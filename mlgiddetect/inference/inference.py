import os
import sys
import hashlib
import logging
from importlib import metadata
from pathlib import Path
import numpy as np
import onnxruntime as rt
from mlgiddetect.utils import path_utils
from mlgiddetect.dataloader import ImageContainer

def _cuda_driver_usable():
    """The onnxruntime-gpu wheel always lists CUDAExecutionProvider in
    get_available_providers() — that reflects what is compiled into the wheel,
    not whether the machine has a driver/GPU. Requesting the CUDA EP without one
    segfaults on some ORT versions (e.g. 1.19.2), so probe the driver directly."""
    import ctypes
    try:
        libcuda = ctypes.CDLL("libcuda.so.1" if sys.platform != "win32" else "nvcuda.dll")
    except OSError:
        return False
    count = ctypes.c_int(0)
    return (libcuda.cuInit(0) == 0 and
            libcuda.cuDeviceGetCount(ctypes.byref(count)) == 0 and
            count.value > 0)


def _engine_cache_dir(model_path):
    """Folder for the compiled TensorRT engine of one model.

    ONNX Runtime re-uses a cached engine without noticing that the model or the libraries changed,
    so the folder name contains the model file (path, size, mtime) and both library versions."""
    stat = os.stat(model_path)
    try:
        trt_version = metadata.version('tensorrt-cu12-libs')
    except metadata.PackageNotFoundError:
        trt_version = 'system'
    key = f'{os.path.abspath(model_path)}|{stat.st_size}|{stat.st_mtime_ns}|{rt.__version__}|{trt_version}'
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return path_utils.get_data_dir() / 'trt_cache' / f'{Path(model_path).stem}-{digest}'


def _tensorrt_provider(model_path):
    """The TensorRT (FP16) provider entry, or None if TensorRT cannot be used on this machine."""
    if 'TensorrtExecutionProvider' not in rt.get_available_providers():
        logging.warning('MODEL.TENSORRT: this onnxruntime build has no TensorRT provider, using CUDA.')
        return None
    try:
        import tensorrt_libs  # noqa: F401  (pip package; importing it loads the TensorRT libraries)
    except ImportError:
        pass  # a system-wide TensorRT installation works as well
    import ctypes
    try:
        ctypes.CDLL('nvinfer_10.dll' if sys.platform == 'win32' else 'libnvinfer.so.10')
    except OSError:
        logging.warning('MODEL.TENSORRT: the TensorRT 10 libraries were not found, using CUDA. Install them with\n'
                        '  pip install "tensorrt-cu12-libs>=10.9,<11" --extra-index-url https://pypi.nvidia.com')
        return None
    cache_dir = _engine_cache_dir(model_path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return ('TensorrtExecutionProvider', {'trt_fp16_enable': 'True',
                                          'trt_engine_cache_enable': 'True',
                                          'trt_engine_cache_path': str(cache_dir)})


class Inference:
    def __init__(self, config, model_path=None):
        self.config = config
        if model_path is None:
            model_path = path_utils.get_model_path(config)
        if model_path is None:
            logging.error('could not get model file. Exiting')
            sys.exit()

        sess_options = rt.SessionOptions()
        sess_options.log_severity_level = 3
        # Set intra-op threads explicitly so onnxruntime does NOT auto-pin CPU affinity
        # (pthread_setaffinity_np fails + floods stderr on cgroup-restricted SLURM nodes).
        sess_options.intra_op_num_threads = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
        logging.info("Loading model")
        available_providers = rt.get_available_providers()
        # onnxruntime GPU inference does NOT depend on torch's CUDA build, so we do not gate on
        # torch.cuda.is_available() (the conda env may ship a CPU-only torch while onnxruntime-gpu
        # + the CUDA runtime are present). Gate only on the provider being available.
        use_gpu = (
            "CUDAExecutionProvider" in available_providers and
            not config.MODEL_FORCE_CPU and
            _cuda_driver_usable()
        )

        # Keep CPU in the list so ORT falls back instead of failing outright
        # if the CUDA EP cannot be initialized despite a usable driver.
        preferred_providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_gpu \
            else ["CPUExecutionProvider"]

        if use_gpu:
            logging.info("Using the GPU for inference")
            sess_options.intra_op_num_threads = 1

        tensorrt = None
        if getattr(config, 'MODEL_TENSORRT', False):
            if config.MODEL_TYPE != 'dino':
                logging.warning('MODEL.TENSORRT is only supported for dino models, ignoring it.')
            elif use_gpu:
                tensorrt = _tensorrt_provider(model_path)
            else:
                logging.warning('MODEL.TENSORRT needs a usable GPU, using the CPU.')
        if tensorrt:
            preferred_providers.insert(0, tensorrt)
            logging.info('Using TensorRT (FP16). The first start builds the engine, which can take a few minutes.')

        self.sess = rt.InferenceSession(model_path, providers=preferred_providers, sess_options=sess_options)
        if tensorrt and self.sess.get_providers()[0] != 'TensorrtExecutionProvider':
            logging.warning('TensorRT could not be initialised, running on %s instead.', self.sess.get_providers()[0])

    def infer(self, img_container: ImageContainer, use_raw=False):
        # Run inference with ONNX Runtime
        input_name = self.sess.get_inputs()[0].name

        try:
            if use_raw:
                return self.sess.run(None, {input_name: img_container.raw_polar_image.astype(np.float32)})
            else:
                return self.sess.run(None, {input_name: img_container.converted_polar_image.astype(np.float32)})
        except rt.capi.onnxruntime_pybind11_state.RuntimeException as e:
            error_message = str(e)
            if "Failed to allocate memory" in error_message or "BFCArena::AllocateRawInternal" in error_message:
                logging.error("GPU memory allocation failed. Consider using CPU execution with the option FORCE_CPU = True")
                # Optionally, re-raise or handle gracefully
                raise MemoryError("GPU memory exhausted during inference.") from e
            else:
                # Re-raise unexpected RuntimeExceptions
                raise


def _resolve_onnx(config, value):
    """Map an ONNX config value to a model path.

    'base'                 -> the default model mlgidDETECT downloads for MODEL_TYPE
                              (path_utils.get_model_path).
    a MODEL_URLS keyword   -> that named downloadable model, e.g. 'dino_old' (the legacy
                              91-class model) or a future 'ssl_pretrain'; cached as <keyword>.onnx.
    anything else          -> treated as a path to an .onnx file.
    """
    if value == 'base':
        return path_utils.get_model_path(config)
    if value in path_utils.MODEL_URLS:
        return path_utils.get_named_model_path(config, value)
    return value


def load_sessions(config):
    """Build the inference session(s) for this run.

    MODEL.ONNX_BASE is the model used on its own; MODEL.ONNX_ENSEMBLE is fused with it when
    MODEL.ENSEMBLE_ENABLED is True (dino only). Each value is either a path to an .onnx file
    or the keyword 'base' (the auto-downloaded default model for MODEL_TYPE).

    dino + ENSEMBLE_ENABLED -> [ONNX_BASE, ONNX_ENSEMBLE]  (fused by ensemble_postprocessing)
    otherwise               -> [ONNX_BASE]                 (faster_rcnn always lands here)
    """
    base = _resolve_onnx(config, config.MODEL_ONNX_BASE)
    if config.MODEL_TYPE == 'dino' and config.MODEL_ENSEMBLE_ENABLED:
        if config.MODEL_ONNX_ENSEMBLE is None:
            logging.warning('MODEL.ENSEMBLE_ENABLED is True but MODEL.ONNX_ENSEMBLE is unset; '
                            'running ONNX_BASE alone.')
            return [Inference(config, model_path=base)]
        ensemble = _resolve_onnx(config, config.MODEL_ONNX_ENSEMBLE)
        return [Inference(config, model_path=base), Inference(config, model_path=ensemble)]
    return [Inference(config, model_path=base)]