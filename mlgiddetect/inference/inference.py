import os
import sys
import logging
import numpy as np
import onnxruntime as rt
from mlgiddetect.utils import path_utils
from mlgiddetect.dataloader import ImageContainer
from mlgiddetect.geometry import WindowedResults
from mlgiddetect.inference import dino_graph
from mlgiddetect.inference.tensorrt_dino import TensorRTSession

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


def _tensorrt_session(model_path, skip_blocks):
    """The TensorRT session, or None if it cannot be set up on this machine."""
    try:
        try:
            return TensorRTSession(model_path, skip_blocks)
        except dino_graph.NoSkippableBlocks as e:
            logging.warning('MODEL.SKIP_BLOCKS: %s. Running the full model.', e)
            return TensorRTSession(model_path, False)
    except ImportError as e:
        logging.warning('MODEL.TENSORRT: %s. Using ONNX Runtime instead. See the README section on TensorRT '
                        'for the packages that are needed.', e)
    except Exception:
        logging.warning('MODEL.TENSORRT could not be set up, using ONNX Runtime instead.', exc_info=True)
    return None


def _model_without_blocks(model_path, sess_options):
    """The model without the skipped backbone blocks, serialized for ONNX Runtime; the file path if that fails."""
    try:
        import onnx
        model = dino_graph.skip_backbone_blocks(onnx.load(model_path, load_external_data=False))
        #weights in separate files stay there (together they can exceed the 2 GB limit of a serialized model);
        #ONNX Runtime is told to read them from the folder of the model
        sess_options.add_session_config_entry('session.model_external_initializers_file_folder_path',
                                              os.path.dirname(os.path.abspath(model_path)))
        return model.SerializeToString()
    except (ImportError, ValueError) as e:
        logging.warning('MODEL.SKIP_BLOCKS: %s. Running the full model.', e)
        return model_path


class Inference:
    def __init__(self, config, model_path=None, skip_blocks=None):
        """skip_blocks: overrides MODEL.SKIP_BLOCKS for this model."""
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

        if skip_blocks is None:
            skip_blocks = getattr(config, 'MODEL_SKIP_BLOCKS', False)
        if skip_blocks and config.MODEL_TYPE != 'dino':
            logging.warning('MODEL.SKIP_BLOCKS is only supported for dino models, ignoring it.')
            skip_blocks = False

        if getattr(config, 'MODEL_TENSORRT', False):
            if config.MODEL_TYPE != 'dino':
                logging.warning('MODEL.TENSORRT is only supported for dino models, ignoring it.')
            elif not use_gpu:
                logging.warning('MODEL.TENSORRT needs a usable GPU, using the CPU.')
            else:
                self.sess = _tensorrt_session(model_path, skip_blocks)
                if self.sess is not None:
                    logging.info('Using TensorRT (FP16)%s', ' with backbone blocks skipped' if self.sess.skips_blocks else '')
                    return

        model = _model_without_blocks(model_path, sess_options) if skip_blocks else model_path
        try:
            self.sess = rt.InferenceSession(model, providers=preferred_providers, sess_options=sess_options)
        except Exception:
            if model is model_path:
                raise
            #old ONNX Runtime versions cannot find separate weight files of an edited model
            logging.warning('MODEL.SKIP_BLOCKS: ONNX Runtime could not load the reduced model. Running the full model.',
                            exc_info=True)
            self.sess = rt.InferenceSession(model_path, providers=preferred_providers, sess_options=sess_options)
        if use_gpu and 'CUDAExecutionProvider' not in self.sess.get_providers():
            logging.warning('A GPU was found but ONNX Runtime could not use it (are the CUDA 12 libraries missing?). '
                            'Running on the CPU. See the GPU installation in the README.')

    def infer(self, img_container: ImageContainer, use_raw=False):
        """Run the model. For an image run in several 90 degree windows (converted_polar_image has
        N > 1 entries) every window is run on its own and a ``WindowedResults`` list is returned."""
        if use_raw:
            return self._run(img_container.raw_polar_image.astype(np.float32))
        images = img_container.converted_polar_image.astype(np.float32)
        if images.shape[0] == 1:
            return self._run(images)
        return WindowedResults(self._run(images[i:i + 1]) for i in range(images.shape[0]))

    def _run(self, image):
        # Run inference with ONNX Runtime
        input_name = self.sess.get_inputs()[0].name

        try:
            return self.sess.run(None, {input_name: image})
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
        #block skipping was chosen for the base model; it costs the ssl_pretrain model much more AP
        return [Inference(config, model_path=base), Inference(config, model_path=ensemble, skip_blocks=False)]
    return [Inference(config, model_path=base)]