import os
import sys
import logging
import numpy as np
import onnxruntime as rt
from mlgiddetect import model_cache
from mlgiddetect.utils import path_utils
from mlgiddetect.dataloader import ImageContainer
from mlgiddetect.geometry import WindowedResults, EnsembleResults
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
                                              os.path.dirname(os.path.realpath(model_path)))     #follows links
        return model.SerializeToString()
    except (ImportError, ValueError) as e:
        logging.warning('MODEL.SKIP_BLOCKS: %s. Running the full model.', e)
        return model_path


class Inference:
    def __init__(self, config, model_path=None, use_cache=True):
        """model_path: the .onnx file to load. Without it the models of the config are used: MODEL.ONNX_BASE, or
        with MODEL.ENSEMBLE_ENABLED both ONNX_BASE and ONNX_ENSEMBLE (``infer`` then returns EnsembleResults,
        which standard_postprocessing fuses). A model that a running model cache holds with the same settings is
        used from there instead of being loaded (see mlgiddetect.model_cache; use_cache=False loads it here)."""
        self.config = config
        self.members = None
        if model_path is None:
            if _ensemble_requested(config):
                self.members = load_sessions(config)
                return
            model_path = _base_model_path(config)
        if model_path is None:
            logging.error('could not get model file. Exiting')
            sys.exit()

        self._model_path = model_path
        self.sess = model_cache.cached_session(config, model_path) if use_cache else None
        if self.sess is None:
            self._load(config, model_path)
        else:
            self.model_type = _model_type(self.sess)

    def _load(self, config, model_path):
        """Set up the session in this process."""
        sess_options = rt.SessionOptions()
        sess_options.log_severity_level = 3
        # Set intra-op threads explicitly so onnxruntime does NOT auto-pin CPU affinity
        # (pthread_setaffinity_np fails + floods stderr on cgroup-restricted SLURM nodes).
        sess_options.intra_op_num_threads = int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
        logging.info("Loading model %s", model_path)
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

        skip_blocks = getattr(config, 'MODEL_SKIP_BLOCKS', False)

        if getattr(config, 'MODEL_TENSORRT', False):
            if not use_gpu:
                logging.warning('MODEL.TENSORRT needs a usable GPU, using the CPU.')
            else:
                self.sess = _tensorrt_session(model_path, skip_blocks)
                if self.sess is not None:
                    logging.info('Using TensorRT (FP16)%s', ' with backbone blocks skipped' if self.sess.skips_blocks else '')
                    self.model_type = _model_type(self.sess)
                    self._warm_up()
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
        self.model_type = _model_type(self.sess)
        if use_gpu and 'CUDAExecutionProvider' not in self.sess.get_providers():
            logging.warning('A GPU was found but ONNX Runtime could not use it (are the CUDA 12 libraries missing?). '
                            'Running on the CPU. See the GPU installation in the README.')
        self._warm_up()

    def _warm_up(self):
        """The first runs on a GPU are several times slower than the later ones (kernels are loaded, memory is
        allocated). They are made on a dummy image while loading, so the first frame is not held up."""
        if self.sess.get_providers()[0] == 'CPUExecutionProvider':
            return      #nothing to gain, and a run takes long there
        try:
            image = np.random.default_rng(0).random(self.sess.get_inputs()[0].shape).astype(np.float32)
            for _ in range(2):
                self._run(image)
        except Exception:
            logging.warning('The warm-up run of the model failed, the first frame will be slower.', exc_info=True)

    def infer(self, img_container: ImageContainer, use_raw=False):
        """Run the model. For an image run in several 90 degree windows (converted_polar_image has
        N > 1 entries) every window is run on its own and a ``WindowedResults`` list is returned.
        An ensemble returns ``EnsembleResults`` with one of these per model."""
        if self.members is not None:
            return EnsembleResults(member.infer(img_container, use_raw) for member in self.members)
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
        except model_cache.CacheGone:
            logging.warning('The model cache was stopped, loading the model here.')
            self._load(self.config, self._model_path)
            return self._run(image)
        except rt.capi.onnxruntime_pybind11_state.RuntimeException as e:
            error_message = str(e)
            if "Failed to allocate memory" in error_message or "BFCArena::AllocateRawInternal" in error_message:
                logging.error("GPU memory allocation failed. Consider using CPU execution with the option FORCE_CPU = True")
                # Optionally, re-raise or handle gracefully
                raise MemoryError("GPU memory exhausted during inference.") from e
            else:
                # Re-raise unexpected RuntimeExceptions
                raise


#MODEL.ONNX_BASE / ONNX_ENSEMBLE keywords and the downloadable model each one stands for ('base' depends on MODEL.TYPE)
MODEL_KEYWORDS = {'base_newbox': 'base_newbox', 'flagship_oldbox': 'flagship_oldbox',
                  'flagship_newbox': 'flagship_newbox', 'faster_rcnn': 'frcnn', 'frcnn': 'frcnn', 'dino': 'dino'}


#model names of earlier releases (0.2.x) that no longer exist, and what is used instead. Configs written for those
#releases (for example the mlgidBASE examples) keep running, with a warning. Remove this in the release after 0.3.
REMOVED_MODELS = {'ssl_pretrain': 'base_newbox', 'dino_old': 'base'}
_warned_removed = set()


def _current_name(value):
    """The model name to use for a value of ONNX_BASE / ONNX_ENSEMBLE: a removed model name is replaced."""
    if isinstance(value, str) and value in REMOVED_MODELS:
        if value not in _warned_removed:
            _warned_removed.add(value)
            logging.warning("The model '%s' no longer exists, using '%s' instead. Change MODEL.ONNX_BASE / "
                            "ONNX_ENSEMBLE in your settings: the name will not be accepted in the next version.",
                            value, REMOVED_MODELS[value])
        return REMOVED_MODELS[value]
    return value


def _model_type(session):
    """'dino' or 'faster_rcnn', from what the loaded model returns."""
    return 'dino' if 'pred_logits' in [output.name for output in session.get_outputs()] else 'faster_rcnn'


def _resolve_onnx(config, value):
    """Map an ONNX config value to a model path.

    'base'            -> the default model of MODEL.TYPE
    a model keyword   -> that downloadable model (MODEL_KEYWORDS), cached as <name>.onnx
    anything else     -> treated as a path to an .onnx file.
    """
    value = _current_name(value)
    if not value or value == 'base':       #an empty value, e.g. from a form field, is the default
        return path_utils.get_model_path(config)
    if value in MODEL_KEYWORDS:
        return path_utils.get_named_model_path(config, MODEL_KEYWORDS[value])
    return value


def _base_model_path(config):
    base = _current_name(config.MODEL_ONNX_BASE)
    if config.MODEL_TYPE == 'faster_rcnn' and base in MODEL_KEYWORDS and MODEL_KEYWORDS[base] != 'frcnn':
        logging.warning('MODEL.TYPE is faster_rcnn, ignoring MODEL.ONNX_BASE: %s.', base)
        base = 'base'
    return _resolve_onnx(config, base)


def _ensemble_requested(config):
    if not getattr(config, 'MODEL_ENSEMBLE_ENABLED', False):
        return False
    if not getattr(config, 'MODEL_ONNX_ENSEMBLE', None):
        logging.warning('MODEL.ENSEMBLE_ENABLED is True but MODEL.ONNX_ENSEMBLE is unset; running ONNX_BASE alone.')
        return False
    return True


def load_sessions(config):
    """Build the inference session(s) for this run.

    MODEL.ONNX_BASE is the model used on its own; MODEL.ONNX_ENSEMBLE is fused with it when
    MODEL.ENSEMBLE_ENABLED is True. Any two models can be combined. Each value is 'base', a model keyword
    or a path to an .onnx file. MODEL.TENSORRT and MODEL.SKIP_BLOCKS apply to both.

    With MODEL.TYPE 'faster_rcnn' a dino keyword in ONNX_BASE is ignored: the type wins, as programs that let
    the user pick a type pass it on top of a config file.
    """
    base = _base_model_path(config)
    if not _ensemble_requested(config):
        return [Inference(config, model_path=base)]
    ensemble = _resolve_onnx(config, config.MODEL_ONNX_ENSEMBLE)
    return [Inference(config, model_path=base), Inference(config, model_path=ensemble)]
