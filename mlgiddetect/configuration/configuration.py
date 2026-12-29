import os
import sys
import logging
import yaml
import cv2

#settings that have no default in Config but are valid in a config file
OTHER_SETTINGS = {'PREPROCESSING_SPLIT', 'EVAL_EPOCH', 'EVAL_OUTPUT_FOLDER'}


class Config:
    def __init__(self, config_file = None, args = None):
        self.init_default()
        if config_file is not None:
            self.config_file = config_file
            self.load_config()
        if args is not None:
            self.load_args(args)
        self.check_cuda_support()
        self.set_logging_level()
    
    def init_default(self):
        self.GENERAL_DEBUG = False
        #If True, the model is redownloaded each run
        self.MODEL_REDOWNLOAD = False
        #Model type used for inference, can be either "dino" or "faster_rcnn"
        self.MODEL_TYPE = 'dino'
        #If True, force model inference to be performed using the CPU 
        self.MODEL_FORCE_CPU = False
        #If True, run the models with TensorRT in half precision (NVIDIA GPUs only; faster_rcnn partly). Much faster with
        #practically the same detections; falls back to ONNX Runtime if TensorRT cannot be used.
        self.MODEL_TENSORRT = False
        #If True, skip backbone blocks (dino only): 14 of the 18 blocks of the third stage of the Swin-L models, 8 of
        #the 32 blocks of the ViT-H+ flagship models. Faster still, but changes the detections.
        self.MODEL_SKIP_BLOCKS = False
        #if True: activate detection-level ensemble: fuse ONNX_BASE + ONNX_ENSEMBLE (any two models).
        self.MODEL_ENSEMBLE_ENABLED = False
        #'base' -> the default model of MODEL_TYPE; 'base_newbox', 'flagship_oldbox', 'flagship_newbox', 'faster_rcnn'
        #-> that model (downloaded automatically); or a path to an .onnx file.
        self.MODEL_ONNX_BASE = 'base'
        #second model, used only when MODEL_ENSEMBLE_ENABLED is True; the same values as MODEL_ONNX_BASE
        self.MODEL_ONNX_ENSEMBLE = None
        #Input paths to dataset (pygid NeXus h5) or image (e.g. tif)
        self.INPUT_IMGPATH = None
        self.INPUT_DATASET = None
        #Used to evaluate model performance. If True data/analysis/frameXXXXX/fitted_peaks in *.h5 will be treated as GT boxes to calculate APr (only works for datasets not images).  
        self.INPUT_LABELED = False
        #Scale of the reciprocal-space image in pixels per Å⁻¹; overwritten by the loader from the actual data.
        self.GEO_PIXELPERANGSTROEM = 500
        #Pixel dimensions [q_z, q_xy] of the reciprocal-space image; overwritten with the real array shape on load.
        self.GEO_RECIPROCAL_SHAPE = [1501,1501]
        #[min, max] of the q_xy axis (columns) and the q_z axis (rows) of the reciprocal-space image in Å⁻¹.
        #None = legacy assumption: the first pixel is q = 0 and the pixel size is 1/GEO_PIXELPERANGSTROEM.
        #Set e.g. GEO_QXY_RANGE: [-3.5, 3.5] for an image with negative q_xy (angles 0-180) or
        #GEO_QXY_RANGE: [0.5, 3.5] / GEO_QZ_RANGE: [0.3, 3.5] if the beam (q = 0) is outside the image.
        self.GEO_QXY_RANGE = None
        self.GEO_QZ_RANGE = None
        #Detection region (default None = whole image). Only this region is analysed by the model: pixels outside are zero,
        #windows that are not needed are not run and boxes are clipped to the region.
        #[min, max] polar angle in degrees from the +q_xy axis (0 = in-plane, 90 = q_z axis, 180 = -q_xy); either bound may be None (open)
        self.ROI_ANGLE_RANGE = None
        #[min, max] radial |q| = sqrt(q_xy² + q_z²) in Å⁻¹; either bound may be None (open)
        self.ROI_Q_RANGE = None
        #Maximum q value (image-corner diagonal, sqrt(q_z² + q_xy²)) used to convert polar detections back to q; None means it is derived at runtime.
        self.GEO_QMAX = None
        #use CUDA for preprocessing if available
        self.PREPROCESSING_CUDA = False
        #use quazipolar transformation for preprocessing 
        self.PREPROCESSING_QUAZIPOLAR = False
        #flip the image horizontally for preprocessing
        self.PREPROCESSING_FLIPHORIZONTAL = False
        #use to perform polar conversion 
        self.PREPROCESSING_POLAR_CONVERSION = True
        #images spanning more than 90 degrees are run in 90 degree windows: 'sliding' (50% overlap) or 'mirror'
        self.PREPROCESSING_WINDOW_MODE = 'sliding'
        #boxes closer than this many degrees to an internal window edge are dropped (seen centred in the neighbour window)
        self.PREPROCESSING_WINDOW_MARGIN_DEG = 6.0
        #model input size
        self.PREPROCESSING_POLAR_SHAPE = [512,1024]
        #perform clipping of pixel values for preprocessing
        self.PREPROCESSING_PERFORMCLIPPING = True
        #use log contrast correction for preprocessing
        self.PREPROCESSING_LOG = True
        #model trained on histeq input
        self.PREPROCESSING_HISTOGRAMEQUALIZATION = True
        #upper clipping percentile for preprocessing
        self.PREPROCESSING_HIGHERCLIPPINGPERCENTILE = 99.5
        #lower clipping percentile for preprocessing
        self.PREPROCESSING_LOWERCLIPPINGPERCENTILE = 5.0
        #image output folder
        self.OUTPUT_FOLDER = './outputs/'
        #image prefix for saving images
        self.OUTPUT_IMAGEPREFIX = ''
        #minimum score for peaks (eval_on_dataset overrides to 0.1)
        self.POSTPROCESSING_SCORE = 0.4
        #NMS for non-class-aware models (legacy single-class model uses this threshold)
        self.POSTPROCESSING_NMSIOU = 0.4
        #class-aware NMS for the 2-class ring/segment dino model (segment=0, ring=1).
        #Leave False for the legacy single-class (91-class) model. Mirror of mlgidDETECT_DINO.
        self.POSTPROCESSING_CLASSAWARE_NMS = False
        self.POSTPROCESSING_NMSIOU_RING = 0.1
        self.POSTPROCESSING_NMSIOU_SEG = 0.4


    def load_config(self):
        if not os.path.isfile(self.config_file):
            logging.error(f"Configuration file not found: {self.config_file}")
            sys.exit()

        try:        
            with open(self.config_file, 'r', encoding='utf-8') as file:
                config = yaml.safe_load(file)
                logging.debug(f"Configuration successfully loaded from: {self.config_file}")
        except yaml.YAMLError as e:
            logging.error(f"YAML parsing error in config file: {e}")
            sys.exit()
        except Exception as e:
            logging.exception(f"Unexpected error while loading config: {e}")
            sys.exit()

        # Set attributes dynamically
        unknown = []
        for section, settings in config.items():
            if not settings:  #section without active entries (e.g. only commented-out examples)
                continue
            for key, value in settings.items():
                name = f"{section}_{key}"
                if not hasattr(self, name) and name not in OTHER_SETTINGS:
                    unknown.append(name)
                setattr(self, name, value)
        if unknown:
            #settings of earlier versions that were removed, and typos: nothing reads them, so they do no harm
            logging.warning("Unknown settings in %s, ignored: %s. They do not exist (any more) in this version.",
                            self.config_file, ', '.join(f"{name.split('_')[0]}.{name.split('_', 1)[1]}" for name in unknown))


    def load_args(self, args):
        if args.epoch:
            self.EVAL_EPOCH = args.epoch
        if args.output_folder:
            self.EVAL_OUTPUT_FOLDER = args.output_folder
        if args.input_dataset:
            self.INPUT_DATASET = args.input_dataset
        if args.image_path:
            self.INPUT_IMGPATH = args.image_path


    def check_cuda_support(self):
        if self.PREPROCESSING_CUDA and (cv2.cuda.getCudaEnabledDeviceCount() > 0):
            try:
                import cupy as cp
                logging.info("Using CUDA for preprocessing!")
                self.PREPROCESSING_CUDA = True
            except ImportError:
                self.PREPROCESSING_CUDA = False
                logging.info("Cupy not installed, fallback to CPU!")
                logging.info("CUDA support for preprocessing not available. Use the script 'setup_cuda.py' to install it.\n The inference might still run on the GPU though.")
        elif self.PREPROCESSING_CUDA:
            self.PREPROCESSING_CUDA = False
            logging.info("CUDA support for preprocessing not available. Use the script 'setup_cuda.py' to install it.\n The inference might still run on the GPU though.")
        else:
            self.PREPROCESSING_CUDA = False

    def set_logging_level(self):
        if self.GENERAL_DEBUG:
            logging.getLogger().setLevel(logging.DEBUG)
        else:
            logging.getLogger().setLevel(logging.INFO)
