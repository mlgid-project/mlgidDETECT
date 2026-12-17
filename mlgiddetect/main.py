"""Peak detection from the command line: the ``mlgiddetect`` command, or ``python main.py`` in a checkout."""
import argparse
import logging
import multiprocessing as mp
import os

import numpy as np

from mlgiddetect.configuration import Config
from mlgiddetect.inference import load_sessions
from mlgiddetect.preprocessing import standard_preprocessing
from mlgiddetect.postprocessing import standard_postprocessing
from mlgiddetect.postprocessing.postprocessing import ensemble_postprocessing
from mlgiddetect.dataloader import load_img_from_disk, PyGIDDataset
from mlgiddetect.evaluation import eval_on_dataset
from mlgiddetect.export import plot_img_with_boxes, export_pygid_h5
from mlgiddetect.geometry import PolarGeometry, stitch_windows


def _parser():
    parser = argparse.ArgumentParser(prog='mlgiddetect', description='Peak detection in GIWAXS images.')
    parser.add_argument('--config_file', help='path to a config file, such as dino.yaml')
    parser.add_argument('--input_dataset', help='dataset (.h5) to detect in')
    parser.add_argument('--image_path', help='single image to detect in')
    parser.add_argument('--onnx_path', help='model to use: a keyword or an .onnx file (MODEL.ONNX_BASE)')
    parser.add_argument('--output_folder')
    parser.add_argument('--epoch', help='epoch, for training purposes')
    return parser


def _config(args, default_config):
    """The config file (--config_file, else default_config, else the built-in settings) with the arguments applied."""
    config_file = args.config_file or default_config
    config = Config(config_file, args)
    if config_file is None:
        config.POSTPROCESSING_CLASSAWARE_NMS = True     #as in the config files; the current dino models need it
    if args.image_path and not args.input_dataset:
        config.INPUT_DATASET = None     #an input named on the command line wins over one of the config file
    if args.onnx_path:
        config.MODEL_ONNX_BASE = args.onnx_path
    if args.output_folder:
        config.OUTPUT_FOLDER = args.output_folder
    return config


def _detect(config, sessions, img_container):
    if len(sessions) > 1:
        config.POSTPROCESSING_CLASSAWARE_NMS = True
        return ensemble_postprocessing(img_container, [s.infer(img_container) for s in sessions])
    return standard_postprocessing(img_container, sessions[0].infer(img_container))


def main(argv=None, default_config=None):
    """default_config: the config file to use without --config_file (None: the built-in settings)."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    mp.set_start_method('spawn', force=True)    #the dataset loaders run in their own process

    config = _config(args, default_config)
    if config.INPUT_DATASET:
        #evaluation on labeled dataset
        if config.INPUT_LABELED:
            eval_on_dataset(config, standard_preprocessing)
        else:
            #add detected boxes to PyGIDDataset dataset
            dataset = PyGIDDataset(config, config.INPUT_DATASET, preprocess_func=standard_preprocessing, buffer_size=10)
            sessions = load_sessions(config)
            for i, img_container in enumerate(dataset):
                logging.info("Processing image %s", i)
                dataset.export_pygid(_detect(config, sessions, img_container))
            dataset.close()

    elif config.INPUT_IMGPATH:
        #peak detection on single image
        sessions = load_sessions(config)
        img_container = load_img_from_disk(config)
        img_container.converted_polar_image, img_container.raw_polar_image, img_container.converted_mask = standard_preprocessing(config, img_container.raw_reciprocal)
        img_container = _detect(config, sessions, img_container)
        os.makedirs(config.OUTPUT_FOLDER, exist_ok=True)
        #images spanning more than 90 degrees were run in several windows -> plot the stitched polar canvas
        polar_canvas = stitch_windows(PolarGeometry.from_config(config), img_container.converted_polar_image)
        plot_img_with_boxes(config, polar_canvas[:, :, np.newaxis], img_container.scores, img_container.boxes, config.OUTPUT_FOLDER, name='testoutput')
        export_pygid_h5(config, img_container=img_container)

    else:
        parser.error('nothing to detect in: give --input_dataset or --image_path, '
                     'or a --config_file that sets INPUT.DATASET or INPUT.IMGPATH')


if __name__ == '__main__':
    main()
