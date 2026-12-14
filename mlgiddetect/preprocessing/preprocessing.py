import sys
import numpy as np
import cv2
import logging

try:
    import cupy as cp
except ImportError:
    cp = None  # CuPy not available

from mlgiddetect.geometry import PolarGeometry
from mlgiddetect.preprocessing import (preprocess_geometry, contrast_correction, add_batch_and_color_channel,
                                        grayscale_to_color)

def standard_preprocessing(config, raw_reciprocal_img: np.array, counter = None):

    config.GEO_RECIPROCAL_SHAPE = list(raw_reciprocal_img.shape)
    if (config.ROI_ANGLE_RANGE is not None or config.ROI_Q_RANGE is not None) and \
            (config.PREPROCESSING_QUAZIPOLAR or not config.PREPROCESSING_POLAR_CONVERSION):
        raise ValueError('The detection region (ROI_ANGLE_RANGE / ROI_Q_RANGE) needs the regular polar conversion: '
                         'PREPROCESSING_POLAR_CONVERSION: True and PREPROCESSING_QUAZIPOLAR: False.')
    if config.PREPROCESSING_QUAZIPOLAR and (config.GEO_QXY_RANGE is not None and config.GEO_QXY_RANGE[0] != 0 or
                                            config.GEO_QZ_RANGE is not None and config.GEO_QZ_RANGE[0] != 0):
        logging.warning('QUAZIPOLAR assumes an image that starts at q = 0; negative q_xy / a beam outside the image '
                        'are only supported with the regular polar conversion.')

    if config.PREPROCESSING_CUDA:
        gpu_img = cv2.cuda_GpuMat()
        gpu_img.upload(raw_reciprocal_img)
        raw_reciprocal_img = gpu_img
        
    #conversion to polar coordinates
    if config.PREPROCESSING_POLAR_CONVERSION:
        raw_polar_img = preprocess_geometry(config, raw_reciprocal_img)
    else:
        raw_polar_img = raw_reciprocal_img

    geometry = PolarGeometry.from_config(config) if config.PREPROCESSING_POLAR_CONVERSION and not config.PREPROCESSING_QUAZIPOLAR else None
    if geometry is not None and not geometry.is_single_window:
        return _windowed_contrast_correction(config, geometry, raw_polar_img)

    equalized_polar, mask = contrast_correction(config, raw_polar_img)
    equalized_polar = add_batch_and_color_channel(equalized_polar)
    mask = add_batch_and_color_channel(mask)

    if config.PREPROCESSING_CUDA:
        equalized_polar = cp.asnumpy(equalized_polar)
        raw_polar_img = cp.asnumpy(raw_polar_img)
        mask = cp.asnumpy(mask)

    return equalized_polar, raw_polar_img, mask


def _windowed_contrast_correction(config, geometry: PolarGeometry, raw_polar_canvas):
    """Image wider than 90 degrees: cut the polar canvas into 90 degree windows and run the contrast
    correction on every window on its own, so each window looks like a normal training image.

    Returns the windows as (N, 1, rows, cols) model input, the full raw canvas (canvas_rows, cols) and
    the masks (N, 1, rows, cols). The windows are the ones of ``geometry.windows()`` (same order).
    """
    if config.PREPROCESSING_CUDA:
        raw_polar_canvas = raw_polar_canvas.download()
    cuda = config.PREPROCESSING_CUDA
    config.PREPROCESSING_CUDA = False  #contrast correction of the windows runs on the CPU
    try:
        inputs, masks = [], []
        for window in geometry.windows():
            part = np.ascontiguousarray(geometry.crop_window(raw_polar_canvas, window)).copy()
            equalized, mask = contrast_correction(config, part)
            inputs.append(add_batch_and_color_channel(equalized)[0])
            masks.append(add_batch_and_color_channel(mask)[0])
    finally:
        config.PREPROCESSING_CUDA = cuda
    return np.stack(inputs), raw_polar_canvas, np.stack(masks)
