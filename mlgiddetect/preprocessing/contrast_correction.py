import numpy as np
import cv2
try:
    import cupy as cp
except ImportError:
    cp = None  # CuPy not available

from mlgiddetect.configuration import Config
from mlgiddetect.utils import cv_cuda_gpumat_from_cp_array, cp_array_from_cv_cuda_gpumat
from scipy.ndimage import gaussian_filter

DEFAULT_CLAHE_LIMIT: float = 2000.
DEFAULT_CLAHE_COEF: float = 500.

def normalize_with_std_mean(img: np.array, mean= None, std= None):
    if mean is None:
        mean = 0.485
    if std is None:
        std = 0.229
    return (img - mean) / std

def normalize(img: np.ndarray, nonzero_indices: np.ndarray) -> np.ndarray:
    return (img[nonzero_indices] - np.nanmin(img[nonzero_indices])) / (np.nanmax(img[nonzero_indices]) - np.nanmin(img[nonzero_indices]))


def normalize_image(image, mean=0.5, std=0.1):
    # Convert image to float32
    image = image.astype(np.float32)
    
    # Normalize to range [0, 1], ignoring zeros
    nonzero_indices = image != 0    
    #image = (image - image.min()) / (image.max() - image.min())
    nonzero_values = image[nonzero_indices]
    min_nonzero = np.min(nonzero_values)
    max_nonzero = np.max(nonzero_values)
    image[nonzero_indices] = (image[nonzero_indices] - min_nonzero) / (max_nonzero - min_nonzero)
    
    # Normalize to desired mean and std
    image[nonzero_indices] = image[nonzero_indices] * std + (mean-(std/2))
    
    return image

def clahe_func(img, limit: float = DEFAULT_CLAHE_LIMIT):

    return cv2.createCLAHE(clipLimit=limit, tileGridSize=(1, 1)).apply(img.astype('uint16')).astype(np.float32)

def gaussian(x, amplitude, mean, stddev):
    return amplitude * np.exp(-((x - mean) / stddev) ** 2 / 2)

def _contrast_correction(
        config: Config = None,    
        img: np.array = None, 
        log: bool = True,
        histogram_equalization: bool = True,
        perform_clipping = True,
):
    """Clipping, log and histogram equalization of the pixels that hold data (not zero, not NaN); all others
    become 0. Returns the result and the mask of the data pixels.

    The data pixels are worked on as one vector, which is much faster than picking them out of the image again in
    every step. ``img`` itself is changed by the steps before the first one that makes a new array: by the
    clipping, and without LOG also by the normalization.
    """

    if config: 
        log = config.PREPROCESSING_LOG
        histogram_equalization = config.PREPROCESSING_HISTOGRAMEQUALIZATION
        perform_clipping = config.PREPROCESSING_PERFORMCLIPPING

    if config.PREPROCESSING_CUDA:
        xp = cp
        img = cp_array_from_cv_cuda_gpumat(img)
    else:
        xp = np

    mask = ~xp.isnan(img) & (img != 0)
    data = xp.flatnonzero(mask)
    values = xp.take(img, data)

    if perform_clipping:
        #finding a percentile is the most expensive step here: both reorder one scratch copy, so the second is quick
        scratch = values.copy()
        lower_clip_limit, upper_clip_limit = [
            xp.percentile(scratch, percentile, overwrite_input=True)
            for percentile in (config.PREPROCESSING_LOWERCLIPPINGPERCENTILE, config.PREPROCESSING_HIGHERCLIPPINGPERCENTILE)]
        values = xp.clip(values, lower_clip_limit, upper_clip_limit).astype(img.dtype, copy=False)
        xp.put(img, data, values)

    if log:
        values = xp.log10(xp.abs(values) + 1e-7)
        values = normalize(values, ...)     #... = all of them

    if histogram_equalization:
        values = normalize(values, ...)
        if not log:
            xp.put(img, data, values.astype(img.dtype, copy=False))
            values = xp.take(img, data)
        values = values * 255
        hist_input = values
        if config.PREPROCESSING_CUDA:
            hist_input = cp.asnumpy(hist_input)
        equalized = cv2.equalizeHist(hist_input.astype(np.uint8).reshape(-1, 1)).ravel()
        if config.PREPROCESSING_CUDA:
            equalized = cp.asarray(equalized)
        values = (equalized.astype(values.dtype) / 255).astype(np.float32)

    if log or histogram_equalization:
        result = xp.zeros(img.shape, values.dtype)
        xp.put(result, data, values)
    else:
        result = img
        result[~mask] = 0

    return result, mask

def contrast_correction(config, raw_polar_img: np.array):
    return _contrast_correction(config, raw_polar_img)


def add_batch_and_color_channel(img: np.array):
    img = np.repeat(img[ np.newaxis, :, :], 1, axis=0)
    return np.repeat(img[ np.newaxis, :, :], 1, axis=0)

def grayscale_to_color(img: np.array):
    return np.concatenate((img,)*3, axis=1)

