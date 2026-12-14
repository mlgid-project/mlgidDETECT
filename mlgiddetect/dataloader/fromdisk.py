import tifffile
import numpy as np
import logging
from mlgiddetect.dataloader import ImageContainer
logging.getLogger('PIL').setLevel(logging.INFO)

def load_img_from_disk(config):
    img_container = ImageContainer()    
    img_container.raw_reciprocal = np.nan_to_num(tifffile.imread(config.INPUT_IMGPATH)).astype(np.float32)
    img_container.nr = 0
    #q ranges of the image in Å⁻¹ (default: 0 ... 2.7 on both axes, beam in the corner). Set GEO_QXY_RANGE / GEO_QZ_RANGE
    #for images with negative q_xy or without the beam.
    if config.GEO_QXY_RANGE is None:
        config.GEO_QXY_RANGE = (0., 2.7)
    if config.GEO_QZ_RANGE is None:
        config.GEO_QZ_RANGE = (0., 2.7)
    img_container.q_xy = config.GEO_QXY_RANGE[1]
    img_container.q_z = config.GEO_QZ_RANGE[1]
    config.GEO_RECIPROCAL_SHAPE = list(img_container.raw_reciprocal.shape)
    config.GEO_PIXELPERANGSTROEM = (config.GEO_RECIPROCAL_SHAPE[0] - 1) / (config.GEO_QZ_RANGE[1] - config.GEO_QZ_RANGE[0])
    img_container.config = config
    logging.info('Loaded image sucessfully from ' + config.INPUT_IMGPATH)    
    return img_container