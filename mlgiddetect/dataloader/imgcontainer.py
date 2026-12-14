from dataclasses import dataclass, field
from typing import Tuple
import numpy as np

DEFAULT_POLAR_SHAPE: Tuple[int, int] = (512, 512)

@dataclass
class Labels():
    """Container for the labeled peaks. Exists for reciprocal- and polar shape."""

    boxes: list = field(default_factory=list)
    split_boxes: list = field(default_factory=list)
    radii: list = field(default_factory=list)
    widths: list = field(default_factory=list)
    angles: list = field(default_factory=list)
    angles_std: list = field(default_factory=list)
    confidences: list = field(default_factory=list)
    intensities: list = field(default_factory=list)
    background_levels: list = field(default_factory=list)
    background_slopes: list = field(default_factory=list)
    is_ring: list = field(default_factory=list)
    visibility: list = field(default_factory=list)
    img_nr: int = 0
    img_name: str = None
    peak_height: int = 0

    
    def get_num_low_conf(self):
        return np.count_nonzero(self.confidences == 0.1)
    
    def get_num_med_conf(self):
        return np.count_nonzero(self.confidences == 0.5)
    
    def get_num_high_conf(self):
        return np.count_nonzero(self.confidences == 1)

    def __len__(self):
        return len(self.boxes)

@dataclass
class ImageContainer:
    """Container for GIWAXS images. Contains the image in raw and polar coordinates."""
    config = None
    raw_reciprocal: np.ndarray = None
    raw_polar_image: np.ndarray = field(init=False)
    converted_polar_image: np.ndarray = field(init=False)
    split_polar_images: np.array = field(init=False)
    #image mask, necessary to calculate the linear profile
    converted_mask: np.ndarray = field(init=False)
    polar_img_shape: tuple = DEFAULT_POLAR_SHAPE
    q_z: float = None
    q_xy: float = None
    #full q axes (first/last value give the image's q range; may start above 0 or be negative for q_xy)
    q_xy_axis = None
    q_z_axis = None
    beam_center_x = None
    beam_center_y = None
    h5_group = None
    nr: int = None
    qzqxyboxes : np.array = None
    boxes: np.array = None
    scores: np.array = None
    radius: np.array = None
    radius_width: np.array = None
    angle: np.array = None
    angle_width = None
    reciprocal_labels: Labels = field(default_factory=Labels)
    polar_labels: Labels = field(default_factory=Labels)
    is_ring: np.array = None

    def __post_init__(self):
        if self.config is not None:
            self.polar_img_shape: tuple = self.config.PREPROCESSING_POLAR_SHAPE

    def from_pygid(self, config, raw_reciprocal_img, q_z, q_xy, i, q_z_axis=None, q_xy_axis=None):
        """q_z / q_xy are the last values of the axes. Pass the full axes (q_z_axis / q_xy_axis) if the
        image does not start at q = 0, e.g. negative q_xy (0-180 degrees) or a beam outside the image.
        Without axes the image is assumed to span q = 0 ... q_z (rows) and 0 ... q_xy (columns)."""
        self.config = config
        self.raw_reciprocal = raw_reciprocal_img
        self.q_z = q_z
        self.q_xy = q_xy
        self.nr = i
        if q_xy_axis is not None and q_z_axis is not None:
            self.q_xy_axis, self.q_z_axis = q_xy_axis, q_z_axis
            config.GEO_QXY_RANGE = (float(q_xy_axis[0]), float(q_xy_axis[-1]))
            config.GEO_QZ_RANGE = (float(q_z_axis[0]), float(q_z_axis[-1]))
        else:
            config.GEO_QXY_RANGE = (0., float(q_xy))
            config.GEO_QZ_RANGE = (0., float(q_z))
        self.config.GEO_RECIPROCAL_SHAPE = list(raw_reciprocal_img.shape)
        self.config.GEO_PIXELPERANGSTROEM = config.GEO_RECIPROCAL_SHAPE[0] / q_z
        return self