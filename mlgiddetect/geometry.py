"""Single source of truth for the reciprocal-space <-> polar-image geometry.

The ONNX models take a fixed ``[1, 1, 512, 1024]`` input: 512 rows span exactly 90 degrees
(angle measured from the q_xy axis) and 1024 columns span r = 0 ... q_max. To detect on images
that are *not* a full first quadrant (negative q_xy -> up to 180 degrees; beam outside the image
-> only a part of 0-90 degrees) the model's pixel geometry is kept fixed and only the content that
is put into the window changes:

* the polar grid is centred on the *true* origin q = (0, 0), which may lie outside the array
  (``cv2.remap`` returns 0 outside the image, and zeros are masked in the contrast correction),
* the angular scale is fixed (``90 / (rows - 1)`` degrees per sampled row); it is never stretched
  to the data,
* an angular canvas wider than 90 degrees is cut into 90-degree windows, the model is run on each
  window and the boxes are put back into one global coordinate system.

Box coordinates ("label convention", identical to the training labels): x = r / q_max * cols and
y = angle / 90 * rows. In this convention a box in the global canvas decodes with the same two
constants as before, so :func:`mlgiddetect.postprocessing.geometry.polar_to_q` does not change.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple
import logging
import numpy as np

DEFAULT_POLAR_SHAPE: Tuple[int, int] = (512, 1024)
#slack (degrees) when deciding whether an image extends beyond 90 degrees
_ANGLE_TOL = 0.5


@dataclass(frozen=True)
class Window:
    """One 90-degree window of the polar canvas."""
    #first canvas row of the window
    start: int
    #True: the rows of the window are reversed (mirror about the window's centre)
    flip: bool = False
    #global (label-convention) y-range inside which boxes of this window are trusted
    y_lo: float = -np.inf
    y_hi: float = np.inf


@dataclass(frozen=True)
class PolarGeometry:
    #(rows, cols) of the reciprocal-space image: rows run along q_z, columns along q_xy
    img_shape: Tuple[int, int]
    #[q_min, q_max] of the image axes (value of the first / last pixel centre)
    q_xy_range: Tuple[float, float]
    q_z_range: Tuple[float, float]
    polar_shape: Tuple[int, int] = DEFAULT_POLAR_SHAPE
    #'sliding' (50 % overlapping windows) or 'mirror' (0-90 and the mirrored 90-180 window)
    window_mode: str = 'sliding'
    #boxes closer than this (degrees) to an internal window edge are dropped (seen centred elsewhere)
    window_margin_deg: float = 6.0

    # ----------------------------------------------------------------- construction
    @classmethod
    def from_config(cls, config, img_shape=None) -> 'PolarGeometry':
        """Build the geometry from the GEO_* / PREPROCESSING_* config values.

        Without ``GEO_QXY_RANGE`` / ``GEO_QZ_RANGE`` the legacy assumption is used: the first pixel
        is q = 0 and the pixel size is ``1 / GEO_PIXELPERANGSTROEM``.
        """
        shape = tuple(img_shape if img_shape is not None else config.GEO_RECIPROCAL_SHAPE)
        qxy = getattr(config, 'GEO_QXY_RANGE', None)
        qz = getattr(config, 'GEO_QZ_RANGE', None)
        if qxy is None:
            qxy = (0., (shape[1] - 1) / config.GEO_PIXELPERANGSTROEM)
        if qz is None:
            qz = (0., (shape[0] - 1) / config.GEO_PIXELPERANGSTROEM)
        return cls(img_shape=shape,
                   q_xy_range=(float(qxy[0]), float(qxy[1])),
                   q_z_range=(float(qz[0]), float(qz[1])),
                   polar_shape=tuple(config.PREPROCESSING_POLAR_SHAPE),
                   window_mode=getattr(config, 'PREPROCESSING_WINDOW_MODE', 'sliding'),
                   window_margin_deg=getattr(config, 'PREPROCESSING_WINDOW_MARGIN_DEG', 6.0))

    # ----------------------------------------------------------------- reciprocal image
    @property
    def dq_xy(self) -> float:
        return (self.q_xy_range[1] - self.q_xy_range[0]) / (self.img_shape[1] - 1)

    @property
    def dq_z(self) -> float:
        return (self.q_z_range[1] - self.q_z_range[0]) / (self.img_shape[0] - 1)

    @property
    def beam_center_px(self) -> Tuple[float, float]:
        """(x0, z0): pixel position of q = (0, 0). May be negative / outside the array."""
        return (-self.q_xy_range[0] / self.dq_xy, -self.q_z_range[0] / self.dq_z)

    @property
    def q_max(self) -> float:
        """Distance from the true origin to the farthest image corner (= right edge of the polar image)."""
        xs = np.abs(self.q_xy_range)
        zs = np.abs(self.q_z_range)
        return float(np.hypot(xs.max(), zs.max()))

    def angular_extent(self) -> Tuple[float, float]:
        """(min, max) polar angle in degrees (from +q_xy) covered by the image corners."""
        if self.q_z_range[0] < -1e-9:
            logging.warning('Negative q_z is not supported; the part below q_z = 0 is ignored.')
        zs = [max(z, 0.) for z in self.q_z_range]
        angles = [np.degrees(np.arctan2(z, x)) for x in self.q_xy_range for z in zs]
        return float(min(angles)), float(max(angles))

    # ----------------------------------------------------------------- polar canvas
    @property
    def window_rows(self) -> int:
        return int(self.polar_shape[0])

    @property
    def deg_per_row(self) -> float:
        """Angular step of the sampled rows (same as the legacy linspace(0, 90, rows))."""
        return 90. / (self.window_rows - 1)

    @property
    def canvas_rows(self) -> int:
        """Rows of the full polar canvas: one window for <= 90 degrees, else 0-180 degrees."""
        if self.angular_extent()[1] <= 90. + _ANGLE_TOL:
            return self.window_rows
        return 2 * (self.window_rows - 1) + 1

    @property
    def is_single_window(self) -> bool:
        return self.canvas_rows == self.window_rows

    def polar_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        """Sampling maps (x_px, z_px), each (canvas_rows, cols), for ``cv2.remap`` on the reciprocal image.

        The grid is fixed (phi from 0, r from 0) and does not depend on the data.
        """
        rows, cols = self.canvas_rows, self.polar_shape[1]
        phi = np.deg2rad(np.arange(rows, dtype=np.float64) * self.deg_per_row)
        r = np.linspace(0., self.q_max, cols)
        qxy = r[None, :] * np.cos(phi)[:, None]
        qz = r[None, :] * np.sin(phi)[:, None]
        x_px = (qxy - self.q_xy_range[0]) / self.dq_xy
        z_px = (qz - self.q_z_range[0]) / self.dq_z
        return x_px, z_px

    # ----------------------------------------------------------------- windows
    def _label_offset(self, start: int) -> float:
        """Label-convention y offset of a window starting at canvas row ``start``."""
        return start * self.window_rows / (self.window_rows - 1)

    def windows(self) -> List[Window]:
        """Windows that cover the image (windows without image content are left out)."""
        hw = self.window_rows
        if self.is_single_window:
            return [Window(0, False)]

        n = self.canvas_rows
        margin = int(round(self.window_margin_deg / self.deg_per_row))
        if self.window_mode == 'mirror':
            specs = [(0, False), (n - hw, True)]
            margin = 0
        else:
            k = int(np.ceil((n - hw) / (hw / 2))) + 1
            specs = [(int(round(s)), False) for s in np.linspace(0, n - hw, k)]

        lo, hi = self.angular_extent()
        #windows that contain image content; a sliver of < 2 degrees is left to the neighbouring window
        kept = [(start, flip) for start, flip in specs
                if min(hi, (start + hw - 1) * self.deg_per_row) - max(lo, start * self.deg_per_row) >= 2.]
        if not kept:
            kept = [specs[int(np.argmax([min(hi, (st + hw - 1) * self.deg_per_row) - max(lo, st * self.deg_per_row)
                                         for st, _ in specs]))]]

        out = []
        for start, flip in kept:
            y0, y1 = self._label_offset(start), self._label_offset(start) + hw
            #only edges that are shared with another kept window are margin-protected
            has_prev = any(st < start for st, _ in kept)
            has_next = any(st > start for st, _ in kept)
            y_lo = y0 + margin if has_prev else -np.inf
            y_hi = y1 - margin if has_next else np.inf
            out.append(Window(start, flip, y_lo, y_hi))
        return out

    def crop_window(self, canvas: np.ndarray, window: Window) -> np.ndarray:
        """Cut one window out of the polar canvas (rows reversed for mirrored windows)."""
        part = canvas[window.start:window.start + self.window_rows]
        return part[::-1] if window.flip else part

    def window_boxes_to_global(self, boxes: np.ndarray, window: Window) -> np.ndarray:
        """(N, 4) xyxy boxes in window label coordinates -> global canvas label coordinates."""
        out = np.array(boxes, dtype=np.float64, copy=True)
        off = self._label_offset(window.start)
        if window.flip:
            y1 = off + self.window_rows - boxes[:, 3]
            y2 = off + self.window_rows - boxes[:, 1]
            out[:, 1], out[:, 3] = y1, y2
        else:
            out[:, 1] += off
            out[:, 3] += off
        return out

    def trusted(self, boxes_global: np.ndarray, window: Window) -> np.ndarray:
        """Boolean mask of boxes whose centre lies in the window's trusted y-range."""
        cy = (boxes_global[:, 1] + boxes_global[:, 3]) / 2
        return (cy >= window.y_lo) & (cy <= window.y_hi)

    # ----------------------------------------------------------------- label <-> q
    def q_to_polar_boxes(self, radius, radius_width, angle, angle_width) -> np.ndarray:
        """(N, 4) xyxy boxes in global label coordinates from peak parameters (q units / degrees)."""
        rows, cols = self.polar_shape[0], self.polar_shape[1]
        r_px = np.asarray(radius, dtype=np.float64) / self.q_max * cols
        r_half = np.asarray(radius_width, dtype=np.float64) / self.q_max * cols / 2
        a_px = np.asarray(angle, dtype=np.float64) * rows / 90.
        a_half = np.asarray(angle_width, dtype=np.float64) * rows / 90. / 2
        return np.stack([r_px - r_half, a_px - a_half, r_px + r_half, a_px + a_half], axis=-1)


class WindowedResults(list):
    """Raw model outputs of an image that was run in several windows: one entry per window
    (each entry is the usual ``sess.run`` output list), in the order of ``PolarGeometry.windows()``."""


def stitch_windows(geometry: PolarGeometry, windows_img: np.ndarray) -> np.ndarray:
    """Merge the (N, 1, rows, cols) model inputs into one (canvas_rows, cols) image (for plotting)."""
    wins = geometry.windows()
    imgs = np.asarray(windows_img)
    if len(wins) == 1:
        return imgs[0, 0]
    canvas = np.zeros((geometry.canvas_rows, imgs.shape[-1]), dtype=imgs.dtype)
    for w, img in zip(wins, imgs):
        img = img[0][::-1] if w.flip else img[0]
        part = canvas[w.start:w.start + geometry.window_rows]
        np.maximum(part, img, out=part)
    return canvas
