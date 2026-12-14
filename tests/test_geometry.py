# Geometry tests for images that are not a full first quadrant:
#   a) negative q_xy -> angles 0-180 (run as several 90 degree windows)
#   b) beam (q = 0) outside the image -> only part of 0-90 degrees
# The first block needs no model (forward grid <-> decode round trip), the second runs the full pipeline.

import os
import numpy as np
import pytest

from mlgiddetect.configuration import Config
from mlgiddetect.geometry import PolarGeometry
from mlgiddetect.preprocessing import standard_preprocessing
from mlgiddetect.preprocessing.geometry import calc_polar_image
from mlgiddetect.postprocessing import (boxes_polar_to_reciprocal, boxes_reciprocal_q_to_xy,
                                        polar_to_cartesian, standard_postprocessing)
from mlgiddetect.dataloader import ImageContainer, load_img_from_disk

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_IMG = os.path.join(REPO_ROOT, 'inputs', 'w4_mapbbr32.tif')

N = 400
CASES = {
    #name: (q_xy range, q_z range)
    'default': ((0., 3.), (0., 3.)),
    'negative_qxy': ((-3., 3.), (0., 3.)),
    'beam_outside': ((0.5, 3.), (0.3, 3.)),
    'negative_qxy_beam_outside': ((-3., -0.4), (0.2, 3.)),
}


def _config_and_geometry(qxy, qz, shape):
    config = Config()
    config.GEO_RECIPROCAL_SHAPE = list(shape)
    config.GEO_QXY_RANGE, config.GEO_QZ_RANGE = qxy, qz
    return config, PolarGeometry.from_config(config)


def _blob_image(qxy_range, qz_range, shape, q_xy0, q_z0, sigma=0.03):
    qxy = np.linspace(*qxy_range, shape[1])
    qz = np.linspace(*qz_range, shape[0])
    xx, zz = np.meshgrid(qxy, qz)
    return (np.exp(-((xx - q_xy0) ** 2 + (zz - q_z0) ** 2) / (2 * sigma ** 2)) + 1e-3).astype(np.float32)


def _decode_point(config, x, y):
    """Label-convention polar point -> (q_z, q_xy) through the production decode functions."""
    box = np.array([[x, y, x, y]], dtype=np.float64)
    container = ImageContainer()
    container.config = config
    container = boxes_reciprocal_q_to_xy(config, container, boxes_polar_to_reciprocal(config, box))
    container = polar_to_cartesian(container)
    return container.qzqxyboxes[:, 0]


@pytest.mark.parametrize('case', list(CASES))
def test_forward_grid_and_decode_round_trip(case):
    qxy_range, qz_range = CASES[case]
    shape = (N, N)
    config, geometry = _config_and_geometry(qxy_range, qz_range, shape)
    config.GEO_QMAX = geometry.q_max

    # a blob at a known position inside the image (clearly away from the borders)
    q_xy0 = qxy_range[0] + 0.7 * (qxy_range[1] - qxy_range[0])
    q_z0 = qz_range[0] + 0.6 * (qz_range[1] - qz_range[0])
    img = _blob_image(qxy_range, qz_range, shape, q_xy0, q_z0)

    canvas = calc_polar_image(config, img, geometry)
    assert canvas.shape == (geometry.canvas_rows, config.PREPROCESSING_POLAR_SHAPE[1])
    row, col = np.unravel_index(np.argmax(canvas), canvas.shape)

    rows, cols = config.PREPROCESSING_POLAR_SHAPE
    # label convention of the training labels (x = col * cols / (cols - 1), y = row * rows / (rows - 1))
    q_z, q_xy = _decode_point(config, col * cols / (cols - 1), row * rows / (rows - 1))
    assert q_xy == pytest.approx(q_xy0, abs=0.03)
    assert q_z == pytest.approx(q_z0, abs=0.03)


@pytest.mark.parametrize('mode', ['sliding', 'mirror'])
def test_window_boxes_to_global_matches_canvas(mode):
    shape = (N, 2 * N)
    config, geometry = _config_and_geometry((-3., 3.), (0., 3.), shape)
    config.PREPROCESSING_WINDOW_MODE = mode
    geometry = PolarGeometry.from_config(config)
    rows, cols = config.PREPROCESSING_POLAR_SHAPE
    assert geometry.canvas_rows == 2 * (rows - 1) + 1

    img = _blob_image((-3., 3.), (0., 3.), shape, -1.1, 1.9)
    canvas = calc_polar_image(config, img, geometry)
    crow, ccol = np.unravel_index(np.argmax(canvas), canvas.shape)
    y_canvas = crow * rows / (rows - 1)

    found = 0
    for window in geometry.windows():
        part = geometry.crop_window(canvas, window)
        lrow, lcol = np.unravel_index(np.argmax(part), part.shape)
        if not (window.start <= crow < window.start + rows):
            continue
        local = np.array([[lcol, lrow * rows / (rows - 1)] * 2], dtype=np.float64)
        g = geometry.window_boxes_to_global(local, window)
        assert g[0, 1] == pytest.approx(y_canvas, abs=1.0)
        found += 1
    assert found >= 1


def test_default_is_single_legacy_window():
    config, geometry = _config_and_geometry((0., 2.7), (0., 2.7), (1342, 1342))
    assert geometry.is_single_window and len(geometry.windows()) == 1
    assert geometry.beam_center_px == (0., 0.)
    assert geometry.q_max == pytest.approx(np.hypot(2.7, 2.7))
    x, z = geometry.polar_grid()
    # first row is the q_xy axis, last row the q_z axis, centred on pixel (0, 0)
    assert np.allclose(z[0], 0) and np.allclose(x[-1], 0, atol=1e-6)


@pytest.mark.parametrize('case,n_windows', [('negative_qxy', 3), ('beam_outside', 1),
                                            ('negative_qxy_beam_outside', 2)])
def test_windows_cover_image_without_gaps(case, n_windows):
    qxy_range, qz_range = CASES[case]
    config, geometry = _config_and_geometry(qxy_range, qz_range, (N, N))
    windows = geometry.windows()
    assert len(windows) == n_windows
    # the trusted y-ranges of neighbouring windows must overlap (no gap in which boxes are dropped)
    windows = sorted(windows, key=lambda w: w.start)
    for a, b in zip(windows[:-1], windows[1:]):
        assert a.y_hi > b.y_lo


def test_beam_outside_has_negative_beam_center():
    _, geometry = _config_and_geometry((0.5, 3.), (0.3, 3.), (N, N))
    x0, z0 = geometry.beam_center_px
    assert x0 < 0 and z0 < 0
    lo, hi = geometry.angular_extent()
    assert 0 < lo < hi < 90


# ------------------------------------------------------------------------------------------------
# full pipeline (auto-downloaded model, as in test_inference_pipeline.py)
# ------------------------------------------------------------------------------------------------

def _detect(config, img, qxy_axis, qz_axis):
    from mlgiddetect.inference import Inference
    config.POSTPROCESSING_CLASSAWARE_NMS = True
    container = ImageContainer()
    container.from_pygid(config, img, qz_axis[-1], qxy_axis[-1], 0, q_z_axis=qz_axis, q_xy_axis=qxy_axis)
    (container.converted_polar_image, container.raw_polar_image,
     container.converted_mask) = standard_preprocessing(config, container.raw_reciprocal)
    return standard_postprocessing(container, Inference(config).infer(container)), container


def _example():
    config = Config()
    config.INPUT_IMGPATH = EXAMPLE_IMG
    img = load_img_from_disk(config).raw_reciprocal
    q = np.linspace(0, 2.7, img.shape[0])
    return img, q


def test_pipeline_negative_qxy():
    img, q = _example()
    wide = np.concatenate([img[:, :0:-1], img], axis=1)  # mirrored about q_xy = 0
    q_xy = np.concatenate([-q[:0:-1], q])
    container_out, container = _detect(Config(), wide, q_xy, q)

    assert container.converted_polar_image.shape[0] == 3          # three 90 degree windows
    assert len(container_out.boxes) > 0
    angle = np.asarray(container_out.angle)
    assert ((angle >= 0) & (angle <= 180)).all()
    assert (angle < 90).any() and (angle > 90).any()               # peaks on both sides of q_xy = 0
    qxy_det = container_out.qzqxyboxes[1]
    assert (qxy_det < 0).any() and (qxy_det > 0).any()
    # the image is mirror-symmetric -> roughly as many detections on each side
    n_left, n_right = (angle > 90).sum(), (angle < 90).sum()
    assert 0.5 < n_left / max(n_right, 1) < 2.0


def test_pipeline_beam_outside_image():
    img, q = _example()
    i0 = int(0.25 * len(q))                                        # q_z and q_xy start at ~0.68 1/A
    cropped = np.ascontiguousarray(img[i0:, i0:])
    container_out, container = _detect(Config(), cropped, q[i0:], q[i0:])

    assert container.converted_polar_image.shape[0] == 1
    assert len(container_out.boxes) > 0
    lo, hi = PolarGeometry.from_config(container_out.config).angular_extent()
    angle = np.asarray(container_out.angle)
    assert angle.min() >= lo - 5 and angle.max() <= hi + 5          # detections stay inside the visible wedge
    # detected peaks lie inside the image's q-range (radius >= distance of the nearest corner)
    assert (np.asarray(container_out.radius) >= q[i0] - 0.1).all()
    qz_det, qxy_det = container_out.qzqxyboxes
    assert qxy_det.min() > q[i0] - 0.3 and qz_det.min() > q[i0] - 0.3
