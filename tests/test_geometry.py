# Geometry tests for images that are not a full first quadrant:
#   a) negative q_xy -> angles 0-180 (run as several 90 degree windows)
#   b) beam (q = 0) outside the image -> only part of 0-90 degrees
# The first block needs no model (forward grid <-> decode round trip), the second runs the full pipeline.

import os
import numpy as np
import pytest
import torch

from mlgiddetect.configuration import Config
from mlgiddetect.preprocessing.contrast_correction import contrast_correction
from mlgiddetect.preprocessing.geometry import _polar_maps
from mlgiddetect.geometry import PolarGeometry, stitch_windows
from mlgiddetect.preprocessing import standard_preprocessing
from mlgiddetect.preprocessing.geometry import calc_polar_image
from mlgiddetect.postprocessing.faster_rcnn import merge_boxes
from mlgiddetect.postprocessing.utils import merge_window_boxes, fuse_detections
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
                                            ('negative_qxy_beam_outside', 1)])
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


# ------------------------------------------------------------------------------------------------
# detection region (ROI_ANGLE_RANGE / ROI_Q_RANGE)
# ------------------------------------------------------------------------------------------------

def _roi_geometry(qxy, qz, angle=None, q=None, shape=(N, N)):
    config, _ = _config_and_geometry(qxy, qz, shape)
    config.ROI_ANGLE_RANGE, config.ROI_Q_RANGE = angle, q
    return config, PolarGeometry.from_config(config)


def test_roi_unset_changes_nothing():
    _, plain = _config_and_geometry((0., 3.), (0., 3.), (N, N))
    _, roi = _roi_geometry((0., 3.), (0., 3.))
    assert not roi.roi_active
    assert all(np.array_equal(a, b) for a, b in zip(plain.polar_grid(), roi.polar_grid()))


def test_roi_zeroes_everything_outside_the_sector():
    config, geometry = _roi_geometry((0., 3.), (0., 3.), angle=(20., 60.), q=(1.0, 2.0))
    img = np.ones((N, N), dtype=np.float32)
    canvas = calc_polar_image(config, img, geometry)
    rows, cols = np.nonzero(canvas > 0.5)
    angles = rows * geometry.deg_per_row
    radii = cols / (canvas.shape[1] - 1) * geometry.q_max
    assert angles.min() >= 20 - 0.2 and angles.max() <= 60 + 0.2
    assert radii.min() >= 1.0 - 0.01 and radii.max() <= 2.0 + 0.01
    # and the sector itself is filled
    assert angles.min() < 20.5 and angles.max() > 59.5 and radii.min() < 1.01 and radii.max() > 1.99


def test_roi_open_bounds():
    _, geometry = _roi_geometry((0., 3.), (0., 3.), angle=(None, 45.), q=(1.0, None))
    assert geometry.roi_angle_bounds == (0., 45.)
    lo, hi = geometry.roi_q_bounds
    assert lo == 1.0 and hi == pytest.approx(geometry.q_max)


@pytest.mark.parametrize('angle,q', [((100., 120.), None), (None, (10., 20.)), ((60., 30.), None)])
def test_roi_without_overlap_or_inverted_raises(angle, q):
    _, geometry = _roi_geometry((0., 3.), (0., 3.), angle=angle, q=q)
    with pytest.raises(ValueError):
        geometry.windows()
        geometry.polar_grid()


@pytest.mark.parametrize('angle,n_windows,start', [
    (None, 3, None),            # whole 0-180 image: all three windows
    ((20., 70.), 1, 0),         # inside the first window
    ((60., 100.), 1, 256),      # centred in the 45-135 window
    ((100., 170.), 1, 511),     # only the 90-180 window
    ((20., 130.), 2, None),
])
def test_roi_selects_the_minimal_windows(angle, n_windows, start):
    _, geometry = _roi_geometry((-3., 3.), (0., 3.), angle=angle)
    windows = geometry.windows()
    assert len(windows) == n_windows
    if start is not None:
        assert windows[0].start == start


def test_apply_roi_keeps_clips_and_drops():
    _, geometry = _roi_geometry((0., 3.), (0., 3.), angle=(20., 60.), q=(1.0, 2.0))
    rows, cols = geometry.polar_shape
    x = lambda q: q / geometry.q_max * cols
    y = lambda a: a * rows / 90.
    boxes = np.array([
        [x(1.4), y(30), x(1.5), y(40)],      # inside: unchanged
        [x(1.8), y(30), x(2.1), y(40)],      # centre inside (1.95), sticks out radially: clipped at q = 2
        [x(1.4), y(10), x(1.5), y(15)],      # centre outside in angle: dropped
        [x(0.4), y(30), x(0.5), y(40)],      # centre outside in q: dropped
    ])
    keep, clipped = geometry.apply_roi(boxes)
    assert keep.tolist() == [True, True, False, False]
    assert np.allclose(clipped[0], boxes[0])
    assert clipped[1, 2] == pytest.approx(x(2.0))


def test_stitch_places_single_window_that_does_not_start_at_row_zero():
    config, geometry = _roi_geometry((-3., 3.), (0., 3.), angle=(100., 170.))
    window = geometry.windows()[0]
    assert window.start == 511
    imgs = np.ones((1, 1, 512, 1024), dtype=np.float32)
    canvas = stitch_windows(geometry, imgs)
    assert canvas.shape[0] == geometry.canvas_rows
    assert canvas[:511].sum() == 0 and canvas[511:].min() == 1


def test_roi_with_quazipolar_is_rejected():
    config = Config()
    config.PREPROCESSING_QUAZIPOLAR = True
    config.ROI_ANGLE_RANGE = [10, 50]
    with pytest.raises(ValueError):
        standard_preprocessing(config, np.ones((50, 50), dtype=np.float32))


def _roi_config(angle=None, q=None):
    config = Config()
    config.ROI_ANGLE_RANGE, config.ROI_Q_RANGE = angle, q
    return config


def test_pipeline_roi_limits_detections_to_the_region():
    img, q = _example()
    full, _ = _detect(Config(), img, q, q)
    roi_angle, roi_q = (20., 70.), (1.0, 2.6)
    out, container = _detect(_roi_config(roi_angle, roi_q), img, q, q)

    assert len(out.boxes) > 0
    angle, radius = np.asarray(out.angle), np.asarray(out.radius)
    assert angle.min() >= roi_angle[0] - 0.3 and angle.max() <= roi_angle[1] + 0.3
    assert radius.min() >= roi_q[0] - 0.02 and radius.max() <= roi_q[1] + 0.02
    # the polar input outside the region is empty for the model
    polar = container.raw_polar_image
    rows, cols = polar.shape
    geometry = PolarGeometry.from_config(out.config)
    assert polar.any()
    assert not polar[:int(0.9 * roi_angle[0] / 90 * rows)].any()                  # below the angle range
    assert not polar[int(1.1 * roi_angle[1] / 90 * rows):].any()                  # above the angle range
    assert not polar[:, int(1.02 * roi_q[1] / geometry.q_max * cols):].any()      # beyond the q range
    assert not polar[:, :int(0.98 * roi_q[0] / geometry.q_max * cols)].any()      # below the q range
    # most full-image detections inside the region are found again
    a, r = np.asarray(full.angle), np.asarray(full.radius)
    inside = (a >= roi_angle[0]) & (a <= roi_angle[1]) & (r >= roi_q[0]) & (r <= roi_q[1])
    assert inside.sum() > 0
    found = sum(np.any(np.abs(radius - ri) < 0.03) for ri in r[inside])
    assert found >= 0.7 * inside.sum()      # (rings are clipped to the region; a narrow wedge would turn them into segments)


def test_pipeline_roi_runs_only_the_needed_window_and_decodes_it_correctly():
    img, q = _example()
    wide = np.concatenate([img[:, :0:-1], img], axis=1)
    q_xy = np.concatenate([-q[:0:-1], q])
    full, full_container = _detect(Config(), wide, q_xy, q)
    assert full_container.converted_polar_image.shape[0] == 3

    roi_angle = (100., 170.)
    out, container = _detect(_roi_config(roi_angle), wide, q_xy, q)
    assert container.converted_polar_image.shape[0] == 1            # one model call instead of three
    angle = np.asarray(out.angle)
    assert len(angle) > 0 and angle.min() >= roi_angle[0] - 0.3 and angle.max() <= roi_angle[1] + 0.3
    assert (out.qzqxyboxes[1] < 0).all()                            # all on the negative q_xy side

    # same peaks as the full run (this guards the row offset of a single non-zero window)
    fa, fr = np.asarray(full.angle), np.asarray(full.radius)
    #by arc, not by centre: a ring joined across the missing wedge is centred near 90 degrees
    half = np.abs(np.asarray(full.angle_width)) / 2
    inside = np.minimum(fa + half, roi_angle[1]) - np.maximum(fa - half, roi_angle[0]) > 10
    radius = np.asarray(out.radius)
    matched = sum(np.any(np.abs(radius - ri) < 0.03) for ri in fr[inside])
    assert inside.sum() > 0 and matched >= 0.7 * inside.sum()


def _join(boxes, windows, labels=None, gap_without_data=None):
    """merge_window_boxes on xyxy boxes; gap_without_data: rows of a 0-180 degree canvas without data"""
    mask = np.ones((1023, 1024), bool)
    if gap_without_data is not None:
        mask[slice(*gap_without_data)] = False
    n = len(boxes)
    out, _, _ = merge_window_boxes(torch.tensor(boxes, dtype=torch.float32), torch.linspace(0.9, 0.5, n),
                                   torch.tensor(labels or [1] * n), windows, data_mask=mask)
    return sorted([round(float(v)) for v in box] for box in out)


def test_ring_pieces_are_joined_despite_a_small_radial_offset():
    #x-IoU 0.43: below the 0.5 that was needed before, centres 1.6 pixels apart
    assert _join([[100, 50, 104, 450], [101.6, 260, 105.6, 450]], [0, 1]) == [[101, 50, 105, 450]]
    #two different rings next to each other stay apart
    assert len(_join([[100, 50, 104, 450], [106, 260, 110, 450]], [0, 1])) == 2


@pytest.mark.parametrize('windows', [[0, 2], [1, 1]])
def test_ring_is_joined_across_the_missing_wedge(windows):
    """also when one window saw both sides of the wedge"""
    boxes = [[100, 10, 104, 455], [101, 575, 105, 1000]]
    assert _join(boxes, windows, gap_without_data=(456, 574)) == [[100, 10, 104, 1000]]


def test_ring_is_not_joined_across_a_gap_that_has_data():
    boxes = [[100, 10, 104, 455], [101, 575, 105, 1000]]
    assert len(_join(boxes, [0, 2])) == 2
    #the pieces stop far before the wedge: the ring ends there, the wedge does not explain the gap
    assert len(_join([[100, 10, 104, 300], boxes[1]], [0, 2], gap_without_data=(456, 574))) == 2


def test_segments_are_not_joined_across_the_missing_wedge():
    boxes = [[100, 400, 104, 455], [100, 575, 104, 640]]
    assert len(_join(boxes, [0, 2], labels=[0, 0], gap_without_data=(456, 574))) == 2


def test_close_rings_are_not_chained_into_one():
    #window 0 sees two rings 4 pixels apart, window 1 one box between them
    boxes = [[100, 50, 103, 450], [104, 50, 107, 450], [102, 260, 105, 450]]
    assert len(_join(boxes, [0, 0, 1])) == 2


def _fuse(boxes, scores, member, labels=None):
    out, s, _ = fuse_detections(Config(), torch.tensor(boxes, dtype=torch.float32), torch.tensor(scores),
                                torch.tensor(labels or [0] * len(boxes)), torch.tensor(member))
    return [[round(float(v)) for v in box] for box in out], [round(float(v), 2) for v in s]


def test_ensemble_finds_one_peak_despite_different_box_widths():
    #the same peak, 3 and 9 pixels wide: IoU 0.33 would keep both
    narrow, wide = [100, 50, 103, 70], [97, 50, 106, 70]
    assert _fuse([narrow, wide], [0.9, 0.5], [0, 1]) == ([narrow], [0.9])
    #the box of the first model is used, with the better score
    assert _fuse([narrow, wide], [0.5, 0.9], [0, 1]) == ([narrow], [0.9])
    #found by one model only: unchanged
    assert _fuse([wide], [0.9], [1]) == ([wide], [0.9])


def test_ensemble_keeps_different_peaks():
    #neighbours in q and in angle
    assert len(_fuse([[100, 50, 103, 70], [104, 50, 113, 70]], [0.9, 0.8], [0, 1])[0]) == 2
    assert len(_fuse([[100, 50, 103, 70], [100, 75, 103, 95]], [0.9, 0.8], [0, 1])[0]) == 2
    #a ring and a segment at the same place
    assert len(_fuse([[100, 0, 103, 400], [100, 190, 103, 210]], [0.9, 0.8], [0, 1], labels=[1, 0])[0]) == 2


def test_contrast_correction_keeps_pixels_without_data_at_zero():
    img = np.linspace(1., 100., 400, dtype=np.float32).reshape(20, 20)
    img[:5] = 0
    img[5:7] = np.nan
    out, mask = contrast_correction(Config(), img)
    assert out.dtype == np.float32 and mask[7:].all() and not mask[:7].any()
    assert (out[~mask] == 0).all() and out[mask].min() >= 0 and out[mask].max() == 1
    #the input comes back clipped (it is returned as the raw polar image)
    assert img[mask].min() > 1. + 1 and img[mask].max() < 100.


def test_polar_grid_is_computed_once_per_geometry():
    config = Config()
    config.GEO_RECIPROCAL_SHAPE = [200, 200]
    plain = PolarGeometry.from_config(config)
    config.ROI_ANGLE_RANGE = [20, 60]
    region = PolarGeometry.from_config(config)
    assert _polar_maps(plain)[0] is _polar_maps(PolarGeometry.from_config(Config(), img_shape=(200, 200)))[0]
    assert not np.array_equal(_polar_maps(plain)[0], _polar_maps(region)[0])


def test_ensemble_takes_the_base_box_even_if_its_score_is_below_the_threshold():
    narrow, wide = [100, 50, 103, 70], [97, 50, 106, 70]
    assert _fuse([narrow, wide], [0.01, 0.9], [0, 1]) == ([narrow], [0.9])
    assert _fuse([narrow, wide], [0.01, 0.02], [0, 1]) == ([], [])


def test_merge_boxes_merges_overlapping_boxes_and_keeps_single_ones():
    boxes = torch.tensor([[100., 50., 104., 70.], [101., 50., 105., 70.], [300., 10., 304., 30.]])
    merged, scores = merge_boxes(boxes, torch.tensor([0.75, 0.25, 0.5]))
    assert torch.allclose(merged, torch.tensor([[100.25, 50., 104.25, 70.], [300., 10., 304., 30.]]))
    assert scores.tolist() == [0.75, 0.5]
    empty, none = merge_boxes(boxes[:0], scores[:0])
    assert empty.shape == (0, 4) and none.numel() == 0
