import logging
import numpy as np
import torch
from mlgiddetect.geometry import PolarGeometry, WindowedResults, EnsembleResults
from mlgiddetect.postprocessing.utils import filter_boxes, onnx_to_xyxy, merge_window_boxes, fuse_detections
from mlgiddetect.postprocessing import boxes_polar_to_reciprocal, boxes_reciprocal_q_to_xy, SmallQFilter, MergeBoxesPostprocessing, StandardPostprocessing, polar_to_cartesian

def _roi_active(config):
    return getattr(config, 'ROI_ANGLE_RANGE', None) is not None or getattr(config, 'ROI_Q_RANGE', None) is not None


def _as_windowed(config, raw_results):
    """A single window that is not the first one (image / detection region only covers e.g. 100-170 degrees)
    comes back from the model as a plain result; mark it as windowed so it is decoded with its row offset.
    Untouched (legacy) when neither q ranges nor a detection region are configured."""
    if isinstance(raw_results, WindowedResults):
        return raw_results
    if config.GEO_QXY_RANGE is None and config.GEO_QZ_RANGE is None and not _roi_active(config):
        return raw_results
    windows = PolarGeometry.from_config(config).windows()
    if len(windows) == 1 and (windows[0].start != 0 or windows[0].flip):
        return WindowedResults([raw_results])
    return raw_results


def _apply_roi(config, img_container):
    """Keep only boxes whose centre is inside the detection region and clip them to its borders."""
    if not _roi_active(config) or img_container.boxes is None or len(img_container.boxes) == 0:
        return img_container
    keep, clipped = PolarGeometry.from_config(config).apply_roi(img_container.boxes.numpy())
    keep_t = torch.from_numpy(keep)
    img_container.boxes = torch.from_numpy(clipped).to(img_container.boxes.dtype)[keep_t]
    img_container.scores = img_container.scores[keep_t]
    labels = getattr(img_container, 'pred_labels', None)
    if labels is not None and len(labels) == len(keep):
        img_container.pred_labels = labels[keep_t]
    if img_container.is_ring is not None and len(img_container.is_ring) == len(keep):
        img_container.is_ring = [r for r, k in zip(img_container.is_ring, keep) if k]
    return img_container


def _is_dino(raw):
    """dino returns logits (1, queries, classes) and boxes, faster_rcnn boxes (N, 4) and scores."""
    return np.asarray(raw[0]).ndim == 3


def _is_empty(raw_results):
    if isinstance(raw_results, WindowedResults):
        return any(r[0].size == 0 for r in raw_results)
    return raw_results[0].size == 0


def _data_mask(img_container, geometry):
    """Where the polar canvas has data (bool, canvas_rows x cols), or None if that is not known."""
    canvas = getattr(img_container, 'raw_polar_image', None)
    if not isinstance(canvas, np.ndarray) or canvas.shape != (geometry.canvas_rows, geometry.polar_shape[1]):
        return None
    return np.nan_to_num(canvas) != 0


def _pool_windows(config, img_container, raw_windowed):
    """Decode the raw outputs of every window, move the boxes into the global polar-canvas
    coordinates (``PolarGeometry``), drop boxes that sit on an internal window edge and pool the rest.

    Returns (boxes, scores, labels) tensors; labels is None for faster_rcnn.
    """
    geometry = PolarGeometry.from_config(config)
    windows = geometry.windows()
    if len(windows) != len(raw_windowed):
        raise ValueError(f'{len(raw_windowed)} window results but the geometry expects {len(windows)} windows')

    boxes, scores, labels, win_ids = [], [], [], []
    for k, (window, raw) in enumerate(zip(windows, raw_windowed)):
        if _is_dino(raw):
            onnx_to_xyxy(config, img_container, raw)
            b, sc, lb = img_container.boxes.clone(), img_container.scores.clone(), img_container.pred_labels.clone()
        else:
            b, sc, lb = torch.tensor(raw[0]), torch.tensor(raw[1]), None
        b_global = geometry.window_boxes_to_global(b.numpy(), window)
        keep = torch.from_numpy(geometry.trusted(b_global, window))
        b, sc = torch.from_numpy(b_global).to(b.dtype)[keep], sc[keep]
        lb = lb[keep] if lb is not None else None
        if lb is not None:
            #NMS + score threshold inside the window first, so that low-score duplicates cannot bloat merged boxes
            img_container.boxes, img_container.scores, img_container.pred_labels = b, sc, lb
            filter_boxes(config, img_container)
            b, sc, lb = img_container.boxes, img_container.scores, img_container.pred_labels
        boxes.append(b)
        scores.append(sc)
        win_ids += [k] * len(b)
        if lb is not None:
            labels.append(lb)

    boxes, scores = torch.cat(boxes), torch.cat(scores)
    labels = torch.cat(labels) if labels else None
    if labels is not None and getattr(config, 'POSTPROCESSING_CLASSAWARE_NMS', False):
        #rings (class 1) are one arc over all windows and over regions without data (missing wedge);
        #in mirror mode peaks cut at the seam are joined as well
        seam_y = geometry.window_rows if geometry.window_mode == 'mirror' else None
        boxes, scores, labels = merge_window_boxes(boxes, scores, labels, win_ids, seam_y=seam_y,
                                                   data_mask=_data_mask(img_container, geometry))
    return boxes, scores, labels


def _polar_boxes_to_xy(config, img_container):
    reciprocal_boxes_q = boxes_polar_to_reciprocal(config, img_container.boxes)
    img_container = boxes_reciprocal_q_to_xy(config, img_container, reciprocal_boxes_q)
    return polar_to_cartesian(img_container)


def _frcnn_postprocessing(boxes, scores):
    postprocessing = (
            SmallQFilter(50) +
            MergeBoxesPostprocessing(min_score=0.01) +
            StandardPostprocessing(nms_level=0.01, score_level=0.01)
    )
    return postprocessing(boxes, scores)


def standard_postprocessing(img_container, raw_results):
    if isinstance(raw_results, EnsembleResults):
        img_container.config.POSTPROCESSING_CLASSAWARE_NMS = True
        return ensemble_postprocessing(img_container, list(raw_results))
    if _is_empty(raw_results):
        logging.error('No peaks found in image %s. Maybe try another contrast correction.', img_container.nr)
        return img_container

    config = img_container.config
    raw_results = _as_windowed(config, raw_results)
    windowed = isinstance(raw_results, WindowedResults)
    if windowed:
        #image spans more than 90 degrees: one result per window -> pooled boxes in global coordinates
        img_container.boxes, img_container.scores, labels = _pool_windows(config, img_container, raw_results)
        if labels is not None:
            img_container.pred_labels = labels

    dino = _is_dino(raw_results[0] if windowed else raw_results)
    if dino:
        if not windowed:
            img_container = onnx_to_xyxy(config, img_container, raw_results)
        img_container = filter_boxes(config, img_container)

    else:
        if not windowed:
            img_container.boxes, img_container.scores = torch.tensor(raw_results[0]), torch.tensor(raw_results[1])
        img_container.boxes, img_container.scores = _frcnn_postprocessing(img_container.boxes, img_container.scores)
        img_container.is_ring = [0] * len(img_container.boxes)
    img_container = _apply_roi(config, img_container)
    return _polar_boxes_to_xy(config, img_container)


def _ensemble_detections(config, img_container, raw_results):
    """(boxes, scores, labels) of one member of an ensemble (over all windows, in global coordinates, for an
    image that was run in several windows)."""
    windowed = isinstance(raw_results, WindowedResults)
    if _is_dino(raw_results[0] if windowed else raw_results):
        if windowed:
            return _pool_windows(config, img_container, raw_results)
        onnx_to_xyxy(config, img_container, raw_results)    #top-k cxcywh -> xyxy
        return (img_container.boxes.clone(), img_container.scores.clone(),
                img_container.pred_labels.clone())

    if windowed:
        boxes, scores, _ = _pool_windows(config, img_container, raw_results)
    else:
        boxes, scores = torch.tensor(raw_results[0]), torch.tensor(raw_results[1])
    boxes, scores = _frcnn_postprocessing(boxes, scores)
    #faster_rcnn has no ring / segment classes: an arc over more than 45 degrees counts as a ring
    labels = (boxes[:, 3] - boxes[:, 1] > config.PREPROCESSING_POLAR_SHAPE[0] / 2).long()
    return boxes, scores, labels


def ensemble_postprocessing(img_container, raw_results_list):
    """Detection-level fusion of two or more models (mirrors mlgidDETECT_DINO/ensemble_eval.py).

    Pools the detections of each model and removes duplicates over the union (fuse_detections), then the standard
    q-space coordinate transforms. The first entry of raw_results_list is the model MODEL.ONNX_BASE.
    """
    config = img_container.config
    found = [(k, r) for k, r in enumerate(raw_results_list) if not _is_empty(r)]
    if not found:
        logging.error('No peaks found in image %s.', img_container.nr)
        return img_container

    boxes, scores, labels, member = [], [], [], []
    for k, raw in found:
        b, s, l = _ensemble_detections(config, img_container, _as_windowed(config, raw))
        boxes.append(b.float()); scores.append(s.float()); labels.append(l.long())
        member.append(torch.full((len(b),), k))
    img_container.boxes, img_container.scores, img_container.pred_labels = fuse_detections(
        config, torch.cat(boxes), torch.cat(scores), torch.cat(labels), torch.cat(member))
    img_container = _apply_roi(config, img_container)
    return _polar_boxes_to_xy(config, img_container)
