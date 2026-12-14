import numpy as np
import torch
from torchvision.ops import nms

# for output bounding box post-processing
def box_cxcywh_to_xyxy(config, x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    
    boxes = torch.stack(b, dim=-1)[0]
    scale = torch.tensor([config.PREPROCESSING_POLAR_SHAPE[1], config.PREPROCESSING_POLAR_SHAPE[0], config.PREPROCESSING_POLAR_SHAPE[1], config.PREPROCESSING_POLAR_SHAPE[0]], dtype=boxes.dtype)
    boxes = boxes * scale
    return boxes

def onnx_to_xyxy(config, img_container, raw_results, num_select: int = 225):
    out_logits = torch.from_numpy(raw_results[0])
    out_bbox = torch.from_numpy(raw_results[1])

    prob = out_logits.sigmoid()
    num_select = min(num_select, prob.shape[1] * prob.shape[2])
    topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), num_select, dim=1)
    img_container.scores = topk_values[0]
    topk_boxes = topk_indexes[0] // out_logits.shape[2]
    # predicted class per selected box (used by class-aware NMS; harmless for single-class models)
    img_container.pred_labels = topk_indexes[0] % out_logits.shape[2]

    img_container.boxes = box_cxcywh_to_xyxy(config, out_bbox)
    img_container.boxes = img_container.boxes[topk_boxes]

    return img_container

def filter_boxes(config, img_container):
    """NMS then score threshold.

    If ``config.POSTPROCESSING_CLASSAWARE_NMS`` is set (2-class ring/segment model, segment=0 /
    ring=1), NMS is run per predicted class with class-specific IoU thresholds
    (ring -> POSTPROCESSING_NMSIOU_RING, segment -> POSTPROCESSING_NMSIOU_SEG). Otherwise a single
    NMS at POSTPROCESSING_NMSIOU is used (legacy single-class behaviour). Kept in lockstep with
    mlgidDETECT_DINO/util/postprocessing.py.
    """
    boxes, scores = img_container.boxes, img_container.scores
    labels = getattr(img_container, 'pred_labels', None)

    if getattr(config, 'POSTPROCESSING_CLASSAWARE_NMS', False) and labels is not None:
        class_iou = {1: config.POSTPROCESSING_NMSIOU_RING, 0: config.POSTPROCESSING_NMSIOU_SEG}
        keep_parts = []
        for cls, iou_thr in class_iou.items():
            cls_idx = (labels == cls).nonzero(as_tuple=True)[0]
            if cls_idx.numel():
                kept = nms(boxes[cls_idx], scores[cls_idx], iou_thr)
                keep_parts.append(cls_idx[kept])
        idx_keep = torch.cat(keep_parts) if keep_parts else torch.empty(0, dtype=torch.long, device=boxes.device)
    else:
        idx_keep = nms(boxes, scores, config.POSTPROCESSING_NMSIOU)

    boxes = boxes[idx_keep]
    scores = scores[idx_keep]
    labels = labels[idx_keep] if labels is not None else None

    to_keep = scores > config.POSTPROCESSING_SCORE
    img_container.boxes = boxes[to_keep]
    img_container.scores = scores[to_keep]
    if labels is not None:
        img_container.pred_labels = labels[to_keep]

    return img_container



def merge_window_boxes(boxes, scores, labels, win_ids, ring_label=1, x_iou=0.5, y_tol=3.0, seam_y=None):
    """Join detections of the same object that were found in different 90 degree windows.

    A ring seen in several windows is one box per window (e.g. 0-90 and 45-135 degrees); they are merged
    into one box covering the whole arc (union in y, score-weighted mean in x, max score). Boxes are only
    merged if they come from different windows, have the same class, nearly the same radial extent
    (x-IoU >= x_iou) and touch/overlap in angle (gap <= y_tol rows).

    seam_y (mirror mode): additionally merge boxes of any class that end at the seam between the two
    windows (the model only ever saw such peaks cut at the image edge).
    """
    n = len(boxes)
    if n < 2 or labels is None:
        return boxes, scores, labels
    b = boxes.numpy().astype(np.float64)
    s = scores.numpy().astype(np.float64)
    lab = labels.numpy()
    wid = np.asarray(win_ids)

    parent = list(range(n))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if wid[i] == wid[j] or lab[i] != lab[j]:
                continue
            ix = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
            ux = max(b[i, 2], b[j, 2]) - min(b[i, 0], b[j, 0])
            if ix <= 0 or ix / ux < x_iou:
                continue
            gap = max(b[i, 1], b[j, 1]) - min(b[i, 3], b[j, 3])
            if gap > y_tol:
                continue
            touches_seam = (seam_y is not None and
                            min(abs(b[i, 3] - seam_y), abs(b[i, 1] - seam_y)) <= y_tol and
                            min(abs(b[j, 3] - seam_y), abs(b[j, 1] - seam_y)) <= y_tol)
            if lab[i] == ring_label or touches_seam:
                parent[find(i)] = find(j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out_b, out_s, out_l = [], [], []
    for idx in groups.values():
        idx = np.array(idx)
        w = s[idx] / s[idx].sum()
        out_b.append([(b[idx, 0] * w).sum(), b[idx, 1].min(), (b[idx, 2] * w).sum(), b[idx, 3].max()])
        out_s.append(s[idx].max())
        out_l.append(lab[idx[0]])
    return (torch.tensor(out_b, dtype=boxes.dtype), torch.tensor(out_s, dtype=scores.dtype),
            torch.tensor(out_l, dtype=labels.dtype))
