import numpy as np
import torch
from torchvision.ops import nms, box_iou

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



def fuse_detections(config, boxes, scores, labels, member):
    """Class-aware NMS over the pooled detections of an ensemble, then the score threshold (like filter_boxes).

    member: which model each box comes from (0 = ONNX_BASE). Two boxes of one class describe the same peak if their
    IoU is above the NMS threshold of the class, or if they come from different models and the centre of each lies
    inside the other: models can be trained on different box sizes (the new box ratio boxes are 2-3 times wider),
    and IoU alone then keeps both. The box with the highest score stays; if ONNX_BASE found the peak as well, its
    box is used, so that box sizes follow one convention.
    """
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    inside = ((centre[:, None, :] >= boxes[None, :, :2]) & (centre[:, None, :] <= boxes[None, :, 2:])).all(-1)
    same_place = inside & inside.T
    iou = box_iou(boxes, boxes)
    threshold = torch.where(labels == 1, config.POSTPROCESSING_NMSIOU_RING, config.POSTPROCESSING_NMSIOU_SEG)

    alive = torch.ones(len(boxes), dtype=torch.bool)
    kept, shapes = [], []
    for i in torch.argsort(scores, descending=True, stable=True).tolist():
        #from the highest score down, so none of the rest reaches the result. The pooled boxes are mostly such
        #low-score candidates; above the threshold they still count as duplicates and can give their box
        if scores[i] <= config.POSTPROCESSING_SCORE:
            break
        if not alive[i]:
            continue
        duplicate = (iou[i] > threshold[i]) | (same_place[i] & (member != member[i]))
        duplicate &= alive & (labels == labels[i])
        duplicate[i] = True
        shape = i
        if member[i] != 0:
            of_base = torch.where(duplicate & same_place[i] & (member == 0))[0]
            if len(of_base):
                shape = int(of_base[scores[of_base].argmax()])
        kept.append(i)
        shapes.append(shape)
        alive &= ~duplicate

    kept, shapes = torch.tensor(kept, dtype=torch.long), torch.tensor(shapes, dtype=torch.long)
    return boxes[shapes], scores[kept], labels[kept]


def _rows_in_gap(data_mask, box_low, box_high):
    """(rows without data, rows with data) of the polar canvas between two boxes, at their radial position."""
    if data_mask is None:
        return 0, 0
    rows, cols = data_mask.shape
    #label convention of the boxes: a 90 degree window of 512 label rows is sampled by 512 rows, 0 ... 511
    to_row = 511. / 512.
    col = int(round((box_low[0] + box_low[2] + box_high[0] + box_high[2]) / 4))
    first = max(int(np.ceil(box_low[3] * to_row)), 0)
    last = min(int(np.floor(box_high[1] * to_row)), rows - 1)
    if last < first:
        return 0, 0
    part = data_mask[first:last + 1, min(max(col, 0), cols - 1)]
    return int((~part).sum()), int(part.sum())


def merge_window_boxes(boxes, scores, labels, win_ids, ring_label=1, x_iou=0.5, y_tol=3.0, seam_y=None,
                       data_mask=None, x_tol=3.0, edge_tol=10):
    """Join detections of the same object that were found in different 90 degree windows.

    A ring seen in several windows is one box per window (e.g. 0-90 and 45-135 degrees); they are merged
    into one box covering the whole arc (union in y, score-weighted mean in x, max score). Boxes are only
    merged if they have the same class and the same radial position, and touch/overlap in angle
    (gap <= y_tol rows). The radial position of two ring boxes is the same if their x-IoU is >= x_iou,
    or their centres are <= x_tol pixels apart at a similar width: ring boxes are only a few pixels wide,
    so the x-IoU alone changes a lot with a shift of one pixel.

    data_mask: (canvas_rows, cols), True where the polar canvas has data. A ring is also joined across a
    region without data (the missing wedge around q_z, which widens with q, or the image border) if
    both pieces reach that region up to edge_tol rows. This also applies to two boxes of one window.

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

    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            if lab[i] != lab[j]:
                continue
            ring = lab[i] == ring_label
            ix = min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0])
            ux = max(b[i, 2], b[j, 2]) - min(b[i, 0], b[j, 0])
            distance = abs(b[i, 0] + b[i, 2] - b[j, 0] - b[j, 2]) / 2
            widths = sorted((b[i, 2] - b[i, 0], b[j, 2] - b[j, 0]))
            same_radius = ix > 0 and ix / ux >= x_iou
            if ring and distance <= x_tol and widths[0] >= 0.5 * widths[1]:
                same_radius = True
            if not same_radius:
                continue
            low, high = (i, j) if b[i, 1] <= b[j, 1] else (j, i)
            missing, present = _rows_in_gap(data_mask, b[low], b[high]) if ring else (0, 0)
            across_missing_data = missing > 0 and present <= edge_tol
            if wid[i] == wid[j] and not across_missing_data:
                continue
            gap = max(b[i, 1], b[j, 1]) - min(b[i, 3], b[j, 3])
            touches_seam = (seam_y is not None and
                            min(abs(b[i, 3] - seam_y), abs(b[i, 1] - seam_y)) <= y_tol and
                            min(abs(b[j, 3] - seam_y), abs(b[j, 1] - seam_y)) <= y_tol)
            if across_missing_data or (gap <= y_tol and (ring or touches_seam)):
                candidates.append((distance, i, j))

    parent = list(range(n))
    members = [[i] for i in range(n)]
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    #closest pairs first. Two boxes of one window that lie side by side are two different rings (they survived the
    #NMS of their window), so a group never takes both: otherwise close rings would be chained into one
    for _, i, j in sorted(candidates):
        first, second = find(i), find(j)
        if first == second or any(wid[p] == wid[q] and min(b[p, 3], b[q, 3]) > max(b[p, 1], b[q, 1])
                                  for p in members[first] for q in members[second]):
            continue
        parent[first] = second
        members[second] += members[first]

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
