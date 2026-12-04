"""Detector-only object memory. One immutable state per video in a batch."""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_convert, box_iou


@dataclass
class Slots:
    features: torch.Tensor
    boxes: torch.Tensor
    scores: torch.Tensor
    missed: torch.Tensor


@dataclass
class FrameState:
    slots: list[Slots]
    spatial: dict   # layer index -> tensor, plus previous frame multi-scale geometry


class ObjectMemory:
    def __init__(self, cfg):
        self.write = cfg["DCA_WRITE_THRESHOLD"]
        self.observe = cfg["DCA_OBSERVE_THRESHOLD"]
        self.read = cfg["DCA_READ_THRESHOLD"]
        self.alpha = cfg["DCA_MEMORY_ALPHA"]
        self.decay = cfg["DCA_CONF_DECAY"]
        self.ttl = cfg["DCA_MEMORY_TTL"]
        self.capacity = cfg["DCA_MEMORY_CAPACITY"]
        self.iou_weight = cfg["DCA_IOU_WEIGHT"]
        self.min_iou = cfg["DCA_MATCH_MIN_IOU"]
        self.min_cos = cfg["DCA_MATCH_MIN_COS"]
        self.max_cost = cfg["DCA_MATCH_MAX_COST"]
        self.recovery_cos = cfg.get("DCA_RECOVERY_MIN_COS", 0.90)
        self.recovery_margin = cfg.get("DCA_RECOVERY_COS_MARGIN", 0.05)
        self.recovery_box_shift = cfg.get("DCA_RECOVERY_MAX_BOX_SHIFT", 2.0)
        if not (0 <= self.observe <= self.write <= 1 and 0 <= self.read <= 1
                and 0 < self.alpha <= 1 and 0 <= self.decay <= 1
                and self.capacity > 0 and self.ttl >= 0 and 0 <= self.iou_weight <= 1
                and 0 <= self.min_iou <= 1 and -1 <= self.min_cos <= 1 and self.max_cost > 0
                and -1 <= self.recovery_cos <= 1 and 0 < self.recovery_margin <= 2
                and self.recovery_box_shift >= 0):
            raise ValueError("Invalid DCA memory thresholds, capacity or update rates")

    def associate(self, old, boxes, features, scores=None):
        # The extra columns let each slot remain unmatched without consuming a detection.
        iou = box_iou(box_convert(old.boxes.float(), "cxcywh", "xyxy"),
                      box_convert(boxes.float(), "cxcywh", "xyxy"))
        cosine = F.normalize(old.features.float(), dim=-1) @ F.normalize(features.float(), dim=-1).T
        cost = self.iou_weight * (1 - iou) + (1 - self.iou_weight) * (1 - cosine)
        valid = ((iou >= self.min_iou) | (cosine >= self.min_cos)) & (cost <= self.max_cost)
        cost = cost.masked_fill(~valid, self.max_cost + 2)
        dummy = cost.new_full((len(cost), len(cost)), self.max_cost + 1e-5)
        rows, cols = linear_sum_assignment(torch.cat((cost, dummy), dim=1).cpu().numpy())
        real = cols < len(boxes)
        rows = torch.as_tensor(rows[real], device=boxes.device)
        cols = torch.as_tensor(cols[real], device=boxes.device)
        if (scores is None or self.recovery_box_shift == 0
                or len(rows) == min(len(old.scores), len(boxes))):
            return rows, cols

        # Rapid motion can eliminate overlap. Use appearance only for a nearby,
        # reliable detection with a clear reciprocal match. Normal matches win.
        shifts = (old.boxes[:, None, :2] - boxes[None, :, :2]).abs()
        nearby = (shifts <= self.recovery_box_shift * old.boxes[:, None, 2:]).all(dim=-1)
        similarity = cosine.masked_fill(~(nearby & (scores >= self.write)), -torch.inf)
        row_best, best_cols = similarity.max(dim=1)
        _, best_rows = similarity.max(dim=0)
        row_runner_up = similarity.scatter(1, best_cols[:, None], -torch.inf).amax(dim=1)
        col_runner_up = similarity.scatter(0, best_rows[None, :], -torch.inf).amax(dim=0)
        row_ids = torch.arange(len(old.scores), device=boxes.device)
        recover = ((row_best >= self.recovery_cos) & (best_rows[best_cols] == row_ids)
                   & (row_best - row_runner_up >= self.recovery_margin)
                   & (row_best - col_runner_up[best_cols] >= self.recovery_margin))
        # Assigned detections remain competitors above so a look-alike cannot
        # become an apparently unambiguous match simply by removing its rival.
        available = torch.ones_like(scores, dtype=torch.bool)
        available[cols] = False
        recover &= available[best_cols]
        recover[rows] = False
        return torch.cat((rows, row_ids[recover])), torch.cat((cols, best_cols[recover]))

    def update_sample(self, old, features, boxes, scores):
        visible = scores >= self.observe
        features, boxes, scores = features[visible], boxes[visible], scores[visible]
        if old is None:
            old = Slots(features[:0], boxes[:0], scores[:0], scores.new_empty(0, dtype=torch.long))
        memory, anchors = old.features.clone(), old.boxes.clone()
        confidence, missed = old.scores * self.decay, old.missed + 1
        unmatched = torch.ones_like(scores, dtype=torch.bool)
        if len(old.scores) and len(scores):
            rows, cols = self.associate(old, boxes, features, scores)
            confidence[rows] = scores[cols]
            missed[rows] = 0
            unmatched[cols] = False
            # The spatial map in the next state belongs to this frame. Keep
            # its observed box even when the appearance is too weak to write.
            anchors[rows] = boxes[cols]
            reliable = scores[cols] >= self.write
            rows, cols = rows[reliable], cols[reliable]
            memory[rows] = torch.lerp(memory[rows], features[cols], self.alpha)
        keep = missed <= self.ttl
        memory, anchors, confidence, missed = memory[keep], anchors[keep], confidence[keep], missed[keep]
        births = torch.where(unmatched & (scores >= self.write))[0]
        free = self.capacity - len(memory)
        births = births[scores[births].argsort(descending=True)[:free]]
        return Slots(torch.cat((memory, features[births])), torch.cat((anchors, boxes[births])),
                     torch.cat((confidence, scores[births])), torch.cat((missed, torch.zeros_like(births))))

    @torch.no_grad()
    def advance_missing(self, state, count):
        """Age memory across missing input images. No spatial observation was made."""
        if state is None or count <= 0:
            return state
        if count > self.ttl:
            return None
        slots = []
        for old in state.slots:
            missed = old.missed + count
            keep = missed <= self.ttl
            slots.append(Slots(old.features[keep], old.boxes[keep],
                               old.scores[keep] * self.decay ** count, missed[keep]))
        return FrameState(slots, state.spatial)

    @torch.no_grad()
    def commit(self, state, output, spatial):
        scores = output["pred_logits"].sigmoid().amax(-1)
        if state is not None and len(state.slots) != len(scores):
            raise ValueError("Batch layout changed; reset the sequence state")
        slots = [self.update_sample(None if state is None else state.slots[b],
                                    output["outputs"][b], output["pred_boxes"][b], scores[b])
                 for b in range(len(scores))]
        return FrameState(slots, {key: value.detach() for key, value in spatial.items()})
