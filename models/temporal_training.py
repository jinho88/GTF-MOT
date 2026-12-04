"""Train a detector on individual frames and an ID decoder on ordered clips."""
import torch
from utils.nested_tensor import NestedTensor
from structures.instances import Instances
from .criterion import build as build_id_loss


def configure_stage(model, cfg):
    stage = cfg["TRAIN_STAGE"]
    if cfg["BATCH_SIZE"] != 1:
        raise ValueError("DCA training requires BATCH_SIZE=1 per rank")
    if stage == "only_detr":
        if (set(cfg["SAMPLE_MODES"]) != {"random_frame"} or set(cfg["SAMPLE_LENGTHS"]) != {1}
                or cfg["DETR_NUM_TRAIN_FRAMES"] != 1):
            raise ValueError("DCA stage 1 supervises one randomly sampled frame per rank")
    elif stage == "only_decoder":
        if any(length < 2 for length in cfg["SAMPLE_LENGTHS"]) or cfg["AUG_REVERSE_CLIP"]:
            raise ValueError("DCA stage 2 requires time-ordered multi-frame clips")
        model.detr.requires_grad_(False)
        model.detr.eval()
    else:
        raise ValueError("DCA supports only_detr (stage 1) or only_decoder (stage 2)")
    return model


def clip_losses(model, frames, infos, cfg, state=None, return_state=False, active_ranks=None):
    batch, length = frames.tensors.shape[:2]
    if batch != 1 or len(infos) != batch or len(infos[0]) != length:
        raise ValueError("Expected one sample per rank and matching frame annotations")
    if cfg["TRAIN_STAGE"] == "only_detr":
        if length != 1:
            raise ValueError("DCA stage 1 expects one supervised frame")
        frame = NestedTensor(frames.tensors[:, 0], frames.mask[:, 0])
        target = {k: infos[0][0][k].to(frame.tensors.device) for k in ("labels", "boxes")}
        output, next_state = model.detr(frame, temporal_state=state, return_state=True)
        terms, _ = model.detr_criterion(output, [target], active_ranks=active_ranks)
        weights = model.detr_criterion.weight_dict
        loss = sum(terms[k] * w for k, w in weights.items() if k in terms)
        readable = loss.new_zeros(())
        if state is not None:
            readable = (state.slots[0].scores >= cfg["DCA_READ_THRESHOLD"]).any().float()
        metrics = {
            "loss": loss, "dca_history_read_rate": readable,
            "dca_group_reuse_rate": loss.new_tensor(float(state is not None)),
            **{k: v.detach() for k, v in terms.items() if k in weights},
        }
        return (metrics, next_state) if return_state else metrics

    seq = infos[0]
    if length < 2 or any(a["seq"] != b["seq"] or a["frame"] >= b["frame"] for a, b in zip(seq, seq[1:])):
        raise ValueError("ID training requires one video in increasing frame order")
    instances = []
    with torch.no_grad():
        for t, info in enumerate(seq):
            frame = NestedTensor(frames.tensors[:, t].contiguous(), frames.mask[:, t].contiguous())
            target = {k: info[k].to(frame.tensors.device) for k in ("labels", "boxes")}
            out, state = model.detr(frame, temporal_state=state, return_state=True)
            (pred, gt), = model.detr_criterion.matcher(out, [target])
            item = Instances(image_size=(0, 0))
            item.ids = info["ids"][gt.cpu()]
            item.gt_boxes = info["boxes"][gt.cpu()]
            item.pred_boxes = out["pred_boxes"][0, pred]
            item.outputs = out["outputs"][0, pred]
            instances.append(item)
    model.add_random_id_words_to_instances(instances)
    predictions, targets = model.forward_train([instances], cfg["TRAJ_DROP_RATIO"], cfg["TRAJ_SWITCH_RATIO"],
                                                cfg["SEQ_DECODER_CHECKPOINT"])
    criterion = build_id_loss(cfg)
    id_loss = criterion(predictions, targets) * criterion.weight
    return {"loss": id_loss, "id_loss": id_loss.detach()}
