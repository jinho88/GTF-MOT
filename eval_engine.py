# Copyright (c) Ruopeng Gao. All Rights Reserved.
# ------------------------------------------------------------------------
import os
import json
import time
from pathlib import Path

import torch
import torch.distributed
import torch.nn as nn

from models import build_model
from models.utils import load_checkpoint, get_model
from log.logger import Logger
from log.log import Metrics
from utils.utils import is_distributed, distributed_rank, yaml_to_dict, \
    distributed_world_size, is_main_process
from submit_engine import submit_one_seq, get_seq_names
from configs.utils import load_super_config
from utils.visualization import inference_output_options
from utils.tracking_eval import validate_ground_truth, run_trackeval
from utils.parallel_eval import partition_sequences


def evaluate(config: dict, logger: Logger):
    """
    Evaluate a model.

    Args:
        config:
        logger:
    Returns:

    """
    if config.get("INFERENCE_MAX_FRAMES", 0):
        raise ValueError("partial predictions are not a validation evaluation; select fewer complete sequences.")
    if config["INFERENCE_SPLIT"] != "val":
        raise ValueError("Checkpoint evaluation is validation-only; INFERENCE_SPLIT must be val.")
    seq_names = get_seq_names(config["DATA_ROOT"], config["INFERENCE_DATASET"], config["INFERENCE_SPLIT"],
                              sequences=config.get("INFERENCE_SEQUENCES"))
    validate_ground_truth(config["DATA_ROOT"], config["INFERENCE_DATASET"], config["INFERENCE_SPLIT"], seq_names)
    if config["INFERENCE_CONFIG_PATH"] is None:
        model_config = config
    else:
        model_config = yaml_to_dict(path=config["INFERENCE_CONFIG_PATH"])
        model_config = load_super_config(model_config, model_config.get("SUPER_CONFIG_PATH"))
        model_config["DEVICE"] = config["DEVICE"]
    model = build_model(config=model_config)
    # Each GPU runs its own replica. There are no per-frame DDP collectives.
    load_checkpoint(model, path=config["INFERENCE_MODEL"], load_on_all_ranks=True)

    if config["INFERENCE_GROUP"] is not None:
        eval_outputs_dir = os.path.join(config["OUTPUTS_DIR"], config["MODE"], config["INFERENCE_GROUP"],
                                        config["INFERENCE_SPLIT"],
                                        f'{config["INFERENCE_MODEL"].split("/")[-1][:-4]}')
    else:
        eval_outputs_dir = os.path.join(config["OUTPUTS_DIR"], config["MODE"], "default", config["INFERENCE_SPLIT"],
                                        f'{config["INFERENCE_MODEL"].split("/")[-1][:-4]}')
    eval_metrics = evaluate_one_epoch(
        config=config,
        model=model,
        logger=logger,
        dataset=config["INFERENCE_DATASET"],
        data_split=config["INFERENCE_SPLIT"],
        outputs_dir=eval_outputs_dir,
        only_detr=config["INFERENCE_ONLY_DETR"]
    )
    eval_metrics.sync()
    logger.save_metrics(
        metrics=eval_metrics,
        prompt=f"[Eval Checkpoint '{config['INFERENCE_MODEL']}'] ",
        fmt="{global_average:.4f}",
        statistic=None
    )

    return


@torch.no_grad()
def evaluate_one_epoch(config: dict, model: nn.Module,
                       logger: Logger, dataset: str, data_split: str,
                       outputs_dir: str, only_detr: bool = False):
    # Also unwrap training-time DDP during evaluation: sequence lengths may differ.
    model = get_model(model)
    model.eval()
    metrics = Metrics()

    if config.get("INFERENCE_MAX_FRAMES", 0):
        raise ValueError("Validation metrics require every frame of the selected sequences.")
    all_seq_names = get_seq_names(data_root=config["DATA_ROOT"], dataset=dataset, data_split=data_split,
                                  sequences=config.get("INFERENCE_SEQUENCES"))
    validate_ground_truth(config["DATA_ROOT"], dataset, data_split, all_seq_names)
    rank = distributed_rank()
    seq_root = Path(config["DATA_ROOT"]) / dataset / data_split
    shards = partition_sequences(all_seq_names, seq_root, distributed_world_size())
    seq_names = shards[rank]["sequences"]
    output = Path(outputs_dir)
    output.mkdir(parents=True, exist_ok=True)
    gpu_ids = str(config.get("AVAILABLE_GPUS", os.environ.get("CUDA_VISIBLE_DEVICES", ""))).split(",")
    for shard in shards:
        shard["physical_gpu"] = gpu_ids[shard["rank"]] if shard["rank"] < len(gpu_ids) else None
    if is_main_process():
        (output / "parallel_plan.json").write_text(json.dumps(shards, indent=2) + "\n")
    status = {**shards[rank], "status": "running", "pid": os.getpid(), "started_at": time.time()}
    status_path = output / f"worker_{rank}.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(f"[Eval rank {rank}/{len(shards)} GPU {status['physical_gpu']}] "
          f"{len(seq_names)} sequences, {status['frames']} frames: {seq_names}", flush=True)
    try:
        for seq in seq_names:
            submit_one_seq(
                model=model, dataset=dataset,
                seq_dir=str(seq_root / seq),
                only_detr=only_detr, max_temporal_length=config["MAX_TEMPORAL_LENGTH"],
                outputs_dir=outputs_dir,
                det_thresh=config["DET_THRESH"],
                newborn_thresh=config.get("NEWBORN_THRESH", config["DET_THRESH"]),
                area_thresh=config["AREA_THRESH"], id_thresh=config["ID_THRESH"],
                image_max_size=config.get("INFERENCE_MAX_SIZE", 1333),
                inference_ensemble=config.get("INFERENCE_ENSEMBLE", 0),
                **inference_output_options(config),
            )
    except Exception as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}", finished_at=time.time())
        status_path.write_text(json.dumps(status, indent=2) + "\n")
        raise  # torchrun stops the remaining workers when a worker fails.
    status["status"] = "completed"
    status["finished_at"] = time.time()
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    # An idle worker performs no duplicate/fake inference and joins this barrier.
    tracker_dir = output / "tracker"
    if is_distributed():
        torch.distributed.barrier()

    result = [{"metrics": None, "error": None}]
    if is_main_process():
        try:
            run_trackeval(config["DATA_ROOT"], dataset, data_split, outputs_dir, all_seq_names,
                          num_cores=config.get("TRACKEVAL_NUM_CORES", 8))
            result[0]["metrics"] = get_eval_metrics_dict(str(tracker_dir / "pedestrian_summary.txt"))
        except Exception as error:
            result[0]["error"] = f"{type(error).__name__}: {error}. See {output / 'trackeval.log'}"
    if is_distributed():
        # Broadcast both success and failure so other ranks cannot hang at a final barrier.
        torch.distributed.broadcast_object_list(result, src=0)
    if result[0]["error"] is not None:
        raise RuntimeError(result[0]["error"])
    eval_metrics_dict = result[0]["metrics"]
    metrics["HOTA"].update(eval_metrics_dict["HOTA"])
    metrics["DetA"].update(eval_metrics_dict["DetA"])
    metrics["AssA"].update(eval_metrics_dict["AssA"])
    metrics["DetPr"].update(eval_metrics_dict["DetPr"])
    metrics["DetRe"].update(eval_metrics_dict["DetRe"])
    metrics["AssPr"].update(eval_metrics_dict["AssPr"])
    metrics["AssRe"].update(eval_metrics_dict["AssRe"])
    metrics["MOTA"].update(eval_metrics_dict["MOTA"])
    metrics["IDF1"].update(eval_metrics_dict["IDF1"])

    return metrics


def get_eval_metrics_dict(metric_path: str):
    with open(metric_path) as f:
        metric_names = f.readline().split()
        metric_values = f.readline().split()
    metrics = {
        n: float(v) for n, v in zip(metric_names, metric_values)
    }
    return metrics
