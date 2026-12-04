# Copyright (c) RuopengGao. All Rights Reserved.
import os
import argparse
import torch.distributed

from utils.utils import yaml_to_dict, is_main_process, is_distributed, distributed_rank, set_seed
from log.logger import Logger, parser_to_dict
from configs.utils import update_config, load_super_config
from train_engine import train
from eval_engine import evaluate
from submit_engine import submit


def parse_option():
    """
    Build a parser that can set up runtime options, such as choose device, data path, and so on.
    Every option in this parser should appear in .yaml config file (like ./configs/resnet18_mnist.yaml),
    except --config-path.

    Returns:
        A parser.

    """
    parser = argparse.ArgumentParser("Network training and evaluation script.", add_help=True)

    # Git:
    parser.add_argument("--git-version", type=str)

    # Running mode, Training? Evaluation? or ?
    parser.add_argument("--mode", type=str, help="Running mode.")

    # About model setting:
    parser.add_argument("--backbone", type=str)
    parser.add_argument("--detr-num-queries", type=int)
    parser.add_argument("--detr-pretrain", type=str)    # DETR pretrain
    # parser.add_argument("--num-seq-decoder-layers", type=int)
    parser.add_argument("--seq-hidden-dim", type=int)
    parser.add_argument("--seq-dim-feedforward", type=int)
    parser.add_argument("--id-decoder-layers", type=int)
    parser.add_argument("--num-id-vocabulary", type=int)

    # Config file.
    parser.add_argument("--config-path", type=str, help="Config file path.",
                        default="./configs/dca/gate_stage1.yaml")
    parser.add_argument("--super-config-path", type=str)

    # About system.
    parser.add_argument("--device", type=str, help="Device.")
    parser.add_argument("--available-gpus", type=str)
    parser.add_argument("--num-cpu-per-gpu", type=int)
    parser.add_argument("--num-workers", type=int)

    # About data.
    parser.add_argument("--data-path", type=str, help="Data path.")
    parser.add_argument("--data-root", type=str)
    parser.add_argument("--sample-lengths", nargs="*", type=int)
    parser.add_argument("--sample-intervals", nargs="*", type=int)
    parser.add_argument("--dca-sequence-prefix-length", type=int,
                        help="Number of leading sequence-name characters identifying a memory group")
    parser.add_argument("--max-temporal-length", type=int)
    parser.add_argument("--aug-random-shift-max-ratio", type=float)
    parser.add_argument("--dataset-weights", nargs="*", type=float)
    parser.add_argument("--datasets", nargs="*", type=str)
    parser.add_argument("--dataset-splits", nargs="*", type=str)

    # About outputs.
    parser.add_argument("--use-wandb", type=str)
    parser.add_argument("--use-tensorboard", type=str)
    parser.add_argument("--outputs-dir", type=str, help="Outputs dir.")
    parser.add_argument("--exp-owner", type=str)
    parser.add_argument("--exp-name", type=str, help="Exp name.")
    parser.add_argument("--exp-group", type=str, help="Exp group, for wandb.")
    parser.add_argument("--save-checkpoint-per-epoch", type=int)

    # About train setting:
    parser.add_argument("--resume-model", type=str, help="Resume training model path.")
    parser.add_argument("--smoke-test", action="store_true", default=None,
                        help="Run a bounded DCA stage 1 training check")
    parser.add_argument("--smoke-steps", type=int, help="Stop the smoke test after N optimizer updates")
    parser.add_argument("--resume-optimizer", type=str)
    parser.add_argument("--resume-scheduler", type=str)
    parser.add_argument("--detr-num-train-frames", type=int)
    parser.add_argument("--accumulate-steps", type=int)
    parser.add_argument("--detr-checkpoint-frames", type=int)
    parser.add_argument("--seq-decoder-checkpoint", type=str)
    parser.add_argument("--training-num-id", type=int)
    parser.add_argument("--memory-optimized-detr-criterion", type=str)
    parser.add_argument("--auto-memory-optimized-detr-criterion", type=str)
    parser.add_argument("--checkpoint-detr-criterion", type=str)
    # Training augmentation parameters:
    parser.add_argument("--traj-drop-ratio", type=float)
    parser.add_argument("--traj-switch-ratio", type=float)

    # About evaluation and submit:
    parser.add_argument("--inference-model", type=str)
    parser.add_argument("--inference-config-path", type=str)
    parser.add_argument("--inference-group", type=str)
    parser.add_argument("--inference-split", type=str)
    parser.add_argument("--inference-dataset", type=str)
    parser.add_argument("--inference-max-size", type=int)
    parser.add_argument("--inference-sequences", nargs="+", type=str)
    parser.add_argument("--inference-max-frames", type=int)
    parser.add_argument("--save-track-images", choices=["True", "False"])
    parser.add_argument("--save-track-video", choices=["True", "False"])
    parser.add_argument("--visualization-fps", type=float)
    parser.add_argument("--visualization-image-stride", type=int)
    parser.add_argument("--trackeval-num-cores", type=int)

    # Distributed.
    parser.add_argument("--use-distributed", type=str, help="Whether use distributed mode.")

    # Hyperparams.
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--scheduler-milestones", type=int, nargs="*")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--lr-warmup-epochs", type=int)
    parser.add_argument("--id-thresh", type=float)
    parser.add_argument("--det-thresh", type=float)
    parser.add_argument("--newborn-thresh", type=float)
    parser.add_argument("--area-thresh", type=int)
    parser.add_argument("--detr-cls-loss-coef", type=float)

    args = parser.parse_args()
    if args.smoke_steps is not None:
        if args.smoke_steps < 1:
            parser.error("--smoke-steps must be positive")
        args.smoke_test = True
    return args


def main(config: dict):
    """
    Main function.

    Args:
        config: Model configs.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = config["AVAILABLE_GPUS"]   # setting available gpus, like: "0,1,2,3"

    _not_use_tf32 = False if "USE_TF32" not in config else not config["USE_TF32"]
    if _not_use_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if is_main_process():
            print("Not use TF32 on Ampere GPUs.")

    if config["USE_DISTRIBUTED"]:
        # https://i.steer.space/blog/2021/01/pytorch-dist-nccl-backend-allgather-stuck
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group("nccl")
        visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        current = torch.cuda.current_device()
        if current != local_rank:
            raise RuntimeError(f"LOCAL_RANK={local_rank} bound to cuda:{current}")
        binding = (f"[DDP] rank={distributed_rank()} LOCAL_RANK={local_rank} "
                   f"cuda:{current} visible_device={visible[current]} "
                   f"device_count={torch.cuda.device_count()} {torch.cuda.get_device_name(current)}")
        bindings = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(bindings, binding)
        if is_main_process():
            print("\n".join(bindings), flush=True)

    # You can only set the `--exp-name` in runtime option,
    # if `--outputs-dir` is None, it will be set to `./outputs/[exp_name]/`.
    if config["OUTPUTS_DIR"] is None:
        config["OUTPUTS_DIR"] = os.path.join("./outputs", config["EXP_NAME"])

    if config["MODE"] == "train":
        log_dir = os.path.join(config["OUTPUTS_DIR"], config["MODE"])
    elif config["MODE"] == "eval":
        log_dir = os.path.join(config["OUTPUTS_DIR"], config["MODE"],
                               config["INFERENCE_GROUP"] if config["INFERENCE_GROUP"] is not None else "default",
                               config["INFERENCE_SPLIT"])
    elif config["MODE"] == "submit":
        log_dir = os.path.join(config["OUTPUTS_DIR"], config["MODE"],
                               config["INFERENCE_GROUP"] if config["INFERENCE_GROUP"] is not None else "default",
                               config["INFERENCE_SPLIT"])
    else:
        raise NotImplementedError(f"Do not support running mode '{config['MODE']}' yet.")

    logger = Logger(
        logdir=log_dir,
        use_tensorboard=config["USE_TENSORBOARD"],
        use_wandb=config["USE_WANDB"],
        only_main=True,
        config=config
    )
    # Log runtime config.
    if is_main_process():
        logger.print_config(config=config, prompt="Runtime Configs: ")
        logger.save_config(config=config, filename="config.yaml")
        # logger.show(log=config, prompt="Main configs: ")
        # logger.write(config, "config.yaml")

    # set seed
    set_seed(config["SEED"])
    # Set num of CPUs
    if "NUM_CPU_PER_GPU" in config and config["NUM_CPU_PER_GPU"] is not None:
        torch.set_num_threads(config["NUM_CPU_PER_GPU"])

    if config["MODE"] == "train":
        train(config=config, logger=logger)
    elif config["MODE"] == "eval":
        evaluate(config=config, logger=logger)
    elif config["MODE"] == "submit":
        submit(config=config, logger=logger)
    if is_distributed():
        torch.distributed.destroy_process_group()
    return


if __name__ == '__main__':
    opt = parse_option()                    # runtime options, a subset of .yaml config file (dict).
    cfg = yaml_to_dict(opt.config_path)     # configs from .yaml file, path is set by runtime options.

    if opt.super_config_path is not None:
        cfg = load_super_config(cfg, opt.super_config_path)
    else:
        cfg = load_super_config(cfg, cfg["SUPER_CONFIG_PATH"])

    # Then, update configs by runtime options, using the different runtime setting.
    main(config=update_config(config=cfg, option=opt))
