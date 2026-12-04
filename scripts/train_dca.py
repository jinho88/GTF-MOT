"""Train the DCA detector on shuffled frames or train its ID decoder on ordered clips."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fusion", choices=["gate", "mean"])
    parser.add_argument("stage", choices=["stage1", "stage2", "both", "eval"])
    parser.add_argument("--data-root", required=True, type=Path, help="Directory containing SportsMOT/")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs", help="Parent of dca_{fusion}/")
    parser.add_argument("--gpus", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
                        help="Comma-separated CUDA devices. Multiple devices use one standalone torchrun.")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--init", type=Path, help="Stage 1 initial weights from COCO DETR or a DCA checkpoint")
    weights.add_argument("--resume", type=Path, help="Resume a single-frame stage 1 epoch checkpoint")
    parser.add_argument("--prefix-length", type=int, help="Leading sequence-name characters per memory group (default 3)")
    parser.add_argument("--smoke-steps", type=int, help="Stop stage 1 after N optimizer updates")
    parser.add_argument("--detector", type=Path, help="Stage 1 detector checkpoint to start standalone stage 2")
    parser.add_argument("--tracker", type=Path, help="Stage 2 tracker checkpoint to evaluate")
    args = parser.parse_args()
    if (args.init or args.prefix_length is not None) and args.stage not in ("stage1", "both"):
        parser.error("--init and --prefix-length apply to stage1 or both")
    if args.prefix_length is not None and args.prefix_length < 1:
        parser.error("--prefix-length must be positive")
    if (args.resume or args.smoke_steps is not None) and args.stage != "stage1":
        parser.error("--resume and --smoke-steps require standalone stage1")
    if args.smoke_steps is not None and args.smoke_steps < 1:
        parser.error("--smoke-steps must be positive")
    if args.detector and args.stage != "stage2":
        parser.error("--detector requires stage2")
    if args.tracker and args.stage != "eval":
        parser.error("--tracker requires eval")
    data = args.data_root.resolve()
    splits = ["val"] if args.stage == "eval" else ["train"]
    if args.stage != "eval" and not args.smoke_steps:
        splits.append("val")
    for split in splits:
        if not (data / "SportsMOT" / split).is_dir():
            parser.error(f"Missing input directory: {data / 'SportsMOT' / split}")

    devices = [part.strip() for part in args.gpus.split(",")]
    if not all(devices) or len(set(devices)) != len(devices):
        parser.error("--gpus requires a comma-separated list of distinct device IDs")
    distributed = len(devices) > 1
    if "LOCAL_RANK" in os.environ:
        parser.error("Run this launcher directly. It starts torchrun when needed.")
    launch = [sys.executable]
    if distributed:
        launch += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(devices)}"]
    mask = ",".join(devices)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": mask}
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    output = args.output.resolve() / f"dca_{args.fusion}"

    for stage in (["stage1", "stage2"] if args.stage == "both" else [args.stage]):
        if stage == "stage1":
            checkpoint = args.resume or args.init or PROJECT / "pretrains/r50_deformable_detr_coco.pth"
            flag = "--resume-model" if args.resume else "--detr-pretrain"
        elif stage == "stage2":
            checkpoint = args.detector or output / "stage1/checkpoint_19.pth"
            flag = "--detr-pretrain"
        else:
            checkpoint = args.tracker or output / "stage2/checkpoint_17.pth"
            flag = "--inference-model"
        checkpoint = checkpoint.resolve()
        if not checkpoint.is_file():
            parser.error(f"Missing {stage} checkpoint: {checkpoint}")
        config_stage = "stage2" if stage == "eval" else stage
        cmd = launch + [
            "main.py", "--mode", "eval" if stage == "eval" else "train",
            "--config-path", f"configs/dca/{args.fusion}_{config_stage}.yaml",
            "--data-root", str(data), "--outputs-dir", str(output / config_stage),
            "--available-gpus", mask, "--use-distributed", str(distributed), flag, str(checkpoint),
        ]
        if stage == "stage1" and args.prefix_length is not None:
            cmd += ["--dca-sequence-prefix-length", str(args.prefix_length)]
        if args.smoke_steps is not None:
            cmd += ["--smoke-steps", str(args.smoke_steps)]
        print(f"[{args.fusion} {stage}] Starting from {checkpoint}, output {output / config_stage}", flush=True)
        subprocess.run(cmd, cwd=PROJECT, env=env, check=True)
        print(f"[{args.fusion} {stage}] Completed", flush=True)


if __name__ == "__main__":
    main()
