"""Run the bundled TrackEval with the same Python environment as inference."""
import subprocess
import sys
from pathlib import Path


def validate_ground_truth(data_root, dataset, split, seq_names):
    root = Path(data_root) / dataset / split
    missing = [str(root / seq / name) for seq in seq_names
               for name in ("gt/gt.txt", "seqinfo.ini") if not (root / seq / name).is_file()]
    if missing:
        raise FileNotFoundError("Validation evaluation needs GT and seqinfo.ini for every selected sequence.\n"
                                + "\n".join(missing[:10]))


def run_trackeval(data_root, dataset, split, outputs_dir, seq_names, num_cores=8):
    validate_ground_truth(data_root, dataset, split, seq_names)
    output = Path(outputs_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    seqmap = output / "seqmap.txt"
    seqmap.write_text("name\n" + "\n".join(seq_names) + "\n")
    code_root = Path(__file__).resolve().parents[1]
    command = [
        sys.executable, str(code_root / "TrackEval/scripts/run_mot_challenge.py"),
        "--SPLIT_TO_EVAL", split, "--METRICS", "HOTA", "CLEAR", "Identity",
        "--GT_FOLDER", str((Path(data_root) / dataset / split).resolve()),
        "--SEQMAP_FILE", str(seqmap), "--SKIP_SPLIT_FOL", "True",
        "--TRACKERS_TO_EVAL", "", "--TRACKER_SUB_FOLDER", "",
        "--USE_PARALLEL", str(num_cores > 1), "--NUM_PARALLEL_CORES", str(num_cores),
        "--PLOT_CURVES", "False", "--TRACKERS_FOLDER", str(output / "tracker"),
    ]
    if dataset in ("MOT15", "MOT15_V2"):
        command += ["--BENCHMARK", "MOT15"]
    # Delete old metrics so a failed evaluation cannot be mistaken for a success.
    summary = output / "tracker/pedestrian_summary.txt"
    summary.unlink(missing_ok=True)
    with (output / "trackeval.log").open("w") as log:
        print("Running TrackEval; log:", log.name, flush=True)
        subprocess.run(command, check=True, cwd=code_root, stdout=log, stderr=subprocess.STDOUT)
    if not summary.is_file():
        raise RuntimeError(f"TrackEval did not create {summary}. See {output / 'trackeval.log'}")
    print(summary.read_text(), flush=True)
    return summary
