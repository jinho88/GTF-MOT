"""Deterministic, disjoint sequence allocation for independent evaluation replicas."""
import configparser
from pathlib import Path


def partition_sequences(seq_names, seq_root, num_ranks):
    if num_ranks < 1:
        raise ValueError("Evaluation needs at least one worker.")
    if len(set(seq_names)) != len(seq_names):
        raise ValueError("Evaluation sequence names must be unique.")
    lengths = {}
    for name in seq_names:
        ini = configparser.ConfigParser()
        path = Path(seq_root) / name / "seqinfo.ini"
        ini.read(path)
        length = ini.getint("Sequence", "seqLength")
        if length < 1:
            raise ValueError(f"Invalid seqLength in {path}: {length}")
        lengths[name] = length
    shards = [{"rank": rank, "sequences": [], "frames": 0} for rank in range(num_ranks)]
    # Assign the longest remaining sequence to the worker with the fewest frames.
    for name in sorted(seq_names, key=lambda name: (-lengths[name], name)):
        shard = min(shards, key=lambda shard: (shard["frames"], shard["rank"]))
        shard["sequences"].append(name)
        shard["frames"] += lengths[name]
    for shard in shards:
        shard["sequences"].sort()
    return shards
