import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from configs.utils import load_super_config
from data import GroupFrameSampler, build_dataset, build_sampler
from data.utils import collate_fn
from utils.utils import yaml_to_dict


class GroupFrameTests(unittest.TestCase):
    def test_each_image_once_in_global_shuffle_on_one_or_many_ranks(self):
        cfg = yaml_to_dict("configs/dca/gate_stage1.yaml")
        cfg = load_super_config(cfg, cfg["SUPER_CONFIG_PATH"])
        sequences = {"ABC_a": [1, 4], "ABC_b": [1, 8, 11], "DEF_a": [3, 6], "X": [2]}
        with tempfile.TemporaryDirectory() as root:
            cfg.update(DATA_ROOT=root, AUG_RESIZE_SCALES=[64], AUG_RANDOM_RESIZE=[64])
            for name, frames in sequences.items():
                seq = Path(root) / "SportsMOT/train" / name
                (seq / "img1").mkdir(parents=True)
                (seq / "gt").mkdir()
                for frame in frames:
                    Image.new("RGB", (70, 64)).save(seq / "img1" / f"{frame}.jpg")
                # Include images without boxes as well as overlapping frame IDs.
                (seq / "gt/gt.txt").write_text(f"{frames[0]},1,5,5,10,12,1,1,1\n")
            ds = build_dataset(cfg)
            self.assertIsInstance(build_sampler(ds, shuffle=True), GroupFrameSampler)
            expected = {("SportsMOT", "train", seq, f) for seq, fs in sequences.items() for f in fs}
            self.assertEqual(len(ds), len(expected))
            self.assertEqual(set(ds.frames), expected)
            orders = []
            for epoch in (0, 1, 0):
                ds.set_epoch(epoch)
                order = list(range(len(ds)))
                random.Random(cfg["SEED"] + epoch).shuffle(order)
                for world in (1, 2, 5):
                    samplers = [GroupFrameSampler(ds, rank, world) for rank in range(world)]
                    workers = list(zip(*samplers))
                    frames_seen = []
                    owners = {}
                    for step, entries in enumerate(workers):
                        real = {rank: index for rank, index in enumerate(entries) if index is not None}
                        self.assertEqual(len(real), samplers[0].active_ranks(step))
                        # Each parallel step consumes the next consecutive draws.
                        self.assertCountEqual(real.values(), order[len(frames_seen):len(frames_seen) + len(real)])
                        frames_seen.extend(real.values())
                        for rank, index in real.items():
                            group = ds.group_keys[index]
                            self.assertEqual(owners.setdefault(group, rank), rank)
                    self.assertCountEqual(frames_seen, order)
                    if world == 1:
                        orders.append(frames_seen)
                for i, (dataset, split, seq, frame) in enumerate(ds.frames):
                    batch = collate_fn([ds[i]])
                    self.assertEqual(batch["nested_tensors"].tensors.shape[:2], (1, 1))
                    info, = batch["infos"][0]
                    self.assertEqual((info["dca_group"], info["seq"], info["frame"]),
                                     ((dataset, split, seq[:3]), seq, frame))
            self.assertEqual(orders[0], orders[2])
            self.assertNotEqual(orders[0], orders[1])
            pad = collate_fn([ds[None]])
            self.assertIsNone(pad["infos"][0][0]["dca_group"])
            self.assertEqual(pad["infos"][0][0]["labels"].numel(), 0)
            self.assertEqual(pad["nested_tensors"].tensors.shape, (1, 1, 3, 64, 64))
