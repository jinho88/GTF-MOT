# @Author       : Ruopeng Gao
# @Date         : 2022/7/6
# @Description  : Data operators, such as data read, dataset, dataloader.

"""
In this package, should include the main operators about dataset.
Mainly include below parts:
1. Use dataset API (For example, COCO API) or just simple code to read files.
2. Build a PyTorch Dataset.
3. Build a PyTorch DataLoader.
4. Maybe you should design a PyTorch Sampler class.
5. Probably you should design how to transform the data.
6. Sometimes, you should build a function 'collate_fn' to tell the dataloader how to aggregate a batch of data.

The above features can be achieved in a single .py file or multi of them.
"""
import random
from collections import Counter
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import RandomSampler, SequentialSampler, DataLoader, Sampler

from utils.utils import distributed_rank, distributed_world_size, is_distributed
from .mot_dataset import GroupFrameDataset, build as build_mot_dataset
from .utils import collate_fn


def build_dataset(config: dict):
    return build_mot_dataset(config=config)


class GroupFrameSampler(Sampler):
    """Shard one global frame permutation while serializing each group's memory updates."""

    def __init__(self, dataset, rank, world_size, shuffle=True):
        self.dataset = dataset
        self.rank = rank
        self.shuffle = shuffle
        # Keep every group's state on one device. Prefer the least loaded rank.
        sizes = Counter(dataset.group_keys)
        loads = [0] * world_size
        self.owners = {}
        for group, size in sorted(sizes.items(), key=lambda item: (-item[1], item[0])):
            owner = min(range(world_size), key=loads.__getitem__)
            self.owners[group] = owner
            loads[owner] += size
        self.set_epoch(dataset.epoch)

    def set_epoch(self, epoch):
        order = list(range(len(self.dataset)))
        if self.shuffle:
            random.Random(self.dataset.seed + epoch).shuffle(order)
        # Consecutive positions in the draw may run together on distinct ranks.
        # If the next owner is busy, finish the step before consuming that draw.
        self.steps = []
        step = {}
        for index in order:
            owner = self.owners[self.dataset.group_keys[index]]
            if owner in step:
                self.steps.append(step)
                step = {}
            step[owner] = index
        if step:
            self.steps.append(step)

    def active_ranks(self, step):
        return len(self.steps[step])

    def __len__(self):
        return len(self.steps)

    def __iter__(self):
        return (step.get(self.rank) for step in self.steps)


def build_sampler(dataset, shuffle: bool):
    if isinstance(dataset, GroupFrameDataset):
        return GroupFrameSampler(dataset, distributed_rank(), distributed_world_size(), shuffle=shuffle)
    if is_distributed():
        sampler = DistributedSampler(dataset=dataset, shuffle=shuffle)
    else:
        sampler = RandomSampler(dataset) if shuffle is True else SequentialSampler(dataset)
    return sampler


def build_dataloader(dataset, sampler, batch_size: int, num_workers: int):
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
