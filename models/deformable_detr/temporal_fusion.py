"""Dual cross-attention at a single encoder depth."""
import torch
from torch import nn
from models.ops.modules import MSDeformAttn


class TemporalFusion(nn.Module):
    def __init__(self, dim, heads, levels, points, mode):
        super().__init__()
        if mode not in {"mean", "gate"}:
            raise ValueError(f"Unknown DCA fusion {mode}")
        self.memory_self = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.memory_norm = nn.LayerNorm(dim)
        self.align_previous = MSDeformAttn(dim, levels, heads, points)
        self.aligned_norm = nn.LayerNorm(dim)
        self.read_current = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.gate = None
        if mode == "gate":
            # The extra MLP must not change the RNG stream for common detector weights.
            with torch.random.fork_rng(devices=[]):
                self.gate = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.Linear(dim, 1), nn.Sigmoid())
            nn.init.zeros_(self.gate[2].weight)
            nn.init.zeros_(self.gate[2].bias)  # start at exactly the fixed mean

    def forward(self, current, pos, mask, state, depth, read_threshold):
        if state is None:
            return current
        prev = state.spatial
        results = []
        for b, slots in enumerate(state.slots):
            image = current[b:b+1]
            active = slots.scores >= read_threshold
            if not active.any():
                results.append(image)
                continue
            objects = slots.features[active].unsqueeze(0)
            objects = self.memory_norm(objects + self.memory_self(
                objects, objects, objects, need_weights=False)[0])
            # Only observed slots have box centers registered to the cached image.
            observed = slots.missed[active] == 0
            aligned = objects
            if observed.any():
                centers = slots.boxes[active, :2][observed]
                references = centers[None, :, None, :] * prev["ratios"][b:b+1, None, :, :]
                observed_objects = objects[:, observed]
                aligned = objects.clone()
                aligned[:, observed] = self.aligned_norm(observed_objects + self.align_previous(
                    observed_objects, references, prev[depth][b:b+1], prev["shapes"], prev["starts"],
                    prev["mask"][b:b+1]))
            # CA2: each current spatial position reads the aligned object tokens.
            query = image + pos[b:b+1]
            if aligned.shape[1] == 1:
                # A lone key would get probability 1 at every pixel. Let each
                # position choose between using that object and keeping its image feature.
                keys = torch.cat((aligned, torch.zeros_like(aligned)), dim=1)
                history, weights = self.read_current(query, keys, aligned.expand(-1, 2, -1))
                object_weight = weights[..., :1]
            else:
                history = self.read_current(query, aligned, aligned, need_weights=False)[0]
                object_weight = 1.0
            gate = 0.5 if self.gate is None else self.gate(torch.cat((image, history), dim=-1))
            fused = image + (gate * object_weight) * (history - image)
            results.append(torch.where(mask[b:b+1, :, None], image, fused))
        return torch.cat(results, dim=0)
