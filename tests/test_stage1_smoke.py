import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from train_engine import train_dca_epoch


class Stage1SmokeTest(unittest.TestCase):
    def test_accumulation_and_epoch_local_memory(self):
        class ScalarModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))
                self.incoming = []

            def forward(self, frames, temporal_state, **kwargs):
                self.incoming.append(temporal_state)
                return {"loss": self.weight * frames}, frames.item()

        class Batches(list):
            sampler = SimpleNamespace(active_ranks=lambda step: 1)

        model = ScalarModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        logger = Mock()
        states = {"start_epoch": 0, "global_iter": 0}
        config = dict(TRAIN_STAGE="only_detr", DEVICE="cpu", SMOKE_TEST=True,
                      ACCUMULATE_STEPS=2, OUTPUTS_PER_STEP=100)
        batches = Batches({"nested_tensors": torch.tensor(float(v)),
                           "infos": [[{"dca_group": ("SportsMOT", "train", "ABC")}]]}
                          for v in (1, 3, 7))
        metrics = train_dca_epoch(config, model, logger, batches, optimizer,
                                  epoch=0, states=states, clip_max_norm=0, lr_warmup_epochs=0)
        self.assertEqual(states, {"start_epoch": 0, "global_iter": 2})
        self.assertAlmostEqual(model.weight.item(), 0.8)
        self.assertIn("optimizer_step=1", logger.save_metrics.call_args.kwargs["prompt"])
        self.assertEqual(metrics["loss"].global_average, 2.0)
        config["SMOKE_TEST"] = False
        for epoch in (0, 1):
            train_dca_epoch(config, model, logger, batches, optimizer,
                            epoch=epoch, states=states, clip_max_norm=0, lr_warmup_epochs=0)
        self.assertEqual(model.incoming, [None, 1., None, 1., 3., None, 1., 3.])
        self.assertEqual(states, {"start_epoch": 2, "global_iter": 8})
