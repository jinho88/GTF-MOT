"""DCA model and training regressions."""
import unittest
from unittest.mock import patch
import torch
from configs.utils import load_super_config
from utils.utils import yaml_to_dict
from utils.nested_tensor import NestedTensor
from models import build_model
from models.temporal_memory import FrameState, ObjectMemory, Slots
from models.deformable_detr.temporal_fusion import TemporalFusion
from models.deformable_detr.deformable_detr import ProjectionGroupNorm
from structures.instances import Instances
from models.temporal_training import configure_stage
from models.utils import load_detr_pretrain
from train_engine import _group_frame_forward


def config(fusion, stage):
    cfg = yaml_to_dict(f"configs/dca/{fusion}_stage{stage}.yaml")
    cfg = load_super_config(cfg, cfg["SUPER_CONFIG_PATH"])
    cfg.update(DEVICE="cpu", DETR_NUM_QUERIES=6, DETR_DEC_LAYERS=2, ID_DECODER_LAYERS=2,
               DETR_DIM_FEEDFORWARD=256, TRAJ_DROP_RATIO=0., TRAJ_SWITCH_RATIO=0.)
    return cfg


class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA GroupNorm backward")
    def test_1x1_projection_accepts_token_gradient(self):
        # The coarsest map from a 64x64 DDP padding image. Flattening and
        # transposing transformer tokens yields this incoming gradient stride.
        norm = ProjectionGroupNorm(32, 256).cuda()
        x = torch.randn(1, 256, 1, 1, device="cuda", requires_grad=True)
        dy = torch.empty_strided(x.shape, (256, 1, 256, 256), device=x.device).normal_()
        expected = torch.nn.functional.group_norm(x, 32, norm.weight, norm.bias, norm.eps)
        actual = norm(x)
        torch.testing.assert_close(actual, expected)
        params = (x, norm.weight, norm.bias)
        expected_grad = torch.autograd.grad(expected, params, dy.clone(memory_format=torch.contiguous_format))
        actual_grad = torch.autograd.grad(actual, params, dy)
        for got, want in zip(actual_grad, expected_grad):
            torch.testing.assert_close(got, want)

    def test_gate_starts_as_the_fixed_mean(self):
        torch.manual_seed(135)
        mean = build_model(config("mean", 1))
        torch.manual_seed(135)
        gate = build_model(config("gate", 1))
        shared = gate.detr.state_dict()
        for name, value in mean.detr.state_dict().items():
            self.assertTrue(torch.equal(value, shared[name]), name)
        for layer in gate.detr.transformer.encoder.fusions.values():
            logits = layer.gate(torch.randn(1, 7, 2 * gate.detr_hidden_dim))
            torch.testing.assert_close(logits, torch.full_like(logits, 0.5))

    def test_trained_detector_init_preserves_weights_and_checks_the_fusion(self):
        model = build_model(config("gate", 1))
        weights = model.detr.state_dict()
        restored = build_model(config("gate", 1))
        # The detector-only epoch format and the full tracker's "detr." namespace.
        for payload in (weights, {f"detr.{key}": value for key, value in weights.items()}):
            with patch("models.utils.torch.load", return_value={"model": payload}):
                load_detr_pretrain(restored, "checkpoint.pth", 1)
            for key, actual in restored.detr.state_dict().items():
                torch.testing.assert_close(actual, weights[key], rtol=0, atol=0)
        partial = {key: value for key, value in weights.items() if ".fusions." not in key}
        with patch("models.utils.torch.load", return_value={"model": partial,
                                                           "states": {"dca_memory_scope": "prefix"}}):
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                load_detr_pretrain(restored, "checkpoint.pth", 1)
        with patch("models.utils.torch.load", return_value={"model": weights}):
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                load_detr_pretrain(build_model(config("mean", 1)), "checkpoint.pth", 1)

    def test_slot_association_and_reliability(self):
        cfg = config("mean", 1)
        memory = ObjectMemory(cfg)
        a = torch.tensor([[1., 0.], [0., 1.]])
        boxes = torch.tensor([[.2,.2,.1,.1], [.8,.8,.1,.1]])
        def step(state, feats, coords, scores):
            out = {"outputs":feats[None], "pred_boxes":coords[None],
                   "pred_logits":torch.logit(torch.tensor(scores))[None,:,None]}
            return memory.commit(state, out, {2: feats}).slots[0]
        first = step(None, a, boxes, [.9, .5])
        self.assertEqual(len(first.features), 2)
        updated = step(FrameState([first], {}), torch.tensor([[.2,1.],[.8,.2]]),
                       boxes.flip(0), [.8,.3])
        self.assertTrue(torch.equal(updated.features[0], a[0]))
        torch.testing.assert_close(updated.features[1], torch.tensor([.02,1.]))
        torch.testing.assert_close(updated.scores, torch.tensor([.3,.8]))
        missed = step(FrameState([updated], {}), a[:0], boxes[:0], [])
        torch.testing.assert_close(missed.scores, updated.scores * .99)
        for _ in range(cfg["DCA_MEMORY_TTL"]):
            missed = step(FrameState([missed], {}), a[:0], boxes[:0], [])
        self.assertEqual(len(missed.scores), 0)

    def test_real_detector_and_two_training_stages(self):
        frames = NestedTensor(torch.randn(1, 3, 3, 64, 64),
                              torch.zeros(1, 3, 64, 64, dtype=torch.bool))
        info = [[{"seq":"demo", "frame":t, "labels":torch.tensor([0,0]),
                  "boxes":torch.tensor([[.3,.3,.2,.2],[.7,.7,.2,.2]]), "ids":torch.tensor([11,22])}
                 for t in range(3)]]
        for fusion in ("mean", "gate"):
            with self.subTest(fusion=fusion):
                cfg = config(fusion, 1)
                model = configure_stage(build_model(cfg), cfg)
                # A cold random DETR suppresses every foreground score. Seed detections for
                # this synthetic clip without relaxing any memory threshold.
                with torch.no_grad():
                    for head in model.detr.class_embed:
                        head.bias.fill_(3.)
                frame = NestedTensor(frames.tensors[:,0], frames.mask[:,0])
                with torch.no_grad():
                    cold, state = model(frame, return_temporal_state=True)
                    self.assertEqual({k for k in state.spatial if isinstance(k,int)}, {2,4})
                    self.assertTrue(all(not x.requires_grad for x in state.spatial.values()))
                    again = model(frame)["outputs"]
                    torch.testing.assert_close(again, cold["outputs"])
                    warm, _ = model(frame, temporal_state=state, return_temporal_state=True)
                    self.assertFalse(torch.allclose(again, warm["outputs"]))
                    # One sample has no prior objects and must take the spatial-only path.
                    pair = NestedTensor(frame.tensors.expand(2,-1,-1,-1).contiguous(),
                                        frame.mask.expand(2,-1,-1).contiguous())
                    _, pair_state = model(pair, return_temporal_state=True)
                    pair_state.slots[1].scores.zero_()
                    mixed, _ = model(pair, temporal_state=pair_state, return_temporal_state=True)
                    torch.testing.assert_close(mixed["outputs"][0], warm["outputs"][0], atol=1e-4, rtol=1e-4)
                    torch.testing.assert_close(mixed["outputs"][1], again[0], atol=1e-4, rtol=1e-4)
                one = NestedTensor(frames.tensors[:, :1], frames.mask[:, :1])
                result = model(one, clip_infos=[info[0][:1]], train_config=cfg, temporal_state=state)
                self.assertEqual(result["dca_history_read_rate"].item(), 1.0)
                loss = result["loss"]
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                for layer in model.detr.transformer.encoder.fusions.values():
                    for mod in (layer.align_previous, layer.read_current, layer.gate):
                        if mod is not None:
                            self.assertGreater(sum(p.grad.abs().sum().item() for p in mod.parameters()
                                                   if p.grad is not None), 0.)
                cfg = config(fusion, 2)
                tracker = configure_stage(build_model(cfg), cfg)
                tracker.detr.load_state_dict(model.detr.state_dict(), strict=True)
                self.assertFalse(tracker.detr.training)
                self.assertFalse(any(p.requires_grad for p in tracker.detr.parameters()))
                id_loss = tracker(frames, clip_infos=info, train_config=cfg)["loss"]
                id_loss.backward()
                self.assertTrue(torch.isfinite(id_loss))
                self.assertTrue(all(p.grad is None for p in tracker.detr.parameters()))
                grads = [p.grad for p in tracker.seq_decoder.parameters() if p.grad is not None]
                self.assertTrue(all(torch.isfinite(g).all() for g in grads))
                self.assertGreater(sum(g.abs().sum().item() for g in grads), 0.)

    def test_interleaved_groups_restore_detached_state_and_supervise_first_frame(self):
        cfg = config("gate", 1)
        model = configure_stage(build_model(cfg), cfg)
        with torch.no_grad():
            for head in model.detr.class_embed:
                head.bias.fill_(3.)
        observed = []
        frame_losses = []

        def before_frame(module, args, kwargs):
            observed.append((torch.is_grad_enabled(), kwargs["temporal_state"]))

        def after_criterion(module, args, output):
            terms, _ = output
            frame_losses.append(sum(v * module.weight_dict[k] for k, v in terms.items()
                                    if k in module.weight_dict).detach())

        model.detr.register_forward_pre_hook(before_frame, with_kwargs=True)
        model.detr_criterion.register_forward_hook(after_criterion)
        bank = {}
        for step, seq in enumerate(("ABC_a", "DEF_a", "ABC_b", None, "DEF_b", "ABC_a")):
            group = ("SportsMOT", "train", seq[:3]) if seq else None
            expected_state = bank.get(group)
            self.assertEqual(expected_state is not None, step in (2, 4, 5))
            before = dict(bank)
            x = torch.randn(1, 1, 3, 64, 64, requires_grad=True)
            frames = NestedTensor(x, torch.zeros(1, 1, 64, 64, dtype=torch.bool))
            labels = torch.tensor([0]) if seq else torch.empty(0, dtype=torch.long)
            boxes = torch.tensor([[.5, .5, .2, .3]]) if seq else torch.empty(0, 4)
            # CUDA DataLoader pinning turns nested metadata tuples into lists.
            infos = [[dict(dca_group=list(group) if seq else None, boxes=boxes, labels=labels)]]
            result = _group_frame_forward(cfg, model, frames, infos, 1, bank)
            self.assertEqual(len(observed), step + 1)
            self.assertTrue(observed[-1][0])
            self.assertIs(observed[-1][1], expected_state)
            self.assertEqual(result["dca_group_reuse_rate"].item(), float(expected_state is not None))
            torch.testing.assert_close(result["loss"].detach(), frame_losses[-1] * (1 if seq else 0))
            result["loss"].backward()
            self.assertEqual(bool(x.grad.count_nonzero()), bool(seq))
            self.assertNotIn(None, bank)
            for key in before.keys() - {group}:
                self.assertIs(bank[key], before[key])
            if seq:
                state = bank[group]
                tensors = list(state.spatial.values()) + list(vars(state.slots[0]).values())
                self.assertTrue(all(t.grad_fn is None and not t.requires_grad for t in tensors))
            model.zero_grad(set_to_none=True)

    def test_memory_geometry_motion_and_gap(self):
        memory = ObjectMemory(config("mean", 1))
        features = torch.tensor([[1., 0.]])
        b0 = torch.tensor([[.2, .5, .1, .1]])
        b1 = torch.tensor([[.21, .5, .1, .1]])
        b2 = torch.tensor([[.35, .5, .1, .1]])
        def observe(state, features, boxes, score):
            return memory.commit(state, {"outputs": features[None], "pred_boxes": boxes[None],
                                 "pred_logits": torch.full((1, len(boxes), 1), score).logit()}, {})
        state = observe(None, features, b0, .9)
        weak = observe(state, torch.tensor([[.8, .2]]), b1, .4)
        torch.testing.assert_close(weak.slots[0].features, features)
        torch.testing.assert_close(weak.slots[0].boxes, b1)
        fast = observe(weak, features, b2, .9)
        torch.testing.assert_close(fast.slots[0].boxes, b2)
        ambiguous = observe(weak, features.expand(2, -1), b2.expand(2, -1), .9)
        self.assertEqual(ambiguous.slots[0].missed.tolist(), [1, 0, 0])
        aged = memory.advance_missing(fast, 3)
        self.assertEqual(aged.slots[0].missed.tolist(), [3])
        torch.testing.assert_close(aged.slots[0].scores, fast.slots[0].scores * .99 ** 3)
        self.assertIsNone(memory.advance_missing(fast, 11))

    def test_single_missed_slot_has_spatially_selective_read(self):
        torch.manual_seed(42)
        fusion = TemporalFusion(8, 2, 1, 1, "mean")
        current = torch.randn(1, 5, 8)
        slot = Slots(torch.randn(1, 8), torch.ones(1, 4), torch.ones(1), torch.ones(1, dtype=torch.long))
        state = FrameState([slot], {})  # A missed object has no registered location on the last image.
        weights = []
        fusion.read_current.register_forward_hook(lambda mod, args, out: weights.append(out[1].detach()))
        mask = torch.tensor([[False, False, False, False, True]])
        fused = fusion(current, torch.zeros_like(current), mask, state, 2, .3)
        self.assertGreater(weights[0][0, :4, 0].std().item(), 0)
        torch.testing.assert_close(fused[:, -1], current[:, -1])

    def test_switch_augmentation_keeps_padding_masked(self):
        model = build_model(config("mean", 2))
        sequence = []
        for ids in ([1, 2], [2, 3], [1, 3]):
            frame = Instances((64, 64))
            frame.id_words = torch.tensor(ids)
            frame.id_labels = torch.tensor(ids)
            frame.gt_boxes = torch.rand(2, 4)
            frame.outputs = torch.randn(2, model.detr_hidden_dim)
            sequence.append(frame)
        trajectory = model.seq_decoder.prepare([sequence], traj_switch_ratio=1.)[0]["trajectory"]
        self.assertTrue(torch.equal(trajectory["ids"] == -1, trajectory["masks"]))


if __name__ == "__main__":
    unittest.main()
