import unittest
from collections import deque
from types import SimpleNamespace

import torch
from models.motip import MOTIP
from structures.instances import Instances
from structures.ordered_set import OrderedSet


class TrackingIdentityTests(unittest.TestCase):
    def test_first_frame_cap_and_active_id_assignment(self):
        def frame(ids, scores):
            inst = Instances((64, 64))
            inst.ids = torch.tensor(ids)
            inst.confs = torch.tensor(scores)[:, None]
            return inst

        history = deque([frame([2, 2, 2], [.85, .99, .95])], maxlen=3)
        dummy = SimpleNamespace()
        ids, _, _, _, _, keep = MOTIP.inference(dummy, history, 2, {}, 0, OrderedSet())
        self.assertEqual(ids, [0, 1])
        self.assertEqual(keep.tolist(), [False, True, True])

        dummy.seq_decoder = lambda **kwargs: (torch.log(torch.tensor([[[.4, .5, .1]]])), None)
        history = deque([frame([0], [.9]), frame([2], [.9])], maxlen=3)
        recent = OrderedSet()
        recent.add(0)
        ids, _, mapping, next_id, _, _ = MOTIP.inference(dummy, history, 2, {0: 12}, 13, recent, id_thresh=.2)
        self.assertEqual((ids, mapping, next_id), ([0], {0: 12}, 13))
