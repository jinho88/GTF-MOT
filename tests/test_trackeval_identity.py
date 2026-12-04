import unittest

import numpy as np
from scipy.optimize import linear_sum_assignment

from TrackEval.trackeval.metrics import Identity


def padded_id_counts(data):
    """Compute FN and FP costs for real matches and explicit unmatched IDs."""
    g, p = data['num_gt_ids'], data['num_tracker_ids']
    overlap = np.zeros((g, p))
    gt_counts = np.zeros(g)
    pred_counts = np.zeros(p)
    for gt, pred, sim in zip(data['gt_ids'], data['tracker_ids'], data['similarity_scores']):
        gt_counts[gt] += 1
        pred_counts[pred] += 1
        overlap[np.ix_(gt, pred)] += sim >= 0.5
    fn = np.zeros((g + p, g + p))
    fp = np.zeros_like(fn)
    fn[:g, :p] = gt_counts[:, None] - overlap
    fp[:g, :p] = pred_counts - overlap
    fn[:g, p:] = np.inf
    fp[g:, :p] = np.inf
    np.fill_diagonal(fn[:g, p:], gt_counts)
    np.fill_diagonal(fp[g:, :p], pred_counts)
    assignment = linear_sum_assignment(fn + fp)
    misses, extras = fn[assignment].sum(), fp[assignment].sum()
    return gt_counts.sum() - misses, misses, extras


class IdentityTests(unittest.TestCase):
    def test_rectangular_assignment_matches_padded_costs(self):
        rng = np.random.default_rng(42)
        metric = Identity({'PRINT_CONFIG': False})
        for g, p in [(0, 0), (0, 3), (4, 0), (1, 1), (3, 3), (2, 9), (9, 2)]:
            for threshold_case in ['no matches', 'ties', 'mixed']:
                with self.subTest(g=g, p=p, threshold_case=threshold_case):
                    # Every ID appears in frame 0. Later frames can have missing IDs.
                    gt_ids = [np.arange(g)] + [np.flatnonzero(rng.random(g) > 0.4) for _ in range(8)]
                    pred_ids = [np.arange(p)] + [np.flatnonzero(rng.random(p) > 0.4) for _ in range(8)]
                    scores = [rng.choice([0.1, 0.5, 0.9], size=(len(gt), len(pred)))
                              for gt, pred in zip(gt_ids, pred_ids)]
                    if threshold_case != 'mixed':
                        for score in scores:
                            score.fill(0.5 if threshold_case == 'ties' else 0.0)
                    data = dict(gt_ids=gt_ids, tracker_ids=pred_ids, similarity_scores=scores,
                                num_gt_ids=g, num_tracker_ids=p, num_gt_dets=sum(map(len, gt_ids)),
                                num_tracker_dets=sum(map(len, pred_ids)))
                    result = metric.eval_sequence(data)
                    self.assertEqual(tuple(result[field] for field in ('IDTP', 'IDFN', 'IDFP')),
                                     padded_id_counts(data))
