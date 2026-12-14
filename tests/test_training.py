"""CPU checks for training. No model downloads, datasets or GPU required."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "distill"))
import train
import train_study
from boundary_pairs import BoundaryPairs
from retention import averaged_state


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_pools(self):
        split = train.allocation()
        for run, cfg in train.RUNS.items():
            pool = train.training_pool(cfg, split)
            ids = {i for i, _ in pool}
            self.assertEqual(len(ids), 500 if run == "human500" else 2738)
            self.assertFalse(ids.intersection(split["pilot"]))
        self.assertEqual(Counter(s for _, s in train.training_pool(train.RUNS["human500+self"], split)),
                         {"human": 500, "self": 2238})
        for label, shared in [("A", 99), ("B", 97)]:
            draw = train.allocation(label)
            self.assertEqual(draw["pilot"], split["pilot"])
            self.assertEqual(len(set(draw["human"]) & set(split["human"])), shared)
            self.assertEqual(sorted(draw["human"] + draw["box_only"]), sorted(split["human"] + split["box_only"]))

    def test_soft_targets_only_affect_teacher_examples(self):
        torch.manual_seed(8)
        z = torch.randn(2, 1, 32, 32, requires_grad=True)
        labels, teacher = (z.detach() > 0).float(), torch.randn_like(z)

        def loss(flags, mixed=False):
            torch.manual_seed(77)
            return train.mask_losses(z, labels, teacher, torch.tensor(flags), 2., mixed=mixed)

        hard, dice = loss([False, False])
        soft, dice_soft = loss([False, True])
        mixed, dice_mixed = loss([False, True], mixed=True)
        torch.testing.assert_close(dice, dice_soft)
        torch.testing.assert_close(dice, dice_mixed)
        torch.testing.assert_close(hard[0], soft[0])
        torch.testing.assert_close(hard[0], mixed[0])
        torch.testing.assert_close(mixed[1], hard[1] + .25 * soft[1])
        (mixed + dice).sum().backward()
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_pairs_ignore_padding_and_empty_boundaries(self):
        teacher = torch.full((1, 1, 24, 24), -3.)
        teacher[:, :, :, :8] = 3.
        valid = torch.ones_like(teacher, dtype=torch.bool)
        valid[:, :, 16:] = False
        pairs = BoundaryPairs(12, device="cpu")
        i, j, use, _ = pairs.sample(teacher, valid, 2.)
        self.assertTrue(use.any())
        for index in (i, j):
            self.assertTrue(valid.flatten(1).gather(1, index)[use].all())
        self.assertAlmostEqual(pairs.loss(teacher, teacher, valid, 2.).item(), 0., places=5)
        self.assertEqual(pairs.loss(teacher, torch.ones_like(teacher), valid, 2.).item(), 0.)

    def test_schedule(self):
        self.assertEqual(train.lr_factor(0, 2000, 100), .01)
        self.assertEqual(train.lr_factor(99, 2000, 100), 1.)
        self.assertAlmostEqual(train.lr_factor(1050, 2000, 100), .5)

    def test_study_dependencies(self):
        calls, scored = train_study.plan("main", [1, 2, 3], Path("runs/test"))
        self.assertEqual(len(scored), 10)
        self.assertIn("100", calls[0])
        self.assertIn("--make-self-labels", calls[1])
        self.assertFalse("human500-s100" in scored)
        students = [c for c in calls if "human500+self" in c]
        self.assertEqual(len(students), 3)
        self.assertTrue(all("runs/test/labels/self.pt" in c for c in students))
        self.assertEqual(sum(c[1] == "distill/coco_eval.py" for c in calls), 10)
        self.assertEqual(sum(c[1] == "distill/evaluate.py" for c in calls), 20)
        for study, seeds, n in [("losses", [1, 2, 3], 12), ("replication", [4, 5, 6], 6),
                                ("draw-A", [1], 2), ("controls", [1], 4), ("pilot", [1], 0)]:
            calls, tags = train_study.plan(study, seeds, Path("runs/test"), coco=False)
            self.assertEqual(len(tags), n)
            self.assertEqual(len(set(tags)), n)
            self.assertFalse(any(c[1] == "distill/coco_eval.py" for c in calls))

    def test_weight_averaging(self):
        a = {"image_encoder.running_mean": torch.tensor(0.), "decoder": torch.tensor(0.),
             "image_encoder.num_batches_tracked": torch.tensor(7)}
        b = {key: torch.ones_like(x) for key, x in a.items()}
        state = averaged_state(a, b)
        self.assertAlmostEqual(state["image_encoder.running_mean"].item(), .55)
        self.assertAlmostEqual(state["decoder"].item(), .4)
        self.assertEqual(state["image_encoder.num_batches_tracked"].item(), 7)


if __name__ == "__main__":
    unittest.main()
