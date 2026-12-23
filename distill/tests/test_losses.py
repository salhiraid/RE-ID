from __future__ import annotations

import math
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from distill import losses


def _softmax(a):
    e = np.exp(a - a.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


class EmbedTests(unittest.TestCase):
    def test_zero_when_equal_and_scale_invariant_for_cosine(self):
        t = torch.randn(5, 8)
        self.assertAlmostEqual(float(losses.embed_loss(t.clone(), t)), 0.0, places=6)
        self.assertAlmostEqual(float(losses.embed_loss(3 * t, t)), 0.0, places=6)
        self.assertAlmostEqual(float(losses.embed_loss(3 * t, t, "l2")), 0.0, places=6)

    def test_hand_values_and_gradient(self):
        p = torch.tensor([[1.0, 0.0]], requires_grad=True)
        t = torch.tensor([[0.0, 2.0]], requires_grad=True)
        self.assertAlmostEqual(float(losses.embed_loss(p, t).detach()), 1.0)  # orthogonal
        self.assertAlmostEqual(float(losses.embed_loss(p, t, "l2").detach()), 2.0)  # |(1,0)-(0,1)|^2
        losses.embed_loss(p, t).backward()
        self.assertGreater(float(p.grad.abs().sum()), 0)
        self.assertIsNone(t.grad)  # teacher is a constant
        with self.assertRaises(ValueError):
            losses.embed_loss(p, t, "x")


class RelationTests(unittest.TestCase):
    def test_zero_when_equal(self):
        f = torch.randn(6, 8)
        for kind in ("kl", "mse"):
            self.assertAlmostEqual(float(losses.relation_loss(f, f.clone(), kind)), 0.0, places=6)
        self.assertAlmostEqual(float(losses.relation_loss(f, 5 * f)), 0.0, places=6)  # cosine: scale-free

    def test_hand_computed(self):
        s = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        t = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        norm = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
        S, Tm = norm(s) @ norm(s).T, norm(t) @ norm(t).T
        off = lambda m: np.stack([m[i][[j for j in range(3) if j != i]] for i in range(3)])  # noqa: E731
        ps, pt = _softmax(off(S) / 0.5), _softmax(off(Tm) / 0.5)
        kl = float((pt * (np.log(pt) - np.log(ps))).sum(1).mean())
        got = losses.relation_loss(torch.tensor(s, dtype=torch.float64), torch.tensor(t, dtype=torch.float64), "kl", 0.5)
        self.assertAlmostEqual(float(got), kl, places=6)
        self.assertGreater(kl, 0)
        mse = float(((off(S) - off(Tm)) ** 2).mean())
        self.assertAlmostEqual(float(losses.relation_loss(torch.tensor(s), torch.tensor(t), "mse")), mse, places=5)

    def test_gradient_only_to_student(self):
        f = torch.randn(4, 6, requires_grad=True)
        t = torch.randn(4, 6, requires_grad=True)
        losses.relation_loss(f, t).backward()
        self.assertGreater(float(f.grad.abs().sum()), 0)
        self.assertIsNone(t.grad)


class LogitTests(unittest.TestCase):
    def test_hand_value_t1(self):
        s = torch.zeros(1, 2)
        t = torch.tensor([[math.log(3), 0.0]])  # softmax = [.75, .25] vs [.5, .5]
        expected = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)
        self.assertAlmostEqual(float(losses.logit_kd_loss(s, t, 1.0)), expected, places=6)

    def test_temperature_scaling_zero_and_gradient(self):
        s, t = np.array([[0.3, -1.0, 2.0]]), np.array([[1.0, 0.5, -0.5]])
        for T in (2.0, 4.0):
            ps, pt = _softmax(s / T), _softmax(t / T)
            expected = T * T * float((pt * (np.log(pt) - np.log(ps))).sum())
            self.assertAlmostEqual(float(losses.logit_kd_loss(torch.tensor(s), torch.tensor(t), T)), expected, places=5)  # float32 inside the loss vs float64 here
        x = torch.randn(3, 5, requires_grad=True)
        self.assertAlmostEqual(float(losses.logit_kd_loss(x, x.detach().clone())), 0.0, places=5)
        losses.logit_kd_loss(x, torch.randn(3, 5)).backward()
        self.assertGreater(float(x.grad.abs().sum()), 0)
        with self.assertRaises(ValueError):
            losses.logit_kd_loss(torch.zeros(2, 3), torch.zeros(2, 4))


class IdTests(unittest.TestCase):
    def test_hand_values(self):
        logits = torch.tensor([[math.log(3), 0.0]])  # p = [.75, .25]
        self.assertAlmostEqual(float(losses.id_loss(logits, torch.tensor([0]), 0.0)), -math.log(0.75), places=6)
        # eps 0.2, 2 classes, label 0: fastreid target [.8, .2] (eps / (C - 1) = .2 on the other class), torch [.9, .1] (eps / C on all)
        fastreid = -(0.8 * math.log(0.75) + 0.2 * math.log(0.25))
        torch_form = -(0.9 * math.log(0.75) + 0.1 * math.log(0.25))
        self.assertAlmostEqual(float(losses.id_loss(logits, torch.tensor([0]), 0.2, "fastreid")), fastreid, places=6)
        self.assertAlmostEqual(float(losses.id_loss(logits, torch.tensor([0]), 0.2, "torch")), torch_form, places=6)

    def test_smoothing_forms_differ_with_three_classes(self):
        logits = torch.tensor([[math.log(2), 0.0, 0.0]])  # p = [.5, .25, .25], label 0, eps 0.3
        y = torch.tensor([0])
        fastreid = -(0.7 * math.log(0.5) + 0.3 * math.log(0.25))  # target [.7, .15, .15]: eps / (C - 1) on the others
        torch_form = -(0.8 * math.log(0.5) + 0.2 * math.log(0.25))  # target [.8, .1, .1]: eps / C on every class
        self.assertAlmostEqual(float(losses.id_loss(logits, y, 0.3)), fastreid, places=6)  # default is fastreid
        self.assertAlmostEqual(float(losses.id_loss(logits, y, 0.3, "fastreid")), fastreid, places=6)
        self.assertAlmostEqual(float(losses.id_loss(logits, y, 0.3, "torch")), torch_form, places=6)
        with self.assertRaises(ValueError):
            losses.id_loss(logits, y, 0.3, "x")
        with self.assertRaises(ValueError):
            losses.id_loss(logits, y, -1.0)

    def test_distill_loss_passes_the_smoothing_option(self):
        out = {"logits": torch.tensor([[math.log(2), 0.0, 0.0]])}
        y = torch.tensor([0])
        a = losses.DistillLoss({"weights": {"id": 1}, "label_smoothing": 0.3})(out, y)[1]["id"]
        b = losses.DistillLoss({"weights": {"id": 1}, "label_smoothing": 0.3, "smoothing": "torch"})(out, y)[1]["id"]
        self.assertAlmostEqual(a, -(0.7 * math.log(0.5) + 0.3 * math.log(0.25)), places=5)
        self.assertNotAlmostEqual(a, b)


class LowPrecisionTests(unittest.TestCase):
    """fp16 / bf16: the 1e-12 distance clamp underflows in fp16, the sqrt backward at 0 then gives NaN. All terms run in fp32."""

    def _check(self, make):
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        feat = make(torch.randn(8, 5)).requires_grad_()
        t = make(torch.randn(8, 5))
        logits = make(torch.randn(8, 6)).requires_grad_()
        proj = make(torch.randn(8, 5)).requires_grad_()
        terms = [losses.triplet_loss(feat, labels, 5.0), losses.triplet_loss(feat, labels, soft=True), losses.relation_loss(feat, t),
                 losses.relation_loss(feat, t, "mse"), losses.embed_loss(proj, t), losses.embed_loss(proj, t, "l2"),
                 losses.logit_kd_loss(logits, make(torch.randn(8, 6))), losses.id_loss(logits, labels), losses.id_loss(logits, labels, 0.1, "torch")]
        for term in terms:
            self.assertEqual(term.dtype, torch.float32)
            self.assertTrue(torch.isfinite(term))
        sum(terms).backward()
        for x in (feat, logits, proj):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(float(x.grad.abs().sum()), 0)

    def test_half_inputs(self):
        self._check(lambda a: a.half())

    def test_bfloat16_inputs(self):
        self._check(lambda a: a.bfloat16())

    def test_duplicate_features_do_not_give_nan(self):  # d_ap = 0 case: sqrt at the clamp
        f = torch.zeros(4, 3).half().requires_grad_()
        losses.triplet_loss(f, torch.tensor([0, 0, 1, 1]), 1.0).backward()
        self.assertTrue(torch.isfinite(f.grad).all())


class TripletTests(unittest.TestCase):
    x = torch.tensor([[0.0, 0], [2, 0], [3, 0], [5, 0]])
    y = torch.tensor([0, 0, 1, 1])

    def test_hinge_hand_value(self):
        # anchors: d_ap / d_an = (2,3), (2,1), (2,1), (2,3); margin 2 -> relu: 1, 3, 3, 1 -> mean 2
        self.assertAlmostEqual(float(losses.triplet_loss(self.x, self.y, margin=2.0, normalize=False)), 2.0, places=4)

    def test_soft_margin_hand_value(self):
        sp = lambda v: math.log1p(math.exp(v))  # noqa: E731
        expected = (sp(-1) + sp(1) + sp(1) + sp(-1)) / 4
        self.assertAlmostEqual(float(losses.triplet_loss(self.x, self.y, soft=True, normalize=False)), expected, places=4)

    def test_no_valid_anchor_is_zero_with_grad_path(self):
        f = torch.randn(4, 3, requires_grad=True)
        out = losses.triplet_loss(f, torch.arange(4))  # all labels distinct: no positives
        self.assertEqual(float(out), 0.0)
        out.backward()
        self.assertTrue(torch.isfinite(f.grad).all())

    def test_gradient_finite_and_flows(self):
        f = torch.randn(8, 5, requires_grad=True)
        losses.triplet_loss(f, torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]), margin=5.0).backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        self.assertGreater(float(f.grad.abs().sum()), 0)


class DistillLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.labels = torch.tensor([0, 0, 1, 1])
        self.t_feat, self.t_logits = torch.randn(4, 16), torch.randn(4, 6)
        self.out = {"feat": torch.randn(4, 8, requires_grad=True), "logits": torch.randn(4, 6, requires_grad=True), "proj": torch.randn(4, 16, requires_grad=True)}
        self.all = {"embed": 1, "relation": 1, "logit": 1, "id": 1, "triplet": 1}

    def test_all_terms_total_is_weighted_sum_and_gradients_flow(self):
        cfg = {"weights": {"embed": 1.0, "relation": 2.0, "logit": 0.5, "id": 1.5, "triplet": 3.0}}
        total, parts = losses.DistillLoss(cfg)(self.out, self.labels, self.t_feat, self.t_logits)
        w = cfg["weights"]
        self.assertAlmostEqual(parts["total"], sum(w[k] * parts[k] for k in w), places=4)
        self.assertEqual(set(parts), set(w) | {"total"})
        self.assertTrue(all(isinstance(v, float) for v in parts.values()))
        total.backward()
        for k in ("feat", "logits", "proj"):
            self.assertGreater(float(self.out[k].grad.abs().sum()), 0, k)

    def test_weight_zero_is_off(self):
        dl = losses.DistillLoss({"weights": {"id": 1.0, "triplet": 0.0, "embed": 0}})
        total, parts = dl(self.out, self.labels)  # no teacher tensors needed: no distillation term is active
        self.assertEqual(set(parts), {"id", "total"})
        total.backward()
        self.assertIsNone(self.out["proj"].grad)  # embed off: the projector output is untouched
        with self.assertRaises(ValueError):
            losses.DistillLoss({"weights": {"embed": 1.0}})(self.out, self.labels)  # embed needs t_feat
        with self.assertRaises(ValueError):
            losses.DistillLoss({"weights": {"logit": 1.0}})(self.out, self.labels, self.t_feat)

    def test_zero_when_student_equals_teacher(self):
        out = {"feat": self.t_feat.clone(), "proj": self.t_feat.clone(), "logits": self.t_logits.clone()}
        _, parts = losses.DistillLoss({"weights": {"embed": 1, "relation": 1, "logit": 1}})(out, self.labels, self.t_feat, self.t_logits)
        for k in ("embed", "relation", "logit"):
            self.assertAlmostEqual(parts[k], 0.0, places=5, msg=k)

    def test_config_validation(self):
        for bad in ({"weights": {}}, {"weights": {"foo": 1}}, {"weights": {"id": -1}}, {"weights": {"id": 1}, "bar": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                losses.DistillLoss(bad)

    def test_options_reach_the_terms(self):
        base = {"weights": {"relation": 1}}
        a = losses.DistillLoss({**base, "relation_kind": "mse"})(self.out, self.labels, self.t_feat)[1]["relation"]
        b = losses.DistillLoss(base)(self.out, self.labels, self.t_feat)[1]["relation"]
        self.assertNotAlmostEqual(a, b)
        d = losses.DistillLoss({"weights": {"id": 1}, "label_smoothing": 0.0, "smoothing": "torch"})(self.out, self.labels)[1]["id"]
        self.assertAlmostEqual(d, float(F.cross_entropy(self.out["logits"].detach(), self.labels)), places=5)


if __name__ == "__main__":
    unittest.main()
