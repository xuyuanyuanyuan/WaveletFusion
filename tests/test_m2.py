from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from demo import synthetic_panel
from wavelet_fusion import TemporalGate, fit, make_features, score
from wavelet_fusion.pace import evaluate_pace, historical_path, match_pairs, ridge_probe


class TestTemporalGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.data = synthetic_panel(days=510, stocks=22)
        cls.x, cls.raw, cls.valid = make_features(*cls.data[:4], 460, 481)

    def setUp(self):
        torch.manual_seed(17)
        self.net = TemporalGate()

    def test_weights_and_reference(self):
        x = self.x
        self.assertEqual(sum(p.numel() for p in self.net.parameters() if p.requires_grad), 1980)
        w = self.net.time_weights(x)
        self.assertEqual(w.shape, (22, 21, 2, 20))
        torch.testing.assert_close(w.sum(-1), torch.ones_like(w[..., 0]))
        for j in (0, 10, 20):
            for side, layer in enumerate([self.net.a_from_d, self.net.d_from_a]):
                a = x[:, 95 + j, :, side]
                b = x[:, 76 + j:96 + j, :, 1 - side]
                p = ((layer.q(a)[:, None] * layer.k(b)).sum(-1) / 8**.5).softmax(-1)
                torch.testing.assert_close(p, w[:, j, side])

    def test_gradient_and_fit(self):
        targets = torch.randn(22, 21, 3)
        self.net.fit_loss(self.x, self.raw, targets, self.valid).backward()
        for part in (self.net.a_from_d, self.net.d_from_a):
            for p in part.parameters():
                self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)
        trained = fit(self.x, self.raw, targets, self.valid, variant="M2", epochs=1)
        self.assertIsInstance(trained, TemporalGate)
        self.assertFalse(torch.equal(trained.a_from_d.q.weight, self.net.a_from_d.q.weight))

    def test_no_future_and_checkpoint(self):
        z = score(self.net, self.x, self.raw, self.valid)
        other = self.x.clone()
        other[:, 106:] *= -3
        changed = score(self.net, other, self.raw, self.valid)
        for field in z:
            torch.testing.assert_close(changed[field][:, :11], z[field][:, :11])
        self.assertGreater((changed["score"] - z["score"]).abs().max(), 0.01)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / "m2.npz"
            np.savez(p, **{k: v.numpy() for k, v in self.net.state_dict().items()})
            loaded = TemporalGate.from_npz(p)
            torch.testing.assert_close(score(loaded, self.x, self.raw, self.valid)["score"], z["score"])

    def test_matched_controls(self):
        for variant, indices in (("no_A", [0, 3]), ("no_D", [1, 2, 3]),
                                 ("no_energy", [2]), ("no_Q", [4]), ("no_I", [3])):
            net = TemporalGate(variant)
            x = self.x.clone()
            x[..., indices] = 123.
            left, right = [score(net, xx, self.raw, self.valid) for xx in [self.x, x]]
            for field in left:
                torch.testing.assert_close(left[field], right[field])
            for a, b in zip(net.pooled(self.x), net.pooled(x)):
                torch.testing.assert_close(a, b)
        equal = TemporalGate("M2mean").time_weights(self.x)
        torch.testing.assert_close(equal, torch.full_like(equal, 1 / 20))
        for idx, mode in enumerate(("no_DtoA", "no_AtoD")):
            net = TemporalGate(mode)
            self.assertEqual(net.time_weights(self.x)[:, :, idx].abs().max(), 0)
        net = TemporalGate("no_mem")
        u = self.x.clone()
        u[:, :76] = -100
        torch.testing.assert_close(score(net, self.x, self.raw, self.valid)["score"],
                                   score(net, u, self.raw, self.valid)["score"])

    def test_readout_intervention(self):
        base = score(self.net, self.x, self.raw, self.valid)
        for kind in ("flip", "off", "equal", "magnitude", 7):
            ablated = score(self.net, self.x, self.raw, self.valid, detail_readout=kind)
            torch.testing.assert_close(ablated["trend"], base["trend"])
            if kind == "flip":
                torch.testing.assert_close(ablated["detail"], -base["detail"])
            elif kind == "off":
                self.assertEqual(float(ablated["detail"].abs().max()), 0)
            elif kind == "magnitude":
                from wavelet_fusion.model import torch_z
                expected = (base["weights"][:, :, 1] * self.x[:, 95:, :, 1].abs()).sum(-1)
                torch.testing.assert_close(ablated["weights"], base["weights"])
                torch.testing.assert_close(ablated["detail"], torch_z(expected, self.valid))
            else:
                self.assertTrue((ablated["weights"][:, :, 1, 7] == (1 if kind == 7 else 1/16)).all())
        with self.assertRaises(ValueError):
            score(self.net, self.x, self.raw, self.valid, detail_readout=-1)


class TestPace(unittest.TestCase):
    def test_effective_half_width(self):
        from wavelet_fusion.features import basis
        from wavelet_fusion.pace import effective_half_width

        valid = np.array([[True, False], [True, True]])
        w = np.full((2, 2, 2, 16), 1 / 16)
        w[~valid] = 0
        w[0, 0] = np.eye(16)[[0, 15]]
        half = effective_half_width(w, valid)
        self.assertTrue(np.isnan(half[0, 1]).all())
        explicit = (w[valid] @ basis()) @ np.arange(1., 121.)
        np.testing.assert_allclose(half[valid], explicit)
        self.assertLess(half[0, 0, 0], half[0, 0, 1])
        with self.assertRaises(ValueError):
            effective_half_width(w * .8, valid)
        with self.assertRaises(ValueError):
            effective_half_width(w[..., 0, :], valid)

    def test_known_transition_scale(self):
        d = np.arange(1, 121)
        for q in range(1, 121):
            x = np.zeros(240)
            x[-q:] = .008
            p = np.r_[0, np.cumsum(x)]
            score = (p[-1] - 2 * p[-1-d] + p[-1-2*d]) / np.sqrt(2*d)
            self.assertEqual(d[score.argmax()], q)

    def test_same_endpoint_opposite_pace(self):
        r = np.zeros((160, 4))
        r[-25:-15] = np.expm1([.001, .004, -.001, -.004])
        r[-15:-5] = np.expm1([.004, .001, -.004, -.001])
        live = np.ones_like(r, dtype=bool)
        obs = historical_path(r, live, live, [159])
        np.testing.assert_array_equal(obs.pace, [[1, -1, 1, -1]])
        np.testing.assert_array_equal(match_pairs(obs), [[0, 0, 1, 1], [0, 2, 3, -1]])
        r[-5:] = .1
        check = historical_path(r, live, live, [159])
        np.testing.assert_allclose(obs.change, check.change)
        live[-6, 0] = False
        self.assertFalse(historical_path(r, live, live, [159]).eligible[0, 0])

    def test_probe_is_train_only(self):
        r, a, live, valid, *_ = synthetic_panel(days=540)
        x, _, _ = make_features(r, a, live, valid, 370, 540)
        features = x[:, 95:, :, 1].transpose(0, 1).numpy()
        days = np.arange(370, 540)
        path = historical_path(r, live, valid, days)
        mask = days < 480
        common = valid[days - 5]
        y = ridge_probe(features, path, mask, 20, common)
        path.change[~mask] *= -1
        np.testing.assert_array_equal(y, ridge_probe(features, path, mask, 20, common))
        out = evaluate_pace(r, live, valid, days, features, mask.sum())
        for item in out.values():
            self.assertGreater(item["count"], 0)
            self.assertTrue(0 <= item["accuracy"] <= 1)


if __name__ == "__main__":
    unittest.main()
