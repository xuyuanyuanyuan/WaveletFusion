"""Offline checks for timing, gradients, masks, readout and target constraints."""

import unittest

import numpy as np
import torch

from demo import synthetic_panel
from wavelet_fusion import (
    WaveletGate, fit, forward_returns_from_open, forward_returns_from_prices,
    make_features, make_targets, predict, score, settled_feedback, target_weights,
)
from wavelet_fusion.features import basis


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(41)
        cls.data = synthetic_panel()
        cls.gate = WaveletGate().eval()

    def test_band_bank_and_lag(self):
        r, amount, live, valid, *_ = self.data
        x, raw, eligible = make_features(r, amount, live, valid, 475, 479)
        self.assertEqual(x.shape, (72, 99, 16, 5))
        self.assertEqual(raw.shape, (72, 99, 3))
        np.testing.assert_array_equal(eligible.numpy(), valid[475:479].T)
        np.testing.assert_allclose(basis().sum(1), 1.0)
        r2 = r.copy()
        r2[471:] *= -1.0
        changed = make_features(r2, amount, live, valid, 475, 479)[0]
        torch.testing.assert_close(x[:, :96], changed[:, :96], atol=0, rtol=0)
        self.assertFalse(torch.equal(x[:, 96], changed[:, 96]))

    def test_targets_and_training_cutoff(self):
        r, amount, live, valid, index, industry, op = self.data
        fwd = forward_returns_from_open(op, 5)
        np.testing.assert_allclose(fwd[476], np.prod(1 + op[477:482], axis=0) - 1, atol=1e-7)
        self.assertTrue(np.isnan(fwd[-6:]).all())
        y, mask = make_targets(r, valid, index, industry, op, 475, 485, live=live, cutoff=500)
        self.assertTrue(mask[:, :5].any())
        self.assertFalse(mask[:, 5:].any())  # decision 480 exits on 501
        x, raw, _ = make_features(r, amount, live, valid, 475, 485)
        model = WaveletGate()
        loss = model.fit_loss(x, raw, torch.as_tensor(y), torch.as_tensor(mask))
        loss.backward()
        for parameter in (model.order, model.encoder[0].weight, model.read[2].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().max().item(), 0)
        self.assertIsNone(model.cross.weight.grad)
        trained = fit(x, raw, y, mask, epochs=1)
        self.assertNotEqual(trained.order.item(), WaveletGate().order.item())

    def test_cash_dividends(self):
        inside = np.ones((10, 2))
        night = np.ones_like(inside)
        cash = np.zeros_like(inside)
        valid = np.ones_like(inside, dtype=bool)
        inside[1] = 1.2
        cash[2] = 0.01
        night[3] = 1.1
        y = forward_returns_from_prices(inside, night, cash, valid, valid, 2)
        np.testing.assert_allclose(y[0], 1.2 * 1.1 + 1.2 * 0.01 - 1, atol=1e-7)

    def test_feedback_settles_at_six(self):
        r, amount, live, valid, *_ = self.data
        x, _, ok = make_features(r, amount, live, valid, 475, 491)
        forward = np.full((16, 72), np.nan)
        forward[3] = x[:, 98, 0, 3].numpy()
        f = settled_feedback(x, ok, forward)
        np.testing.assert_array_equal(f[:9], 0)
        self.assertGreater(f[9].std(), 0.5)
        np.testing.assert_array_equal(f[~ok.numpy().T], 0)

    def test_weight_normalization(self):
        x, raw, ok = make_features(*self.data[:4], 475, 482)
        out = score(self.gate, x, raw, ok)
        self.assertEqual(out["weights"].shape, (72, 7, 2, 16))
        torch.testing.assert_close(out["weights"].sum(-1), torch.ones((72, 7, 2)))
        self.assertTrue((out["score"][~ok] == 0).all())
        self.assertLess(out["score"].sum(0).abs().max(), 1e-9)
        self.assertTrue(0.5 < self.gate.alpha().item() < 1)

    def test_future_perturbation_does_not_change_today(self):
        r, amount, live, valid, index, industry, op = self.data
        forward = forward_returns_from_open(op, 5)
        original = predict([self.gate], r, amount, live, valid, index, industry,
                           forward, 572, 587, return_weights=True)
        # Change future bars and all labels not yet settled at signal close 579.
        r2, amount2, index2, forward2 = [a.copy() for a in (r, amount, index, forward)]
        r2[580:] *= -1
        index2[580:] *= 1.1
        amount2[580:] *= 3
        forward2[574:] *= -1
        changed = predict([self.gate], r2, amount2, live, valid, index2, industry,
                          forward2, 572, 587, return_weights=True)
        for k in original:
            np.testing.assert_allclose(original[k][:8], changed[k][:8], atol=1e-7, rtol=0)
        self.assertGreater(np.max(abs(original["feedback"][8:] - changed["feedback"][8:])), 1e-3)

    def test_one_factor_optimizer(self):
        mu = np.linspace(-0.003, 0.003, 80)
        beta = np.linspace(-0.1, 1.8, 80)
        old = np.zeros_like(mu)
        high = target_weights(mu, beta, old, 1)
        low = target_weights(mu, beta, old, 0)
        for w in (low, high):
            self.assertAlmostEqual(w.sum(), 1, places=9)
            self.assertTrue((w >= 0).all() and (w <= 0.02).all())
        self.assertGreater(beta @ high, beta @ low)
        with self.assertRaises(ValueError):
            target_weights(mu[:40], beta[:40], old[:40], 1)


if __name__ == "__main__":
    unittest.main()
