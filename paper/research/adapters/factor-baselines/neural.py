import itertools
import os

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence


def configure_device(device):
    target = torch.device(device)
    if target.type == "cuda":
        limit = float(os.environ.get("HSMM_GPU_MEMORY_GIB", "8")) * 1024**3
        total = torch.cuda.get_device_properties(target).total_memory
        torch.cuda.set_per_process_memory_fraction(min(limit / total, 1), target)
    return target


def finite(value, name):
    if not torch.isfinite(value).all():
        raise FloatingPointError(name)
    return value


class GaussianHead(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(inputs, hidden), nn.LeakyReLU())
        self.mean = nn.Linear(hidden, outputs)
        self.scale = nn.Linear(hidden, outputs)

    def forward(self, value):
        hidden = self.body(value)
        return Normal(self.mean(hidden), F.softplus(self.scale(hidden)) + 1e-6)


class HireVAE(nn.Module):
    def __init__(self, features=101, hidden=64, market_latent=8, stock_latent=16,
                 regimes=3, smoothing=0.95, modality_features=3):
        super().__init__()
        self.stock_encoder = nn.GRU(features, hidden, batch_first=True)
        self.market_encoders = nn.ModuleList(
            [nn.GRU(modality_features, hidden, batch_first=True) for _ in range(3)])
        self.pairs = list(itertools.permutations(range(3), 2))
        self.cross_attention = nn.ModuleList(
            [nn.MultiheadAttention(hidden, 1, batch_first=True) for _ in self.pairs])
        market_features = hidden * len(self.pairs)
        self.market_prior = GaussianHead(market_features, hidden, market_latent)
        self.market_posterior = GaussianHead(market_features + 1, hidden, market_latent)
        self.stock_pool = nn.Linear(hidden, stock_latent)
        self.stock_prior = GaussianHead(hidden + market_latent, hidden, stock_latent)
        self.stock_posterior = GaussianHead(hidden + market_latent + stock_latent, hidden, stock_latent)
        self.decoders = nn.ModuleList([
            GaussianHead(hidden + market_latent + stock_latent, hidden, 1)
            for _ in range(regimes)])
        self.score = nn.Linear(market_latent, 1)
        self.regime_mean = nn.Linear(market_features, regimes)
        self.regime_scale = nn.Linear(market_features, regimes)
        self.smoothing = smoothing
        self.register_buffer("centers", torch.linspace(1, -1, regimes))
        self.register_buffer("scales", torch.ones(regimes))
        self.register_buffer("initialized", torch.tensor(False))

    def encode(self, stock, market):
        e = self.stock_encoder(stock)[1][-1]
        modalities = [encoder(market[:, i].unsqueeze(0))[0]
                      for i, encoder in enumerate(self.market_encoders)]
        pair_features = [
            attention(modalities[i], modalities[j], modalities[j], need_weights=False)[0][:, -1]
            for (i, j), attention in zip(self.pairs, self.cross_attention)]
        return e, torch.cat(pair_features, dim=-1)

    def route(self, v, m, update):
        means, order = self.regime_mean(v).squeeze(0).sort(descending=True)
        scales = (F.softplus(self.regime_scale(v)).squeeze(0) + 1e-6)[order]
        if update:
            with torch.no_grad():
                if not self.initialized:
                    self.centers.copy_(means)
                    self.scales.copy_(scales)
                    self.initialized.fill_(True)
                else:
                    self.centers.lerp_(means, 1 - self.smoothing)
                    self.scales.lerp_(scales, 1 - self.smoothing)
        probabilities = Normal(self.centers.clone(), self.scales.clone()).log_prob(
            self.score(m).reshape(())).softmax(-1)
        separation = sum(
            -kl_divergence(Normal(means[i], scales[i]), Normal(means[j], scales[j]))
            for i, j in itertools.combinations(range(len(means)), 2))
        return int(probabilities.argmax()), probabilities, separation

    def forward(self, stock, market, target=None, update_regimes=False):
        e, v = self.encode(stock, market)
        mp = self.market_prior(v)
        mq = mp if target is None else self.market_posterior(
            torch.cat([v, target.mean().reshape(1, 1)], dim=-1))
        m = mq.rsample() if self.training else mq.mean
        context = torch.cat([e, m.expand(len(e), -1)], dim=-1)
        portfolio = self.stock_pool(e).softmax(dim=0)
        pooled = torch.cat([e.mean(0, keepdim=True), m], dim=-1)
        zp = self.stock_prior(pooled)
        zq = zp if target is None else self.stock_posterior(
            torch.cat([pooled, (portfolio.T @ target)[None]], dim=-1))
        z = zq.rsample() if self.training else zq.mean
        regime, probabilities, separation = self.route(v, m, update_regimes)
        decoded = self.decoders[regime](torch.cat([context, z.expand(len(e), -1)], dim=-1))
        result = {"prediction": decoded.mean[:, 0], "prediction_scale": decoded.scale[:, 0],
                  "state_probability": probabilities, "market_latent": m[0],
                  "stock_latent": z[0], "factor_portfolio": portfolio,
                  "state": torch.tensor(regime, device=stock.device)}
        if target is not None:
            reconstruction = -decoded.log_prob(target[:, None]).mean()
            hierarchy = kl_divergence(mq, mp).sum() + kl_divergence(zq, zp).sum(-1).mean()
            result["loss"] = finite(reconstruction + hierarchy + separation, "HireVAE 损失")
            result.update(reconstruction=reconstruction, hierarchy=hierarchy,
                          regime_separation=separation)
        return result


class RSAPDFM(nn.Module):
    def __init__(self, features=101, hidden=64, factors=16, market_dim=16, epsilon=0.1):
        super().__init__()
        self.hidden, self.factors, self.epsilon = hidden, factors, epsilon
        self.encoder = nn.GRU(features, hidden, batch_first=True)
        self.market = nn.Sequential(nn.Linear(hidden, market_dim), nn.LeakyReLU())
        self.jumping = nn.Sequential(nn.Linear(market_dim, hidden), nn.LeakyReLU(),
                                     nn.Linear(hidden, factors))
        self.key = nn.Linear(hidden, factors * hidden)
        self.value = nn.Linear(hidden, factors * hidden)
        self.query = nn.Parameter(torch.randn(factors, hidden) / hidden**0.5)
        self.prior = GaussianHead(factors * hidden + factors, hidden, factors)
        self.loading_market = nn.Sequential(nn.Linear(market_dim, hidden), nn.LeakyReLU())
        self.loading = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.LeakyReLU(),
                                     nn.Linear(hidden, factors + 1))
        self.alpha = GaussianHead(hidden, hidden, 1)
        self.beta = nn.Linear(hidden, factors)

    def construction_parameters(self):
        modules = [self.encoder, self.market, self.jumping, self.key, self.value, self.prior]
        return [self.query] + [p for module in modules for p in module.parameters()]

    def decoder_parameters(self):
        return [p for module in [self.loading_market, self.loading, self.alpha, self.beta]
                for p in module.parameters()]

    def encode(self, stock):
        e = self.encoder(stock)[1][-1]
        m = self.market(e.mean(0, keepdim=True))
        keys = self.key(e).reshape(len(e), self.factors, self.hidden)
        values = self.value(e).reshape(len(e), self.factors, self.hidden)
        similarity = F.cosine_similarity(keys, self.query[None], dim=-1).relu()
        denominator = similarity.sum(0).clamp_min(1e-8)
        attention = similarity / denominator
        summary = (attention[..., None] * values).sum(0).reshape(1, -1)
        distribution = self.prior(torch.cat([summary, self.jumping(m)], dim=-1))
        return e, m, distribution, attention

    def decode(self, e, m, factors):
        alpha = self.alpha(e)
        loading = self.loading(torch.cat([e, self.loading_market(m).expand(len(e), -1)], -1))
        alpha_value = alpha.rsample() if self.training else alpha.mean
        intercept = loading[:, 0] * alpha_value[:, 0]
        exposure = loading[:, 1:] * self.beta(e)
        return intercept + exposure @ factors.reshape(-1), intercept, exposure, alpha, loading

    def forward(self, stock, target=None, auxiliary=False):
        e, m, distribution, attention = self.encode(stock)
        factors = distribution.rsample() if self.training else distribution.mean
        prediction, alpha, beta, alpha_distribution, loading = self.decode(e, m, factors)
        scale = torch.sqrt((loading[:, 0] * alpha_distribution.scale[:, 0])**2
                           + (beta**2 * distribution.scale**2).sum(-1))
        result = {"prediction": prediction, "prediction_scale": scale, "alpha": alpha,
                  "beta": beta, "factor_mean": distribution.mean[0],
                  "factor_scale": distribution.scale[0], "factor_sample": factors[0],
                  "attention": attention, "regime_embedding": m[0]}
        if target is not None:
            main_loss = F.mse_loss(prediction, target)
            loss = main_loss
            if auxiliary:
                gradient = torch.autograd.grad(main_loss, factors, retain_graph=True)[0]
                length = torch.linalg.vector_norm(gradient)
                if length == 0:
                    raise FloatingPointError("RSAP-DFM 后验扰动梯度为零")
                adversarial = factors + self.epsilon * (gradient / length).detach()
                reconstructed = alpha + beta @ adversarial.reshape(-1)
                loss = main_loss + F.mse_loss(reconstructed, target)
                result["adversarial_factor"] = adversarial[0]
            result.update(loss=finite(loss, "RSAP-DFM 损失"), mse=main_loss)
        return result


def optimize(loss, optimizer, parameters, clip):
    optimizer.zero_grad(set_to_none=True)
    finite(loss, "训练损失").backward()
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients:
        raise RuntimeError("模型没有产生梯度")
    for gradient in gradients:
        finite(gradient, "训练梯度")
    norms = torch.stack([torch.linalg.vector_norm(gradient.detach().to(torch.float64), 2)
                         for gradient in gradients])
    norm = finite(torch.linalg.vector_norm(norms, 2), "训练梯度范数")
    coefficient = (clip / (norm + 1e-6)).clamp(max=1)
    for gradient in gradients:
        gradient.mul_(coefficient.to(device=gradient.device, dtype=gradient.dtype))
    optimizer.step()
    return float(norm)


def rsap_step(model, stock_a, target_a, stock_b, target_b, construction, decoder, clip):
    c, d = model.construction_parameters(), model.decoder_parameters()
    for parameter in d:
        parameter.requires_grad_(False)
    auxiliary = model(stock_a, target_a, auxiliary=True)["loss"]
    norm_c = optimize(auxiliary, construction, c, clip)
    for parameter in d:
        parameter.requires_grad_(True)
    for parameter in c:
        parameter.requires_grad_(False)
    main = model(stock_b, target_b)["loss"]
    norm_d = optimize(main, decoder, d, clip)
    for parameter in c:
        parameter.requires_grad_(True)
    return float(auxiliary.detach()), float(main.detach()), norm_c, norm_d
