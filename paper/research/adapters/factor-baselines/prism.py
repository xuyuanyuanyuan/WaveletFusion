import sys
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F


def load_author(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    from module.autoencoder import VQVAE
    from trainer.train_ypred import GenerateReturn
    return VQVAE, GenerateReturn


def configuration(root):
    config = yaml.safe_load((Path(root) / "configs/config.yaml").read_text(encoding="utf-8"))
    config["vqvae"].update(num_features=101, num_prior_factors=101, seq_len=60)
    config["vqvae"]["decoder"]["initial_T"] = 15
    config["vqvae"]["predictor"]["pred_len"] = 1
    config["predictor"].update(num_features=101, n_expert=2, k=1, aux_weight=0.01,
                               pred_len=60, target_day=1)
    config["predictor"]["transformer"]["num_heads"] = 2
    return config


def save_pretrained(model, path):
    torch.save({"state_dict": {"vqvae." + name: value for name, value in model.state_dict().items()}},
               path)


def prediction_model(root, config, checkpoint, total_steps):
    _, GenerateReturn = load_author(root)
    config["predictor"]["saved_model"] = str(Path(checkpoint).resolve())
    return GenerateReturn(config, total_steps)


def set_training(model):
    model.train()
    model.encoder.eval()
    model.quantizer.eval()
    model.revin.eval()


def forward(model, stock, prior, target=None):
    captured = {}

    def quantized(module, inputs, result):
        captured["code_index"] = result[2][2].reshape(-1)

    def loadings(module, inputs, result):
        captured["alpha"] = result[0]

    def latent(module, inputs, result):
        captured["latent_factor"] = result

    hooks = [model.quantizer.register_forward_hook(quantized),
             model.loadings.register_forward_hook(loadings),
             model.latent_value_head.register_forward_hook(latent)]
    prediction, beta_prior, beta_latent, zq, auxiliary = model(stock, prior)
    for hook in hooks:
        hook.remove()
    result = {**captured, "prediction": prediction.reshape(-1), "beta_prior": beta_prior,
              "beta_latent": beta_latent, "quantized_latent": zq,
              "prior_normalized": model.z_prior_norm(prior)}
    if target is not None:
        result["loss"] = F.mse_loss(result["prediction"], target) + model.aux_weight * auxiliary
    return result
