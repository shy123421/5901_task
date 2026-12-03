import torch
from torch import nn


class DnCNN(nn.Module):
    """17-layer RGB residual backbone; FiLM is applied after intermediate BN."""
    def __init__(self, depth=17, channels=64, conditional=False, film_layers=(6, 12), seed=42):
        super().__init__()
        if depth < 3 or channels < 1 or any(not 2 <= layer < depth for layer in film_layers):
            raise ValueError("Invalid backbone / FiLM locations")
        self.conditional = conditional
        self.film_layers = tuple(film_layers)
        self.channels = channels
        # Model construction must not alter the noise/data RNG or shared weights.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.first = nn.Conv2d(3, channels, 3, padding=1)
            self.convs = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1, bias=False) for _ in range(depth-2))
            self.norms = nn.ModuleList(nn.BatchNorm2d(channels) for _ in range(depth-2))
            self.last = nn.Conv2d(channels, 3, 3, padding=1)
        self.condition = None
        if conditional:
            with torch.random.fork_rng(devices=[]):
                torch.default_generator.manual_seed(seed + 104729)
                self.condition = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 2*channels*len(film_layers)))
                nn.init.zeros_(self.condition[-1].weight)
                nn.init.zeros_(self.condition[-1].bias)

    def forward(self, noisy, sigma=None):
        coefficients = None
        if self.conditional:
            if sigma is None:
                raise ValueError("The conditional model requires sigma in 0-255 intensity units")
            sigma = torch.as_tensor(sigma, dtype=noisy.dtype, device=noisy.device).reshape(-1)
            if sigma.numel() == 1:
                sigma = sigma.expand(noisy.shape[0])
            if sigma.numel() != noisy.shape[0] or not bool(torch.isfinite(sigma).all()) or bool((sigma < 0).any()):
                raise ValueError("Sigma must be nonnegative, finite, one value per image")
            coefficients = self.condition(sigma[:, None]/255).reshape(noisy.shape[0], len(self.film_layers), 2, self.channels, 1, 1)
        h = torch.relu(self.first(noisy))
        for layer, (conv, norm) in enumerate(zip(self.convs, self.norms), 2):
            h = norm(conv(h))
            if coefficients is not None and layer in self.film_layers:
                gamma, beta = coefficients[:, self.film_layers.index(layer)].unbind(1)
                h = (1+gamma)*h+beta
            h = torch.relu(h)
        return noisy-self.last(h)


def make_model(config, seed):
    return DnCNN(config["depth"], config["channels"], config["conditional"], config["film_layers"], seed)
