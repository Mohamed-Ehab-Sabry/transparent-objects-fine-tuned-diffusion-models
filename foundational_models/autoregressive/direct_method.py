import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DirectModel(nn.Module):

    def __init__(
        self,
        input_shape: tuple[int, ...],
        lr: float = 1e-2,
        device: str = "cpu",
    ):
        super().__init__()
        self.input_shape = input_shape
        self.device = torch.device(device)
        self.flat_dim = math.prod(input_shape)

        self.logits = nn.Parameter(torch.zeros(self.flat_dim, device=self.device))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.to(self.device).flatten(1)
        logits = self.logits.expand_as(x_flat)
        return -F.binary_cross_entropy_with_logits(logits, x_flat, reduction="none").sum(dim=1)

    def train_step(self, real_x: torch.Tensor) -> dict[str, float]:
        self.opt.zero_grad()
        loss = -self.log_prob(real_x).mean()
        loss.backward()
        self.opt.step()
        return {"nll": loss.item()}

    @torch.no_grad()
    def generate(self, num_samples: int) -> torch.Tensor:
        probs = torch.sigmoid(self.logits).expand(num_samples, -1)
        samples = torch.bernoulli(probs)
        return samples.view(num_samples, *self.input_shape)