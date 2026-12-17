import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class FVSBN(nn.Module):

    def __init__(
        self,
        input_shape: tuple[int, ...],
        lr: float = 1e-3,
        device: str = "cpu",
    ):
        super().__init__()
        self.input_shape = input_shape
        self.device = torch.device(device)
        self.flat_dim = math.prod(input_shape)

        self.weight = nn.Parameter(0.01 * torch.randn(self.flat_dim, self.flat_dim, device=self.device))
        self.bias = nn.Parameter(torch.zeros(self.flat_dim, device=self.device))
        self.register_buffer("mask", torch.tril(torch.ones(self.flat_dim, self.flat_dim, device=self.device), diagonal=-1))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.to(self.device).flatten(1)
        return F.linear(x_flat, self.weight * self.mask, self.bias)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.to(self.device).flatten(1)
        return -F.binary_cross_entropy_with_logits(self(x_flat), x_flat, reduction="none").sum(dim=1)

    def train_step(self, real_x: torch.Tensor) -> dict[str, float]:
        self.opt.zero_grad()
        loss = -self.log_prob(real_x).mean()
        loss.backward()
        self.opt.step()
        return {"nll": loss.item()}

    @torch.no_grad()
    def generate(self, num_samples: int) -> torch.Tensor:
        samples = torch.zeros(num_samples, self.flat_dim, device=self.device)
        for i in range(self.flat_dim):
            logits_i = samples[:, :i] @ self.weight[i, :i] + self.bias[i]
            samples[:, i] = torch.bernoulli(torch.sigmoid(logits_i))
        return samples.view(num_samples, *self.input_shape)