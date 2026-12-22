import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2]))

from main_project.xai import CrossAttention1d


class FVSBN(nn.Module):

    def __init__(
        self,
        input_shape: tuple[int, ...],
        lr: float = 1e-3,
        device: str = "cpu",
        use_cross_attn: bool = True,
        attn_dim: int = 32,
    ):
        super().__init__()
        self.input_shape = input_shape
        self.device = torch.device(device)
        self.flat_dim = math.prod(input_shape)
        self.use_cross_attn = use_cross_attn

        self.weight = nn.Parameter(0.01 * torch.randn(self.flat_dim, self.flat_dim, device=self.device))
        self.bias = nn.Parameter(torch.zeros(self.flat_dim, device=self.device))
        self.register_buffer("mask", torch.tril(torch.ones(self.flat_dim, self.flat_dim, device=self.device), diagonal=-1))

        if use_cross_attn:
            # Learned query per pixel; context = null token + preceding pixels.
            self.query_embed = nn.Parameter(
                0.02 * torch.randn(self.flat_dim, attn_dim, device=self.device)
            )
            self.null_context = nn.Parameter(
                torch.zeros(1, 1, attn_dim, device=self.device)
            )
            self.context_proj = nn.Linear(1, attn_dim).to(self.device)
            self.context_pos = nn.Parameter(0.02 * torch.randn(1, self.flat_dim, attn_dim, device=self.device))
            self.cross_attn = CrossAttention1d(attn_dim, attn_dim).to(self.device)
            self.attn_to_logits = nn.Linear(attn_dim, 1).to(self.device)
            
        self.to(self.device)
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def _causal_mask(self, num_positions: int) -> torch.Tensor:
        # Row i may attend to the null token (col 0) and pixels 0..i-1 (cols 1..i).
        return torch.tril(
            torch.ones(
                num_positions,
                num_positions + 1,
                dtype=torch.bool,
                device=self.device,
            ),
            diagonal=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.to(self.device).flatten(1)
        logits = F.linear(x_flat, self.weight * self.mask, self.bias)

        if self.use_cross_attn:
            batch_size = x_flat.size(0)
            queries = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
            context = torch.cat(
                [
                    self.null_context.expand(batch_size, -1, -1),
                    self.context_proj(x_flat.unsqueeze(-1)) + self.context_pos,
                ],
                dim=1,
            )
            attn_features = self.cross_attn(
                queries,
                context,
                attn_mask=self._causal_mask(self.flat_dim),
            )
            logits = logits + self.attn_to_logits(attn_features).squeeze(-1)

        return logits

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

        if self.use_cross_attn:
            queries = self.query_embed.unsqueeze(0).expand(num_samples, -1, -1)
            null_context = self.null_context.expand(num_samples, -1, -1)

        for i in range(self.flat_dim):
            logits_i = samples[:, :i] @ self.weight[i, :i] + self.bias[i]

            if self.use_cross_attn:
                if i > 0:
                    context = torch.cat(
                        [
                            null_context,
                            self.context_proj(samples[:, :i].unsqueeze(-1))
                            + self.context_pos[:, :i, :],
                        ],
                        dim=1,
                    )
                else:
                    context = null_context

                attn_features = self.cross_attn(queries[:, i:i + 1, :], context)
                logits_i = logits_i + self.attn_to_logits(attn_features).squeeze(-1).squeeze(-1)

            samples[:, i] = torch.bernoulli(torch.sigmoid(logits_i))

        return samples.view(num_samples, *self.input_shape)
