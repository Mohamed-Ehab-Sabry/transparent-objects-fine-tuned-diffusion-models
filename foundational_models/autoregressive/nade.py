import math

import torch
import torch.nn as nn


class GaussianNADE(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.input_weights = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.hidden_bias = nn.Parameter(torch.zeros(hidden_dim))
        self.mean_weights = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.mean_bias = nn.Parameter(torch.zeros(input_dim))
        self.log_scale_weights = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.log_scale_bias = nn.Parameter(torch.full((input_dim,), -2.0))
        nn.init.xavier_uniform_(self.input_weights)
        nn.init.xavier_uniform_(self.mean_weights)
        nn.init.xavier_uniform_(self.log_scale_weights)

    def conditional_parameters(self, values):
        contributions = values.unsqueeze(-1) * self.input_weights.unsqueeze(0)
        cumulative = torch.cumsum(contributions, dim=1) - contributions
        hidden = torch.sigmoid(cumulative + self.hidden_bias)
        means = (hidden * self.mean_weights.unsqueeze(0)).sum(dim=-1) + self.mean_bias
        log_scales = (
            (hidden * self.log_scale_weights.unsqueeze(0)).sum(dim=-1)
            + self.log_scale_bias
        ).clamp(min=-5.0, max=1.5)
        return means, log_scales

    def forward(self, values):
        return self.conditional_parameters(values)

    @torch.no_grad()
    def sample(self, num_samples=1, device=None):
        device = device or self.input_weights.device
        samples = torch.zeros(num_samples, self.input_dim, device=device)
        preactivation = self.hidden_bias.unsqueeze(0).expand(num_samples, -1).clone()
        for index in range(self.input_dim):
            hidden = torch.sigmoid(preactivation)
            mean = (hidden * self.mean_weights[index]).sum(dim=1) + self.mean_bias[index]
            log_scale = (
                (hidden * self.log_scale_weights[index]).sum(dim=1)
                + self.log_scale_bias[index]
            ).clamp(min=-5.0, max=1.5)
            value = mean + torch.randn_like(mean) * log_scale.exp()
            samples[:, index] = value.clamp(0.0, 1.0)
            preactivation.add_(samples[:, index:index + 1] * self.input_weights[index])
        return samples


def gaussian_nll(means, log_scales, targets):
    standardized = (targets - means) * torch.exp(-log_scales)
    per_feature_nll = 0.5 * standardized.square() + log_scales + 0.5 * math.log(2.0 * math.pi)
    return per_feature_nll.sum(dim=1).mean()