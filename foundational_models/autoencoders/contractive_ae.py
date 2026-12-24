import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv_ae import ConvAutoencoder


class ContractiveAutoencoder(ConvAutoencoder):
    arch = "contractive_cnn_ae"

    def __init__(self, input_shape=(3, 128, 128), contractive_lambda=1e-4, lr=1e-3, device="cuda"):
        super().__init__(input_shape, nn.Sigmoid(), lr, device)
        self.contractive_lambda = contractive_lambda

    def contractive_loss(self, z, x):
        """Unbiased one-sample estimate of ||dz/dx||_F^2, averaged over the batch.

        With random signs v, E[||v^T J||^2] = ||J||_F^2 (Hutchinson). Differentiating z.sum()
        instead would let the gradients of different code units cancel each other out.
        """
        v = torch.randint_like(z, 2) * 2 - 1
        grad_x = torch.autograd.grad((z * v).sum(), x, create_graph=True)[0]
        return grad_x.pow(2).flatten(1).sum(dim=1).mean()

    def _loss(self, x):
        x = x.detach().requires_grad_(True)
        recon, z = self.forward(x)
        return F.mse_loss(recon, x.detach()) + self.contractive_lambda * self.contractive_loss(z, x)
