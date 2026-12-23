import torch.nn as nn
import torch.nn.functional as F

from .conv_ae import ConvAutoencoder


class SparseAutoencoder(ConvAutoencoder):
    arch = "sparse_cnn_ae"

    def __init__(self, input_shape=(3, 128, 128), sparsity_lambda=1e-3, lr=1e-3, device="cuda"):
        super().__init__(input_shape, nn.ReLU(inplace=True), lr, device)
        self.sparsity_lambda = sparsity_lambda

    def _loss(self, x):
        recon, z = self.forward(x)
        return F.mse_loss(recon, x) + self.sparsity_lambda * z.abs().mean()
