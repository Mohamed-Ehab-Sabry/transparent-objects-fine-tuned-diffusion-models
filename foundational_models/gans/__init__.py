from .bigan import BiGAN
from .cogan import CoupledGenerator
from .conditional_gan import cGAN
from .latent_walk_gan import LatentWalkGAN
from .vanilla_gan import VanillaGAN

__all__ = [
    "BiGAN",
    "CoupledGenerator",
    "cGAN",
    "LatentWalkGAN",
    "VanillaGAN",
]
