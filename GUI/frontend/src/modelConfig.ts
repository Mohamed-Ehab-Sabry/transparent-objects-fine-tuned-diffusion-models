// src/modelConfig.ts

export type ModelFamily = 'diffusion' | 'gans' | 'autoencoders' | 'autoregressive';

export type InputMode =
  | 'text_prompt'      // Fine-tuned Diffusion
  | 'seed_only'        // Direct, FVSBN, NADE, VAE, Vanilla GAN, BiGAN, CoGAN
  | 'class_seed'       // Conditional GAN (cup, bottle, bowl, prism, other)
  | 'two_seeds'        // Latent Space Walk GAN (Seed 1, Seed 2 + Alpha)
  | 'image_to_image'   // Vanilla, Denoising, Sparse, Stacked, Contractive AE
  | 'cycle_image';     // CycleGAN (Image + Class A <-> Class B toggle)

export type OutputMode = 'single' | 'dual_cogan' | 'before_after';

export type XaiMethodId =
  | 'input_perturbation' // General (Works on ALL models)
  | 'cross_attention'    // Diffusion & Autoregressive
  | 'grad_cam'           // GANs & Autoencoders
  | 'latent_traversal'   // GANs & VAE
  | 'channel_ablation';  // Diffusion & GANs

export interface ModelSpec {
  id: string;
  name: string;
  family: ModelFamily;
  inputMode: InputMode;
  outputMode: OutputMode;
  description: string;
  supportedXai: XaiMethodId[];
}

export const CGAN_CLASSES = ['cup', 'bottle', 'bowl', 'prism', 'other'] as const;

export const XAI_METHODS: Record<
  XaiMethodId,
  { name: string; badge: string; description: string }
> = {
  input_perturbation: {
    name: 'Input / Token Perturbation',
    badge: 'General (All Models)',
    description:
      'Masks prompt words or input patches to measure which regions causally drive transparency.',
  },
  cross_attention: {
    name: 'Cross-Attention / Token Maps',
    badge: 'Diffusion & Autoregressive',
    description:
      'Visualizes spatial attention weights for individual prompt tokens or pixel dependencies.',
  },
  grad_cam: {
    name: 'Discriminator / Encoder Grad-CAM',
    badge: 'GANs & Autoencoders',
    description:
      'Highlights specular reflections, caustics, and edges that activate internal spatial layers.',
  },
  latent_traversal: {
    name: 'Latent Space Traversal (SeFa / Walk)',
    badge: 'GANs & VAE',
    description:
      'Steps along principal latent directions showing smooth opaque-to-transparent transitions.',
  },
  channel_ablation: {
    name: 'Feature Channel Ablation',
    badge: 'Diffusion & GANs',
    description:
      'Mutes top internal feature channels to verify which neurons render see-through refraction.',
  },
};

export const MODELS: ModelSpec[] = [
  // 1. Fine-Tuned Diffusion
  {
    id: 'diffusion_ft',
    name: 'Fine-Tuned Diffusion Model',
    family: 'diffusion',
    inputMode: 'text_prompt',
    outputMode: 'single',
    description: 'Generates high-resolution transparent objects conditioned on a text prompt.',
    supportedXai: ['input_perturbation', 'cross_attention', 'channel_ablation'],
  },

  // 2. GANs
  {
    id: 'vanilla_gan',
    name: 'Vanilla GAN',
    family: 'gans',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Generates an unconditional transparent object from a random noise vector z.',
    supportedXai: ['input_perturbation', 'grad_cam', 'latent_traversal', 'channel_ablation'],
  },
  {
    id: 'conditional_gan',
    name: 'Conditional GAN (cGAN)',
    family: 'gans',
    inputMode: 'class_seed',
    outputMode: 'single',
    description: 'Generates a transparent object conditioned on a selected object class.',
    supportedXai: ['input_perturbation', 'grad_cam', 'latent_traversal', 'channel_ablation'],
  },
  {
    id: 'bigan',
    name: 'BiGAN (Bidirectional GAN)',
    family: 'gans',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Generates transparent objects from noise while learning an inverse encoder mapping.',
    supportedXai: ['input_perturbation', 'grad_cam', 'latent_traversal'],
  },
  {
    id: 'cogan',
    name: 'CoGAN (Coupled GAN)',
    family: 'gans',
    inputMode: 'seed_only',
    outputMode: 'dual_cogan',
    description: 'Generates two coupled domain images simultaneously from one shared noise seed.',
    supportedXai: ['input_perturbation', 'grad_cam', 'latent_traversal'],
  },
  {
    id: 'cyclegan',
    name: 'CycleGAN',
    family: 'gans',
    inputMode: 'cycle_image',
    outputMode: 'before_after',
    description: 'Translates an input image from one object/material class to another.',
    supportedXai: ['input_perturbation', 'grad_cam', 'channel_ablation'],
  },
  {
    id: 'latent_walk_gan',
    name: 'Latent Space Walk GAN',
    family: 'gans',
    inputMode: 'two_seeds',
    outputMode: 'single',
    description: 'Interpolates smoothly between two random noise seeds (Seed 1 and Seed 2).',
    supportedXai: ['input_perturbation', 'latent_traversal', 'grad_cam'],
  },

  // 3. Autoencoders + VAE
  {
    id: 'vanilla_ae',
    name: 'Vanilla Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Compresses an input image into a bottleneck representation and reconstructs it.',
    supportedXai: ['input_perturbation', 'grad_cam'],
  },
  {
    id: 'denoising_ae',
    name: 'Denoising Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Removes synthetic corruption/noise from an input image to recover clean glass details.',
    supportedXai: ['input_perturbation', 'grad_cam'],
  },
  {
    id: 'sparse_ae',
    name: 'Sparse Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Reconstructs the input image using L1/KL sparsity constraints on hidden activations.',
    supportedXai: ['input_perturbation', 'grad_cam'],
  },
  {
    id: 'stacked_ae',
    name: 'Stacked Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Uses deep multi-layer encoder/decoder stacks for hierarchical image reconstruction.',
    supportedXai: ['input_perturbation', 'grad_cam'],
  },
  {
    id: 'contractive_ae',
    name: 'Contractive Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Penalizes Jacobian sensitivity so reconstructions remain stable under small input shifts.',
    supportedXai: ['input_perturbation', 'grad_cam'],
  },
  {
    id: 'vae',
    name: 'Variational Autoencoder (VAE)',
    family: 'autoencoders',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Samples random noise from a Gaussian latent prior to generate a new transparent image.',
    supportedXai: ['input_perturbation', 'latent_traversal', 'grad_cam'],
  },

  // 4. Autoregressive Models (Mode A: Random Seed Generation)
  {
    id: 'ar_direct',
    name: 'Direct Autoregressive Method',
    family: 'autoregressive',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Generates pixels sequentially from a random seed using direct conditional factorization.',
    supportedXai: ['input_perturbation', 'cross_attention'],
  },
  {
    id: 'ar_fvsbn',
    name: 'FVSBN',
    family: 'autoregressive',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Fully Visible Sigmoid Belief Network generating images pixel-by-pixel from a random seed.',
    supportedXai: ['input_perturbation', 'cross_attention'],
  },
  {
    id: 'ar_nade',
    name: 'NADE',
    family: 'autoregressive',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Neural Autoregressive Distribution Estimator sampling images from a random seed.',
    supportedXai: ['input_perturbation', 'cross_attention'],
  },
];
