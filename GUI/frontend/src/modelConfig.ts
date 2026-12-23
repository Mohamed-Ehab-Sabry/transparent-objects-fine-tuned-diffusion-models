// src/modelConfig.ts

export type ModelFamily = 'diffusion' | 'gans' | 'autoencoders' | 'autoregressive';

export type InputMode =
  | 'text_prompt'      // Fine-tuned Diffusion
  | 'seed_only'        // Direct, FVSBN, NADE, VAE, Vanilla GAN, BiGAN, CoGAN
  | 'class_seed'       // Conditional GAN (cup, bottle, bowl, prism, other)
  | 'two_seeds'        // Latent Space Walk GAN (Seed 1, Seed 2 + Alpha)
  | 'image_to_image';  // Vanilla, Denoising, Sparse, Stacked, Contractive AE
  // | 'cycle_image';  // CycleGAN (Image + Class A <-> Class B toggle)

export type OutputMode = 'single' | 'before_after' | 'dual_cogan';

export type XaiMethodId =
  | 'daam'                  // Diffusion
  | 'cross_attention'       // FVSBN & Vanilla Autoencoder
  | 'self_attention'        // Vanilla GAN, cGAN, BiGAN, Latent Walk GAN & Stacked AE
  | 'integrated_gradients'  // NADE
  | 'grad_cam'              // VAE & Vanilla Autoencoder (saliency)
  | 'latent_dimension_walk'; // VAE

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
  daam: {
    name: 'DAAM (Diffusion Attentive Attribution Maps)',
    badge: 'Diffusion',
    description:
      'Aggregates cross-attention maps across denoising steps and layers to show where each prompt word lands in the image.',
  },
  cross_attention: {
    name: 'Cross-Attention Maps',
    badge: 'FVSBN & Vanilla AE',
    description:
      'Visualizes learned cross-attention weights linking input/conditioning features to generated spatial regions.',
  },
  self_attention: {
    name: 'Self-Attention Maps',
    badge: 'Vanilla GAN, cGAN, BiGAN, Latent Walk GAN & Stacked AE',
    description:
      'Shows how spatial regions attend to each other to maintain global shape, reflections, and background consistency.',
  },
  integrated_gradients: {
    name: 'Integrated Gradients',
    badge: 'NADE',
    description:
      'Integrates gradients along a straight path from a baseline to the sample to attribute which pixels drive the model output.',
  },
  grad_cam: {
    name: 'Grad-CAM',
    badge: 'VAE & Vanilla AE',
    description:
      'Highlights spatial regions - such as edges, specular reflections, and transparency cues - that most activate internal layers.',
  },
  latent_dimension_walk: {
    name: 'Latent Dimension Walk',
    badge: 'VAE',
    description:
      'Sweeps individual latent dimensions to reveal which visual attributes each dimension controls.',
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
    supportedXai: ['daam'],
  },

  // 2. GANs (CycleGAN commented out)
  {
    id: 'vanilla_gan',
    name: 'Vanilla GAN',
    family: 'gans',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Generates an unconditional transparent object from a random noise vector z.',
    supportedXai: ['self_attention'],
  },
  {
    id: 'conditional_gan',
    name: 'Conditional GAN (cGAN)',
    family: 'gans',
    inputMode: 'class_seed',
    outputMode: 'single',
    description: 'Generates a transparent object conditioned on a selected object class.',
    supportedXai: ['self_attention'],
  },
  {
    id: 'bigan',
    name: 'BiGAN (Bidirectional GAN)',
    family: 'gans',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Generates transparent objects from noise while learning an inverse encoder mapping.',
    supportedXai: ['self_attention'],
  },
  // {
  //   id: 'cyclegan',
  //   name: 'CycleGAN',
  //   family: 'gans',
  //   inputMode: 'cycle_image',
  //   outputMode: 'before_after',
  //   description: 'Translates an input image from one object/material class to another.',
  //   supportedXai: [],
  // },
  // {
  //   id: 'cogan',
  //   name: 'CoGAN (Coupled GAN)',
  //   family: 'gans',
  //   inputMode: 'seed_only',
  //   outputMode: 'dual_cogan',
  //   description: 'Generates two coupled domain images simultaneously from one shared noise vector z.',
  //   supportedXai: [],
  // },
  {
    id: 'latent_walk_gan',
    name: 'Latent Space Walk GAN',
    family: 'gans',
    inputMode: 'two_seeds',
    outputMode: 'single',
    description: 'Interpolates smoothly between two random noise seeds (Seed 1 and Seed 2).',
    supportedXai: ['self_attention'],
  },

  // 3. Autoencoders + VAE
  {
    id: 'vanilla_ae',
    name: 'Vanilla Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Compresses an input image into a bottleneck representation and reconstructs it.',
    supportedXai: ['cross_attention', 'grad_cam'],
  },
  {
    id: 'denoising_ae',
    name: 'Denoising Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Removes synthetic corruption/noise from an input image to recover clean glass details.',
    supportedXai: [],
  },
  {
    id: 'sparse_ae',
    name: 'Sparse Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Reconstructs the input image using L1/KL sparsity constraints on hidden activations.',
    supportedXai: [],
  },
  {
    id: 'stacked_ae',
    name: 'Stacked Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Uses deep multi-layer encoder/decoder stacks for hierarchical image reconstruction.',
    supportedXai: ['self_attention'],
  },
  {
    id: 'contractive_ae',
    name: 'Contractive Autoencoder',
    family: 'autoencoders',
    inputMode: 'image_to_image',
    outputMode: 'before_after',
    description: 'Penalizes Jacobian sensitivity so reconstructions remain stable under small input shifts.',
    supportedXai: [],
  },
  {
    id: 'vae',
    name: 'Variational Autoencoder (VAE)',
    family: 'autoencoders',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Samples random noise from a Gaussian latent prior to generate a new transparent image.',
    supportedXai: ['grad_cam', 'latent_dimension_walk'],
  },

  // 4. Autoregressive Models (Mode A: Random Seed Generation)
  {
    id: 'ar_direct',
    name: 'Direct Autoregressive Method',
    family: 'autoregressive',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Generates pixels sequentially from a random seed using direct conditional factorization.',
    supportedXai: [],
  },
  {
    id: 'ar_fvsbn',
    name: 'FVSBN',
    family: 'autoregressive',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Fully Visible Sigmoid Belief Network generating images pixel-by-pixel from a random seed.',
    supportedXai: ['cross_attention'],
  },
  {
    id: 'ar_nade',
    name: 'NADE',
    family: 'autoregressive',
    inputMode: 'seed_only',
    outputMode: 'single',
    description: 'Neural Autoregressive Distribution Estimator sampling images from a random seed.',
    supportedXai: ['integrated_gradients'],
  },
];
