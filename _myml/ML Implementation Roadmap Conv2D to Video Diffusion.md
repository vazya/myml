# ML Implementation Roadmap: Conv2D to Video Diffusion

A hands-on plan for coding-interview practice and theory, designed for a laptop CPU plus free Colab/Kaggle GPUs.

## 0. How this plan works

Every stage has the same four parts:

1. **Build**: what to implement from scratch.
2. **Prove it**: a tiny experiment that shows the improvement (ablation) with your own numbers.
3. **Why?**: questions about the change, with short hints.
4. **Done when**: a checkpoint. Do not move on until you can explain your experiment result out loud.

**Compute strategy**

- **CPU is enough for stages 0-5** if you shrink everything: MNIST/Fashion-MNIST (28x28), a 10k-image CIFAR-10 subset (optionally downsampled to 16x16 or 32x32), char-level text, channel widths of 32-64, training runs of 5-20 minutes.
- **Free Colab or Kaggle GPU** (T4-class; availability and quotas vary) for stages 6-10. Save checkpoints to Drive and keep runs under about an hour.
- Habits that save time: overfit a single batch first, fix seeds, log a CSV and plot with matplotlib, change one thing per experiment.
- **Cheap metric for generative models:** train a small MNIST/CIFAR classifier once. Then use (a) its accuracy on class-conditional samples and (b) a 'mini-FID', the Frechet distance between its penultimate-layer features for real vs generated images. It is crude but consistent across your own ablations. For real FID use torchmetrics or clean-fid on Colab.

## Overview

| Stage | Topic | Compute | Time (6-8 h/week) |
| --- | --- | --- | --- |
| 0 | Foundations refresh (backprop, norms, optimizers) | CPU | 1 week |
| 1 | CNNs and ResNet | CPU | 1 week |
| 2 | Transformer / mini-GPT, positional encodings | CPU | 2 weeks |
| 3 | ViT and Swin | CPU / Colab | 1-2 weeks |
| 4 | Autoencoder and VAE (+ VQ-VAE idea) | CPU | 1 week |
| 5 | U-Net and DDPM / DDIM / CFG | Colab (CPU is slow) | 2 weeks |
| 6 | Modern diffusion: v-prediction, schedules, flow matching, samplers | Colab | 1-2 weeks |
| 7 | DiT | Colab | 1 week |
| 8 | CLIP and text conditioning | CPU / Colab | 1-2 weeks |
| 9 | Latent diffusion | Colab | 1-2 weeks |
| 10 | Video diffusion (toy) | Colab | 2 weeks |
| 11 | GANs (short, optional) | CPU | 3-4 days |
| 12 | LLM extras: LoRA, KV cache, MoE, sampling | CPU | 1-2 weeks |

Total: roughly 16-22 weeks. Your order (attention, then U-Net, ResNet, VAE, CLIP, diffusion, video) is good. I moved ResNet before U-Net (U-Net is built from residual blocks), put CLIP before latent diffusion (it explains text conditioning), and added a short GAN stage. GANs are rarely used for production image generation now, but interviews still ask about them, a 2D toy experiment takes an hour, and adversarial losses still live inside VQGAN-style autoencoders.

## Stage 0: Foundations refresh

**Build**

- A small MLP with manual backprop in numpy, plus a numerical gradient check.
- Numerically stable softmax and cross-entropy (log-sum-exp).
- BatchNorm, LayerNorm and RMSNorm from scratch (forward and backward for at least one).
- SGD with momentum, Adam and AdamW from scratch.

**Prove it**

- Gradient check: relative error under about 1e-6 against finite differences.
- Naive softmax overflows on logits of about 1000; the stable one does not.
- Adam with L2 vs AdamW on the same net: compare weight norms and test loss for the same decay value.

**Why?**

- Why does subtracting the max not change softmax? (It is shift invariant; it only prevents overflow.)
- Why does BatchNorm behave differently in train and eval? (Batch stats vs running averages.)
- Why is L2 regularization not the same as weight decay under Adam? (The L2 gradient is rescaled by the adaptive denominator; AdamW applies decay directly.)
- Why does Adam need bias correction? (Moment estimates start at zero, so early steps are biased low.)

**Done when:** you can write softmax-CE and LayerNorm forward/backward on a whiteboard.

## Stage 1: CNNs and ResNet

**Build** (you already have conv2d in numpy)

- Conv2d backward pass, max-pool, im2col-based conv.
- A small PyTorch CNN and a ResNet-style net (8-20 layers) on a CIFAR-10 subset.
- Optional: depthwise-separable conv.

**Prove it (residual ablation)**

Train a plain deep stack and the same stack with skip connections, at depth 8 and depth 32. The plain net should get *worse* when it is deeper, and the residual net should not.

```python
class Block(nn.Module):
    def __init__(s, c, skip=True):
        super().__init__(); s.skip = skip
        s.f = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))
    def forward(s, x):
        out = s.f(x)
        return F.relu(out + x if s.skip else out)
```

Second ablation: remove BatchNorm and sweep the learning rate. With BN, a wider range of learning rates trains.

**Why?**

- Why do skip connections help? (Easier optimization: gradients flow through the identity path, and a block only has to learn a residual. It is an optimization benefit, not extra capacity.)
- What is the receptive field of stacked 3x3 convs? (Grows by 2 per layer; two 3x3 cover a 5x5 with fewer parameters.)
- What does a 1x1 conv do? (Channel mixing, cheap dimension change.)
- How many parameters does a conv layer have? (k*k*Cin\*Cout + Cout.)
- Why does a CNN beat an MLP on images? (Locality and translation equivariance as inductive bias.)

**Done when:** your plot shows the depth-32 plain net losing to the depth-32 residual net, and you can explain why.

## Stage 2: Transformer and mini-GPT

**Build** (you have attention)

- Multi-head attention with a causal mask, a Pre-LN block, a GELU or SwiGLU FFN, and token plus positional embeddings.
- A char-level GPT on tiny Shakespeare (about 1M parameters is enough on CPU).
- Greedy, temperature, top-k and top-p sampling.
- Positional variants: sinusoidal, learned, RoPE, ALiBi.
- A KV cache.

**Prove it (a different experiment for each claim)**

1. **Positional encoding and length extrapolation.** Train with context 128, then evaluate loss at 256 or 512. Learned embeddings cannot extrapolate (out of range index); RoPE degrades; ALiBi degrades least. No positional encoding at all: compare loss on the same data (the model should do clearly worse than with a good encoding).
2. **Pre-LN vs Post-LN.** Train both with no learning-rate warmup and a fairly high learning rate. Post-LN is more likely to diverge or train poorly.
3. **Scaling by sqrt(d\_k).** Remove it and print attention-entropy and gradient norms. Logits grow, softmax saturates, learning slows.
4. **KV cache.** Time generation of 500 tokens with and without cache. Without it, time per token grows with length; with it, it is nearly flat.
5. **GQA.** Compute KV-cache memory for MHA vs MQA vs GQA from the shapes.

```python
def rope(x, base=10000):            # x: (B, H, T, D) with D even; apply to q and k only
    B, H, T, D = x.shape
    pos = torch.arange(T, device=x.device)[:, None]
    freq = base ** (-torch.arange(0, D, 2, device=x.device) / D)
    ang = pos * freq                 # (T, D/2)
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)
```

Sanity test: for random q, k vectors, the score rope(q) at position m dotted with rope(k) at position n should depend only on m-n.

**Why?**

- Why is attention permutation-equivariant and what fixes it?
- Why does RoPE give relative information through an absolute rotation? (Rotations compose: R(m)^T R(n) = R(n-m).)
- Why is the causal mask applied before softmax as -inf, not after?
- Why does the KV cache make decoding O(n) per token instead of O(n^2) recompute, and what does it cost? (Memory.)
- Why does Pre-LN train more stably? (The residual path stays an identity; gradients do not shrink or blow up through LayerNorms.)
- Why top-p over top-k? (Adaptive candidate set size.)

**Done when:** you can write multi-head causal attention plus RoPE in 15 minutes without notes.

## Stage 3: ViT and Swin

**Build**

- ViT: patch embedding (a strided conv), class token or mean pooling, position embeddings, Transformer encoder. Train on MNIST/CIFAR subset.
- Swin: window partition, window attention, shifted windows with attention masks, patch merging. A tiny 2-stage version is enough.

```python
def window_partition(x, ws):        # x: (B, H, W, C) -> (B*nW, ws*ws, C)
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)
# shifted windows: x = torch.roll(x, shifts=(-ws // 2, -ws // 2), dims=(1, 2)) + a mask
```

**Prove it**

- **Inductive bias:** ViT vs CNN on 5k, 10k and 50k CIFAR images. ViT should lag on small data and close the gap with more data. Then add augmentation to ViT and watch it improve.
- **Swin cost:** measure time and memory vs image size for global attention (quadratic in tokens) and window attention (linear). Plot both.
- **Shifted windows:** compare Swin with and without the shift; the shift lets information cross window borders.

**Why?**

- Why does ViT need more data than a CNN?
- Why is window attention linear in image size? (Fixed window size, so cost is tokens x window area.)
- What problem do shifted windows solve? (Cross-window communication.)
- Why patch merging? (Builds a feature pyramid, useful for detection and segmentation; ViT is single-scale.)
- Class token vs global average pooling: does it matter?

**Done when:** your plot shows linear vs quadratic scaling and you can explain the masks for shifted windows.

## Stage 4: Autoencoder and VAE

**Build**

- A plain convolutional autoencoder, then a VAE on MNIST/Fashion-MNIST with the reparameterization trick.
- Beta-VAE (a weight on the KL term).
- Optional: VQ-VAE (codebook, straight-through estimator).

**Prove it**

- AE vs VAE: sample from the prior. The AE gives junk (latent space has holes), the VAE gives plausible digits.
- Sweep KL weight: low gives sharp reconstructions but poor samples; high gives blurry reconstructions, and at the extreme **posterior collapse** (KL near 0, decoder ignores z).
- Latent interpolation between two digits: smooth for VAE.

**Why?**

- What is the ELBO and what do its two terms do?
- Why do we need the reparameterization trick? (Backprop through sampling.)
- Why are VAE samples blurry? (Gaussian likelihood / MSE averages modes.)
- Why does a latent diffusion model need an autoencoder at all? (Cheap, compact space.) Keep this model; you will reuse it in stage 9.
- VQ-VAE: why a straight-through estimator?

**Done when:** you can derive the VAE loss from the ELBO and explain posterior collapse.

## Stage 5: U-Net and DDPM

**Build**

- U-Net: ResNet blocks, sinusoidal timestep embedding injected into each block, downsample/upsample with skip connections, and self-attention at the lowest resolution.
- DDPM: noise schedule, training loop, ancestral sampling.
- DDIM sampler (same trained model).
- Class-conditional model with classifier-free guidance, plus EMA of weights.
- Start on MNIST/Fashion-MNIST at 28x28 with a small U-Net (1-2M parameters). It runs on CPU but is slow; a free GPU makes it comfortable.

```python
betas = torch.linspace(1e-4, 0.02, T); abar = torch.cumprod(1 - betas, 0)

def ddpm_loss(model, x0, y=None):
    t = torch.randint(0, T, (x0.size(0),))
    eps = torch.randn_like(x0)
    a = abar[t][:, None, None, None]
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return F.mse_loss(model(xt, t, y), eps)

# CFG: during training replace labels by a null label with probability 0.1
# sampling:  eps = eps_uncond + w * (eps_cond - eps_uncond)
```

**Prove it**

1. **Steps vs quality:** DDPM with 1000 steps vs DDIM with 10, 20, 50 steps (mini-FID and visual check).
2. **EMA:** with vs without EMA weights. EMA samples are usually cleaner.
3. **CFG sweep:** guidance scale w in {0, 1, 2, 4, 7}. Plot class accuracy (up) and diversity (down).
4. **Timestep embedding off:** the model cannot know the noise level and quality drops.
5. **Attention off:** compare with and without attention in the bottleneck.

**Why?**

- Why predict noise rather than the image? (Stable, scale-normalized target; equivalent to score matching.)
- Why can you jump to any t in training? (Closed form q(x\_t | x\_0).)
- Why is DDIM faster? (It follows a deterministic ODE-like path, so it can take big steps.)
- Why does CFG trade diversity for fidelity, and what is the cost? (Pushes samples toward the conditional mode; two forward passes per step.)
- Why do U-Net skip connections matter for denoising? (They carry high-frequency detail the bottleneck loses.)
- Why does EMA help? (Smooths noisy weight trajectories.)

**Done when:** you can write the DDPM training step and DDIM sampler from memory.

## Stage 6: Modern diffusion (objectives, schedules, flow matching)

**Build / try**

- Linear vs cosine schedule.
- Epsilon-, x0- and v-prediction (v = sqrt(abar)\*eps - sqrt(1-abar)\*x0).
- A zero-terminal-SNR schedule with trailing timestep spacing.
- Heun / second-order sampler (EDM-style).
- Flow matching / rectified flow, first on a 2D toy (two moons), then MNIST.

```python
# rectified flow loss: straight path between data and noise
t = torch.rand(B, 1, 1, 1); x1 = torch.randn_like(x0)
xt = (1 - t) * x0 + t * x1
loss = F.mse_loss(model(xt, t.flatten()), x1 - x0)   # target velocity
# sample with Euler: start x = noise at t=1, repeat x = x - dt * model(x, t), t from 1 to 0
```

**Prove it**

- Same U-Net, same training budget: compare eps vs v-prediction and linear vs cosine schedule. On small images the cosine schedule and v-prediction are usually better or equal; report your numbers either way.
- Sampling with 4, 8, 16 and 32 steps: flow matching with Euler vs DDIM. Straighter paths usually degrade less at low step counts.
- Check the final-timestep SNR of a linear schedule vs a zero-SNR schedule.

**Why?**

- Why does cosine beat linear? (Linear wastes many late steps on near-pure noise.)
- Why can eps-prediction be a poor target at very high noise? (Tiny signal makes x0 recovery ill-conditioned; v behaves well across noise levels.)
- Why is the zero-terminal-SNR fix needed? (Train/inference mismatch: sampling starts from pure noise.)
- How are flow matching, DDIM and the probability-flow ODE related?
- Why do straight paths allow fewer steps?

**Done when:** you can explain the eps, x0, v and velocity targets as reparametrizations of one idea.

## Stage 7: Diffusion Transformer (DiT)

**Build**

- Patchify latents/images, Transformer blocks, timestep and class conditioning via adaLN-Zero, un-patchify head.
- Train on MNIST/CIFAR with the stage 5 or 6 objective.

```python
shift, scale, gate = self.ada(c).chunk(3, dim=-1)   # c = time embedding + class embedding
h = self.norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
x = x + gate.unsqueeze(1) * self.attn(h)
# zero-init the last layer of self.ada: every block starts as the identity
```

**Prove it**

- Conditioning ablation: adaLN-Zero vs adding the embedding to tokens vs cross-attention.
- Zero-init vs default init: compare early loss curves.
- DiT vs U-Net at equal parameter counts and equal wall-clock budget. Do not expect DiT to win on tiny data; the claim is that it scales better.
- Patch size 2 vs 4: more tokens, better quality, more compute.

**Why?**

- Why adaptive normalization for conditioning?
- Why zero-init the gates?
- What does patch size trade off?
- Why do Transformers scale more predictably than U-Nets?

## Stage 8: CLIP and text conditioning

**Build**

- A small CLIP: CNN or small ViT image encoder, small Transformer text encoder, projection heads, learnable temperature, symmetric InfoNCE.
- Data without downloads: CIFAR-10 with template captions ('a photo of a cat') or MNIST with captions ('handwritten digit seven').
- Zero-shot classification and retrieval evaluation.
- Then condition a diffusion model on your text embeddings through cross-attention.

```python
def clip_loss(img, txt, logit_scale):
    img, txt = F.normalize(img, dim=-1), F.normalize(txt, dim=-1)
    logits = logit_scale.exp() * img @ txt.T
    y = torch.arange(len(img), device=img.device)
    return (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y)) / 2
```

**Prove it**

- Batch size 16 vs 64 vs 256: retrieval accuracy goes up with more negatives.
- Fixed vs learnable temperature.
- Softmax (CLIP) vs sigmoid (SigLIP) loss at small batch sizes.
- Prompt templates: single prompt vs ensemble of templates for zero-shot accuracy.
- Text-conditioned generation: does a new caption you did not train on (e.g., a combination) work? Note where it fails; this is the compositionality limitation.

**Why?**

- Why a symmetric loss?
- Why does batch size matter, and how do MoCo queues or SigLIP avoid that dependence?
- Why normalize embeddings?
- Why cross-attention for text but adaLN for class or time?
- What are CLIP's failure modes?

## Stage 9: Latent diffusion

**Build**

- A better autoencoder (stage 4 base) for 64x64 images such as CelebA or a CIFAR upsample: compress 8x per side, small KL or VQ regularization, optionally a perceptual or adversarial loss.
- Diffusion (U-Net or DiT) in the latent space, text or class conditioned.

**Prove it**

- Pixel-space vs latent-space diffusion at the same quality target: time per training step, memory and samples per second.
- Compression sweep (4x, 8x, 16x): reconstruction quality caps what diffusion can achieve; show the plot.
- Latent scaling: normalize latents to roughly unit variance. Without it training is much worse.

**Why?**

- Why work in latent space? (Most pixel bits are imperceptible detail; the autoencoder handles them.)
- Why does the autoencoder quality bound the final image quality?
- Why do autoencoders use adversarial and perceptual losses? (MSE alone gives blur.)
- Where does conditioning enter?

## Stage 10: Video diffusion (toy)

**Build**

- Generate your own **Moving MNIST** (a few lines of numpy: digits bouncing in a 64x64 frame), 8-16 frames.
- Extend the image U-Net to video, two ways: (a) factorized: 2D spatial layers plus temporal attention or temporal 1D conv; (b) full 3D conv. Include a frame-index embedding.
- Image-to-video: condition on the first frame by channel concatenation.
- Later, with latents: a video autoencoder or reuse the image autoencoder per frame.

**Prove it**

- **Independent frames baseline:** generate each frame with the image model. You will see flicker and incoherent motion.
- Add temporal layers: measure mean absolute frame-to-frame difference vs real data, or the digit trajectory smoothness.
- Factorized vs full 3D: parameters, memory and quality at equal compute.
- Joint image and video training (images treated as one-frame videos) as a regularizer.

**Why?**

- Why factorize space and time? (Full space-time attention costs O((T*H*W)^2).)
- Why is video usually done in latent space?
- How do spacetime patches and a Transformer replace the U-Net in modern systems?
- How do you keep long videos consistent? (Autoregressive extension, frame conditioning, cascades.)
- How does image-to-video conditioning differ from text-to-video?

**Background reading (IDs from memory, verify):** [Video Diffusion Models](https://arxiv.org/abs/2204.03458), [Make-A-Video](https://arxiv.org/abs/2209.14792), [Imagen Video](https://arxiv.org/abs/2210.02303), [Stable Video Diffusion](https://arxiv.org/abs/2311.15127). OpenAI's Sora technical report ('Video generation models as world simulators') describes spacetime patches with a diffusion Transformer.

## Stage 11: GANs (short)

**Build:** a DCGAN on MNIST, then WGAN-GP, then a 2D toy.

```python
ang = torch.arange(8) * 2 * math.pi / 8
centers = 2 * torch.stack([ang.cos(), ang.sin()], 1)
real = centers[torch.randint(0, 8, (B,))] + 0.05 * torch.randn(B, 2)
```

**Prove it**

- On the 8-Gaussians toy, a vanilla GAN often covers only a few modes (mode collapse); WGAN-GP covers more. Scatter-plot generated points every few hundred steps.
- Non-saturating vs saturating generator loss early in training: compare generator gradient norms.
- Add spectral norm to the discriminator and compare stability.

**Why?**

- Why does the generator loss saturate early?
- Why is JS divergence a poor signal for disjoint supports?
- What does the gradient penalty enforce, and where is it evaluated?
- Where do adversarial losses still show up? (Autoencoders for latent diffusion; distillation.)

## Stage 12: LLM extras

**Build:** LoRA on your mini-GPT or a small pretrained model; a tiny Mixture-of-Experts layer with top-2 routing and load-balancing loss; BPE tokenizer from scratch; speculative decoding toy; int8 weight quantization.

**Prove it**

- LoRA rank sweep (r = 1, 4, 16, 64) vs full fine-tuning: trainable parameters vs loss.
- MoE with and without load-balancing loss: plot per-expert token counts (without it a few experts take over).
- Benchmark `F.scaled_dot_product_attention` against a naive implementation; observe memory and time, and relate it to FlashAttention's IO-aware design.

**Why?**

- Why does low-rank adaptation work? (Task updates have low intrinsic rank.)
- Why does MoE need a balancing loss?
- Why is BPE better than character or word tokenization?

## Coding-interview drills (15-30 minutes each)

Practice from a blank file, no notes, and talk through complexity and edge cases.

1. Stable softmax and cross-entropy; log-sum-exp.
2. Conv2d forward (naive loops, then im2col) and its backward.
3. BatchNorm and LayerNorm forward, with train and eval behavior.
4. Scaled dot-product attention with masks, then multi-head.
5. Sinusoidal positional encoding, then RoPE.
6. Top-k and top-p sampling; beam search.
7. Attention with a KV cache for incremental decoding.
8. DDPM forward noising, training step and sampling loop.
9. DDIM step; classifier-free guidance step.
10. InfoNCE / CLIP loss.
11. VAE loss with reparameterization.
12. IoU and non-max suppression; k-means; AUC-ROC from scratch.
13. Adam / AdamW update rule.
14. Window partition and reverse for Swin.

Common follow-ups to prepare: time and memory complexity, how to vectorize it, what breaks in float16, how to test it (shape checks, gradient check, comparison against a PyTorch reference).

## Extra ideas if you want more

- MAE (masked autoencoder) on small images; DINO-style self-distillation toy.
- ControlNet toy: edge-map conditioning on MNIST with a zero-initialized conv branch.
- DDIM inversion and image editing; LoRA fine-tuning of your diffusion model on a new class.
- Mixed precision, gradient accumulation and checkpointing, DDP concepts (you can discuss these even without multi-GPU).
- Consistency distillation of your DDPM into 1-4 steps.
- Reproduce one paper table at toy scale and write a one-page report. This is great interview material.

## Suggested weekly routine

- 2 sessions: implement from scratch (no copy-paste).
- 1 session: run the proof experiment and write 3-5 sentences on the result.
- 1 session: answer the Why? questions aloud, then read the matching paper section from the earlier reading guide.
- Keep one repository with a folder per stage, a README with your plot and one-sentence conclusion. It doubles as a portfolio.
