# Training the VINO feature autoencoder and dynamics model

Both stages use the same 170 DROID cup-in-bowl episodes. **153 whole episodes are used for training and 17 for validation. There is no separate test set.** An episode stays entirely in one split. We use VINO features at zoom 7 and eight feature channels per voxel.

<details>
<summary><b><font size="+2">Feature autoencoder — reconstruct one observed frame</font></b></summary>

The autoencoder learns to reconstruct one frame at a time. At each time step, we voxelise the point cloud and average the unit-length, 768-dimensional VINO features of the points in each occupied voxel. This gives one feature map per frame. The 153 training episodes contain **16,718 frames** in total, so the autoencoder has **16,718 maps** to learn from.

Each training update uses a batch of eight maps.

1. Pick **eight maps** at random from the full set of 16,718. Each pick is independent, so a map chosen earlier is still eligible.
2. Re-normalise each occupied voxel's mean feature $m_c$ to its direction $t_c = u(m_c)$ and centre it to $g_c = t_c - \mu$ (defined below). Encode $g_c$ into eight feature channels per voxel, scale those eight channels to unit length per voxel, add Gaussian noise across the dense grid (with one random standard deviation drawn uniformly from $[0, 0.03]$ per batch, without re-normalising), and decode them back to 768 dimensions at the occupied voxels.
3. Compare each reconstruction with the target for **that voxel in that same frame**. Average the loss over the occupied voxels in the batch and update the feature encoder and decoder once.

The run was configured to do this **1,000 times before each validation**. That block is called an *epoch*. Eight maps per update gives **8,000 map selections and 1,000 weight updates per epoch**. Some maps can appear several times while others are skipped. In the next epoch the trainer samples again from all 16,718 maps. [Training sampler](../../../experiments/feature_fusion/scripts/train_ae.py)

After each epoch, we check how well the autoencoder reconstructs frames from the 17 held-out episodes. Together these contain **1,915 frames**. Checking a subset keeps this repeated evaluation cheaper while still sampling the course of every episode. The trainer starts at the first frame of each episode and selects one frame every five, giving **390 validation maps** in total over all validation episodes. [Frame selection](../../../experiments/feature_fusion/scripts/pca_eval.py)

The trainer selects the validation frames once and reconstructs **exactly the same 390 maps after every epoch**. Their inputs and targets stay fixed across all 40 checks. During each check, the trainer holds the current weights fixed, switches off the added noise and averages the loss over all occupied voxels in the 390 maps. This gives one validation loss per epoch. The checkpoint with the lowest of the 40 losses is saved as `best.pth`.

<details>
<summary>Initialisation, architecture &amp; optimisation details (Stage 1)</summary>

- **Frozen base:** The pretrained 8-channel geometry/colour autoencoder (`ae_run_a`) is loaded and kept completely frozen; only the new feature branch and feature decoder (~0.52M parameters) are trained.
- **Latent grid:** $64 \times 64 \times 32$ voxels ($131{,}072$ cells total; ~5,160 occupied per frame on average).
- **Optimiser &amp; schedule:** AdamW (`lr = 5e-4`, `weight_decay = 1e-4`), 1-epoch linear warmup, cosine decay to `min_lr = 2e-5` over 40 epochs, gradient norm clipped at `1.0`, loss weight $\beta = 1.0$.

</details>

### What the mean and the two cosine scores measure

Let $u(v)=v/\lVert v\rVert_2$ denote the direction of a vector. For an occupied voxel $c$, let $m_c$ be its average VINO feature and $t_c=u(m_c)$ its direction. Before training, we take **12 evenly spaced frames from each training episode**, collect every occupied voxel in those frames, and average their directions. This gives **one fixed 768-dimensional vector** $\mu$, shared by all voxels in all frames. Each occupied voxel in each sampled frame counts once.

$$
\mu=\frac{1}{M}\sum_{c=1}^{M}t_c,
\qquad M=9{,}474{,}255.
$$

The decoder learns to predict $g_c=t_c-\mu$. Call its prediction $\hat g_c$. The training and validation losses (`train/loss`, `val/loss`) average the following over occupied voxels:

$$
1-\text{cos\_centred}(\hat g_c,g_c)+\beta\,\lVert\hat g_c-g_c\rVert_2^2,
\qquad \beta=1 \text{ for now},
$$

$$
\text{cos\_centred}(\hat g_c,g_c)=u(\hat g_c)^\top u(g_c)=u(\hat g_c)^\top u(t_c-\mu).
$$

Lower is better. If training loss keeps falling while validation loss rises, the model may be overfitting.

For the two cosine scores below, $N$ is the total number of occupied voxels across the 390 validation frames. Each score is **one cosine per occupied voxel, averaged over all $N$ voxels**. Each lies in $[-1, 1]$; higher is better. `train/cos_centred` is the same score on the training batches; there is no `train/cos`.

- **`val/cos_centred` asks whether the model recovered how each voxel differs from the training mean.** A score of 1 means the predicted and true deviations point in the same direction.

  $$
  \text{val/cos\_centred}
  =\frac{1}{N}\sum_{c=1}^{N}u(\hat g_c)^\top u(t_c-\mu).
  $$

- **`val/cos` asks whether the reconstructed VINO feature points in the original direction.** We have to add $\mu$ back to the decoder output, because the decoder predicts the centred target $g_c=t_c-\mu$, and take its direction. As a baseline, imagine ignoring the entire input and predicting the *same* direction $u(\mu)$ for every voxel. Because VINO features share a common direction, this baseline already scores well above zero. The centred score measures how much of the voxel-specific direction the model recovers once that shared component is removed.

  $$
  \text{val/cos}
  =\frac{1}{N}\sum_{c=1}^{N}u(\hat g_c+\mu)^\top t_c,
  \qquad
  \text{mean baseline}
  =\frac{1}{N}\sum_{c=1}^{N}u(\mu)^\top t_c.
  $$