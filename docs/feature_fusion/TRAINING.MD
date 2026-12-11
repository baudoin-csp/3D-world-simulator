# Training the VINO feature autoencoder and dynamics model

Both stages use the same 170 DROID cup-in-bowl episodes. **153 whole episodes are used for training and 17 for validation. There is no separate test set.** An episode stays entirely in one split. The numbers below come from the experiment named `vino7_k8`, which used VINO at zoom 7 and eight feature channels per voxel. [Episode split](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/splits.json)

## 1. Feature autoencoder — reconstruct one observed frame

The autoencoder learns to reconstruct one frame at a time. At each time step, we voxelise the point cloud and average the unit-length, 768-dimensional VINO features of the points in each occupied voxel. This gives one feature map per frame. The 153 training episodes contain **16,718 frames** in total, so the autoencoder has **16,718 maps** to learn from. [Per-episode frame counts](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/feature_stats/vino7.json)

Each training update uses a batch of eight maps.

1. Pick **eight maps** at random from the full set of 16,718. Each pick is independent, so a map chosen earlier is still eligible.
2. Re-normalise each occupied voxel's mean feature $m_c$ to its direction $t_c = u(m_c)$ and centre it to $g_c = t_c - \mu$ (defined below). Encode $g_c$ into eight feature channels per voxel, scale those eight channels to unit length per voxel, add Gaussian noise across the dense grid (with one random standard deviation drawn uniformly from $[0, 0.03]$ per batch, without re-normalising), and decode them back to 768 dimensions at the occupied voxels.
3. Compare each reconstruction with the target for **that voxel in that same frame**. Average the loss over the occupied voxels in the batch and update the feature encoder and decoder once.

The run was configured to do this **1,000 times before each validation**. That block is called an *epoch*. Eight maps per update gives **8,000 map selections and 1,000 weight updates per epoch**. Some maps can appear several times while others are skipped. In the next epoch the trainer samples again from all 16,718 maps. [Training sampler](../../scripts/train_feature_ae.py) · [Autoencoder training run](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws/runs/a47c3fab)

After each epoch, we check how well the autoencoder reconstructs frames from the 17 held-out episodes. Together these contain **1,915 frames**. Checking a subset keeps this repeated evaluation cheaper while still sampling the course of every episode. The trainer starts at the first frame of each episode and selects one frame every five, giving **390 validation maps** in total over all validation episodes. [Frame selection](../../scripts/train_feature_ae.py) · [Per-episode frame counts](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/feature_stats/vino7.json)

The trainer selects the validation frames once and reconstructs **exactly the same 390 maps after every epoch**. Their inputs and targets stay fixed across all 40 checks. During each check, the trainer holds the current weights fixed, switches off the added noise and averages the loss over all occupied voxels in the 390 maps. This gives one validation loss per epoch. The checkpoint with the lowest of the 40 losses is saved as `best.pth`. [Autoencoder training run](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws/runs/a47c3fab)

<details>
<summary>Initialisation, architecture &amp; optimisation details (Stage 1)</summary>

- **Frozen base:** The pretrained 8-channel geometry/colour autoencoder (`ae_run_a`) is loaded and kept completely frozen; only the new feature branch and feature decoder (~0.52M parameters) are trained.
- **Latent grid:** $64 \times 64 \times 32$ voxels ($131{,}072$ cells total; ~5,160 occupied per frame on average).
- **Empty cells in `vino7_k8`:** This run was trained before the `fixed_empty=True` option was added, so empty voxels received the feature head's GroupNorm output for a zero input rather than a fixed constant vector.
- **Optimiser &amp; schedule:** AdamW (`lr = 5e-4`, `weight_decay = 1e-4`), 1-epoch linear warmup, cosine decay to `min_lr = 2e-5` over 40 epochs, gradient norm clipped at `1.0`, loss weight $\beta = 1.0$.

</details>

### What the mean and the two cosine scores measure

Let $u(v)=v/\lVert v\rVert_2$ denote the direction of a vector. For an occupied voxel $c$, let $m_c$ be its average VINO feature and $t_c=u(m_c)$ its direction. Before training, we take **12 evenly spaced frames from each training episode**, collect every occupied voxel in those frames, and average their directions. This gives **one fixed 768-dimensional vector** $\mu$, shared by all voxels in all frames. Each occupied voxel in each sampled frame counts once. [Saved feature statistics](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/feature_stats/vino7.json)

$$
\mu=\frac{1}{M}\sum_{c=1}^{M}t_c,
\qquad M=9{,}474{,}255.
$$

The decoder learns to predict $g_c=t_c-\mu$. Call its prediction $\hat g_c$. The training and validation losses average $1-\cos(\hat g_c,g_c)+\lVert\hat g_c-g_c\rVert_2^2$ over occupied voxels. Lower is better. If training loss keeps falling while validation loss rises, the model may be overfitting.

For the two cosine scores below, $N$ is the total number of occupied voxels across the 390 validation frames. Each score is **one cosine per occupied voxel, averaged over all $N$ voxels**. Higher is better.

**`val/cos_centred` asks whether the model recovered how each voxel differs from the training mean.** A score of 1 means the predicted and true deviations point in the same direction. The validation centred cosine reached **0.884**.

$$
\text{val/cos\_centred}
=\frac{1}{N}\sum_{c=1}^{N}u(\hat g_c)^\top u(t_c-\mu).
$$

**`val/cos` asks whether the reconstructed VINO feature points in the original direction.** Add $\mu$ back to the decoder output and take its direction. This scored **0.929**. As a baseline, imagine ignoring the entire input and predicting the *same* direction $u(\mu)$ for every voxel. That already scores **0.594** because VINO features share a common direction. The centred score measures how much of the voxel-specific direction the model recovers once that shared component is removed. [Autoencoder validation metrics](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/run/metrics.jsonl)

$$
\text{val/cos}
=\frac{1}{N}\sum_{c=1}^{N}u(\hat g_c+\mu)^\top t_c,
\qquad
\text{mean baseline}
=\frac{1}{N}\sum_{c=1}^{N}u(\mu)^\top t_c.
$$

## 2. Feature dynamics — predict a sequence of future frames

First, freeze the trained autoencoder and use it to encode every frame of all 170 episodes. Save the latent maps in time order alongside the recorded robot actions. **One dynamics training example is a window within one episode.** Starting from eight observed maps and the recorded actions, the frozen geometry/colour dynamics model predicts the next frame's geometry and colour; the feature dynamics model reads the 8-frame history (all 16 channels), the actions, and that predicted next geometry/colour in its future slot alongside standard Gaussian noise $\mathcal{N}(0, 1)$ in the unknown feature channels, and predicts the next frame's eight feature channels. Both models feed their predictions back into the history (without re-normalising predicted latents to unit length) and predict again. At each step, the target is the latent map obtained by encoding the actual future frame. Only the feature dynamics model learns.

During training, each of the eight history frames fed to the feature dynamics model is also perturbed with Gaussian noise of independent standard deviation drawn uniformly from $[0, 0.4]$ (passed as noise conditioning). During validation and rollout evaluation, the history is kept clean with noise conditioning set to $0.1$, while the future slot still receives fresh $\mathcal{N}(0, 1)$ noise.

### Training loss

**1. One predicted frame.** At voxel $c$, compare the predicted feature vector $\hat z_c$ with the true feature vector $z_c$ from the encoded target frame. Both have $k=8$ feature channels, so $\lVert\hat z_c-z_c\rVert_2^2/k$ is the mean squared error across those channels. The target frame’s object mask gives object voxels weight $w_c=20$ and all other voxels, including empty ones, weight $w_c=1$. Let $W$ be the total voxel weight. The frame loss $\ell$ is the weighted mean over the whole grid.

$$
W=\sum_c w_c, \qquad
\ell=\frac{\sum_c w_c\,\lVert\hat z_c-z_c\rVert_2^2}{kW}.
$$

**2. Rollout horizon.** Each rollout predicts $H$ successive frames. Use $h$ to identify each prediction. The first predicted frame gives $(\ell_1,W_1)$, the second gives $(\ell_2,W_2)$, and so on. The trainer makes one initial prediction plus `max_ar` further predictions, so $H=1+\text{max\_ar}$ grows from **2 to 11** during training.

For example, after observing frames 1–8, the model predicts frame 9. With `max_ar = 1`, it uses that prediction to predict frame 10, so $H=2$.

**3. Window.** Each window is one such rollout, from its own starting frame. Add $i$ to identify the window. Now $\ell_{i,h}$ is the loss on the $h$-th frame predicted from window $i$, and $W_{i,h}$ is the total voxel weight in that target frame.

**4. Batch.** A batch contains four windows, which can come from different training episodes. At a given step $h$, pool the errors from all four. Because each frame loss is already a weighted mean, multiply it by its total voxel weight before pooling. Adding $b$ to identify the batch gives

$$
L_{b,h}=
\frac{\sum_{i=1}^{4} W_{b,i,h}\,\ell_{b,i,h}}
     {\sum_{i=1}^{4} W_{b,i,h}}.
$$

Now combine the steps. The first step has weight 1, the second has weight 0.95, and each subsequent step has 0.95 times the weight of the preceding one. The trainer accumulates gradients across all $H$ steps into one weight update, **detaching** each predicted feature latent before feeding it into the next step's history (1-step truncated gradients, so gradients do not flow backward through earlier predicted frames).

$$
X_b=\sum_{h=1}^{H} 0.95^{h-1} L_{b,h}.
$$

<details>
<summary>Why predictions are detached between rollout steps (no full BPTT)</summary>

During an autoregressive rollout, each predicted frame is **detached** from the computation graph before being appended to the history for the next step (1-step truncated gradients rather than full backpropagation through time across all $H$ steps). Each step $h$ therefore trains the model to predict frame $h$ accurately from its own imperfect predicted history, without sending step $h$'s gradient back through steps $h-1, \dots, 1$.

This is the **conventional and standard** approach for multi-step 3D world-model and neural-simulator rollouts (including the upstream 3DWS dynamics trainer):

- **Memory:** Full BPTT would require keeping intermediate activations of all $H$ passes (up to 11) of the 3D U-Net in GPU memory at once.
- **Stability:** Differentiating repeatedly through a deep 3D network across many rollout steps causes exploding or unstable gradients.
- **Same practical benefit:** Detaching still exposes the model to its own compounding rollout errors (closing the train/test distribution gap) while keeping training fast and stable.

</details>

**5. Epoch.** Each epoch draws 500 batches of four windows **without replacement** from a shuffled pass over all training windows (2,000 distinct windows per epoch, reshuffled at the start of every epoch). Write $X_{e,b}$ for the loss computed on batch $b$ of epoch $e$, before that batch’s weight update. The logged `train/loss` is the ordinary average of those 500 batch losses.

$$
\text{train/loss}(e)=\frac{1}{500}\sum_{b=1}^{500} X_{e,b}.
$$

In W&B, plot `train/max_ar` alongside `train/loss` with **Step** on the horizontal axis. Each step is one epoch, counted from 0, running for **150 epochs** in total. `max_ar` follows the schedule `1, 2, 4, 6, 8, 10` starting at epochs `0, 10, 20, 30, 40, 50` (so the predicted horizon $H = 1 + \text{max\_ar}$ steps through **2, 3, 5, 7, 9, 11**). Read the loss trend within each flat stretch of `train/max_ar`: at epoch 10, for example, the horizon increases from 2 to 3 predicted frames, and a jump in loss there comes from adding the third frame’s error. From epoch 50 onward, the horizon stays at 11. The local `metrics.jsonl` records the same curves as `max_ar` and `train` for each `epoch`. [Dynamics training code](../../scripts/train_feature_dynamics.py)

<details>
<summary>Initialisation &amp; optimisation details (Stage 2)</summary>

- **Warm start (`--init-expand`):** The 16-channel feature dynamics model is initialised from the frozen 8-channel `dyn_100pct` checkpoint widened to 16 channels (the geometry/colour weights are copied; the weights touching the 8 new feature channels start from scratch).
- **Action normalisation:** Reuses `dyn_100pct`'s saved `action_mean` and `action_std` so both dynamics models see identical normalised actions.
- **Optimiser &amp; precision:** AdamW with constant `lr = 8e-5`, `weight_decay = 1e-4`, `bfloat16` autocast during forward passes (fp32 loss), gradient norm clipped at `10.0`, 150 epochs.
- **Checkpoint selection (`best.pth`):** Because validation rollout length grows with `max_ar`, only epochs at the final horizon (`max_ar = 10`, epochs 50–149) are eligible for `best.pth`, selected by lowest `val/feat`.

</details>

### What happens after each dynamics epoch?

After the 500 weight updates of an epoch, the trainer holds the new weights fixed and evaluates **160 validation windows** using the **same `max_ar` horizon as the current training epoch** ($H$ grows from 2 to 11 alongside training). It uses the same 160 starting windows at every epoch. Windows are ordered by episode and starting frame, so the first 160 consist of **111 starts in episode 9 and 49 in episode 19**. [Window sampling](../../datasets/latent_seq.py) · [Dynamics training run](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws/runs/84a81bae)

For example, at $H=11$ (epochs 50–149), the first window observes frames **1–8** and predicts **9–19**. The next window starts fresh with observed frames **2–9** and predicts **10–20**. That is what *overlapping windows* means. At this horizon the check scores **160 rollouts of 11 future frames each**.

Because validation uses the current `max_ar`, **`val/feat`, `val/feat_last`, and `val/persist_feat` also jump at epochs 10, 20, 30, 40, and 50** as the rollout gets longer and harder. Compare validation curves within each flat stretch of `max_ar` (especially from epoch 50 onward). Only epochs at the final horizon (`max_ar = 10`, epochs 50–149) compete for `best.pth` (lowest `val/feat`).

### How to read the dynamics validation curves

Let $N=160$ be the number of windows and $C$ the number of voxels in the grid. For each future step $h$, define the error $E_h$ by averaging over every window, every voxel and all $k=8$ feature channels. During validation **every voxel has equal weight**, including empty voxels.

$$
E_h=\frac{1}{N C k}\sum_{i=1}^{N}\sum_{c=1}^{C}
\lVert\hat z_{ihc}-z_{ihc}\rVert_2^2.
$$

- **`val/feat`** is the average over all predicted frames, $\displaystyle \frac{1}{H}\sum_{h=1}^{H} E_h$.
- **`val/feat_last`** is $E_H$. It scores **only the last predicted frame of every window**. At $H=11$, it tells you how accurate the model is eleven frames ahead, after feeding back its previous ten predictions.
- **`val/persist_feat`** uses the same average as `val/feat`, replacing every $\hat z_{ihc}$ with $z_{i0c}$, the feature vector from the **last observed frame**. This baseline predicts that the scene will stay as it was. If copying the last observation gives a lower error, the learned forecast is doing worse on this metric than assuming nothing changes. At the last logged epoch, the model scored **0.00254** against **0.00386** for copying. Lower is better. [Dynamics validation metrics](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws/runs/84a81bae)

### What was the separate rollout evaluation?

This job loaded **both** dynamics checkpoints (the frozen 8-channel geometry/colour model `dyn_100pct` and the trained feature dynamics `best.pth`) together with the trained feature autoencoder (`best.pth`), made no weight updates, and **used all 17 validation episodes**. It selected **six starts spread across each episode**, giving 102 rollouts. Each started with eight observed frames and predicted exactly ten future frames.

**After decoding the eight predicted channels, do we recover the VINO feature that was actually observed?** At each future step $t$, the evaluation decoded the predicted latent (without re-normalising its feature channels) at the voxels occupied in the actual frame and compared the resulting 768-dimensional directions with that frame’s VINO directions.

To see whether the model genuinely predicts motion rather than just preserving static background, the evaluator reports **both raw cosine** (`feat_cos_*`, which includes the shared training mean $\mu$) **and centred cosine** (`feat_cos_centred_*`, after subtracting $\mu$) across three voxel subsets:

- **`/all`**: every occupied voxel in the actual future frame $t$.
- **`/moving`**: occupied voxels at frame $t$ that either were **empty** at the last observed frame $s_0$ (meaning the robot or object moved into them) **or** belong to the object mask in frame $s_0$ or frame $t$.
- **`/static`**: all other occupied voxels at frame $t$ (mostly static scene/table voxels that stayed occupied).

At **step 10** (0.67 s ahead), the learned forecast beats copying the last observed latent across every subset and metric (higher is better; `ae_recon` is the autoencoder ceiling obtained by decoding the true step-10 latent): [Rollout evaluation](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws/runs/d033bac9)

| Voxel subset | Metric | Learned forecast (`pred`) | Copy last latent (`persist_latent`) | Autoencoder ceiling (`ae_recon`) |
|---|---|---:|---:|---:|
| **`/all`** | Raw cosine (`feat_cos_*`) | **0.871** | 0.779 | 0.929 |
| **`/all`** | Centred cosine (`feat_cos_centred_*`) | **0.786** | 0.630 | 0.884 |
| **`/moving`** | Raw cosine (`feat_cos_*`) | **0.853** | 0.742 | 0.926 |
| **`/moving`** | Centred cosine (`feat_cos_centred_*`) | **0.798** | 0.638 | 0.902 |
| **`/static`** | Raw cosine (`feat_cos_*`) | **0.880** | 0.798 | 0.930 |
| **`/static`** | Centred cosine (`feat_cos_centred_*`) | **0.779** | 0.626 | 0.875 |
