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

- **`val/cos_centred` asks whether the model recovered how each voxel differs from the training mean.** A score of 1 means the predicted and true deviations point in the same direction. The validation centred cosine reached **0.884**.

  $$
  \text{val/cos\_centred}
  =\frac{1}{N}\sum_{c=1}^{N}u(\hat g_c)^\top u(t_c-\mu).
  $$

- **`val/cos` asks whether the reconstructed VINO feature points in the original direction.** We have to add $\mu$ back to the decoder output, because the decoder predicts the centred target $g_c=t_c-\mu$, and take its direction. This scored **0.929**. As a baseline, imagine ignoring the entire input and predicting the *same* direction $u(\mu)$ for every voxel. That already scores **0.594** because VINO features share a common direction. The centred score measures how much of the voxel-specific direction the model recovers once that shared component is removed. [Autoencoder validation metrics](https://huggingface.co/research-cvg/droid-3dws-checkpoints/blob/main/feature_ae_vino7_k8/run/metrics.jsonl)

  $$
  \text{val/cos}
  =\frac{1}{N}\sum_{c=1}^{N}u(\hat g_c+\mu)^\top t_c,
  \qquad
  \text{mean baseline}
  =\frac{1}{N}\sum_{c=1}^{N}u(\mu)^\top t_c.
  $$

## 2. Feature dynamics — predict a sequence of future frames

This part needs more explanation than the autoencoder, which reconstructs the current frame from that frame alone. The feature dynamics model predicts **future** frames: it reads a history of 8 latent maps, the robot actions and the next geometry/colour from a frozen dynamics model, and predicts the next frame's features. Each prediction is fed back into the history to predict the following frame, so one training example covers the next $H$ frames, where $H$ varies from 2 to 11 during training, each with its own loss.

First, freeze the trained autoencoder and use it to encode every frame of all 170 episodes. Save the latent maps in time order alongside the recorded robot actions. **One dynamics training example is a window within one episode.** Starting from eight observed maps and the recorded actions, the frozen geometry/colour dynamics model predicts the next frame's geometry and colour; the feature dynamics model reads the 8-frame history (all 16 channels), the actions, and that predicted next geometry/colour in its future slot alongside standard Gaussian noise $\mathcal{N}(0, 1)$ in the unknown feature channels, and predicts the next frame's eight feature channels. Both models feed their predictions back into the history (without re-normalising predicted latents to unit length) and predict again. At each step, the target is the latent map obtained by encoding the actual future frame. Only the feature dynamics model learns.

**Extra input: 9 noise levels, one per frame.** There is one number for each of the 8 history frames and one for the future slot. Each number tells the model how noisy that frame is.

- **Training:** each history frame gets Gaussian noise with its own standard deviation, drawn uniformly from $[0, 0.4]$, so the 8 levels differ, e.g. $[0.31, 0.05, \dots, 0.19]$. This teaches the model to predict from an imperfect history, as in a rollout.
- **Validation and rollout evaluation:** no noise is added, but all 8 history levels are set to $0.1$, so the model treats the history as good but not perfect.

In both cases the future slot's feature channels hold fresh $\mathcal{N}(0, 1)$ noise, with level $1$.

![Feature dynamics rollout and 9-slot noise conditioning scheme](dynamics_rollout_scheme.png)

### Training loss

**1. One predicted frame.** At voxel $c$, compare the predicted feature vector $\hat z_c$ with the true feature vector $z_c$ from the encoded target frame. Both have $k=8$ feature channels, so $\lVert\hat z_c-z_c\rVert_2^2/k$ is the mean squared error across those channels. The target frame’s object mask gives object voxels weight $w_c=20$ and all other voxels, including empty ones, weight $w_c=1$. Let $W$ be the total voxel weight. The frame loss $\ell$ is the weighted mean over the whole grid.

$$
W=\sum_c w_c, \qquad
\ell=\frac{\sum_c w_c\,\lVert\hat z_c-z_c\rVert_2^2}{kW}.
$$

**2. One window ($H$ predicted frames).** A window starts from 8 consecutive observed frames in an episode and rolls out $H = 1 + \text{max\_ar}$ future predictions (*ar* = autoregressive), where $H$ grows from **2 to 11** during training. For example, observing frames 1–8 predicts frame 9; with `max_ar = 1`, that prediction feeds back to predict frame 10 ($H=2$); with `max_ar = 2`, frames 3–8 plus predicted frames 9–10 predict frame 11 ($H=3$). Each predicted frame $h \in \{1,\dots,H\}$ gives a frame loss and total voxel weight $(\ell_{i,h}, W_{i,h})$ for window $i$.

**3. One batch (4 random windows).** The trainer puts all valid windows from all 153 training episodes into one shuffled pool and draws four windows per batch, generally from different episodes. At each step $h$, it pools the four windows by their voxel weight $W_{b,i,h}$ rather than averaging the four per-window losses directly (since object voxel counts differ across windows):

$$
L_{b,h}=
\frac{\sum_{i=1}^{4} W_{b,i,h}\,\ell_{b,i,h}}
     {\sum_{i=1}^{4} W_{b,i,h}}.
$$

It then combines the $H$ steps with discount $0.95^{h-1}$ into one weight update:

$$
X_b=\sum_{h=1}^{H} 0.95^{h-1} L_{b,h}.
$$

Before feeding a predicted frame (e.g., frame 9) back into the history to predict frame 10, we freeze its gradients (.detach()): frame 10’s error teaches the model to predict well from an imperfect frame 9, rather than pushing updates backward through how frame 9 was generated.

<details>
<summary>Why predictions are detached between rollout steps (no full BPTT)</summary>

During an autoregressive rollout, each predicted frame is **detached** from the computation graph before being appended to the history for the next step (1-step truncated gradients rather than full backpropagation through time across all $H$ steps). Each step $h$ therefore trains the model to predict frame $h$ accurately from its own imperfect predicted history, without sending step $h$'s gradient back through steps $h-1, \dots, 1$.

This is the **conventional and standard** approach for multi-step 3D world-model and neural-simulator rollouts (including the upstream 3DWS dynamics trainer):

- **Memory:** Full BPTT would require keeping intermediate activations of all $H$ passes (up to 11) of the 3D U-Net in GPU memory at once.
- **Stability:** Differentiating repeatedly through a deep 3D network across many rollout steps causes exploding or unstable gradients.
- **Same practical benefit:** Detaching still exposes the model to its own compounding rollout errors (closing the train/test distribution gap) while keeping training fast and stable.

</details>

**4. One epoch.** Each epoch draws 500 batches of four windows **without replacement** from a shuffled pass over all training windows (2,000 distinct windows per epoch, reshuffled at the start of every epoch). Write $X_{e,b}$ for the loss computed on batch $b$ of epoch $e$, before that batch’s weight update. The logged `train/loss` is the ordinary average of those 500 batch losses.

$$
\text{train/loss}(e)=\frac{1}{500}\sum_{b=1}^{500} X_{e,b}.
$$

**Curriculum learning.** All batches within an epoch use the same `max_ar`, but `max_ar` grows over training: the model first learns short rollouts, then progressively longer ones. Training runs for **150 epochs**, and `max_ar` follows the schedule `1, 2, 4, 6, 8, 10` starting at epochs `0, 10, 20, 30, 40, 50` (so the predicted horizon $H = 1 + \text{max\_ar}$ steps through **2, 3, 5, 7, 9, 11**). Since $X_b$ sums one loss per predicted frame, `train/loss` jumps whenever $H$ grows.

In W&B, plot `train/max_ar` alongside `train/loss`, and read the epoch on the bottom axis (**Step**, counted from 0). Read the loss trend within each `train/max_ar` bin. The local `metrics.jsonl` records the same curves as `max_ar` and `train` for each `epoch`. [Dynamics training code](../../scripts/train_feature_dynamics.py)

<details>
<summary>Initialisation &amp; optimisation details (Stage 2)</summary>

- **Warm start (`--init-expand`):** The geometry/colour dynamics model (`dyn_100pct`) stays frozen. The feature dynamics model starts as a copy of it, plus randomly initialised weights for the 8 new feature channels, and all its weights are then trained.

  **Why build it this way:**
  - *Frozen `dyn_100pct` + separate model:* Keeps geometry and colour rollouts untouched by construction (avoiding degradation or multi-task loss balancing on 153 episodes), and feeds `dyn_100pct`'s predicted next-frame geometry and colour into the future slot so the feature model already knows *where* the arm and objects will move instead of re-solving 3D physics from scratch.
  - *Copy and fine-tune all weights:* 153 training episodes (~17k frames) is small for training a 3D U-Net + temporal attention model from scratch. Copying `dyn_100pct` transfers its pretrained action conditioning and 3D motion tracking on day 1; unfreezing all copied weights lets the network repurpose those motion circuits to predict VINO feature latents rather than geometry/colour.

  ![Widening dyn_100pct to 16 channels via --init-expand](init_expand_scheme.png)

  Each frame carries `8` geometry/colour channels + `8` action-embedding channels + `1` noise-level channel = `17` channels in `dyn_100pct`. Adding `8` feature channels brings each frame to **`25` channels**. The `CoarseDynamics3D` architecture itself is unchanged from upstream `dyn_100pct` — it already fed the 9 frames into two parallel entry points (one for 3D space, one for time), so only three layers change size (`expand_state` in `train_dynamics.py`):
  - **Spatial U-Net input (`enc0.0`):** stacks all **9 frames** (`f1…f8` history + `f9` future slot) along channels for 3D spatial convolutions and skip connections, widening from `9 × 17 = 153` to **`9 × 25 = 225`** input channels.
  - **Per-frame token input (`lat`):** keeps the 9 frames separate and projects **1 frame at a time** into a token for temporal attention, widening from `17` to **`25`** input channels.
  - **Next-frame output (`out`):** widens from `8` to **`16`** output channels (the original 8 geo/col channels keep copied weights, get zero loss gradient, and are discarded; the 8 new feature channels start from random weights and learn). Every other layer has the exact same shape and is copied verbatim.
- **Action normalisation:** Reuses `dyn_100pct`'s saved `action_mean` and `action_std` so both dynamics models see identical normalised actions.
- **Optimiser &amp; precision:** AdamW with constant `lr = 8e-5`, `weight_decay = 1e-4`, `bfloat16` autocast during forward passes (fp32 loss), gradient norm clipped at `10.0`, 150 epochs.
- **Checkpoint selection (`best.pth`):** Every epoch is validated at the final horizon (`val_max_ar = max(ar_schedule) = 10`, $H = 11$ frames) on the same fixed set of 160 validation windows, so all epochs are directly comparable and the checkpoint with the lowest `val/feat` is saved as `best.pth`.

</details>

### What happens after each dynamics epoch?

An epoch is 500 weight updates, one per batch of four training windows (see *4. One epoch* above). After each epoch, the trainer holds the new weights fixed and evaluates **160 validation windows** at the **final horizon** (`val_max_ar = max(ar_schedule) = 10`, $H = 11$ predicted frames), with a fixed RNG seed (`val_seed = seed`) for deterministic future-slot noise. The 160 windows are chosen once at startup by `select_val_indices` in [`train_feature_dynamics.py`](../../scripts/train_feature_dynamics.py), spread evenly across all **17 validation episodes** and evenly across each episode's valid start frames (so the same 160 rollouts of 11 future frames are scored after every epoch).

Because validation always uses the final horizon $H = 11$, `val/feat`, `val/feat_last`, and `val/persist_feat` stay directly comparable across all 150 epochs (even as the training curriculum `max_ar` grows from 1 to 10), and every epoch competes for `best.pth` (lowest `val/feat`). *(Note: the earlier logged `vino7_k8` run [84a81bae](https://forge.coreweave.com/wandb/bcoispeau-ethz/feature-3dws/runs/84a81bae) predates this fix—in that run, validation used the current training `max_ar` on the first 160 sequential windows from episodes 9 and 19, causing validation curves to jump at epochs 10, 20, 30, 40, and 50.)*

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
