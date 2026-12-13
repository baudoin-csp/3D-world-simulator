# Training the VINO feature autoencoder and dynamics model

Both stages use the same 170 DROID cup-in-bowl episodes. **153 whole episodes are used for training and 17 for validation. There is no separate test set.** An episode stays entirely in one split. We use VINO features at zoom 7 and eight feature channels per voxel.

<details>
<summary><b><font size="+2">Feature dynamics — predict a sequence of future frames</font></b></summary>


This part needs more explanation than the autoencoder, which reconstructs the current frame from that frame alone. The feature dynamics model predicts **future** frames: it reads a history of 8 latent maps, the robot actions and the next geometry/colour from a frozen dynamics model, and predicts the next frame's features. Each prediction is fed back into the history to predict the following frame, so one training example covers the next $H$ frames, where $H$ varies from 2 to 11 during training, each with its own loss.

First, freeze the trained autoencoder and use it to encode every frame of all 170 episodes. Save the latent maps in time order alongside the recorded robot actions. **One dynamics training example is a window within one episode.** Starting from eight observed maps and the recorded actions, the frozen geometry/colour dynamics model predicts the next frame's geometry and colour; the feature dynamics model reads the 8-frame history (all 16 channels), the actions, and that predicted next geometry/colour in its future slot alongside standard Gaussian noise $\mathcal{N}(0, 1)$ in the unknown feature channels, and predicts the next frame's eight feature channels. Both models feed their predictions back into the history (without re-normalising predicted latents to unit length) and predict again. At each step, the target is the latent map obtained by encoding the actual future frame. Only the feature dynamics model learns.

**Extra input: 9 noise levels, one per frame.** There is one number for each of the 8 history frames and one for the future slot. Each number tells the model how noisy that frame is.

- **Training:** each history frame gets Gaussian noise with its own standard deviation, drawn uniformly from $[0, 0.4]$, so the 8 levels differ, e.g. $[0.31, 0.05, \dots, 0.19]$. Meanwhile, the frozen geometry/colour model (`dyn_100pct`) reads **clean** geometry/colour history with conditioning $0.1$, not the $\mathcal{U}[0, 0.4]$ noised history fed to the feature model.
- **Validation:** no noise is added, but all 8 history levels are set to $0.1$, so the model treats the history as good but not perfect.

In both cases `CoarseDynamics3D` accepts a single scalar noise level per frame, so slot 9 passes conditioning `1` even though its 8 geometry/colour channels are clean predictions from `dyn_100pct` and only the 8 feature channels hold fresh $\mathcal{N}(0, 1)$ noise.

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

In W&B, plot `opt/max_ar` and `train/loss` in **separate panels** (they have incompatible scales on a single W&B Y-axis: `1..10` vs. `~1e-3..1e-1`; use dual Y-axes only in matplotlib figures), and read the loss trend within each `max_ar` bin against `epoch` on the bottom axis. The local `metrics.jsonl` records the same curves as `max_ar` and `train` for each `epoch`.

<details>
<summary>Initialisation &amp; optimisation details (Stage 2)</summary>

- **Warm start (`--init-expand`):** The geometry/colour dynamics model (`dyn_100pct`) stays frozen. The feature dynamics model starts as a copy of it, plus randomly initialised weights for the 8 new feature channels, and all its weights are then trained.

  **Why build it this way:**
  - *Frozen `dyn_100pct` + separate model:* Keeps geometry and colour rollouts untouched by construction (avoiding degradation or multi-task loss balancing on 153 episodes), and feeds `dyn_100pct`'s predicted next-frame geometry and colour into the future slot so the feature model already knows *where* the arm and objects will move instead of re-solving 3D physics from scratch.
  - *Copy and fine-tune all weights:* 153 training episodes (~17k frames) is small for training a 3D U-Net + temporal attention model from scratch. Copying `dyn_100pct` transfers its pretrained action conditioning and 3D motion tracking on day 1; unfreezing all copied weights lets the network repurpose those motion circuits to predict VINO feature latents rather than geometry/colour.

  ![Widening dyn_100pct to 16 channels via --init-expand](../autoencoder/init_expand_scheme.png)

  Each frame carries `8` geometry/colour channels + `8` action-embedding channels + `1` noise-level channel = `17` channels in `dyn_100pct`. Adding `8` feature channels brings each frame to **`25` channels**. The `CoarseDynamics3D` architecture itself is unchanged from upstream `dyn_100pct` — it already fed the 9 frames into two parallel entry points (one for 3D space, one for time), so only three layers change size (`expand_state` in `train_dynamics.py`):
  - **Spatial U-Net input (`enc0.0`):** stacks all **9 frames** (`f1…f8` history + `f9` future slot) along channels for 3D spatial convolutions and skip connections, widening from `9 × 17 = 153` to **`9 × 25 = 225`** input channels.
  - **Per-frame token input (`lat`):** keeps the 9 frames separate and projects **1 frame at a time** into a token for temporal attention, widening from `17` to **`25`** input channels.
  - **Next-frame output (`out`):** widens from `8` to **`16`** output channels (the original 8 geo/col channels keep copied weights, get zero loss gradient—though decoupled AdamW weight decay still decays those unused weights—and are discarded; the 8 new feature channels start from random weights and learn). Every other layer has the exact same shape and is copied verbatim.
- **Action normalisation:** Reuses `dyn_100pct`'s saved `action_mean` and `action_std` so both dynamics models see identical normalised actions.
- **Optimiser &amp; precision:** AdamW with constant `lr = 8e-5`, `weight_decay = 1e-4`, `bfloat16` autocast during forward passes (fp32 loss), gradient norm clipped at `10.0`, 150 epochs.
- **Checkpoint selection (`best.pth`):** Every epoch is validated at the final horizon (`val_max_ar = max(ar_schedule) = 10`, $H = 11$ frames) on the same fixed set of 160 validation windows, so all epochs are directly comparable and the checkpoint with the lowest object-weighted validation MSE (`latent_mse/feat_weighted`, using $w_c = 20$ on `obj_occ` and $w_c = 1$ elsewhere, pooled by total voxel weight $W_{i,h}$ per step and averaged over $H = 11$) is saved as `best.pth`.

</details>

### What happens after each dynamics epoch?

An epoch is 500 weight updates, one per batch of four training windows (see *4. One epoch* above). After each epoch, the trainer holds the new weights fixed and evaluates **160 validation windows** at the **final horizon** (`val_max_ar = max(ar_schedule) = 10`, $H = 11$ predicted frames), with a fixed RNG seed (`val_seed = seed`) for deterministic future-slot noise. The 160 windows are chosen once at startup, spread evenly across all **17 validation episodes** and evenly across each episode's valid start frames (so the same 160 rollouts of 11 future frames are scored after every epoch).

Because validation always uses the final horizon $H = 11$, `latent_mse/feat_weighted`, `latent_mse/feat`, `horizon/h11_moving`, and `latent_mse/persist_moving` stay directly comparable across all 150 epochs (even as the training curriculum `max_ar` grows from 1 to 10), and every epoch competes for `best.pth` (lowest `latent_mse/feat_weighted`).

### How to read the dynamics validation curves

Let $N=160$ be the number of windows and $C$ the number of voxels in the grid. For each future step $h$, define the unweighted error $E_h$ by averaging over every window, every voxel and all $k=8$ feature channels (`latent_mse/feat` uses equal weight across all voxels, while `latent_mse/feat_weighted` pools by $W_{i,h}$ with $w_c=20$ on `obj_occ` and $w_c=1$ elsewhere for `best.pth` selection).

$$
E_h=\frac{1}{N C k}\sum_{i=1}^{N}\sum_{c=1}^{C}
\lVert\hat z_{ihc}-z_{ihc}\rVert_2^2.
$$

- **`latent_mse/feat_weighted`** is the object-weighted average over all $H = 11$ predicted frames ($w_c = 20$ on `obj_occ`, $w_c = 1$ elsewhere, pooled by total voxel weight $W_{i,h}$) and serves as the `best.pth` selection criterion.
- **`latent_mse/feat`** is the unweighted whole-grid average over all predicted frames, $\displaystyle \frac{1}{H}\sum_{h=1}^{H} E_h$ (kept for backward compatibility with upstream 3DWS).
- **`horizon/h11_{moving,object}`** scores **only the last predicted frame ($h = 11$, 0.73 s at 15 Hz)** of every window, showing how accurate the model is eleven frames ahead after feeding back its previous ten predictions.
- **`latent_mse/persist_{moving,object}`** uses the same region average, replacing every $\hat z_{ihc}$ with $z_{i0c}$, the feature vector from the **last observed frame**. This baseline predicts that the scene will stay as it was. If copying the last observation gives a lower error, the learned forecast is doing worse on this metric than assuming nothing changes. Lower is better.

To see whether the model genuinely predicts motion rather than just preserving static background, validation also breaks metrics down across spatial voxel subsets using `obj_occ` saved in the exported `8 + k` latent `.h5` files alongside GT feature-occupied masks loaded from `PointFeatures` (since exported `.h5` files do not store a separate feature-occupancy mask):

- **`/all`**: every occupied voxel in the target future frame $t$.
- **`/moving`**: occupied voxels at frame $t$ that either were **empty** at the last observed frame $s_0$ (meaning the robot or object moved into them) **or** belong to the object mask (`obj_occ`) in frame $s_0$ or frame $t$.
- **`/static`**: all other occupied voxels at frame $t$ (mostly static scene/table voxels that stayed occupied).

Across these subsets, the learned forecast (`pred`) is compared against the copy-last-frame persistence baseline (`persist`), and—when decoding the predicted 8 feature channels (without re-normalising by default) through the frozen Stage-1 autoencoder (`best.pth`)—measured by raw and centred cosine similarity against the observed VINO features and the autoencoder ceiling (`ae_recon`).

</details>
