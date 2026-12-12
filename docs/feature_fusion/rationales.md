### 1. Checking your understanding

1. **What `dyn_100pct` predicts and how it feeds into the next model:**
   - Its 8 channels are **4 geometry + 4 colour (RGB)** channels (not 8 colour/RGB).
   - At each step, the frozen `dyn_100pct` reads the 8-frame history of geometry/colour channels + actions and predicts the **next frame's** 8 geometry/colour channels.
   - That predicted next geometry/colour is placed into the **future slot (slot 9)** of the feature dynamics model alongside $\mathcal{N}(0, 1)$ noise in the 8 unknown feature channels, and is also appended to the rolling 8-frame history for future steps. So the feature model sees both the **8-frame history of all 16 channels** (geo/col + features) and the **predicted next frame's 8 geo/col channels**.
2. **Which layers are modified when copying `dyn_100pct`:**
   - Three layers are widened (`expand_state`), not two: **two input entry points** (`enc0.0` for the 3D spatial U-Net and `lat` for per-frame temporal-attention tokens) plus **one output layer** (`out`) — see [TRAINING.md](file:///Users/baudoincoispeau/Documents/ETHZ/MA3/MR/3D-world-simulator/docs/feature_fusion/TRAINING.md#L144-L147).
   - All other weights (and the original geo/col slices of those three layers) are copied verbatim from `dyn_100pct`; only the newly added slices for the 8 feature channels are randomly initialised.
3. **Training and unused outputs:**
   - You are right: **all weights** of the second model (including the copied ones) are trained end-to-end, with an object-weighted MSE loss applied **only to the 8 feature channels** (`cw = [0..0, 1..1]` in [train_feature_dynamics.py](file:///Users/baudoincoispeau/Documents/ETHZ/MA3/MR/3D-world-simulator/scripts/train_feature_dynamics.py#L203)).
   - Its first 8 output channels only exist because `CoarseDynamics3D` assumes `in_channels == out_channels == 16`; they receive zero gradient, are discarded (`f[:, :, 8:]`), and are never used or measured. (The `val/geo` and `val/col` values logged during validation measure the frozen `dyn_100pct`.)

---

### 2. Rationale: why construct it this way, and what are we checking?

This setup is a **no-fusion baseline** ([DESIGN.md](file:///Users/baudoincoispeau/Documents/ETHZ/MA3/MR/3D-world-simulator/docs/feature_fusion/DESIGN.md)): geometry/colour can inform features, while nothing flows back into geometry/colour.

#### What we actually want to check (the empirical question)
The experiment isolates and tests whether we can **attach and roll out 3D foundation-model features (VINO / Utonia) on top of the existing world model**:
- Can 768-D per-voxel features be compressed to $k=8$ latent channels and decoded back accurately?
- Given the history, robot actions, and predicted next geometry/colour, can a dynamics model **forecast how those 8-D semantic feature latents evolve over a 10-step rollout (0.67 s)**—and specifically beat simply copying the last observed frame on **moving voxels** (cup, gripper), rather than only preserving static background?

#### Why freeze `dyn_100pct` and use a *separate* feature dynamics model?
1. **Guarantees untouched geometry & colour by construction:** Retraining a single joint 16-channel dynamics model on only 153 episodes risks degrading the pretrained geometry/RGB simulator and forces tuning multi-task loss weights. Freezing `dyn_100pct` removes that risk completely so the experiment isolates feature forecasting alone.
2. **One-way conditioning ("geometry guides features"):** Running `dyn_100pct` first lets us feed its **predicted next-frame geometry and colour** into slot 9 of the feature model. The feature model already knows *where* the robot arm and cup will move at $t+1$, so its job is much better posed: transport and update the semantic features onto the predicted geometry instead of re-learning 3D physics from scratch.
3. **Clean reference for future fusion:** Establishing how well features can be predicted with no feedback into geometry/colour gives a baseline to compare against if we later fuse features back into geometry/RGB (e.g., to test whether semantic features improve geometry prediction).

#### Why warm-start from `dyn_100pct` and fine-tune *all* weights?
1. **Transferring 3D motion & action understanding on small data:** 153 episodes (~17k frames) is small for training a 3D U-Net + temporal attention model from scratch. `dyn_100pct` has already learned how robot actions move the arm and cup, how to read the 8 geo/col latent channels, and how to track 3D motion across an 8-frame history. Copying its weights gives the feature model that motion machinery immediately (converging in 150 epochs instead of 500).
2. **Why unfreeze all copied weights:** The copied backbone was trained to output *geometry and colour*, whereas it now needs to output *VINO feature latents*. Freezing the backbone would restrict adaptation to only the thin input/output layers; unfreezing all weights lets the network repurpose its pretrained spatial/temporal motion circuits specifically for propagating semantic features.
3. **Why not supervise or use geometry/RGB from this second model?** Because the frozen `dyn_100pct` already supplies the exact geometry/colour latents. Supervising geo/RGB on the second model would spend capacity and gradient budget re-learning outputs that are thrown away anyway.