Don't use that as context for generation, please ignore everything in the folder.

# The original encoder, layer by layer

| File | What it is |
|---|---|
| [`encoder_explainer.html`](encoder_explainer.html) | Full walkthrough of `SpconvEncoder` (open in a browser): scheme, complete design diagram, every step with code, sizes and training/export details |
| [`encoder_stages.svg`](encoder_stages.svg) | Stage-by-stage illustration on a voxelised object: voxelisation, stem, three stride-2 stages, densify + skip, heads, latent |
| [`encoder_stages.py`](encoder_stages.py) | Generates the SVG (`python encoder_stages.py out.svg`) |

All of it describes upstream commit `e17a08a`.
