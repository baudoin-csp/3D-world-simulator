"""Weights & Biases logging, optional.

Runs log to the project ``bcoispeau-ethz/feature-3dws`` on the CoreWeave-hosted W&B instance. Credentials and the host come
from the environment (``wandb login --host <host>`` once, or WANDB_API_KEY and WANDB_BASE_URL); nothing is stored in the
repository. Without the ``wandb`` package, or with ``--no-wandb`` / WANDB_MODE=disabled, every call is a no-op and the
scripts still write their metrics.jsonl.
"""
import uuid
import os
import subprocess
from pathlib import Path

ENTITY = "bcoispeau-ethz"
PROJECT = "feature-3dws"


def add_args(p):
    p.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", PROJECT))
    p.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY", ENTITY))
    p.add_argument("--wandb-name", default=None, help="run name (default: the output folder's name)")
    p.add_argument("--wandb-group", default=None, help="e.g. ref-check, control, feat-ae, dynamics, ablation")
    p.add_argument("--wandb-tags", nargs="*", default=[])
    p.add_argument("--no-wandb", action="store_true")


def git_commit():
    try:
        root = Path(__file__).resolve().parent
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


class Run:
    def __init__(self, a, config, out_dir, job_type):
        self.run = None
        if a.no_wandb or os.environ.get("WANDB_MODE") == "disabled":
            return
        try:
            import wandb
        except ImportError:
            print("[wandb] package not installed: logging to metrics.jsonl only", flush=True)
            return
        cfg = dict(config, git_commit=git_commit(), out_dir=str(out_dir))
        self.run = wandb.init(
            project=a.wandb_project,
            entity=a.wandb_entity,
            name=a.wandb_name or Path(out_dir).name,
            group=a.wandb_group,
            tags=a.wandb_tags,
            job_type=job_type,
            config=cfg,
            dir=str(out_dir),
            resume="allow",
            id=_run_id(out_dir),
        )

    def log(self, metrics, step=None):
        if self.run is not None:
            self.run.log(metrics, step=step)

    def summary(self, metrics):
        if self.run is not None:
            self.run.summary.update(metrics)

    def finish(self):
        if self.run is not None:
            self.run.finish()


def _run_id(out_dir):
    """One W&B run per output folder, so a resumed job keeps logging to the same run."""
    f = Path(out_dir) / "wandb_run_id.txt"
    if f.exists():
        return f.read_text().strip()
    import wandb

    rid = uuid.uuid4().hex[:8]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(rid)
    return rid
