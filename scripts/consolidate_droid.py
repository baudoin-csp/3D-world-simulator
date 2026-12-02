"""Consolidate a dataset whose episodes sit in train/ and val/ (no packed/ folder), such as the DROID cup-in-bowl data.

scripts/consolidate_packed.py expects `<root>/packed/episode_<E>.hdf5`. The DROID data was packed by a later upstream
version and ships its episodes in `<root>/train/` and `<root>/val/` instead, with the side folders (sam3_masks/,
gripper_supervision/, robot_label_cache/, ...) next to them. This script runs the same per-episode conversion and writes
the layout this code base reads:

    <out>/packed/episode_<E>.hdf5          self-contained episodes (consolidate_packed.one)
    <out>/train/episode_<E>.hdf5 -> ../packed/...
    <out>/val/episode_<E>.hdf5   -> ../packed/...
    <out>/splits.json

Train with `--data-root <parent of out>` and the dataset name `<out>`'s folder name (droid_autolab_cup_in_bowl):

    python scripts/consolidate_droid.py --root $SCRATCH/darius_droid_autolab_cup_in_bowl \\
        --out $SCRATCH/data_e17/droid_autolab_cup_in_bowl --workers 8 --verify

Nothing in --root is changed. An episode already in --out is skipped, so the script can be re-run after an interruption.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consolidate_packed import one  # noqa: E402


def episodes(folder):
    files = sorted(Path(folder).glob("episode_*.hdf5"), key=lambda q: int(q.stem.split("_")[1]))
    return [(int(f.stem.split("_")[1]), f.resolve()) for f in files]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="dataset folder holding train/, val/ and the side folders")
    p.add_argument("--out", required=True, help="new dataset folder (packed/, train/, val/, splits.json)")
    p.add_argument("--splits", nargs="+", default=["train", "val"])
    p.add_argument("--episodes", nargs="+", type=int, default=None, help="only these episodes (for a quick test)")
    p.add_argument("--verify", action="store_true", help="compare every source array with the converted one, bit for bit")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    root, out = Path(a.root).resolve(), Path(a.out)
    assert root != out.resolve(), "--out is the source folder"
    (out / "packed").mkdir(parents=True, exist_ok=True)
    splits, jobs, seen = {}, [], {}
    for name in a.splits:
        eps = episodes(root / name)
        if a.episodes is not None:
            eps = [(e, f) for e, f in eps if e in set(a.episodes)]
        if not eps:
            raise SystemExit(f"no episodes in {root / name}")
        splits[name] = [e for e, _ in eps]
        for e, f in eps:
            if e in seen:
                raise SystemExit(f"episode {e} is in both {seen[e]} and {name}")
            seen[e] = name
            with h5py.File(f, "r") as h:
                assert int(h.attrs["episode"]) == e, f"{f}: attrs episode {h.attrs['episode']} != file name {e}"
            jobs.append((str(root), str(f), str(out / "packed" / f"episode_{e}.hdf5"), a.verify))
    print(f"{len(jobs)} episodes: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()), flush=True)
    present = [d for d in ("sam3_masks", "gripper_supervision/masks_halo6_surface", "robot_label_cache", "tactile_targets") if (root / d).is_dir()]
    print(f"side folders found: {present or 'none'}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, jobs) if a.workers > 1 else map(one, jobs):
            print(f"{r[0]}: {r[1]}" + (f"; {r[2]:.0f} -> {r[3]:.0f} MB, {r[4]:.0f} s" if len(r) > 4 else ""), flush=True)
    for name, eps in splits.items():
        (out / name).mkdir(exist_ok=True)
        for e in eps:
            dst = out / name / f"episode_{e}.hdf5"
            if not dst.is_symlink() and not dst.exists():
                os.symlink(f"../packed/episode_{e}.hdf5", dst)
    if a.episodes is None:
        (out / "splits.json").write_text(json.dumps(splits))
    print(f"done: {out}", flush=True)


if __name__ == "__main__":
    main()
