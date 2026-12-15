"""Verify the REALIZED per-source sample mix of AlignedEpisodeStream.

Drains a few thousand samples through the SAME stream + DataLoader the trainer uses,
maps each sample's task_id -> source dataset, and prints the realized fraction per
source next to the --batch-ratios target. Use it to confirm the downsampling strategy
actually delivers the requested batch composition before/after a (re)launch.

Run (canonical_vla env, MAE cwd):
  python -m canonical_action.data.verify_batch_ratios \
    --root <D>/DROID-all-aligned <D>/AgibotWorld-Beta-all <D>/LET-all-aligned \
    --action-space camera_pixel_absuv_dz --pairs-per-episode 0 \
    --batch-ratios AgibotWorld=0.5,DROID=0.25,LET=0.25 \
    --batch 64 --samples 4000
"""

from __future__ import annotations

import argparse
from collections import Counter

from torch.utils.data import DataLoader

from .video_dataset_fast import AlignedEpisodeStream, collate


def _parse(s: str) -> dict:
    out = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        k, _, v = part.partition("=")
        out[k.strip()] = float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, nargs="+")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--norm-dir", default="canonical_action/out/norm_px_80")
    ap.add_argument("--index-cache", default="canonical_action/out/ep_index_cache")
    ap.add_argument("--action-space", default="camera_pixel_absuv_dz")
    ap.add_argument("--unit-px", type=float, default=80.0)
    ap.add_argument("--z-scale-coef", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-episodes", type=int, default=2000)
    ap.add_argument("--pairs-per-episode", type=int, default=0)
    ap.add_argument("--mix-temp", type=float, default=1.0)
    ap.add_argument("--source-weights", default="")
    ap.add_argument("--batch-ratios", default="")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=4000, help="how many to tally")
    args = ap.parse_args()

    ds = AlignedEpisodeStream(
        root=args.root, tasks=args.tasks, norm_dir=args.norm_dir, stride=args.stride,
        max_episodes_per_task=args.max_episodes, shuffle_buffer=256,
        index_cache=(args.index_cache or None), action_space=args.action_space,
        unit_px=args.unit_px, z_scale_coef=args.z_scale_coef,
        pairs_per_episode=args.pairs_per_episode, mix_temp=args.mix_temp,
        source_weights=_parse(args.source_weights),
        batch_ratios=_parse(args.batch_ratios),
    )
    # task_id -> source ds_name. Derive from the episode list (each tuple carries
    # (task, pq, ep, ext, arms, ds_name)), which is always present incl. cache-load.
    id2src = {}
    for task, _pq, _ep, _ext, _arms, ds_name in ds.episodes:
        tid = ds._task_to_id.get(task.name)
        if tid is not None:
            id2src[tid] = ds_name

    dl = DataLoader(ds, batch_size=args.batch, num_workers=args.workers,
                    collate_fn=collate, persistent_workers=args.workers > 0,
                    prefetch_factor=4 if args.workers > 0 else None)

    cnt: Counter = Counter()
    seen = 0
    for batch in dl:
        for tid in batch["task_id"].tolist():
            cnt[id2src.get(int(tid), "?")] += 1
            seen += 1
        if seen >= args.samples:
            break

    target = _parse(args.batch_ratios)
    tsum = sum(target.values()) or 1.0

    def tgt_for(src):
        for k, r in target.items():
            if k in src:
                return r / tsum
        return 0.0

    print(f"\n=== realized per-source SAMPLE mix over {seen} samples "
          f"(batch={args.batch}, workers={args.workers}) ===")
    print(f"{'source':<28}{'realized':>10}{'target':>10}{'delta':>9}")
    for src, n in sorted(cnt.items(), key=lambda kv: -kv[1]):
        frac = n / seen
        tg = tgt_for(src)
        print(f"{src:<28}{frac*100:>9.1f}%{tg*100:>9.1f}%{(frac-tg)*100:>+8.1f}%")
    if not target:
        print("(no --batch-ratios given: this is the mix_temp/source_weights baseline)")


if __name__ == "__main__":
    main()
