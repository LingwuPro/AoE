"""Verify the ABSUV (us,vs,ue,ve) labels that ACTUALLY enter the model.

Pulls real samples straight out of AlignedEpisodeStream with the same config the
absuv run trains on, then denormalizes the label's absolute uv onto the SAME
224x224 ext_start / ext_end frames the model receives (the stream already resized
them). If the labels are right, the start dot lands on the gripper in ext_start and
the end dot on the gripper in ext_end. A per-sample sheet + a printed numeric table.

Run (canonical_vla env, MAE cwd, one free GPU not needed -- CPU only):
  python -m canonical_action.data.verify_absuv_labels \
    --root <D>/DROID-all-aligned --num-samples 8 \
    --out canonical_action/out/run14_absuv_viz/_labelcheck
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .video_dataset_fast import AlignedEpisodeStream
from ..core import geometry as geo


def _denorm(un, vn, W, H):
    return geo._denorm_uv(float(un), float(vn), W, H)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, nargs="+")
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--norm-dir", default="canonical_action/out/norm_px_80")
    ap.add_argument("--index-cache", default="canonical_action/out/ep_index_cache")
    ap.add_argument("--unit-px", type=float, default=80.0)
    ap.add_argument("--z-scale-coef", type=float, default=1.0)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--max-episodes", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--img", type=int, default=224, help="model image size (square)")
    ap.add_argument("--out", default="canonical_action/out/run14_absuv_viz/_labelcheck")
    args = ap.parse_args()

    import cv2

    S = args.img
    ds = AlignedEpisodeStream(
        root=args.root, tasks=args.tasks, norm_dir=args.norm_dir,
        stride=args.stride, max_episodes_per_task=args.max_episodes,
        img_hw=(S, S), shuffle_buffer=64,
        index_cache=(args.index_cache or None),
        action_space="camera_pixel_absuv_dz",
        unit_px=args.unit_px, z_scale_coef=args.z_scale_coef,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    task_names = getattr(ds, "_task_names", [])

    print(f"{'#':>3} {'task':<22} "
          f"{'us':>7}{'vs':>7}{'ue':>7}{'ve':>7}   "
          f"{'us_px':>7}{'vs_px':>7}{'ue_px':>7}{'ve_px':>7}  {'ddx':>6}{'ddy':>6}")
    n = 0
    for s in ds:
        a = s["action"].squeeze(0).numpy()           # (12,) the LABEL fed to the model
        us, vs, ue, ve = a[0], a[1], a[2], a[3]
        # denorm onto the model's own SxS image (labels are W/H-normalized, so the
        # native->S resize is a pure stretch and the normalized coord is invariant).
        us_px, vs_px = _denorm(us, vs, S, S)
        ue_px, ve_px = _denorm(ue, ve, S, S)
        tid = int(s["task_id"])
        tname = task_names[tid] if tid < len(task_names) else f"task_{tid}"
        short = tname.split("__", 1)[1] if "__" in tname else tname

        # in-bounds sanity: a correct abs-uv label sits inside [-1,1] (in-frame filter)
        inb = all(-1.0001 <= v <= 1.0001 for v in (us, vs, ue, ve))
        flag = "" if inb else "  <-- OUT OF [-1,1]!"
        print(f"{n:>3} {short[:22]:<22} "
              f"{us:>7.3f}{vs:>7.3f}{ue:>7.3f}{ve:>7.3f}   "
              f"{us_px:>7.1f}{vs_px:>7.1f}{ue_px:>7.1f}{ve_px:>7.1f}  "
              f"{ue_px-us_px:>6.1f}{ve_px-vs_px:>6.1f}{flag}")

        def draw(img_u8, u, v, color, tag):
            im = cv2.cvtColor(img_u8.numpy(), cv2.COLOR_RGB2BGR).copy()
            cv2.circle(im, (int(round(u)), int(round(v))), 6, color, 2)
            cv2.drawMarker(im, (int(round(u)), int(round(v))), color,
                           cv2.MARKER_CROSS, 12, 1)
            cv2.putText(im, tag, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            return im

        # GREEN = start gripper on ext_start ; RED = end gripper on ext_end
        p_start = draw(s["ext_start"], us_px, vs_px, (0, 220, 0), f"{short[:18]} start (us,vs)")
        p_end = draw(s["ext_end"], ue_px, ve_px, (0, 0, 230), "end (ue,ve)")
        # also overlay BOTH on ext_end to read the derived pixel-delta (the trajectory)
        p_both = draw(s["ext_end"], ue_px, ve_px, (0, 0, 230), "end+start on ext_end")
        cv2.circle(p_both, (int(round(us_px)), int(round(vs_px))), 6, (0, 220, 0), 2)
        cv2.arrowedLine(p_both, (int(round(us_px)), int(round(vs_px))),
                        (int(round(ue_px)), int(round(ve_px))), (255, 255, 0), 1, tipLength=0.2)
        sheet = np.concatenate([p_start, p_end, p_both], axis=1)
        cv2.imwrite(str(out_dir / f"absuv_{n:03d}_{short[:18]}.png"), sheet)
        n += 1
        if n >= args.num_samples:
            break

    if n == 0:
        raise RuntimeError("no samples produced -- check root/tasks/calibration")
    print(f"\n[ok] wrote {n} label-check sheets -> {out_dir}")
    print("Read: GREEN circle = label's ABSOLUTE start uv on ext_start; "
          "RED = end uv on ext_end. Correct <=> each dot sits on the gripper.")


if __name__ == "__main__":
    main()
