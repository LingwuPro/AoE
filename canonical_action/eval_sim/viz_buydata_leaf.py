"""Render EE-projection GIFs for buy_data leaves given EXPLICIT leaf dirs.

buy_data suppliers nest datasets far deeper than lerobot_data.find_tasks walks
(depth-1/2 only), e.g.
  bodeng/0616/星海图-R1/OpenloongData-2/xht-7/<task>/<hash>/meta/info.json
  xingzhi0630/part16/<hash>/lerobot/meta/info.json
So we build a TaskRef directly from a leaf dir (the parent of meta/) and reuse
calib_utils.choose_ext_calib + the standard pinhole projection.

STRICTLY READ-ONLY on source data. Output GIFs go under our out/viz_buydata/.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import av
import numpy as np
import pandas as pd
from PIL import Image

from canonical_action.data import lerobot_data as lr
from canonical_action.data import calib_utils as cu

OUT_DIR = "canonical_action/out/viz_buydata"


def _decode_frames(mp4: str, idxs: set[int], nmax: int) -> dict[int, np.ndarray]:
    """Decode only the frames whose index is in idxs (up to max(idxs))."""
    out = {}
    hi = max(idxs) if idxs else -1
    with av.open(mp4) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in idxs:
                out[i] = fr.to_ndarray(format="rgb24")
            if i >= hi:
                break
    return out


def _draw(img: np.ndarray, uv, color, r=2) -> None:
    H, W = img.shape[:2]
    if np.ndim(uv) == 1:
        uv = uv[None]
    for (u, v) in uv:
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        u, v = int(round(u)), int(round(v))
        if 0 <= u < W and 0 <= v < H:
            img[max(0, v - r):v + r + 1, max(0, u - r):u + r + 1] = color


def render_leaf(leaf: Path, tag: str, stride: int = 5, max_frames: int = 120,
                max_px: int = 480, fixed_ke=None, cam: str | None = None,
                pos_offset=None) -> None:
    task = lr.TaskRef(leaf.parent.name, leaf.name, leaf)
    if fixed_ke is not None:
        K, E = fixed_ke
        ext_full = f"observation.images.{cam}"
        suf, transform, in_frac = cam, "fixed_pnp", float("nan")
        pos_offset = np.zeros(3) if pos_offset is None else np.asarray(pos_offset, float)
    else:
        calib = cu.choose_ext_calib(task, stride=stride)
        if calib is None:
            print(f"[{tag}] no calib -> skip")
            return
        ext_full, K, E, transform, in_frac, pos_offset = calib
        suf = ext_full.split("observation.images.")[-1]
    files = lr.episode_parquets(task)
    if not files:
        print(f"[{tag}] no parquet -> skip")
        return
    pq = files[0]
    ep = os.path.basename(pq).replace(".parquet", "")
    chunk = Path(pq).parent.name
    mp4 = leaf / "videos" / chunk / ext_full / f"{ep}.mp4"
    if not mp4.exists():
        print(f"[{tag}] no video {mp4} -> skip")
        return

    cart = np.stack(pd.read_parquet(pq, columns=[lr.CARTESIAN_KEY])[lr.CARTESIAN_KEY].values).astype(np.float64)
    T = len(cart)
    n_arms = max(1, cart.shape[1] // 6)
    fstride = max(1, T // max_frames)
    idxs = list(range(0, T, fstride))

    # project full-res EE points for every sampled frame, per arm
    uv_arm = []  # uv_arm[a] = (len(idxs), 2)
    for a in range(n_arms):
        P = cart[idxs, a * 6:a * 6 + 3] + pos_offset
        uv, z = cu._project_all(K, E, P)
        uv_arm.append(uv)

    frames = _decode_frames(str(mp4), set(idxs), T)
    if not frames:
        print(f"[{tag}] decode 0 frames -> skip")
        return
    H, W = next(iter(frames.values())).shape[:2]
    ds = max(1, int(np.ceil(max(H, W) / max_px)))
    trail = [(255, 40, 40), (40, 120, 255)]     # per-arm trail color
    head = [(255, 255, 0), (0, 255, 255)]       # per-arm current-point color

    gif = []
    for j, t in enumerate(idxs):
        img = frames.get(t)
        if img is None:
            continue
        img = img.copy()
        for a in range(n_arms):
            _draw(img, uv_arm[a][:j + 1], trail[a % 2], r=1)   # accumulated path
            _draw(img, uv_arm[a][j], head[a % 2], r=3)         # current EE
        gif.append(img[::ds, ::ds])

    os.makedirs(OUT_DIR, exist_ok=True)
    outp = os.path.join(OUT_DIR, f"{tag}_{ep}.gif")
    imgs = [Image.fromarray(g) for g in gif]
    imgs[0].save(outp, save_all=True, append_images=imgs[1:], duration=80, loop=0)
    mb = os.path.getsize(outp) / 1e6
    print(f"[{tag}] cam={suf} in_frac={in_frac:.2f} arms={n_arms} T={T} "
          f"frames={len(gif)} ds={ds} {H}x{W} {mb:.1f}MB -> {outp}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--leaf", action="append", default=[],
                    help="leaf dir (parent of meta/). Repeatable. Format: tag=path")
    ap.add_argument("--xingzhi-reg", type=int, default=0,
                    help="also render the top-N PnP-calibrated buy_data/xingzhi datasets")
    ap.add_argument("--stride", type=int, default=5)
    args = ap.parse_args()
    for spec in args.leaf:
        tag, path = spec.split("=", 1)
        render_leaf(Path(path), tag, stride=args.stride)

    if args.xingzhi_reg > 0:
        from canonical_action.data import xingzhi_calib as xc
        reg = xc.load_registry()
        best = sorted(reg.items(), key=lambda kv: kv[1]["rms"])[:args.xingzhi_reg]
        for i, (dsid, r) in enumerate(best):
            render_leaf(Path(r["dir"]), f"xingzhi_pnp{i}_rms{r['rms']:.0f}",
                        fixed_ke=(r["K"], r["E"]), cam="head",
                        pos_offset=xc.KUAVO_SHOULDER_CENTER)
