"""Render a full-episode GIF projecting a labeled leaf's RECOVERED base->cam E onto its
head video, with the hand-labeled gripper pixels overlaid. Lets you SEE why a PnP fit is
good or bad: the projected EE (cross+circle) should track the real gripper every frame;
for 松灵 it tracks on some frames and drifts tens of px on others (the labels don't fit
any single camera pose -> low inlier fraction).

Reads recovered_E_<tag>.json (K,E,leaf,preset) + hand_labels.json (the clicked pts).
Output GIF -> canonical_action/out/viz_buydata/<tag>_recovered.gif. Read-only on source.

  python -m canonical_action.eval_sim.viz_buydata_recovered --tag songling_00042 songling_00153
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import av
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from canonical_action.data.buydata_pnp_solve import PRESETS

CALIB = "canonical_action/out/buydata_calib"
LABELS = os.path.join(CALIB, "hand_labels.json")
OUT_DIR = "canonical_action/out/viz_buydata"


def _decode(mp4, idxs, hi):
    out = {}
    with av.open(mp4) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in idxs:
                out[i] = fr.to_ndarray(format="rgb24")
            if i >= hi:
                break
    return out


def _proj(K, E, P):
    cam = (E @ np.c_[P, np.ones(len(P))].T)[:3]
    z = cam[2]
    uv = (K @ cam)[:2] / np.where(z > 1e-6, z, np.nan)
    return uv.T


def render(tag, e_tag=None, stride_frames=110, max_px=560):
    """Project leaf `tag`'s trajectory onto its video. If e_tag is given, use that OTHER
    leaf's recovered E/K instead of tag's own — a cross-projection test for whether one
    calibration covers multiple leaves (same physical camera)."""
    rec = json.load(open(os.path.join(CALIB, f"recovered_E_{tag}.json")))
    esrc = json.load(open(os.path.join(CALIB, f"recovered_E_{e_tag}.json"))) if e_tag else rec
    K = np.asarray(esrc["K_scaled"], float).reshape(3, 3)
    E = np.asarray(esrc["E_base2cam"], float).reshape(4, 4)
    leaf, cam, preset = rec["leaf"], rec["cam"], rec["preset"]
    frac = rec.get("inlier_frac", rec["n_inliers"] / max(1, rec["n_points"]))
    col, arm_xyz, off = PRESETS[preset]

    labels = json.load(open(LABELS)).get(tag, {}).get("pts", [])
    hand = {}                                   # frame -> {arm:(u,v)}
    for fi, arm, u, v in labels:
        hand.setdefault(fi, {})[arm] = (u, v)

    pq = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))[0]
    ep = os.path.basename(pq).replace(".parquet", "")
    chunk = os.path.basename(os.path.dirname(pq))
    st = np.stack(pd.read_parquet(pq, columns=[col])[col].values).astype(np.float64)
    T = len(st)
    mp4 = os.path.join(leaf, "videos", chunk, f"observation.images.{cam}", f"{ep}.mp4")

    fstride = max(1, T // stride_frames)
    idxs = list(range(0, T, fstride))
    labeled_idxs = sorted(hand)                 # always include the frames you clicked
    show = sorted(set(idxs) | set(labeled_idxs))

    # project both arms over shown frames
    uv_arm = {}
    for arm in ("L", "R"):
        P = np.stack([st[t, arm_xyz[arm]] + off for t in show])
        uv_arm[arm] = _proj(K, E, P)

    frames = _decode(mp4, set(show), max(show))
    if not frames:
        print(f"[{tag}] decode failed"); return
    H, W = next(iter(frames.values())).shape[:2]
    ds = max(1, int(np.ceil(max(H, W) / max_px)))
    colc = {"L": (0, 255, 0), "R": (255, 0, 255)}

    gif = []
    for j, t in enumerate(show):
        if t not in frames:
            continue
        im = Image.fromarray(frames[t]); d = ImageDraw.Draw(im)
        # trail up to now
        for arm in ("L", "R"):
            pts = [(uv_arm[arm][k][0], uv_arm[arm][k][1]) for k in range(j + 1)
                   if np.isfinite(uv_arm[arm][k][0])]
            if len(pts) >= 2:
                d.line(pts, fill=colc[arm], width=2)
            u, v = uv_arm[arm][j]
            if np.isfinite(u):
                d.line([(u - 16, v), (u + 16, v)], fill=(255, 255, 255), width=3)
                d.line([(u, v - 16), (u, v + 16)], fill=(255, 255, 255), width=3)
                d.ellipse([u - 10, v - 10, u + 10, v + 10], outline=colc[arm], width=4)
        # hand labels on this frame = big yellow dot + line to projection (error)
        for arm, (hu, hv) in hand.get(t, {}).items():
            d.ellipse([hu - 7, hv - 7, hu + 7, hv + 7], fill=(255, 255, 0))
            u, v = uv_arm[arm][j]
            if np.isfinite(u):
                d.line([(hu, hv), (u, v)], fill=(255, 255, 0), width=2)
        tagtxt = f"{tag}  rms={rec['rms_px']:.1f}px  inlier-frac={frac:.2f}  f{t}"
        if e_tag:
            tagtxt = f"{tag} projected with {e_tag}'s E  f{t}"
        d.rectangle([0, 0, 8 * len(tagtxt) + 8, 20], fill=(0, 0, 0))
        d.text((4, 4), tagtxt, fill=(0, 255, 255))
        gif.append(im.resize((W // ds, H // ds)))

    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = f"_projBY_{e_tag}" if e_tag else "_recovered"
    outp = os.path.join(OUT_DIR, f"{tag}{suffix}.gif")
    gif[0].save(outp, save_all=True, append_images=gif[1:], duration=90, loop=0)
    mb = os.path.getsize(outp) / 1e6
    print(f"[{tag}{'' if not e_tag else ' <-'+e_tag}] frames={len(gif)} {W}x{H} "
          f"{mb:.1f}MB -> {outp}")


def render_compare(tag, other_tag, stride_frames=110, max_px=560):
    """Overlay TWO projections on tag's video: tag's OWN recovered E (green/magenta) and
    `other_tag`'s recovered E (cyan/orange). If they coincide, one E covers both leaves."""
    rec = json.load(open(os.path.join(CALIB, f"recovered_E_{tag}.json")))
    o2 = json.load(open(os.path.join(CALIB, f"recovered_E_{other_tag}.json")))
    K1 = np.asarray(rec["K_scaled"], float).reshape(3, 3); E1 = np.asarray(rec["E_base2cam"], float).reshape(4, 4)
    K2 = np.asarray(o2["K_scaled"], float).reshape(3, 3);  E2 = np.asarray(o2["E_base2cam"], float).reshape(4, 4)
    leaf, cam, preset = rec["leaf"], rec["cam"], rec["preset"]
    col, arm_xyz, off = PRESETS[preset]
    pq = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))[0]
    ep = os.path.basename(pq).replace(".parquet", ""); chunk = os.path.basename(os.path.dirname(pq))
    st = np.stack(pd.read_parquet(pq, columns=[col])[col].values).astype(np.float64)
    T = len(st); mp4 = os.path.join(leaf, "videos", chunk, f"observation.images.{cam}", f"{ep}.mp4")
    show = list(range(0, T, max(1, T // stride_frames)))
    uv1 = {a: _proj(K1, E1, np.stack([st[t, arm_xyz[a]] + off for t in show])) for a in ("L", "R")}
    uv2 = {a: _proj(K2, E2, np.stack([st[t, arm_xyz[a]] + off for t in show])) for a in ("L", "R")}
    frames = _decode(mp4, set(show), max(show))
    if not frames:
        print(f"[{tag}] decode failed"); return
    H, W = next(iter(frames.values())).shape[:2]; ds = max(1, int(np.ceil(max(H, W) / max_px)))
    own = {"L": (0, 255, 0), "R": (255, 0, 255)}       # own E
    oth = {"L": (0, 200, 255), "R": (255, 150, 0)}     # other leaf's E
    gif = []
    for j, t in enumerate(show):
        if t not in frames:
            continue
        im = Image.fromarray(frames[t]); d = ImageDraw.Draw(im)
        for a in ("L", "R"):
            for uv, c in ((uv1, own[a]), (uv2, oth[a])):
                u, v = uv[a][j]
                if np.isfinite(u):
                    d.line([(u - 15, v), (u + 15, v)], fill=c, width=3)
                    d.line([(u, v - 15), (u, v + 15)], fill=c, width=3)
                    d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=c, width=3)
        txt = f"{tag}: OWN E=green/magenta  vs  {other_tag} E=cyan/orange   f{t}"
        d.rectangle([0, 0, 8 * len(txt) + 8, 20], fill=(0, 0, 0)); d.text((4, 4), txt, fill=(255, 255, 255))
        gif.append(im.resize((W // ds, H // ds)))
    os.makedirs(OUT_DIR, exist_ok=True)
    outp = os.path.join(OUT_DIR, f"{tag}_compareE_{other_tag}.gif")
    gif[0].save(outp, save_all=True, append_images=gif[1:], duration=90, loop=0)
    print(f"[{tag} vs {other_tag}] frames={len(gif)} {W}x{H} {os.path.getsize(outp)/1e6:.1f}MB -> {outp}")


def render_rig(rig_key, n=3, stride_frames=110, max_px=560):
    """Validate a rig's shared E: project it onto UNLABELED leaves of that rig. Picks n
    leaves not in hand_labels and renders each. If the projected EE tracks the gripper on
    leaves you never touched, the shared-E-per-rig assumption holds."""
    reg = json.load(open(os.path.join(CALIB, "rig_registry.json")))
    if rig_key not in reg:
        print(f"[{rig_key}] not in rig_registry ({list(reg)})"); return
    r = reg[rig_key]
    K = np.asarray(r["K"], float).reshape(3, 3); E = np.asarray(r["E"], float).reshape(4, 4)
    cam, preset = r["cam"], r["preset"]
    col, arm_xyz, off = PRESETS[preset]
    labeled_paths = {os.path.abspath(e["path"]) for e in json.load(open(LABELS)).values()}
    root, pat = r["supplier_root"], r["rig_pattern"]
    import re as _re
    leaves = [os.path.dirname(os.path.dirname(i))
              for i in glob.glob(os.path.join(root, "**", "meta", "info.json"), recursive=True)]
    cand = [l for l in leaves if _re.search(pat, l) and _re.search(pat, l).group(0) == r["rig"]
            and os.path.abspath(l) not in labeled_paths]
    cand = sorted(cand)[:: max(1, len(cand) // n)][:n]
    print(f"[{rig_key}] E from {r['source_leaf']} (frac={r['inlier_frac']:.2f}); "
          f"validating on {len(cand)} UNLABELED leaves")
    for k, leaf in enumerate(cand):
        pq = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))[0]
        ep = os.path.basename(pq).replace(".parquet", ""); chunk = os.path.basename(os.path.dirname(pq))
        st = np.stack(pd.read_parquet(pq, columns=[col])[col].values).astype(np.float64)
        T = len(st); mp4 = os.path.join(leaf, "videos", chunk, f"observation.images.{cam}", f"{ep}.mp4")
        show = list(range(0, T, max(1, T // stride_frames)))
        uv = {a: _proj(K, E, np.stack([st[t, arm_xyz[a]] + off for t in show])) for a in ("L", "R")}
        frames = _decode(mp4, set(show), max(show))
        if not frames:
            print(f"    leaf {os.path.basename(leaf)[:12]} decode fail"); continue
        H, W = next(iter(frames.values())).shape[:2]; ds = max(1, int(np.ceil(max(H, W) / max_px)))
        colc = {"L": (0, 255, 0), "R": (255, 0, 255)}
        gif = []
        for j, t in enumerate(show):
            if t not in frames:
                continue
            im = Image.fromarray(frames[t]); d = ImageDraw.Draw(im)
            for a in ("L", "R"):
                pts = [(uv[a][m][0], uv[a][m][1]) for m in range(j + 1) if np.isfinite(uv[a][m][0])]
                if len(pts) >= 2:
                    d.line(pts, fill=colc[a], width=2)
                u, v = uv[a][j]
                if np.isfinite(u):
                    d.line([(u - 16, v), (u + 16, v)], fill=(255, 255, 255), width=3)
                    d.line([(u, v - 16), (u, v + 16)], fill=(255, 255, 255), width=3)
                    d.ellipse([u - 10, v - 10, u + 10, v + 10], outline=colc[a], width=4)
            txt = f"{rig_key} shared-E on UNLABELED {os.path.basename(leaf)[:10]}  f{t}"
            d.rectangle([0, 0, 8 * len(txt) + 8, 20], fill=(0, 0, 0)); d.text((4, 4), txt, fill=(0, 255, 255))
            gif.append(im.resize((W // ds, H // ds)))
        outp = os.path.join(OUT_DIR, f"rigval_{rig_key.replace('/', '_')}_{k}_{os.path.basename(leaf)[:8]}.gif")
        os.makedirs(OUT_DIR, exist_ok=True)
        gif[0].save(outp, save_all=True, append_images=gif[1:], duration=90, loop=0)
        print(f"    -> {outp}  ({os.path.getsize(outp)/1e6:.1f}MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", nargs="+", default=[])
    ap.add_argument("--e-from", default=None,
                    help="use THIS leaf's recovered E to project each --tag (cross-proj test)")
    ap.add_argument("--compare-e", default=None,
                    help="draw BOTH the leaf's own E (green/magenta) AND this leaf's E "
                         "(cyan/orange) on the same video, to see if they diverge")
    ap.add_argument("--rig", nargs="*", default=None,
                    help="validate rig_registry keys on UNLABELED leaves of each rig")
    args = ap.parse_args()
    if args.rig is not None:
        keys = args.rig or list(json.load(open(os.path.join(CALIB, "rig_registry.json"))))
        for rk in keys:
            try:
                render_rig(rk)
            except Exception as ex:
                print(f"[{rk}] FAIL: {ex}")
        raise SystemExit
    for t in args.tag:
        try:
            if args.compare_e:
                render_compare(t, args.compare_e)
            else:
                render(t, e_tag=args.e_from)
        except Exception as ex:
            print(f"[{t}] FAIL: {ex}")
