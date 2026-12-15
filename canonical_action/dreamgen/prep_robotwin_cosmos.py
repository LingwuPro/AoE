"""Prepare RoboTwin (LeRobot v2 format) as Cosmos-Predict2 GR00T training data.

RoboTwin_av1_all/Clean/<task>/ is a LeRobot dataset per task: cam_high video (AV1,
640x480, 15fps) + meta/episodes.jsonl (per-episode language in tasks[0]). We mirror the
Cosmos benchmark_train layout used by prep_libero_cosmos.py:

    <out>/<name>/videos/<task>__demo<i>.mp4     (480x480 square, H.264)
    <out>/<name>/metas/<task>__demo<i>.txt      (language instruction)
    <out>/<name>/metadata.csv                   (video_filename,prompt)

then run scripts.get_t5_embeddings_from_groot_dataset to add t5_xxl/*.pickle.

cam_high is 640(W)x480(H); we CENTER-CROP the width to 480 (no distortion -> isotropic
pinhole K, matching the LIBERO recipe's square framing) rather than stretch-resize.
AV1 is decoded + re-encoded to H.264 (universally readable by the cosmos decord loader).

Run in the canonical_vla env (has PyAV). Usage:
    python -m canonical_action.dreamgen.prep_robotwin_cosmos \
        --root /path/to \
        --out DreamGen/cosmos-predict2/datasets/benchmark_train \
        --name robotwin_clean --max-demos 50 --size 480 --fps 16 --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import numpy as np

CAM = "observation.images.cam_high"


def _episode_captions(task_dir: str) -> dict[int, str]:
    """episode_index -> language (from meta/episodes.jsonl, tasks[0])."""
    caps = {}
    ej = os.path.join(task_dir, "meta", "episodes.jsonl")
    with open(ej) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            t = d.get("tasks") or [""]
            caps[int(d["episode_index"])] = (t[0] if t else "").strip()
    return caps


def _decode_crop(mp4_path: str, size: int) -> np.ndarray | None:
    """Decode a cam_high mp4 (AV1) -> (T, size, size, 3) uint8, center-cropping W->H then
    resizing to `size`. Returns None on failure."""
    try:
        cont = av.open(mp4_path)
        frames = []
        for fr in cont.decode(video=0):
            img = fr.to_ndarray(format="rgb24")            # (H, W, 3)
            h, w = img.shape[:2]
            s = min(h, w)
            y0 = (h - s) // 2; x0 = (w - s) // 2
            img = img[y0:y0 + s, x0:x0 + s]                 # center square crop
            frames.append(img)
        cont.close()
        if not frames:
            return None
        arr = np.stack(frames)                              # (T, s, s, 3)
        if arr.shape[1] != size:
            out = []
            for f in arr:
                fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")
                fr = fr.reformat(width=size, height=size, format="rgb24")
                out.append(fr.to_ndarray(format="rgb24"))
            arr = np.stack(out)
        return arr
    except Exception as e:
        print(f"[decode-fail] {mp4_path}: {e}")
        return None


def _write_h264(path: str, frames_u8: np.ndarray, fps: int):
    T, H, W = frames_u8.shape[:3]
    cont = av.open(path, mode="w")
    st = cont.add_stream("libx264", rate=fps)
    st.width, st.height = W, H
    st.pix_fmt = "yuv420p"
    st.options = {"crf": "18"}
    for f in frames_u8:
        fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")
        for pkt in st.encode(fr):
            cont.mux(pkt)
    for pkt in st.encode():
        cont.mux(pkt)
    cont.close()


def _one_episode(args_tuple):
    src_mp4, caption, out_mp4, out_txt, size, fps, min_frames = args_tuple
    if os.path.exists(out_mp4) and os.path.exists(out_txt):
        return ("skip", os.path.basename(out_mp4))
    arr = _decode_crop(src_mp4, size)
    if arr is None or len(arr) < min_frames:
        return ("short", os.path.basename(out_mp4))
    _write_h264(out_mp4, arr, fps)
    Path(out_txt).write_text(caption)
    return ("ok", os.path.basename(out_mp4), caption)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="RoboTwin Clean dir (has <task>/ LeRobot dirs)")
    ap.add_argument("--out", required=True, help="cosmos benchmark_train dir")
    ap.add_argument("--name", default="robotwin_clean", help="output dataset subdir name")
    ap.add_argument("--max-demos", type=int, default=50, help="episodes per task cap")
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--min-frames", type=int, default=93)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tasks", nargs="*", default=None, help="subset of task dir names (debug)")
    args = ap.parse_args()

    tasks = sorted(d for d in os.listdir(args.root)
                   if os.path.isdir(os.path.join(args.root, d)) and not d.startswith("."))
    if args.tasks:
        tasks = [t for t in tasks if t in set(args.tasks)]
    vid_dir = Path(args.out) / args.name / "videos"
    meta_dir = Path(args.out) / args.name / "metas"
    vid_dir.mkdir(parents=True, exist_ok=True); meta_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for task in tasks:
        tdir = os.path.join(args.root, task)
        caps = _episode_captions(tdir)
        vroot = os.path.join(tdir, "videos")
        for i in sorted(caps)[: args.max_demos]:
            chunk = i // 1000
            src = os.path.join(vroot, f"chunk-{chunk:03d}", CAM, f"episode_{i:06d}.mp4")
            if not os.path.exists(src):
                continue
            name = f"{task}__demo{i}"
            jobs.append((src, caps[i], str(vid_dir / f"{name}.mp4"),
                         str(meta_dir / f"{name}.txt"), args.size, args.fps, args.min_frames))
    print(f"[prep] {len(tasks)} tasks -> {len(jobs)} episode videos to build (workers={args.workers})")

    rows = ["video_filename,prompt"]
    n_ok = n_skip = n_short = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_one_episode, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs)):
            r = fut.result()
            if r[0] == "ok":
                n_ok += 1; rows.append(f"{r[1]},{r[2]}")
            elif r[0] == "skip":
                n_skip += 1
            else:
                n_short += 1
            if (k + 1) % 200 == 0:
                print(f"  {k+1}/{len(jobs)} done (ok={n_ok} skip={n_skip} short={n_short})")
    # rebuild metadata.csv from ALL existing txt (so re-runs stay complete)
    rows = ["video_filename,prompt"]
    for txt in sorted(meta_dir.glob("*.txt")):
        mp4 = txt.with_suffix(".mp4").name
        if (vid_dir / mp4).exists():
            rows.append(f"{mp4},{txt.read_text().strip()}")
    (Path(args.out) / args.name / "metadata.csv").write_text("\n".join(rows) + "\n")
    print(f"[done] ok={n_ok} skip(existing)={n_skip} short={n_short} | "
          f"metadata rows={len(rows)-1} -> {vid_dir.parent}")


if __name__ == "__main__":
    main()
