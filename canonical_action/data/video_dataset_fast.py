"""RoboCOIN (start,end)->delta dataset — episode-batched, sequential video IO.

Video seek was the bottleneck: the dataset videos are mostly **AV1**-encoded, which
``decord`` cannot decode at all (it raises "cannot find video stream"), and even on
h264 a per-pair ``VideoReader`` + ``get_batch`` seeks for every frame. This rewrite
uses sequential access: decode each episode **once,
sequentially** with PyAV (AV1- and h264-capable), keeping only the keyframes we
need. On a 526-frame AV1 clip that is ~2900 fps (≈0.2 s/episode) vs. decord failing
outright — random seeks are replaced by one linear pass per episode.

Design: an ``IterableDataset`` whose unit of work is a whole EPISODE. Each worker
(and each DDP rank) is assigned a disjoint shard of episodes; for each episode it
decodes the needed frames + poses once, then yields every keyframe pair. A shuffle
buffer restores sample-level randomness.

Strictly READ-ONLY on the dataset root.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info

# CRITICAL: pin OpenCV to single-threaded. Each DataLoader worker that calls
# cv2.cvtColor/cv2.resize otherwise spins up an internal pool of nproc (=80) threads;
# with many workers x ranks that blows past RLIMIT_NPROC and OpenCV aborts the worker
# with "Can't spawn new thread: res = 11" (EAGAIN). DataLoader workers already give the
# parallelism, so cv2's own pool is pure oversubscription. Must run at import time,
# before any cv2 call in a worker.
try:
    import cv2 as _cv2
    _cv2.setNumThreads(0)
except Exception:
    pass

from ..core import geometry as geo
from ..core import normalize as nz
from . import lerobot_data as lr
from . import calib_utils as cu


CAM_HIGH = "observation.images.cam_high_rgb"

# Exterior / 3rd-person view candidates (shared by both arms), priority order.
# RoboCOIN: cam_high_rgb / cam_front_rgb / cam_high_left_rgb | DROID: ext1 |
# Agibot: head | Galaxea: head_rgb | RoboMIND: camera_front | LET: cam_h.
EXTERIOR_CANDIDATES = [
    "observation.images.cam_high_rgb",
    "observation.images.cam_front_rgb",
    "observation.images.cam_high_left_rgb",
    "observation.images.head",
    "observation.images.head_rgb",
    "observation.images.ext1",
    "observation.images.camera_front",
    "observation.images.cam_h",
]

# Per-arm wrist-camera candidates: index 0 = left/single arm, 1 = right arm.
WRIST_CANDIDATES = [
    [   # arm 0 (left, or the single arm)
        "observation.images.cam_left_wrist_rgb",
        "observation.images.cam_left_wrist_rgb_rgb",   # Cobot_Magic_C4 double-suffix
        "observation.images.camera_left_wrist",
        "observation.images.left_wrist_rgb",
        "observation.images.hand_left",
        "observation.images.wrist",                    # DROID single wrist
        "observation.images.cam_l",
    ],
    [   # arm 1 (right)
        "observation.images.cam_right_wrist_rgb",
        "observation.images.cam_right_wrist_rgb_rgb",
        "observation.images.camera_right_wrist",
        "observation.images.right_wrist_rgb",
        "observation.images.hand_right",
        "observation.images.cam_r",
    ],
]


def _video_path(task: lr.TaskRef, ep_index: int, cam: str = CAM_HIGH) -> str | None:
    hits = glob.glob(str(task.path / "videos" / "chunk-*" / cam / f"episode_{ep_index:06d}.mp4"))
    return hits[0] if hits else None


def _video_episode_set(task: lr.TaskRef, cam: str = CAM_HIGH) -> set[int]:
    """Episode indices that HAVE a video for ``cam``, found with ONE glob per task.

    The index build checks this for every episode; a per-episode glob (_video_path)
    over the full, un-capped dataset is 100,000s of directory scans on dolphinfs.
    One glob + a set membership test is ~3 orders of magnitude fewer FS ops.
    """
    out: set[int] = set()
    for p in glob.glob(str(task.path / "videos" / "chunk-*" / cam / "episode_*.mp4")):
        base = os.path.basename(p)
        try:
            out.add(int(base[len("episode_"):-len(".mp4")]))
        except ValueError:
            pass
    return out


def _resolve_cam(task: lr.TaskRef, candidates: list[str]) -> str | None:
    """Pick the first candidate camera that has a videos/ subdir for this task."""
    for cam in candidates:
        if glob.glob(str(task.path / "videos" / "chunk-*" / cam)):
            return cam
    return None


def _resolve_ext_calib(task: lr.TaskRef, ext_cam: str, stride: int,
                       max_eps: int = 8, max_pairs: int = 4000):
    """Resolve (K, E_eff, transform) for a task's exterior cam, or None.

    Decides the extrinsics/inverse_extrinsics ambiguity ONCE per task (固化), the
    same way build_camera_scale picks the transform that puts more EE points in
    front of the camera. Returns (K, E_world2cam_effective, transform_str).
    """
    cols = lr.exterior_calib_cols(task, ext_cam)
    if cols is None:
        return None
    k_col, e_col = cols
    files = lr.episode_parquets(task)[:max_eps]
    n_arms = max(1, lr.cartesian_width(task) // 6)
    best = None
    import pandas as pd
    direct_ok = inverse_ok = 0
    K = E = None
    pairs = 0
    for f in files:
        ke = lr.read_episode_KE(f, k_col, e_col)
        if ke is None:
            continue
        K, E = ke
        try:
            df = pd.read_parquet(f, columns=[lr.CARTESIAN_KEY])
        except Exception:
            continue
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        if len(cart) <= stride:
            continue
        idx = np.arange(0, len(cart) - stride, stride)
        for arm in range(n_arms):
            sl = slice(arm * 6, arm * 6 + 3)
            pts = cart[idx][:, sl]
            for transform, E_try in (("extrinsics", E), ("inverse_extrinsics", geo.se3_inverse(E))):
                z = (E_try @ np.concatenate([pts, np.ones((len(pts), 1))], axis=1).T).T[:, 2]
                ok = int(np.sum(z > 1e-4))
                if transform == "extrinsics":
                    direct_ok += ok
                else:
                    inverse_ok += ok
            pairs += len(idx)
        if pairs >= max_pairs:
            break
    if K is None:
        return None
    transform = "extrinsics" if direct_ok >= inverse_ok else "inverse_extrinsics"
    E_eff = geo.resolve_world2cam(E, transform)
    return K, E_eff, transform


def _resolve_arms(task: lr.TaskRef, ext_cam: str | None = None,
                  require_wrist: bool = True) -> tuple[str | None, list[tuple[int, str]]]:
    """Resolve (exterior_cam, [(arm_idx, wrist_cam), ...]) for a task.

    Each arm is trained separately: its action/state come from that arm's slice of
    the cartesian vector, and its images are the shared exterior view + that arm's
    own wrist camera. An arm with no resolvable wrist camera is dropped.

    ``ext_cam``: if given (e.g. the in-frame-best camera chosen by
    ``calib_utils.choose_ext_calib`` for camera_pixel_dz), use it instead of picking
    the first candidate by list order.

    ``require_wrist``: dual-arm (camera_pixel_absuv_dz_dual) uses NO wrist view, so it
    keeps every arm regardless of wrist availability (wrist_cam returned as "" then).
    """
    ext = ext_cam if ext_cam is not None else _resolve_cam(task, EXTERIOR_CANDIDATES)
    n_arms = max(1, lr.cartesian_width(task) // 6)
    arms: list[tuple[int, str]] = []
    for a in range(n_arms):
        cands = WRIST_CANDIDATES[a] if a < len(WRIST_CANDIDATES) else []
        wr = _resolve_cam(task, cands)
        if wr is not None:
            arms.append((a, wr))
        elif not require_wrist:
            arms.append((a, ""))          # no wrist needed in dual mode
    return ext, arms


def _frame_to_rgb(frame, cv2):
    """YUV->RGB without libav's swscale. The yuv420p/yuvj420p h264 frames in our data
    convert with cv2 (its own thread pool), which avoids libswscale's global scaling-graph
    init that fails with EAGAIN ("Resource temporarily unavailable") under many DataLoader
    workers -- the cause of the per-rank stall -> NCCL collective timeout. Non-420p frames
    fall back to a retried libav reformat."""
    fmt = getattr(frame.format, "name", "")
    if fmt in ("yuv420p", "yuvj420p"):
        yuv = frame.to_ndarray()                       # (H*3/2, W) I420 planar
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
    for _ in range(4):
        try:
            return frame.to_ndarray(format="rgb24")
        except (BlockingIOError, OSError, ValueError):
            import time as _t; _t.sleep(0.05)
    return frame.to_ndarray(format="rgb24")


def _pyav_decode_needed(path: str, need: set[int], hw: tuple[int, int]) -> dict[int, np.ndarray]:
    """Sequentially decode ``path`` once, returning {idx: (H,W,3) uint8} for idx in need.

    AV1- and h264-capable (PyAV/ffmpeg). One linear pass, stops after the last
    needed frame — far faster than seeking per frame, and unlike decord it actually
    decodes AV1.
    """
    import av
    import cv2
    cv2.setNumThreads(0)                               # belt-and-suspenders per worker

    H, W = hw
    out: dict[int, np.ndarray] = {}
    if not need:
        return out
    last = max(need)
    try:
        container = av.open(path)
    except Exception:
        return out                                     # unreadable file -> caller drops sample
    try:
        stream = container.streams.video[0]
        # DataLoader workers already give episode-level parallelism, so per-file
        # multi-threaded decode just oversubscribes threads. Keep single-threaded by
        # default now (the color conversion is done by cv2, not libav swscale).
        if os.environ.get("VIDEO_DECODE_THREADS", "1").lower() in ("1", "none", "single"):
            stream.thread_type = "NONE"
        else:
            stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i in need:
                try:
                    img = _frame_to_rgb(frame, cv2)
                except Exception:
                    continue                           # skip a bad frame, never raise
                if img.shape[0] != H or img.shape[1] != W:
                    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
                out[i] = img
            if i >= last:
                break
    except Exception:
        pass                                           # partial decode -> return what we have
    finally:
        container.close()
    return out


def _ep_index_of(parquet_path: str) -> int:
    return int(os.path.basename(parquet_path).split("_")[-1].split(".")[0])


def _to_hwc_u8(img: np.ndarray) -> torch.Tensor:
    # keep frames as uint8 HWC in the shuffle buffer; collate does CHW+float/255.
    return torch.from_numpy(np.ascontiguousarray(img))


def _sample_pairs(idx: np.ndarray, n_pairs: int, rng: random.Random,
                  ordered: bool = False) -> list[tuple[int, int]]:
    """Sample (i, j), i!=j, from in-frame frame indices.

    ``idx`` are absolute frame indices, already in-frame and ASCENDING.

    n_pairs <= 0  -> enumerate ALL C(m,2) distinct frame pairs of the episode (no
                     cap / no subsampling). With ``ordered`` this is every possible
                     start<end pair in the trajectory.
    n_pairs  > 0  -> if all unordered pairs fit under the cap, take them all; else
                     draw ``n_pairs`` random distinct unordered pairs.

    ordered=False (default, relative du/dv space): randomize each pair's direction so
        the model sees +/- deltas symmetrically (data augmentation).
    ordered=True (absuv / any space where the label encodes start vs end): ALWAYS
        emit (i, j) with i < j -- start strictly before end in time. No direction flip.
    """
    m = len(idx)
    if m < 2:
        return []
    take_all = n_pairs is None or n_pairs <= 0
    max_unordered = m * (m - 1) // 2
    if take_all or max_unordered <= n_pairs:
        # idx ascending + p<q  =>  idx[p] < idx[q], i.e. start-before-end (i<j).
        pairs = [(int(idx[p]), int(idx[q])) for p in range(m) for q in range(p + 1, m)]
        rng.shuffle(pairs)
        if ordered:
            return pairs                                   # keep i<j (temporal order)
        return [(b, a) if rng.random() < 0.5 else (a, b) for a, b in pairs]
    seen = set()
    out: list[tuple[int, int]] = []
    tries = 0
    while len(out) < n_pairs and tries < n_pairs * 8:
        tries += 1
        a = int(idx[rng.randrange(m)]); b = int(idx[rng.randrange(m)])
        if a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key in seen:
            continue
        seen.add(key)
        out.append(key if ordered else (a, b))             # ordered -> i<j (start<end)
    return out


class AlignedEpisodeStream(IterableDataset):
    """Episode-sharded stream of per-arm (exterior+wrist, start+end)->delta samples.

    Each yielded sample is for ONE arm and carries FOUR images — exterior{start,end}
    and that arm's wrist{start,end} — plus the arm-specific 10-d delta action and
    proprio state. A dual-arm episode therefore emits two independent sample streams
    (left/right), each tied to its own wrist camera (spec: "两个臂分开搞").
    """

    def __init__(
        self,
        root: str | list[str],
        tasks: list[str] | None = None,
        norm_dir: str = "canonical_action/out/norm",
        arm: int | None = None,
        stride: int = 5,
        max_episodes_per_task: int | None = 40,
        img_hw: tuple[int, int] = (224, 224),
        shuffle_buffer: int = 512,
        max_dp_norm: float = 8.0,
        scale_max_episodes: int = 8,
        mix_temp: float = 1.0,
        index_cache: str | None = None,
        seed: int = 0,
        action_space: str = "base_delta_m",
        unit_px: float = 80.0,
        z_scale_coef: float = 1.0,
        pairs_per_episode: int = 200,
        source_weights: dict[str, float] | None = None,
        batch_ratios: dict[str, float] | None = None,
    ):
        self.roots = [root] if isinstance(root, str) else list(root)
        self.only_arm = arm            # None = train every arm; int = that arm only
        self.stride = stride
        self.img_hw = img_hw
        self.shuffle_buffer = shuffle_buffer
        self.max_dp_norm = max_dp_norm
        self.scale_max_episodes = scale_max_episodes
        self.mix_temp = mix_temp        # dataset-mixing temperature: 1=proportional, 0=equal
        # per-source sampling DOWN-weight: {substring_of_root_basename: weight}. A dataset
        # whose ds_name contains a key is scaled by that weight in the per-epoch mix, so a
        # batch like xingzhi can be inserted at, e.g., 0.3 probability without dropping any
        # of its episodes. {} -> all sources weight 1.0.
        self.source_weights = dict(source_weights or {})
        # Per-source TARGET SAMPLE ratio (expected fraction of each *sample* in the
        # stream, hence in the average batch). Keys match a source the same way as
        # source_weights (first substring of the root-basename ds_name). Because each
        # dataset yields a different number of samples PER EPISODE (a long in-frame
        # AgiBot episode -> O(m^2) absuv pairs; a short DROID one -> few), a target
        # SAMPLE ratio is NOT the same as an episode ratio. We convert it at epoch time:
        #   episodes_d  ∝  ratio_d / samples_per_episode_d
        # so the realized sample mix converges to batch_ratios. {} -> disabled (fall back
        # to mix_temp/source_weights episode-count mixing). Ratios need not sum to 1; they
        # are normalized. A source present in the data but absent from the dict is dropped
        # (ratio 0) -- list every source you want to keep.
        self.batch_ratios = dict(batch_ratios or {})
        self._spe: dict[str, float] | None = None   # measured samples/episode per source
        self.seed = seed
        self.action_space = action_space   # base_delta_m | camera_pixel_dz | camera_pixel_absuv_dz[_dual]
        # all camera label spaces need the exterior K/E projection path
        self.camera_space = action_space in (
            "camera_pixel_dz", "camera_pixel_absuv_dz", "camera_pixel_absuv_dz_dual")
        # DUAL: one sample per exterior frame-pair carries BOTH arms (24-d action + a
        # per-arm mask + 18-d state) and uses NO wrist view. Single-arm tasks fill both
        # arm slots from their one arm (mask [1,1]); a dual task masks an arm out of
        # frame for a given pair. Other spaces keep the per-arm sample stream + wrist.
        self.dual = action_space == "camera_pixel_absuv_dz_dual"
        self.unit_px = unit_px
        self.z_scale_coef = z_scale_coef
        self.pairs_per_episode = pairs_per_episode
        self.norm_dir = Path(norm_dir)
        self.epoch = 0
        self._index_cache = index_cache
        self._tasks_filter = tasks
        self._max_ep = max_episodes_per_task

        # the episode list is built by globbing every episode's video path across all
        # tasks — minutes on a contended network FS. Cache it; later runs (incl. resume)
        # load in seconds.
        if self._load_index():
            self._precompute_spe()
            return

        all_tasks: list[lr.TaskRef] = []
        self._task_ds: dict[str, str] = {}   # task.name -> source dataset (root basename)
        self._xingzhi_reg: dict[str, dict] = {}   # task.name -> fixed-calib entry (xingzhi + buydata)
        for r in self.roots:
            rname = os.path.basename(str(r).rstrip("/"))
            if rname == "xingzhi":
                # xingzhi buy_data: only the hand-labeled + PnP-calibrated datasets are
                # usable (vendor extrinsics is wrong). Build TaskRefs straight from the
                # calib registry, each pointing at its <id>/lerobot dir, and remember the
                # fixed base->cam (K,E) for the projection branch.
                from . import xingzhi_calib as xz
                reg = xz.load_registry()
                for dsid, ent in reg.items():
                    t = lr.TaskRef("xingzhi", dsid, Path(ent["dir"]))
                    self._task_ds[t.name] = rname
                    # normalize to the buydata entry shape (cam + pos_off carried per entry)
                    self._xingzhi_reg[t.name] = {**ent, "cam": "head",
                                                 "pos_off": xz.KUAVO_SHOULDER_CENTER}
                    all_tasks.append(t)
                print(f"[xingzhi] registered {len(reg)} calibrated datasets", flush=True)
                continue
            from . import buydata_stream_calib as bdc
            if rname in bdc.KNOWN:
                # buy_data fixed-calib source (松灵 per-rig E / xingzhi0630 per-leaf E),
                # recovered by hand-label + PnP. Each entry carries its own (K,E), cam and
                # pos_off (松灵=0, xingzhi0630=kuavo shoulder) so projection matches solve.
                reg = bdc.load_source(rname)
                for name, ent in reg.items():
                    t = ent["taskref"]
                    self._task_ds[t.name] = rname
                    self._xingzhi_reg[t.name] = ent
                    all_tasks.append(t)
                print(f"[{rname}] registered {len(reg)} calibrated leaves", flush=True)
                continue
            for t in lr.find_tasks(r):
                self._task_ds[t.name] = rname
                all_tasks.append(t)
        if tasks:
            want = set(tasks)
            all_tasks = [t for t in all_tasks if f"{t.embodiment}/{t.task}" in want or t.task in want]
        self.tasks = all_tasks

        # per-task scale_s + the flat list of episode units, each carrying the
        # resolved exterior cam and the per-arm wrist cams.
        self.scale: dict[str, float] = {}
        self._ext_calib: dict[str, tuple | None] = {}  # task -> (K, E_eff, transform)
        self.episodes: list[tuple] = []
        kept_tasks: list[lr.TaskRef] = []
        for task in self.tasks:
            # camera_pixel_dz needs exterior K/E. Pick the in-frame-best exterior cam
            # and resolve the extrinsics DIRECTION + pos_offset ONCE per task. The K/E
            # VALUES are NOT frozen here: exterior extrinsics vary per episode (DROID/
            # AgiBot move the camera between sessions -> 100-200px error if frozen), so
            # they are read per-episode in _episode_samples. Tasks without usable K/E
            # are dropped.
            ext_calib = None
            ext_override = None
            if self.camera_space and task.name in self._xingzhi_reg:
                # fixed PnP base->cam (K,E) from hand-label calibration (xingzhi / 松灵 /
                # xingzhi0630). exterior cam + pos_off are carried per entry (松灵: head,
                # pos_off 0; kuavo sources: head, shoulder offset). NO vendor-E read, NO
                # kuavo hook (both wrong for these).
                ent = self._xingzhi_reg[task.name]
                ext_full = f"observation.images.{ent.get('cam', 'head')}"
                hw = (ent["H"], ent["W"])
                cols = lr.exterior_calib_cols(task, ext_full)   # only for column names; unused with fixed_ke
                ext_override = ext_full
                pos_off = np.asarray(ent.get("pos_off"), float)
                # 6-tuple: (cols, transform, hw, pos_offset, kuavo, fixed_ke)
                ext_calib = (cols or ("", ""), "fixed", hw, pos_off, False,
                             (ent["K"], ent["E"]))
            elif self.camera_space:
                cc = cu.choose_ext_calib(task, self.stride)
                if cc is None:
                    continue
                ext_full, K_scaled, E_eff, transform, in_frac, pos_offset = cc
                hw = cu.native_hw(task, ext_full)
                cols = lr.exterior_calib_cols(task, ext_full)
                if hw is None or cols is None:
                    continue
                ext_override = ext_full
                kuavo = cu.robot_is_kuavo(task.path)
                # per-episode read metadata: (k_col,e_col), direction, (H,W), offset, kuavo, fixed_ke
                ext_calib = (cols, transform, hw, pos_offset, kuavo, None)
            ext, arms = _resolve_arms(task, ext_override, require_wrist=not self.dual)
            if ext is None or not arms:
                continue
            if self.only_arm is not None:
                arms = [(a, w) for a, w in arms if a == self.only_arm]
                if not arms:
                    continue
            self.scale[task.name] = self._task_scale(task, self.scale_max_episodes)
            self._ext_calib[task.name] = ext_calib
            kept_tasks.append(task)
            ds_name = self._task_ds.get(task.name, "")
            files = lr.episode_parquets(task)
            # Keep ALL episodes in the index. The per-task cap (max_episodes_per_task)
            # is applied at SAMPLE time as a random per-epoch subset (see
            # _epoch_episode_order), NOT as a files[:cap] truncation -- truncating
            # permanently drops everything past the cap, biasing toward whatever the
            # first N episodes happen to be. One glob lists the episodes that have a
            # video (vs a per-episode glob over the now-uncapped set).
            avail = _video_episode_set(task, ext)
            for f in files:
                ep = _ep_index_of(f)
                if ep in avail:
                    self.episodes.append((task, f, ep, ext, arms, ds_name))
        self.tasks = kept_tasks

        # integer ids so batches carry no strings (accelerate can't gather str)
        self._task_names = [t.name for t in self.tasks]
        self._task_to_id = {n: i for i, n in enumerate(self._task_names)}
        self._approx_len = None
        self._save_index()
        self._precompute_spe()

    # ---- episode-index cache (skip the slow per-episode video globbing) --- #
    def _index_key(self) -> str:
        cfg = {
            "v": 6,                       # v6: index keeps ALL episodes (cap now at sample time)
            "roots": sorted(str(r) for r in self.roots),
            "tasks": sorted(self._tasks_filter) if self._tasks_filter else None,
            "stride": self.stride,
            "arm": self.only_arm,
            "norm_dir": str(self.norm_dir),
            "scale_max_ep": self.scale_max_episodes,
            "action_space": self.action_space,
            "unit_px": self.unit_px,
            "z_scale_coef": self.z_scale_coef,
        }
        return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]

    def _index_path(self) -> Path:
        return Path(self._index_cache) / f"epidx_{self._index_key()}.pkl"

    def _load_index(self) -> bool:
        if not self._index_cache or not self._index_path().is_file():
            return False
        try:
            with open(self._index_path(), "rb") as fh:
                d = pickle.load(fh)
            self.scale = d["scale"]
            self.episodes = d["episodes"]
            self.tasks = d["tasks"]
            self._task_names = d["task_names"]
            self._task_to_id = d["task_to_id"]
            self._ext_calib = d.get("ext_calib", {})
            self._approx_len = None
            print(f"[AlignedEpisodeStream] loaded episode index from cache "
                  f"({len(self.episodes)} episodes, {len(self.tasks)} tasks)", flush=True)
            return True
        except Exception:
            return False

    def _save_index(self) -> None:
        if not self._index_cache:
            return
        try:
            Path(self._index_cache).mkdir(parents=True, exist_ok=True)
            d = {"scale": self.scale, "episodes": self.episodes, "tasks": self.tasks,
                 "task_names": self._task_names, "task_to_id": self._task_to_id,
                 "ext_calib": self._ext_calib}
            # per-process tmp so concurrent ranks don't clobber each other's write;
            # os.replace is atomic and all ranks write identical content.
            tmp = self._index_path().with_suffix(f".tmp.{os.getpid()}")
            with open(tmp, "wb") as fh:
                pickle.dump(d, fh, protocol=4)
            os.replace(tmp, self._index_path())
        except Exception:
            pass

    # ---- per-task scale (prefer prebuilt json) ---------------------------- #
    def _task_scale(self, task: lr.TaskRef, max_ep: int | None) -> float:
        jp = self.norm_dir / f"{task.name}.json"
        if jp.exists():
            return float(json.loads(jp.read_text())["scale_s"])
        from ..core.pipeline import trajectory_deltas
        chunks = []
        for frames in lr.iter_task_arm_trajectories(task, max_episodes=max_ep):
            d, _ = trajectory_deltas(frames, self.stride)
            if len(d):
                chunks.append(d)
        return nz.source_scale(np.concatenate(chunks), q=0.5) if chunks else 1.0

    def set_epoch(self, e: int):
        self.epoch = e

    # ---- decode ONE episode -> per-arm sample dicts ----------------------- #
    def _episode_samples(self, task, parquet_path, ep_index, ext_cam, arms):
        if self.dual:
            yield from self._episode_samples_dual(task, parquet_path, ep_index, ext_cam, arms)
            return
        import pandas as pd
        df = pd.read_parquet(parquet_path, columns=[lr.CARTESIAN_KEY, lr.GRIPPER_KEY])
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        grip = None
        if lr.GRIPPER_KEY in df.columns:
            grip = np.stack(df[lr.GRIPPER_KEY].values).astype(np.float64)
        T = len(cart)
        if T < 2:
            return

        scale_s = self.scale[task.name]
        ext_calib = self._ext_calib.get(task.name) if self.camera_space else None
        rng = random.Random((self.seed + self.epoch) * 1_000_003 + ep_index)

        # Resolve THIS episode's own K/E once (exterior K/E is constant within an
        # episode but varies BETWEEN episodes). Frozen task-level K/E would offset the
        # projected EE by 100-200px on DROID/AgiBot and corrupt the (du,dv) label.
        ep_KE = None
        if ext_calib is not None:
            (k_col, e_col), transform, (H_nat, W_nat), pos_off, kuavo, fixed_ke = ext_calib
            ke = cu.episode_world2cam(parquet_path, k_col, e_col, H_nat, W_nat,
                                      kuavo=kuavo, transform=transform, fixed_ke=fixed_ke)
            if ke is None:
                return                                  # this episode lacks valid K/E
            K, E_eff = ke
            ep_KE = (K, E_eff, pos_off, H_nat, W_nat)

        for a, wr_cam in arms:
            sl = slice(a * 6, a * 6 + 6)
            # per-arm SE(3) poses for every frame
            Ts = [lr._decode_arm(cart[t, sl]) for t in range(T)]

            if ep_KE is not None:
                # camera_pixel_dz/absuv: project EVERY frame's EE, keep only IN-FRAME
                # frames (drop out-of-frame), then pair any two of them. The label is the
                # frame-to-frame delta, so we only need the per-frame projection here.
                K, E_eff, pos_off, H_nat, W_nat = ep_KE
                P = np.stack([Tf[:3, 3] for Tf in Ts]) + pos_off    # (T,3) world EE xyz (+kuavo shoulder)
                uv, z = cu._project_all(K, E_eff, P)
                in_frame = np.where((uv[:, 0] >= 0) & (uv[:, 0] < W_nat) &
                                    (uv[:, 1] >= 0) & (uv[:, 1] < H_nat) & (z > 1e-6))[0]
                if len(in_frame) < 2:
                    continue
                # sample (i, j) pairs. absuv encodes start vs end ABSOLUTELY, so the
                # pair must be temporally ordered (i<j, start-before-end) -- a flipped
                # direction would mislabel which endpoint is the start. relative du/dv
                # is direction-symmetric, so it keeps the +/- augmentation. With
                # pairs_per_episode<=0 EVERY in-frame frame pair is enumerated (no cap).
                ordered = self.action_space == "camera_pixel_absuv_dz"
                pairs = _sample_pairs(in_frame, self.pairs_per_episode, rng, ordered=ordered)
            else:
                # base_delta_m: keep the original fixed (t, t+stride) pairing
                ts0 = [t for t in range(0, T - self.stride, self.stride)]
                pairs = [(t, t + self.stride) for t in ts0]
            if not pairs:
                continue

            # decode exactly the frames these pairs touch (per arm: ext + this wrist)
            need = set()
            for i, j in pairs:
                need.add(i); need.add(j)
            ext_path = _video_path(task, ep_index, ext_cam)
            wr_path = _video_path(task, ep_index, wr_cam)
            if ext_path is None or wr_path is None:
                continue
            ext_f = _pyav_decode_needed(ext_path, need, self.img_hw)
            wr_f = _pyav_decode_needed(wr_path, need, self.img_hw)
            if not ext_f or not wr_f:
                continue

            for i, j in pairs:
                if not (i in ext_f and j in ext_f and i in wr_f and j in wr_f):
                    continue
                T0, T1 = Ts[i], Ts[j]
                g1 = float(grip[j, a]) if (grip is not None and grip.shape[1] > a) else 0.0
                if ep_KE is not None:
                    K, E_eff, pos_off, _H, _W = ep_KE
                    # add the kuavo shoulder offset to the EE translation so the
                    # projected (du,dv,dz) matches the pixel motion of the gripper.
                    if pos_off.any():
                        T0 = T0.copy(); T1 = T1.copy()
                        T0[:3, 3] = T0[:3, 3] + pos_off
                        T1[:3, 3] = T1[:3, 3] + pos_off
                    try:
                        if self.action_space == "camera_pixel_absuv_dz":
                            a_norm = geo.abs_pair_to_absuv_dz(
                                T0, T1, g1, K, E_eff, _H, _W,
                                self.unit_px, self.z_scale_coef)
                        else:
                            a_norm = geo.abs_pair_to_camera_delta(
                                T0, T1, g1, K, E_eff, self.unit_px, self.z_scale_coef)
                    except ValueError:
                        continue  # endpoint behind camera -> degenerate, drop
                else:
                    a_raw = geo.abs_pair_to_delta(T0, T1, g1)
                    a_norm = nz.self_normalize(a_raw, scale_s)
                # drop glitchy/discontinuity pairs whose normalized translation is
                # implausibly large (pose jumps, near-static degenerate scales). For
                # absuv the first 4 dims are bounded abs uv in [-1,1], not a delta, so
                # gate on the DERIVED pixel delta instead.
                if self.action_space == "camera_pixel_absuv_dz":
                    dudv = a_norm[2:4] - a_norm[0:2]      # (ue-us, ve-vs) in [-2,2] units
                    if np.linalg.norm(dudv) > self.max_dp_norm:
                        continue
                elif np.linalg.norm(a_norm[:3]) > self.max_dp_norm:
                    continue
                state = np.concatenate([geo.rot6d_encode(T0[:3, :3]), T0[:3, 3]])
                yield {
                    "ext_start": _to_hwc_u8(ext_f[i]),
                    "ext_end": _to_hwc_u8(ext_f[j]),
                    "wrist_start": _to_hwc_u8(wr_f[i]),
                    "wrist_end": _to_hwc_u8(wr_f[j]),
                    "frame_start": torch.tensor(i, dtype=torch.long),
                    "frame_end": torch.tensor(j, dtype=torch.long),
                    "state": torch.tensor(state, dtype=torch.float32),
                    "action": torch.tensor(a_norm, dtype=torch.float32).unsqueeze(0),
                    "scale": torch.tensor(scale_s, dtype=torch.float32),
                    "task_id": torch.tensor(self._task_to_id[task.name], dtype=torch.long),
                    "arm_id": torch.tensor(a, dtype=torch.long),
                }

    # ---- decode ONE episode -> DUAL-ARM per-frame-pair samples ------------- #
    def _episode_samples_dual(self, task, parquet_path, ep_index, ext_cam, arms):
        """One sample per exterior frame-pair, carrying BOTH arms.

        action = (2, 12) = [left absuv 12 | right absuv 12]; mask = (2,) per-arm
        supervision flag; state = (18,) = [left 9 | right 9]; NO wrist view.

        Single-arm task (len(arms)==1): that arm goes ONLY to the LEFT slot (slot 0),
        mask [1,0] -> only the left head learns from single-arm data; the right slot is
        zero/unsupervised. Dual task: arm0->slot0(left), arm1->slot1(right); an arm out
        of frame (or failing the motion gate) for a pair gets mask 0 and zero
        label/state. A pair is emitted iff >=1 arm is supervised.
        """
        import pandas as pd
        df = pd.read_parquet(parquet_path, columns=[lr.CARTESIAN_KEY, lr.GRIPPER_KEY])
        cart = np.stack(df[lr.CARTESIAN_KEY].values).astype(np.float64)
        grip = None
        if lr.GRIPPER_KEY in df.columns:
            grip = np.stack(df[lr.GRIPPER_KEY].values).astype(np.float64)
        T = len(cart)
        if T < 2:
            return

        ext_calib = self._ext_calib.get(task.name)
        if ext_calib is None:
            return                                          # dual needs the camera path
        rng = random.Random((self.seed + self.epoch) * 1_000_003 + ep_index)
        (k_col, e_col), transform, (H_nat, W_nat), pos_off, kuavo, fixed_ke = ext_calib
        ke = cu.episode_world2cam(parquet_path, k_col, e_col, H_nat, W_nat,
                                  kuavo=kuavo, transform=transform, fixed_ke=fixed_ke)
        if ke is None:
            return
        K, E_eff = ke
        single = len(arms) == 1

        # Per-arm: poses, in-frame set, and the candidate pair list. The two arms slot
        # into [left, right] by their cartesian arm index (a==0 -> left, else right).
        per_arm = {}                                        # slot -> dict(Ts,in_frame,grip_idx)
        for a, _wr in arms:
            sl = slice(a * 6, a * 6 + 6)
            Ts = [lr._decode_arm(cart[t, sl]) for t in range(T)]
            P = np.stack([Tf[:3, 3] for Tf in Ts]) + pos_off
            uv, z = cu._project_all(K, E_eff, P)
            inf = np.where((uv[:, 0] >= 0) & (uv[:, 0] < W_nat) &
                           (uv[:, 1] >= 0) & (uv[:, 1] < H_nat) & (z > 1e-6))[0]
            slot = 0 if (single or a == 0) else 1
            per_arm[slot] = dict(Ts=Ts, inf=set(inf.tolist()), arm=a)
        if not per_arm:
            return

        # union of each present arm's ordered in-frame pairs -> the pairs to render.
        pairset: set[tuple[int, int]] = set()
        for slot, d in per_arm.items():
            inf_sorted = np.array(sorted(d["inf"]))
            if len(inf_sorted) >= 2:
                pairset.update(_sample_pairs(inf_sorted, self.pairs_per_episode, rng, ordered=True))
        if not pairset:
            return
        pairs = list(pairset)

        need = set()
        for i, j in pairs:
            need.add(i); need.add(j)
        ext_path = _video_path(task, ep_index, ext_cam)
        if ext_path is None:
            return
        ext_f = _pyav_decode_needed(ext_path, need, self.img_hw)
        if not ext_f:
            return

        A12 = geo.ACTION_DIM_ABSUV                           # 12
        for i, j in pairs:
            if i not in ext_f or j not in ext_f:
                continue
            labels = np.zeros((2, A12), np.float32)
            states = np.zeros((2, 9), np.float32)
            mask = np.zeros(2, np.float32)
            for slot in (0, 1):
                src = per_arm.get(slot)
                if src is None:
                    continue                                # this slot's arm not present
                    # (single-arm data only has slot 0 -> right stays masked)
                if i not in src["inf"] or j not in src["inf"]:
                    continue                                # this arm out of frame here
                T0, T1 = src["Ts"][i], src["Ts"][j]
                a = src["arm"]
                g1 = float(grip[j, a]) if (grip is not None and grip.shape[1] > a) else 0.0
                if pos_off.any():
                    T0 = T0.copy(); T1 = T1.copy()
                    T0[:3, 3] = T0[:3, 3] + pos_off
                    T1[:3, 3] = T1[:3, 3] + pos_off
                try:
                    a_norm = geo.abs_pair_to_absuv_dz(
                        T0, T1, g1, K, E_eff, H_nat, W_nat, self.unit_px, self.z_scale_coef)
                except ValueError:
                    continue
                if np.linalg.norm(a_norm[2:4] - a_norm[0:2]) > self.max_dp_norm:
                    continue                                # motion gate -> leave mask 0
                labels[slot] = a_norm
                states[slot] = np.concatenate([geo.rot6d_encode(T0[:3, :3]), T0[:3, 3]])
                mask[slot] = 1.0
            if mask.sum() < 1.0:
                continue                                    # neither arm usable this pair
            yield {
                "ext_start": _to_hwc_u8(ext_f[i]),
                "ext_end": _to_hwc_u8(ext_f[j]),
                "frame_start": torch.tensor(i, dtype=torch.long),
                "frame_end": torch.tensor(j, dtype=torch.long),
                "state": torch.tensor(states.reshape(-1), dtype=torch.float32),   # (18,)
                "action": torch.tensor(labels, dtype=torch.float32),              # (2,12)
                "mask": torch.tensor(mask, dtype=torch.float32),                  # (2,)
                "scale": torch.tensor(self.scale[task.name], dtype=torch.float32),
                "task_id": torch.tensor(self._task_to_id[task.name], dtype=torch.long),
            }

    # ---- per-epoch episode order with dataset-mixing temperature ---------- #
    def _epoch_episode_order(self, rng: random.Random) -> list:
        """Resample episodes per dataset by temperature ``mix_temp`` so a huge
        dataset (e.g. AgiBot) doesn't drown a small one (e.g. LET).

        Per-dataset allocation prob ∝ count**mix_temp, normalized, times the total
        episode budget. mix_temp=1 -> proportional (no rebalancing); mix_temp=0 ->
        equal episodes per dataset; 0.5 -> sqrt (a balanced middle ground). Within a
        dataset we sample without replacement, or with replacement if its allocation
        exceeds its size (small datasets get oversampled).

        Two probabilistic (not destructive) stages, both resampled every epoch:
          (1) per-TASK cap: a task with more than max_episodes_per_task episodes
              contributes a RANDOM subset of that size this epoch (all episodes are
              reachable across epochs) -- replaces the old files[:cap] truncation.
          (2) per-SOURCE down-weight: a dataset matching source_weights is scaled in
              the mix, e.g. xingzhi at 0.3 -> inserted at ~0.3x sampling probability
              without dropping any of its data.
        """
        # (1) per-task probabilistic downsampling to the cap (random subset this epoch)
        cap = self._max_ep
        if cap:
            by_task: dict[str, list] = {}
            for e in self.episodes:
                by_task.setdefault(e[0].name, []).append(e)
            pooled: list = []
            for eps in by_task.values():
                pooled.extend(rng.sample(eps, cap) if len(eps) > cap else eps)
        else:
            pooled = list(self.episodes)

        groups: dict[str, list] = {}
        for e in pooled:
            groups.setdefault(e[5], []).append(e)

        # ---- per-source TARGET SAMPLE-ratio mixing (takes precedence) ---------- #
        # Allocate episodes so the realized SAMPLE mix matches batch_ratios. Episodes
        # of dataset d ∝ ratio_d / spe_d (spe = measured samples/episode), so a
        # high-yield source isn't over-represented just because each of its episodes
        # emits many pairs. Total episode budget is preserved (== len(pooled)).
        if self.batch_ratios:
            spe = self._samples_per_episode(groups)            # {ds_name: spe>0}
            total = sum(len(g) for g in groups.values())
            alloc_w = {}
            for d, g in groups.items():
                r = self._batch_ratio(d)
                alloc_w[d] = (r / spe[d]) if (r > 0 and spe.get(d, 0) > 0) else 0.0
            wsum = sum(alloc_w.values()) or 1.0
            out: list = []
            for d, g in groups.items():
                n_d = int(round(total * alloc_w[d] / wsum))
                if n_d <= 0:
                    continue
                if n_d <= len(g):
                    out.extend(rng.sample(g, n_d))
                else:                                          # oversample small sources
                    out.extend(g[rng.randrange(len(g))] for _ in range(n_d))
            rng.shuffle(out)
            return out

        if self.mix_temp == 1.0 and not self.source_weights:
            rng.shuffle(pooled)
            return pooled
        counts = {d: len(g) for d, g in groups.items()}
        total = sum(counts.values())
        # weight = count**mix_temp * source_weight(d); source_weight down-scales a source
        weights = {d: counts[d] ** self.mix_temp * self._source_weight(d) for d in counts}
        wsum = sum(weights.values()) or 1.0
        out: list = []
        for d, g in groups.items():
            n_d = int(round(total * weights[d] / wsum))
            if n_d <= 0:
                continue
            if n_d <= len(g):
                out.extend(rng.sample(g, n_d))
            else:
                out.extend(g[rng.randrange(len(g))] for _ in range(n_d))
        rng.shuffle(out)
        return out

    def _source_weight(self, ds_name: str) -> float:
        """Per-source sampling weight: first source_weights key contained in ds_name,
        else 1.0. Lets a whole batch (e.g. 'xingzhi') be down-sampled at once."""
        for key, w in self.source_weights.items():
            if key in ds_name:
                return float(w)
        return 1.0

    def _batch_ratio(self, ds_name: str) -> float:
        """Target SAMPLE ratio for ``ds_name``: first batch_ratios key contained in it,
        else 0.0 (a source not listed is excluded from the mix)."""
        for key, r in self.batch_ratios.items():
            if key in ds_name:
                return float(r)
        return 0.0

    def _spe_cache_path(self) -> Path | None:
        if not self._index_cache:
            return None
        return Path(self._index_cache) / f"spe_{self._index_key()}.json"

    def _precompute_spe(self) -> None:
        """Measure samples-per-episode ONCE in the main process (before the DataLoader
        forks workers), so every worker reads it from memory/disk instead of each
        re-probing (which would decode video N_workers times at startup). No-op unless
        batch_ratios is set."""
        if not self.batch_ratios or self._spe is not None:
            return
        groups: dict[str, list] = {}
        for e in self.episodes:
            groups.setdefault(e[5], []).append(e)
        self._spe = self._measure_spe(groups)

    def _samples_per_episode(self, groups: dict[str, list]) -> dict[str, float]:
        """Return measured samples/episode per source for the sources in ``groups``,
        using the precomputed/cached value when available."""
        if self._spe is not None and all(g in self._spe for g in groups):
            return {g: self._spe[g] for g in groups}
        self._spe = self._measure_spe(groups)
        return {g: self._spe[g] for g in groups}

    def _measure_spe(self, groups: dict[str, list]) -> dict[str, float]:
        """Mean #yielded-samples-per-episode for each source, used to turn a target
        SAMPLE ratio into an EPISODE allocation. Measured by actually streaming a few
        episodes per source through the real sample path, so it reflects in-frame
        filtering, max_dp gating, per-arm doubling and -- for absuv -- the pairwise
        enumeration at the run's own ``pairs_per_episode``. Cached to disk keyed on the
        same config hash as the index, so resumes don't re-probe. Probe episodes are
        drawn deterministically."""
        cache = self._spe_cache_path()
        if cache is not None and cache.is_file():
            try:
                d = json.loads(cache.read_text())
                if all(g in d and d[g] > 0 for g in groups):   # all current sources covered
                    return {g: float(d[g]) for g in groups}
            except Exception:
                pass

        probe_eps = int(os.environ.get("SPE_PROBE_EPISODES", "12"))
        prng = random.Random(self.seed * 7919 + 13)
        spe: dict[str, float] = {}
        for d, g in groups.items():
            sample_eps = g if len(g) <= probe_eps else prng.sample(g, probe_eps)
            n_samples = n_eps = 0
            for task, pq, ep, ext_cam, arms, _ds in sample_eps:
                try:
                    c = sum(1 for _ in self._episode_samples(task, pq, ep, ext_cam, arms))
                except Exception:
                    c = 0
                n_samples += c
                n_eps += 1
            spe[d] = (n_samples / n_eps) if n_eps and n_samples else 1.0
            print(f"[batch_ratios] spe[{d}]={spe[d]:.1f} samples/episode "
                  f"(probed {n_eps} eps)", flush=True)

        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_suffix(f".tmp.{os.getpid()}")
                tmp.write_text(json.dumps(spe))
                os.replace(tmp, cache)
            except Exception:
                pass
        return spe

    # ---- iterate: shard episodes across (rank, worker), shuffle samples --- #
    def __iter__(self):
        # DDP rank sharding
        rank, world = 0, 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            world = torch.distributed.get_world_size()
        wi = get_worker_info()
        wid, nworkers = (wi.id, wi.num_workers) if wi else (0, 1)

        # Advance the epoch every pass so the per-task random subset (and the
        # per-episode pair sampling, which is also keyed on self.epoch) is REDRAWN each
        # time the loader is re-iterated -- otherwise the "random 2000 of N" would be
        # frozen and degenerate back into a fixed subset (set_epoch is never called with
        # persistent_workers). Every (rank, worker) re-enters __iter__ in lockstep, so
        # they stay on the same epoch -> identical global order -> disjoint shards.
        self.epoch += 1
        rng = random.Random(self.seed + self.epoch)
        eps = self._epoch_episode_order(rng)
        # disjoint shard for this (rank, worker)
        shard = eps[rank::world]
        shard = shard[wid::nworkers]

        buf = []
        bufsz = max(1, self.shuffle_buffer)
        # start emitting once the buffer is partially filled so the GPU is fed
        # quickly (don't wait to decode the whole shard before the first yield).
        fill = max(1, bufsz // 2)
        for task, pq, ep, ext_cam, arms, _ds in shard:
            try:
                for s in self._episode_samples(task, pq, ep, ext_cam, arms):
                    buf.append(s)
                    if len(buf) >= fill:
                        j = rng.randrange(len(buf))
                        yield buf[j]
                        buf[j] = buf[-1]
                        buf.pop()
            except Exception:
                continue  # skip a corrupt episode rather than crash training
        rng.shuffle(buf)
        for s in buf:
            yield s


def collate(batch):
    # image views present depend on the space: dual-arm carries only the 2 exterior
    # views (no wrist) + a per-arm mask; others carry the 4 ext/wrist views + arm_id.
    keys_img = [k for k in ("ext_start", "ext_end", "wrist_start", "wrist_end")
                if k in batch[0]]
    out = {k: torch.stack([b[k] for b in batch]).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
           for k in keys_img}
    out["state"] = torch.stack([b["state"] for b in batch])
    out["action"] = torch.stack([b["action"] for b in batch])
    out["scale"] = torch.stack([b["scale"] for b in batch])
    out["task_id"] = torch.stack([b["task_id"] for b in batch])
    for opt in ("arm_id", "mask"):
        if opt in batch[0]:
            out[opt] = torch.stack([b[opt] for b in batch])
    return out
