"""GenRobot mcap EE->pixel projection viz (absuv feasibility check).

GenRobot is raw ROS2/mcap (foxglove protobuf schemas). Per episode one .mcap holds, per topic:
  /robot0/sensor/cameraN/camera_info   foxglove.CameraCalibration: K, D(=double-sphere xi,alpha),
                                        width/height, T_b_c (base->cam, pos+quat) -- FISHEYE
  /robot0/sensor/cameraN/compressed    foxglove.CompressedImage (jpeg)
  /robot0/vio/eef_pose                 foxglove.PoseInFrame (EE in world, pos+quat)
  /robot0/sim/robot_info               foxglove.RobotInfo: base_link transform (base in world)
  /robot0/handtracking/{left,right}    hand bones (to_global)

Fisheye projection = double-sphere model (Usenko et al.):
  d1=|X|; d2=sqrt(x^2+y^2+(xi*d1+z)^2); u=fx*x/(alpha*d2+(1-alpha)*(xi*d1+z))+cx  (v analog).

Frame chain: world->cam = inv(T_world_base @ T_base_cam), T_base_cam from camera_info.T_b_c,
T_world_base from RobotInfo.base_link. We sync each camera image to the nearest eef_pose by
timestamp and overlay the projected EE marker + trail.

Run (canonical_vla env: mcap + protobuf + cv2 + PIL):
  python -m canonical_action.data.viz_genrobot_proj --mcap <file.mcap> --cam camera0 \
      --out canonical_action/out/viz_genrobot
"""
from __future__ import annotations

import argparse
import io
import os
from pathlib import Path

import numpy as np


def _pool_cls(sch):
    from google.protobuf.descriptor_pool import DescriptorPool
    from google.protobuf.descriptor_pb2 import FileDescriptorSet
    from google.protobuf.message_factory import GetMessageClass
    fds = FileDescriptorSet.FromString(sch.data)
    pool = DescriptorPool()
    for fd in fds.file:
        try:
            pool.Add(fd)
        except Exception:
            pass
    return GetMessageClass(pool.FindMessageTypeByName(sch.name))


def _quatR(q):
    x, y, z, w = q
    n = np.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], np.float64)


def _T(pos, quat):
    T = np.eye(4); T[:3, :3] = _quatR(quat); T[:3, 3] = pos
    return T


def _ds_project(pc, fx, fy, cx, cy, xi, alpha):
    x, y, z = pc
    d1 = np.linalg.norm(pc)
    d2 = np.sqrt(x * x + y * y + (xi * d1 + z) ** 2)
    den = alpha * d2 + (1 - alpha) * (xi * d1 + z)
    if den <= 1e-6:
        return None
    return (fx * x / den + cx, fy * y / den + cy)


def _decode_h264(packets):
    """packets: list of (ts, bytes) in stream order (each = one h264 access unit). Returns
    list of (ts, rgb ndarray) via PyAV. Frames come out in decode order; we pair them with
    the input ts in order (GenRobot streams are I/P only, no reordering surprises for viz)."""
    import av
    ctx = av.CodecContext.create("h264", "r")
    out = []
    ts_q = [ts for ts, _ in packets]
    fi = 0
    for ts, data in packets:
        try:
            for pkt in ctx.parse(data):
                for fr in ctx.decode(pkt):
                    t = ts_q[fi] if fi < len(ts_q) else ts
                    out.append((t, fr.to_ndarray(format="rgb24"))); fi += 1
        except Exception:
            pass
    # flush
    try:
        for fr in ctx.decode(None):
            t = ts_q[fi] if fi < len(ts_q) else ts_q[-1]
            out.append((t, fr.to_ndarray(format="rgb24"))); fi += 1
    except Exception:
        pass
    return out


def render(mcap_path, cam, out_dir, fps, max_frames, max_width=640, invert=True, track="eef", flip=False):
    from mcap.reader import make_reader
    from PIL import Image, ImageDraw
    info_topic = f"/robot0/sensor/{cam}/camera_info"
    img_topic = f"/robot0/sensor/{cam}/compressed"
    hand_topic = "/robot0/handtracking/" + ("right" if track == "hand_right" else "left")
    track_topic = hand_topic if track.startswith("hand") else "/robot0/vio/eef_pose"
    calib = None; base = None
    eef = []          # (ts, pos, quat)  -- the tracked 3D point (eef OR hand wrist)
    imgs = []         # (ts, jpeg bytes)
    with open(mcap_path, "rb") as f:
        r = make_reader(f)
        cls_cache = {}
        for sch, ch, msg in r.iter_messages(topics=[info_topic, img_topic,
                                                     track_topic, "/robot0/sim/robot_info"]):
            if sch.name not in cls_cache:
                cls_cache[sch.name] = _pool_cls(sch)
            m = cls_cache[sch.name](); m.ParseFromString(msg.data)
            if ch.topic == info_topic and calib is None:
                calib = m
            elif ch.topic == "/robot0/sim/robot_info" and base is None:
                base = m
            elif ch.topic == track_topic:
                if track.startswith("hand"):
                    b = m.bone_data[0].to_global        # wrist bone in "global" frame
                    p = b.position; o = b.orientation
                else:
                    p = m.pose.position; o = m.pose.orientation
                eef.append((msg.log_time, np.array([p.x, p.y, p.z]),
                            np.array([o.x, o.y, o.z, o.w])))
            elif ch.topic == img_topic:
                imgs.append((msg.log_time, m.data))
    if calib is None or not imgs or not eef:
        print(f"[skip] {mcap_path}: missing calib/img/eef"); return None
    K = np.array(calib.K).reshape(3, 3)
    # CameraCalibration.D for the double-sphere model = [fx, fy, cx, cy, xi, alpha]; the two
    # distortion params are the LAST two (NOT D[0:2] which are just fx,fy).
    D = list(calib.D)
    xi, alpha = (D[4], D[5]) if len(D) >= 6 else (0.0, 0.5)
    Tbc = list(calib.T_b_c)
    T_base_cam = _T(Tbc[:3], Tbc[3:7])
    # base in world
    if base is not None and base.base_link.transform.position is not None:
        bp = base.base_link.transform.position; bo = base.base_link.transform.orientation
        T_world_base = _T([bp.x, bp.y, bp.z], [bo.x, bo.y, bo.z, bo.w])
    else:
        T_world_base = np.eye(4)
    T_world_cam = T_world_base @ T_base_cam
    world2cam = np.linalg.inv(T_world_cam) if invert else T_world_cam
    W, H = calib.width, calib.height
    # sort eef by ts for nearest lookup
    eef.sort(key=lambda e: e[0]); ets = np.array([e[0] for e in eef])
    imgs.sort(key=lambda e: e[0])
    # h264 stream -> RGB frames (PyAV); imgs is list of (ts, access-unit bytes)
    dec = _decode_h264(imgs)
    if not dec:
        print(f"[skip] {mcap_path}: h264 decode yielded 0 frames"); return None
    n = min(len(dec), max_frames) if max_frames else len(dec)
    sel = np.linspace(0, len(dec) - 1, n).round().astype(int)

    frames_out = []
    trail = []
    inframe = 0
    for idx in sel:
        ts, arr = dec[idx]
        vh, vw = arr.shape[:2]
        sx, sy = vw / W, vh / H
        # nearest eef by ts
        j = int(np.argmin(np.abs(ets - ts)))
        pos = eef[j][1]
        pc = (world2cam @ np.array([*pos, 1.0]))[:3]
        if flip:                                       # rotate 180 deg about the optical axis
            pc = np.array([-pc[0], -pc[1], pc[2]])
        uv = _ds_project(pc, K[0, 0] * sx, K[1, 1] * sy, K[0, 2] * sx, K[1, 2] * sy, xi, alpha)
        img = Image.fromarray(np.ascontiguousarray(arr)); d = ImageDraw.Draw(img)
        if uv is not None and 0 <= uv[0] < vw and 0 <= uv[1] < vh:
            inframe += 1
            trail.append(uv)
            # size everything relative to image width so it survives the downscale to max_width
            R = max(14, vw // 45)          # marker radius
            LW = max(6, vw // 160)         # line width
            CH = R * 3                     # crosshair half-length
            u, v = uv
            if len(trail) > 1:
                d.line(trail, fill=(255, 255, 255), width=LW + 4)   # white halo under the trail
                d.line(trail, fill=(0, 255, 255), width=LW)
            # big crosshair (white halo + cyan) so it's unmistakable even when small
            for col, w in ((255, 255, 255), LW + 4), ((255, 0, 0), LW):
                d.line([(u - CH, v), (u + CH, v)], fill=col, width=w)
                d.line([(u, v - CH), (u, v + CH)], fill=col, width=w)
            d.ellipse([u - R, v - R, u + R, v + R], outline=(255, 255, 255), width=LW + 3)
            d.ellipse([u - R, v - R, u + R, v + R], outline=(0, 255, 255), width=LW)
        d.text((6, 6), f"{os.path.basename(mcap_path)[:12]} {cam} {track} f{len(frames_out)}/{n-1} ds-fisheye", fill=(255, 255, 0))
        frames_out.append(img)
    if not frames_out:
        print(f"[skip] {mcap_path}: no decoded frames"); return None
    print(f"[proj] {os.path.basename(mcap_path)} {cam} track={track}: {len(frames_out)} frames, "
          f"in-frame {inframe/len(frames_out)*100:.0f}%  world2cam={'inv' if invert else 'as-is'}")
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    op = Path(out_dir) / f"genrobot_{os.path.basename(mcap_path)[:10]}_{cam}_{track}_{'inv' if invert else 'raw'}{'_flip' if flip else ''}.gif"
    if max_width and frames_out[0].width > max_width:
        h = round(frames_out[0].height * max_width / frames_out[0].width)
        frames_out = [im.resize((max_width, h), Image.BILINEAR) for im in frames_out]
    frames_out[0].save(op, save_all=True, append_images=frames_out[1:], duration=int(1000 / fps), loop=0)
    print(f"[ok] -> {op}")
    return str(op)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcap", required=True)
    ap.add_argument("--cam", default="camera0")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=100)
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--invert", type=int, default=1)
    ap.add_argument("--track", default="eef", choices=["eef", "hand_right", "hand_left"],
                    help="which 3D point to project: eef (device pose) or a hand wrist")
    ap.add_argument("--flip", type=int, default=0, help="1: rotate 180deg about optical axis (x,y -> -x,-y)")
    ap.add_argument("--out", default="canonical_action/out/viz_genrobot")
    args = ap.parse_args()
    render(args.mcap, args.cam, args.out, args.fps, args.max_frames,
           max_width=args.max_width, invert=bool(args.invert), track=args.track, flip=bool(args.flip))


if __name__ == "__main__":
    main()
