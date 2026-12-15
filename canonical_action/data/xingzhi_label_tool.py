#!/usr/bin/env python
"""Browser tool to hand-label gripper pixels on xingzhi head frames (for PnP).

Why: xingzhi's vendor camera_extrinsics.head is head_link->cam, not base->cam, so
projecting the EE lands far off the gripper. To recover a per-dataset base->cam E we
need (EE 3D point, gripper pixel) correspondences. The 3D side is free (state[xyz] +
KUAVO shoulder offset); the 2D side is the bottleneck. This tool lets you CLICK the
gripper in a handful of frames per dataset; clicks are saved to a JSON the PnP solver
reads (canonical_action/data/xingzhi_pnp_solve.py).

Design: stdlib http.server only (no deps). On startup it decodes a fixed set of head
frames for the chosen datasets to JPEG-in-memory. The page shows one frame at a time;
you pick the ARM (Left/Right) then click the gripper claw center. Clicks append to
LABELS_JSON immediately (crash-safe). Use buy_data (NOT LeRobot_v2_1 — its state is
rescaled and won't match).

Run (on the worker; open http://<worker-ip>:<port>/ in your browser):
  python -m canonical_action.data.xingzhi_label_tool \
    --datasets /.../buy_data/xingzhi/part09/2030823795119493120/lerobot \
               /.../buy_data/xingzhi/part01/2000754527388700672/lerobot \
    --port 8753 --frames 8
Labels are written to canonical_action/out/xingzhi_calibcheck/hand_labels.json
keyed by dataset id -> [[frame, "L"|"R", u, v], ...].
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

from .video_dataset_fast import _pyav_decode_needed

LABELS_JSON = "canonical_action/out/xingzhi_calibcheck/hand_labels.json"

# in-memory state, filled at startup
FRAMES: dict[str, dict[int, bytes]] = {}     # dsid -> {frame_idx: jpeg bytes}
ORDER: list[tuple[str, int]] = []            # flat (dsid, frame) sequence to label
META: dict[str, dict] = {}                   # dsid -> {path, H, W, n_frames}
_LOCK = threading.Lock()


def _dsid(path: str) -> str:
    # .../<id>/lerobot -> <id>
    p = path.rstrip("/")
    return os.path.basename(os.path.dirname(p)) if p.endswith("lerobot") else os.path.basename(p)


def _load_labels() -> dict:
    if os.path.exists(LABELS_JSON):
        try:
            return json.load(open(LABELS_JSON))
        except Exception:
            pass
    return {}


def _save_labels(d: dict) -> None:
    os.makedirs(os.path.dirname(LABELS_JSON), exist_ok=True)
    tmp = LABELS_JSON + f".tmp.{os.getpid()}"
    json.dump(d, open(tmp, "w"), indent=2)
    os.replace(tmp, LABELS_JSON)


def _decode_dataset(ds_path: str, n_frames: int) -> None:
    """Decode n_frames evenly-spaced head frames of a dataset's first episode -> JPEG."""
    import cv2
    dl = ds_path.rstrip("/")
    dsid = _dsid(dl)
    feats = json.load(open(os.path.join(dl, "meta", "info.json")))["features"]
    H, W = feats["observation.images.head"]["shape"][:2]
    pq = sorted(glob.glob(os.path.join(dl, "data", "chunk-*", "episode_*.parquet")))[0]
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    st = np.stack(pd.read_parquet(pq, columns=["observation.state"])
                  ["observation.state"].values)
    T = len(st)
    vid = glob.glob(os.path.join(dl, "videos", "chunk-*",
                                 "observation.images.head", f"episode_{ep:06d}.mp4"))[0]
    fids = [int(T * f) for f in np.linspace(0.1, 0.92, n_frames)]
    dec = _pyav_decode_needed(vid, set(fids), (H, W))
    FRAMES[dsid] = {}
    for fi in fids:
        if fi not in dec:
            continue
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(dec[fi], cv2.COLOR_RGB2BGR))
        if ok:
            FRAMES[dsid][fi] = buf.tobytes()
            ORDER.append((dsid, fi))
    META[dsid] = {"path": dl, "H": H, "W": W, "n_frames": T, "episode": ep}
    print(f"[label] {dsid}: decoded {len(FRAMES[dsid])} frames ({W}x{H}, T={T})", flush=True)


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>xingzhi gripper labeler</title>
<style>
body{font-family:monospace;margin:0;background:#222;color:#ddd}
#top{padding:6px 10px;background:#333;position:sticky;top:0}
#wrap{position:relative;display:inline-block}
#img{display:block;max-width:100%}
.btn{padding:4px 10px;margin:0 3px;cursor:pointer;border:1px solid #666;background:#444;color:#ddd}
.on{background:#0a0;color:#fff}
#rdot,#ldot{position:absolute;width:12px;height:12px;border-radius:50%;border:2px solid #000;transform:translate(-50%,-50%);pointer-events:none}
#ldot{background:#0f0}#rdot{background:#f0f}
.hide{display:none}
</style></head><body>
<div id=top>
 arm: <span class=btn id=bL onclick="setArm('L')">LEFT(green)</span>
 <span class=btn id=bR onclick="setArm('R')">RIGHT(magenta)</span>
 &nbsp;|&nbsp; <span class=btn onclick="nav(-1)">&lt;prev</span>
 <span id=pos></span>
 <span class=btn onclick="nav(1)">next&gt;</span>
 &nbsp;|&nbsp; <span class=btn onclick="clr()">clear this frame</span>
 &nbsp; <span id=stat></span>
</div>
<div id=wrap><img id=img><div id=ldot class=hide></div><div id=rdot class=hide></div></div>
<script>
let idx=0, arm='R', items=[], cur=null;
async function load(){ items=await (await fetch('/list')).json();
  document.getElementById('bR').classList.add('on'); show(); }
function setArm(a){arm=a;
  document.getElementById('bL').classList.toggle('on',a=='L');
  document.getElementById('bR').classList.toggle('on',a=='R');}
async function show(){ cur=items[idx];
  document.getElementById('pos').textContent=`[${idx+1}/${items.length}] ${cur.dsid} frame ${cur.frame}`;
  const im=document.getElementById('img'); im.src=`/img?dsid=${cur.dsid}&frame=${cur.frame}&t=`+Date.now();
  im.onload=()=>drawDots();
}
function drawDots(){
  const im=document.getElementById('img'), r=im.getBoundingClientRect();
  const sx=im.clientWidth/cur.W, sy=im.clientHeight/cur.H;
  for(const [a,id] of [['L','ldot'],['R','rdot']]){
    const d=document.getElementById(id), p=cur.labels[a];
    if(p){d.classList.remove('hide'); d.style.left=(im.offsetLeft+p[0]*sx)+'px'; d.style.top=(im.offsetTop+p[1]*sy)+'px';}
    else d.classList.add('hide');
  }
}
document.addEventListener('click',async e=>{
  const im=document.getElementById('img'); if(e.target!==im) return;
  const r=im.getBoundingClientRect();
  const u=Math.round((e.clientX-r.left)/im.clientWidth*cur.W);
  const v=Math.round((e.clientY-r.top)/im.clientHeight*cur.H);
  await fetch('/click',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({dsid:cur.dsid,frame:cur.frame,arm:arm,u:u,v:v})});
  cur.labels[arm]=[u,v]; drawDots(); count();
});
async function clr(){ await fetch('/clear',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({dsid:cur.dsid,frame:cur.frame})}); cur.labels={}; drawDots(); count();}
function nav(d){ idx=(idx+d+items.length)%items.length; show(); }
async function count(){ const c=await (await fetch('/count')).json();
  document.getElementById('stat').textContent=`saved: ${c.total} pts across ${c.datasets} datasets`;}
window.onkeydown=e=>{ if(e.key=='ArrowRight')nav(1); if(e.key=='ArrowLeft')nav(-1);
  if(e.key=='l'||e.key=='L')setArm('L'); if(e.key=='r'||e.key=='R')setArm('R'); };
load(); count();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif u.path == "/list":
            labels = _load_labels()
            items = [{"dsid": d, "frame": f, "W": META[d]["W"], "H": META[d]["H"],
                      "labels": _frame_labels(labels, d, f)}
                     for d, f in ORDER]
            self._send(200, "application/json", json.dumps(items).encode())
        elif u.path == "/img":
            q = parse_qs(u.query)
            d, f = q["dsid"][0], int(q["frame"][0])
            self._send(200, "image/jpeg", FRAMES[d][f])
        elif u.path == "/count":
            labels = _load_labels()
            tot = sum(len(v) for v in labels.values())
            self._send(200, "application/json",
                       json.dumps({"total": tot, "datasets": len(labels)}).encode())
        else:
            self._send(404, "text/plain", b"nope")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        u = urlparse(self.path)
        with _LOCK:
            labels = _load_labels()
            if u.path == "/click":
                d, f, arm = body["dsid"], int(body["frame"]), body["arm"]
                lst = labels.setdefault(d, [])
                # replace any existing pt for this (frame, arm)
                lst[:] = [e for e in lst if not (e[0] == f and e[1] == arm)]
                lst.append([f, arm, int(body["u"]), int(body["v"])])
                _save_labels(labels)
                self._send(200, "application/json", b'{"ok":true}')
            elif u.path == "/clear":
                d, f = body["dsid"], int(body["frame"])
                if d in labels:
                    labels[d] = [e for e in labels[d] if e[0] != f]
                    _save_labels(labels)
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"nope")


def _frame_labels(labels, dsid, frame):
    out = {}
    for e in labels.get(dsid, []):
        if e[0] == frame:
            out[e[1]] = [e[2], e[3]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True,
                    help="xingzhi .../lerobot dataset dirs (buy_data, NOT LeRobot_v2_1)")
    ap.add_argument("--frames", type=int, default=8, help="frames per dataset to label")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8753)
    args = ap.parse_args()

    for ds in args.datasets:
        _decode_dataset(ds, args.frames)
    if not ORDER:
        raise SystemExit("no frames decoded; check dataset paths")

    ip = args.host
    print(f"\n[label] open  http://{ip}:{args.port}/  in your browser", flush=True)
    print(f"[label] {len(ORDER)} frames across {len(FRAMES)} datasets; "
          f"labels -> {LABELS_JSON}", flush=True)
    print("[label] pick arm (L/R buttons or keys), click the gripper claw center; "
          "arrows = prev/next. Ctrl-C when done.", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
