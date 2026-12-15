#!/usr/bin/env python
"""Manifest-driven browser tool to hand-label gripper pixels on buy_data head frames,
for PnP base->cam extrinsics recovery. Works for ANY supplier whose vendor extrinsics
is missing/wrong (松灵 bodeng/0622: E=identity; xingzhi0630: head_link->cam).

You DON'T pick leaves: point it at a shuffled manifest (canonical_action.data.
buydata_manifest) and label straight through in random order. Leaves are decoded
ON DEMAND as you reach them (LRU-cached), so startup is instant even for 1000+ leaves.
"Label as far as you like, use as far as you got" — buydata_pnp_solve only fits the
leaves you actually labeled.

Labels json (default canonical_action/out/buydata_calib/hand_labels.json):
  { "<tag>": {"path", "cam", "H", "W", "episode", "preset", "supplier",
              "pts": [[frame,"L"|"R",u,v], ...]} }

Run (on the worker; open http://<worker-ip>:<port>/):
  python -m canonical_action.data.buydata_label_tool \
    --manifest canonical_action/out/buydata_calib/manifest.json --frames 10 --port 8753
Pick ARM (L/R), click the gripper claw center. n/p or arrows = next/prev frame;
N/P = next/prev leaf; u = jump to next unlabeled leaf. Ctrl-C when done.
STRICTLY READ-ONLY on source data.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import pandas as pd

from .video_dataset_fast import _pyav_decode_needed

DEFAULT_LABELS = "canonical_action/out/buydata_calib/hand_labels.json"

MANIFEST: list[dict] = []                    # [{tag,path,cam,preset,supplier}, ...]
_TAG2I: dict[str, int] = {}
CACHE: "OrderedDict[str, dict]" = OrderedDict()   # tag -> {frames:{fid:jpeg}, fids, H, W, episode}
_LRU = 40
_FRAMES_PER = 10
_LOCK = threading.Lock()
_LABELS_PATH = DEFAULT_LABELS


def _load_labels() -> dict:
    if os.path.exists(_LABELS_PATH):
        try:
            return json.load(open(_LABELS_PATH))
        except Exception:
            pass
    return {}


def _save_labels(d: dict) -> None:
    os.makedirs(os.path.dirname(_LABELS_PATH), exist_ok=True)
    tmp = _LABELS_PATH + f".tmp.{os.getpid()}"
    json.dump(d, open(tmp, "w"), indent=2)
    os.replace(tmp, _LABELS_PATH)


def _decode(tag: str) -> dict:
    """Lazily decode a leaf's frames (LRU-cached)."""
    if tag in CACHE:
        CACHE.move_to_end(tag)
        return CACHE[tag]
    import cv2
    m = MANIFEST[_TAG2I[tag]]
    leaf, cam = m["path"].rstrip("/"), m["cam"]
    ikey = f"observation.images.{cam}"
    feats = json.load(open(os.path.join(leaf, "meta", "info.json")))["features"]
    H, W = feats[ikey]["shape"][:2]
    pq = sorted(glob.glob(os.path.join(leaf, "data", "chunk-*", "episode_*.parquet")))[0]
    ep = int(os.path.basename(pq).split("_")[-1].split(".")[0])
    T = len(pd.read_parquet(pq, columns=["observation.state.cartesian_position"]))
    vid = glob.glob(os.path.join(leaf, "videos", "chunk-*", ikey, f"episode_{ep:06d}.mp4"))[0]
    fids = sorted(set(int(T * f) for f in np.linspace(0.1, 0.92, _FRAMES_PER)))
    dec = _pyav_decode_needed(vid, set(fids), (H, W))
    jpg = {}
    for fi in fids:
        if fi in dec:
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(dec[fi], cv2.COLOR_RGB2BGR))
            if ok:
                jpg[fi] = buf.tobytes()
    entry = {"frames": jpg, "fids": [f for f in fids if f in jpg], "H": H, "W": W,
             "episode": ep, "T": T}
    CACHE[tag] = entry
    CACHE.move_to_end(tag)
    while len(CACHE) > _LRU:
        CACHE.popitem(last=False)
    return entry


PAGE = """<!doctype html><html><head><meta charset=utf-8><title>buy_data gripper labeler</title>
<style>
body{font-family:monospace;margin:0;background:#222;color:#ddd}
#top{padding:6px 10px;background:#333;position:sticky;top:0;font-size:13px}
#wrap{position:relative;display:inline-block}
#img{display:block;max-width:100%}
.btn{padding:3px 8px;margin:0 2px;cursor:pointer;border:1px solid #666;background:#444;color:#ddd}
.on{background:#0a0;color:#fff}
#rdot,#ldot{position:absolute;width:12px;height:12px;border-radius:50%;border:2px solid #000;transform:translate(-50%,-50%);pointer-events:none}
#ldot{background:#0f0}#rdot{background:#f0f}
.hide{display:none}
</style></head><body>
<div id=top>
 arm:<span class=btn id=bL onclick="setArm('L')">L(green)</span><span class=btn id=bR onclick="setArm('R')">R(magenta)</span>
 &nbsp;|&nbsp;<span class=btn onclick="navF(-1)">&lt;frame</span><span id=fpos></span><span class=btn onclick="navF(1)">frame&gt;</span>
 &nbsp;|&nbsp;<span class=btn onclick="navL(-1)">&lt;&lt;leaf</span><span class=btn onclick="navL(1)">leaf&gt;&gt;</span>
 <span class=btn onclick="nextUnlabeled()">next UNLABELED</span>
 &nbsp;|&nbsp;<span class=btn onclick="clr()">clear frame</span>
 &nbsp;<span id=pos></span> &nbsp;<span id=stat></span>
</div>
<div id=wrap><img id=img><div id=ldot class=hide></div><div id=rdot class=hide></div></div>
<script>
let li=0, fi=0, arm='R', total=0, leaf=null, ready=false, skips=0;
async function boot(){ const s=await (await fetch('/info')).json(); total=s.total; li=s.start; await loadLeaf();
  document.getElementById('bR').classList.add('on'); count(); }
function setArm(a){arm=a; document.getElementById('bL').classList.toggle('on',a=='L');
  document.getElementById('bR').classList.toggle('on',a=='R');}
async function loadLeaf(){ ready=false;
  document.getElementById('pos').textContent=`loading leaf ${li+1}/${total} ...`;
  leaf=await (await fetch('/leaf?i='+li)).json();
  if(!leaf.fids||!leaf.fids.length){                     // decode failed -> auto-skip
    document.getElementById('pos').textContent=`leaf ${li+1}/${total} [${leaf.tag}] DECODE FAILED (${leaf.err||'no frames'}) — skipping`;
    if(skips++ < 50){ li=(li+1)%total; return loadLeaf(); }
    skips=0; alert('too many undecodable leaves in a row; stopping auto-skip'); return; }
  skips=0; fi=0; ready=true; show(); }
function show(){ if(!ready||!leaf) return; const f=leaf.fids[fi];
  document.getElementById('pos').textContent=`leaf ${li+1}/${total} [${leaf.tag}] (${leaf.supplier})`;
  document.getElementById('fpos').textContent=` f${fi+1}/${leaf.fids.length} `;
  const im=document.getElementById('img'); im.src=`/img?tag=${leaf.tag}&frame=${f}&t=`+Date.now();
  im.onload=()=>dots();
}
function dots(){ if(!ready||!leaf) return; const im=document.getElementById('img'); const sx=im.clientWidth/leaf.W, sy=im.clientHeight/leaf.H;
  const f=leaf.fids[fi], lab=leaf.labels[f]||{};
  for(const [a,id] of [['L','ldot'],['R','rdot']]){ const d=document.getElementById(id), p=lab[a];
    if(p){d.classList.remove('hide'); d.style.left=(im.offsetLeft+p[0]*sx)+'px'; d.style.top=(im.offsetTop+p[1]*sy)+'px';}
    else d.classList.add('hide'); } }
document.addEventListener('click',async e=>{ const im=document.getElementById('img'); if(e.target!==im||!ready)return;
  const r=im.getBoundingClientRect();
  const u=Math.round((e.clientX-r.left)/im.clientWidth*leaf.W);
  const v=Math.round((e.clientY-r.top)/im.clientHeight*leaf.H);
  const f=leaf.fids[fi];
  await fetch('/click',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({i:li,frame:f,arm:arm,u:u,v:v})});
  (leaf.labels[f]=leaf.labels[f]||{})[arm]=[u,v]; dots(); count(); });
async function clr(){ if(!ready)return; const f=leaf.fids[fi];
  await fetch('/clear',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({i:li,frame:f})});
  leaf.labels[f]={}; dots(); count(); }
function navF(d){ if(!ready)return; fi=(fi+d+leaf.fids.length)%leaf.fids.length; show(); }
async function navL(d){ li=(li+d+total)%total; await loadLeaf(); }
async function nextUnlabeled(){ const r=await (await fetch('/next_unlabeled?i='+li)).json();
  if(r.i<0){alert('all leaves have labels!');return;} li=r.i; await loadLeaf(); }
async function count(){ const c=await (await fetch('/count')).json();
  document.getElementById('stat').textContent=`labeled ${c.leaves}/${total} leaves, ${c.total} pts`; }
window.onkeydown=e=>{ if(!ready)return; if(e.key=='n')navF(1); if(e.key=='p')navF(-1);
  if(e.key=='N')navL(1); if(e.key=='P')navL(-1); if(e.key=='u')nextUnlabeled();
  if(e.key=='ArrowRight')navF(1); if(e.key=='ArrowLeft')navF(-1);
  if(e.key=='l')setArm('L'); if(e.key=='r')setArm('R'); };
boot();
</script></body></html>"""


def _leaf_labels(labels, tag):
    out = {}
    for e in labels.get(tag, {}).get("pts", []):
        out.setdefault(e[0], {})[e[1]] = [e[2], e[3]]
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif u.path == "/info":
            labels = _load_labels()
            start = next((i for i, m in enumerate(MANIFEST) if m["tag"] not in labels), 0)
            self._send(200, "application/json",
                       json.dumps({"total": len(MANIFEST), "start": start}).encode())
        elif u.path == "/leaf":
            i = int(q["i"][0]); m = MANIFEST[i]
            try:
                d = _decode(m["tag"])
            except Exception as ex:
                import traceback
                print(f"[label] decode FAILED i={i} {m['tag']}: {ex}", flush=True)
                traceback.print_exc()
                self._send(200, "application/json",
                           json.dumps({"tag": m["tag"], "supplier": m["supplier"],
                                       "fids": [], "W": 1, "H": 1, "labels": {},
                                       "err": str(ex)}).encode())
                return
            labels = _load_labels()
            self._send(200, "application/json", json.dumps(
                {"tag": m["tag"], "supplier": m["supplier"], "fids": d["fids"],
                 "W": d["W"], "H": d["H"], "labels": _leaf_labels(labels, m["tag"])}).encode())
        elif u.path == "/img":
            try:
                t, f = q["tag"][0], int(q["frame"][0])
                self._send(200, "image/jpeg", _decode(t)["frames"][f])
            except (KeyError, ValueError, IndexError):
                self._send(404, "text/plain", b"no frame")
        elif u.path == "/next_unlabeled":
            i0 = int(q["i"][0]); labels = _load_labels()
            nxt = -1
            for k in range(1, len(MANIFEST) + 1):
                j = (i0 + k) % len(MANIFEST)
                if MANIFEST[j]["tag"] not in labels:
                    nxt = j; break
            self._send(200, "application/json", json.dumps({"i": nxt}).encode())
        elif u.path == "/count":
            labels = _load_labels()
            tot = sum(len(v.get("pts", [])) for v in labels.values())
            self._send(200, "application/json",
                       json.dumps({"total": tot, "leaves": len(labels)}).encode())
        else:
            self._send(404, "text/plain", b"nope")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        u = urlparse(self.path)
        with _LOCK:
            labels = _load_labels()
            if u.path == "/click":
                i = int(body["i"]); m = MANIFEST[i]; d = _decode(m["tag"])
                ent = labels.setdefault(m["tag"], {})
                ent.update({"path": m["path"], "cam": m["cam"], "H": d["H"], "W": d["W"],
                            "episode": d["episode"], "preset": m["preset"],
                            "supplier": m["supplier"]})
                lst = ent.setdefault("pts", [])
                f, arm = int(body["frame"]), body["arm"]
                lst[:] = [e for e in lst if not (e[0] == f and e[1] == arm)]
                lst.append([f, arm, int(body["u"]), int(body["v"])])
                _save_labels(labels)
                self._send(200, "application/json", b'{"ok":true}')
            elif u.path == "/clear":
                i = int(body["i"]); tag = MANIFEST[i]["tag"]; f = int(body["frame"])
                if tag in labels:
                    labels[tag]["pts"] = [e for e in labels[tag].get("pts", []) if e[0] != f]
                    if not labels[tag]["pts"]:
                        labels.pop(tag)
                    _save_labels(labels)
                self._send(200, "application/json", b'{"ok":true}')
            else:
                self._send(404, "text/plain", b"nope")


def main():
    global _LABELS_PATH, _FRAMES_PER, MANIFEST, _TAG2I
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8753)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    args = ap.parse_args()
    _LABELS_PATH = args.labels
    _FRAMES_PER = args.frames
    MANIFEST = json.load(open(args.manifest))
    _TAG2I = {m["tag"]: i for i, m in enumerate(MANIFEST)}

    ip = args.host
    print(f"\n[label] {len(MANIFEST)} leaves in manifest; labels -> {_LABELS_PATH}", flush=True)
    print(f"[label] open  http://{ip}:{args.port}/  in your browser", flush=True)
    print("[label] pick arm (L/R), click gripper claw center; n/p=frame, N/P=leaf, "
          "u=next unlabeled. Ctrl-C when done.", flush=True)
    ThreadingHTTPServer((args.host, args.port), H).serve_forever()


if __name__ == "__main__":
    main()
