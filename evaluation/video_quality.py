import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def covariance_root(cov):
    eigenvalues, basis = np.linalg.eigh((cov + cov.T) / 2)
    return (basis * np.sqrt(np.maximum(eigenvalues, 0))) @ basis.T


def frechet(a, b):
    a, b = np.stack(a).astype(np.float64), np.stack(b).astype(np.float64)
    if (a.ndim != 2 or b.ndim != 2 or min(len(a), len(b)) < 2 or a.shape[1] != b.shape[1]
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("FVD requires at least two finite feature vectors per set, of matching width")
    ca, cb = (np.atleast_2d(np.cov(x, rowvar=False)) for x in (a, b))
    root = covariance_root(ca)
    middle = root @ cb @ root
    squared_distance = np.square(a.mean(0) - b.mean(0)).sum()
    return float(max(0, squared_distance + np.trace(ca + cb) - 2*np.trace(covariance_root(middle))))


def frames(reader, indices):
    return torch.from_numpy(reader.get_batch(indices.tolist()).asnumpy()).permute(0, 3, 1, 2).float() / 255


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--i3d", type=Path, required=True)
    parser.add_argument("--dino", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fps", type=float, default=16)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error("--frames must be at least 2")
    if not np.isfinite(args.fps) or args.fps <= 0:
        parser.error("--fps must be finite and positive")
    from decord import VideoReader, cpu
    from skimage.metrics import structural_similarity
    from transformers import AutoImageProcessor, AutoModel

    dino = AutoModel.from_pretrained(args.dino).to(args.device).eval()
    processor = AutoImageProcessor.from_pretrained(args.dino)
    detector = torch.jit.load(str(args.i3d), map_location=args.device).eval()
    real_features, gen_features, clip_metrics = [], [], []
    short_count = 0
    for line in args.manifest.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ref = VideoReader(row["source_video_path"], ctx=cpu())
        gen = VideoReader(row["generated_video_path"], ctx=cpu())
        if any(not np.isfinite(r.get_avg_fps()) or abs(r.get_avg_fps()-args.fps) > 0.05 for r in (ref, gen)):
            raise ValueError("Replay pair is not on the configured time grid")
        count = row["valid_frames"]
        if type(count) is not int or count < 1 or type(row["clip_start"]) is not int or row["clip_start"] < 0:
            raise ValueError("Expected positive valid_frames and nonnegative clip_start (integers)")
        if len(gen) < count or len(ref) < row["clip_start"] + count:
            raise ValueError(f"Truncated video for {row['episode_id']}")
        if count <= args.frames:
            short_count += 1
            continue
        offsets = np.arange(1, args.frames + 1)
        target = frames(ref, row["clip_start"] + offsets)
        prediction = frames(gen, offsets)
        target = F.interpolate(target, size=prediction.shape[-2:], mode="bilinear",
                               align_corners=False, antialias=True)
        mse = (target-prediction).square().mean((1,2,3))
        psnr = -10 * torch.log10(mse.clamp_min(1e-12))
        ssim = [structural_similarity(x.numpy(), y.numpy(), data_range=1., channel_axis=0)
                for x,y in zip(target,prediction)]
        representations = []
        for clip, feature_list in ((target,real_features),(prediction,gen_features)):
            array = clip.permute(0,2,3,1).mul(255).round().byte().numpy()
            pixels = processor(images=list(array), return_tensors="pt").pixel_values.to(args.device)
            representations.append(dino(pixels).last_hidden_state[:,0].float())
            video = clip.permute(1,0,2,3).unsqueeze(0).to(args.device) * 2 - 1
            feat = detector(video, rescale=False, resize=True, return_features=True)
            feature_list.append(feat.flatten(1)[0].cpu().numpy())
        cosine = F.cosine_similarity(*representations)
        clip_metrics.append([psnr.mean().item(),float(np.mean(ssim)),cosine.mean().item()])
    if len(clip_metrics) < 2:
        raise ValueError("FVD requires at least two complete aligned clips")
    psnr,ssim,dino_score = np.mean(clip_metrics,axis=0).tolist()
    result = dict(clips=len(clip_metrics), skipped_short=short_count, frames=args.frames,
                  fps=args.fps, fvd=frechet(real_features,gen_features), psnr=psnr, ssim=ssim,
                  dino_cosine=dino_score, dino_checkpoint=args.dino, i3d=str(args.i3d))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
