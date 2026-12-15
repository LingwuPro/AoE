"""Build deterministic one-condition Cosmos generation inputs from an aligned split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from aoe_guided_cosmos3_droid.alignment import droid_windows


# Input is an aligned manifest; output is official Cosmos batch JSON plus evaluation JSONL.
def main() -> None:
    """Use frame zero as the sole condition and retain exact episode/action references."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--exposure", choices=["all", "seen", "unseen"], default="all")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    from decord import VideoReader, cpu

    with args.manifest.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows = [row for row in rows if row["split"] == args.split]
    if args.exposure != "all":
        rows = [row for row in rows if row["task_exposure"] == args.exposure]
    if not rows:
        raise ValueError("No episodes match the requested split and task exposure")
    if args.limit > 0:
        rows = rows[: args.limit]
    input_dir = args.output_root / "conditions"
    video_dir = args.output_root / "generated"
    input_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    batch_rows = []
    evaluation_rows = []
    sample_index = 0
    for row in rows:
        reader = VideoReader(row["video_path"], ctx=cpu(0), num_threads=2)
        for clip_start, valid_frames in droid_windows(int(row["length"])):
            first_frame = reader[clip_start].asnumpy()
            condition_path = input_dir / f"window_{sample_index:06d}.png"
            output_path = video_dir / f"window_{sample_index:06d}.mp4"
            Image.fromarray(first_frame).save(condition_path)
            batch_rows.append(
                {
                    "input_video": str(condition_path.resolve()),
                    "prompt": str(row["task"]),
                    "output_video": str(output_path.resolve()),
                }
            )
            evaluation_rows.append(
                {
                    "episode_id": row["episode_id"],
                    "domain": row["domain"],
                    "task": row["task"],
                    "source_video_path": row["video_path"],
                    "condition_path": str(condition_path.resolve()),
                    "image_height": int(first_frame.shape[0]),
                    "image_width": int(first_frame.shape[1]),
                    "generated_video_path": str(output_path.resolve()),
                    "sidecar_path": row["sidecar_path"],
                    "clip_start": clip_start,
                    "valid_frames": valid_frames,
                    "max_pairs": valid_frames - 1,
                }
            )
            sample_index += 1
        del reader
    (args.output_root / "cosmos3_batch.json").write_text(json.dumps(batch_rows, indent=2), encoding="utf-8")
    with (args.output_root / "evaluation.jsonl").open("w", encoding="utf-8") as handle:
        for row in evaluation_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"episodes": len(rows), "windows": sample_index, "output_root": str(args.output_root.resolve())}))


if __name__ == "__main__":
    main()
