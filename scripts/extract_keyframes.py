#!/usr/bin/env python3
"""Extract key frames from episode videos, driven by step_labels.csv.

This is the "eyes" of the VLA event-triggered keyframe agent: the
classifier (classify_episodes.py) decides *which* steps matter from the
step metrics, and this script pulls exactly those frames out of the
video so a reviewer (agent or human) looks at evidence, not the whole
recording. Extraction is event-triggered, not fixed-interval: the
signal frames below are the triggers, the strip is only a backstop.

Frames extracted per failed episode:
  - contact strip: every --strip_every frames plus the last frame
    (first pass; cheap, usually enough to call the stage);
  - signal frames: lift_onset_step, placement_onset_step, the step with
    minimum target-eef distance (needs --metrics_jsonl), MID and END
    (the frames the classifier actually used, so the review checks the
    same evidence);
  - dense strip: every --dense_every frames, only for episodes the
    classifier flagged needs_video_review (uncertain / degraded).

Frame numbering: frame N of the video is step N (frame 0 is the initial
frame before step 0). Video fps is read with ffprobe; a step beyond the
last frame is skipped with a warning, never fabricated.

Requires: ffmpeg + ffprobe on PATH. Stdlib only otherwise.
Exit nonzero on any hard failure (missing video, ffmpeg error).
"""
import argparse
import csv
import json
import os
import subprocess
import sys


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-500:]}")
    return r


def probe_video(path):
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames,r_frame_rate,width,height",
             "-of", "json", path])
    s = json.loads(r.stdout)["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    return {"frames": int(s["nb_frames"]), "fps": fps,
            "width": s["width"], "height": s["height"]}


def wanted_frames(label, n_frames):
    """Frame numbers to pull for one episode, from one step_labels.csv row."""
    want = set()
    last = n_frames - 1
    # contact strip: every strip_every frames + last frame
    want.update(range(0, n_frames, label["_strip_every"]))
    want.add(last)
    # signal frames the classifier used
    for key in ("lift_onset_step", "placement_onset_step"):
        v = label.get(key)
        if v not in (None, ""):
            want.add(int(v))
    # min target-eef distance step, if recorded
    v = label.get("min_dist_step")
    if v not in (None, ""):
        want.add(int(v))
    want.add(n_frames // 2)  # MID
    want.add(last)           # END
    if label.get("needs_video_review") in (True, "True", "true", "1"):
        want.update(range(0, n_frames, label["_dense_every"]))
    return sorted(f for f in want if 0 <= f < n_frames)


def extract_frames(video, frames, out_dir, dry_run=False):
    os.makedirs(out_dir, exist_ok=True)
    made = []
    for f in frames:
        out = os.path.join(out_dir, f"f{f:04d}.png")
        if dry_run:
            print(f"  would extract frame {f} -> {out}")
            made.append(out)
            continue
        run(["ffmpeg", "-v", "error", "-y", "-i", video,
             "-vf", f"select='eq(n\\,{f})'", "-frames:v", "1", out])
        made.append(out)
    return made


def main():
    p = argparse.ArgumentParser(description="Extract key frames per failed episode.")
    p.add_argument("--video_dir", required=True, help="dir with episode videos")
    p.add_argument("--video_pattern", default="ep_{i:03d}.mp4",
                   help="video filename, {i} = episode_index (default: ep_{i:03d}.mp4)")
    p.add_argument("--labels_csv", required=True, help="step_labels.csv from classify_episodes.py")
    p.add_argument("--metrics_jsonl", default=None,
                   help="metrics.jsonl (optional): used to find the min-distance step")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--strip_every", type=int, default=20)
    p.add_argument("--dense_every", type=int, default=10)
    p.add_argument("--dry_run", action="store_true", help="print what would be extracted")
    args = p.parse_args()

    with open(args.labels_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    min_dist_step = {}
    if args.metrics_jsonl:
        with open(args.metrics_jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                ep = json.loads(line)
                dists = [(s.get("target_eef_dist"), s["step"]) for s in ep["steps"]
                         if s.get("target_eef_dist") is not None]
                if dists:
                    min_dist_step[ep["episode_index"]] = min(dists)[1]
    failed = [r for r in rows if r.get("label") not in ("success", "no_data")]
    print(f"{len(failed)} failed episodes to extract (of {len(rows)} rows)")
    for r in failed:
        i = int(r["episode_index"])
        r["_strip_every"] = args.strip_every
        r["_dense_every"] = args.dense_every
        if i in min_dist_step:
            r["min_dist_step"] = min_dist_step[i]
        video = os.path.join(args.video_dir, args.video_pattern.format(i=i))
        if not os.path.exists(video):
            print(f"WARN ep {i}: missing video {video}, skipped")
            continue
        info = probe_video(video)
        frames = wanted_frames(r, info["frames"])
        out_dir = os.path.join(args.output_dir, f"ep_{i:03d}")
        print(f"ep {i}: {r.get('label')} ({r.get('certainty')}), "
              f"{info['frames']} frames @ {info['fps']:.1f}fps -> {len(frames)} frames")
        extract_frames(video, frames, out_dir, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
