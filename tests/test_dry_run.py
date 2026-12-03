#!/usr/bin/env python3
"""CPU dry-run for the public vla-event-keyframe-agent package.

stdlib only (plus ffmpeg for the keyframe check). Exits nonzero on ANY
failed check. Never touches GPU / sim / network.
Checks:
  (a) all scripts compile;
  (b) the classifier on sample_data gives the expected labels
      (success / grasp_slip certain / no_contact certain /
      placement_timeout certain / grasp_slip_uncertain) and flags
      exactly episode 4 for video review;
  (c) every threshold literal in step_metrics_common.THRESHOLDS appears
      in docs/RULES.md (single source of truth, both places);
  (d) extract_keyframes.py extracts the expected frames from a synthetic
      test video (strip + signal frames), and --dry_run prints without
      writing.
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
FAILURES = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILURES.append(name)


def run(args, **kw):
    return subprocess.run(args, capture_output=True, text=True, **kw)


# ---------------- (a) compile ----------------
for f in ("step_metrics_common.py", "classify_episodes.py", "extract_keyframes.py"):
    r = run([sys.executable, "-m", "py_compile", os.path.join(SCRIPTS, f)])
    check(f"compile {f}", r.returncode == 0, r.stderr[-300:])

# ---------------- (b) classifier on sample data ----------------
tmp = tempfile.mkdtemp(prefix="fra_dryrun_")
r = run([sys.executable, os.path.join(SCRIPTS, "classify_episodes.py"),
         "--task_dir", os.path.join(ROOT, "sample_data"),
         "--episodes_csv", os.path.join(ROOT, "sample_data", "episodes.csv"),
         "--output_dir", tmp])
check("classifier runs", r.returncode == 0, r.stderr[-300:] + r.stdout[-200:])
labels_path = os.path.join(tmp, "step_labels.csv")
rows = {}
if os.path.exists(labels_path):
    with open(labels_path, newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["episode_index"])] = row
expected = {
    0: ("success", "certain"),
    1: ("grasp_slip", "certain"),
    2: ("no_contact", "certain"),
    3: ("placement_timeout", "certain"),
    4: ("grasp_slip_uncertain", "uncertain"),
}
for i, (label, cert) in expected.items():
    got = rows.get(i, {})
    check(f"ep{i} label {label}/{cert}",
          got.get("label") == label and got.get("certainty") == cert,
          f"got {got.get('label')}/{got.get('certainty')}")
summary_path = os.path.join(tmp, "step_labels_summary.json")
summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
check("success join PASS", summary.get("success_join_check") == "PASS",
      str(summary.get("success_join_check")))
check("needs_video_review == [4]", summary.get("needs_video_review") == [4],
      str(summary.get("needs_video_review")))

# ---------------- (c) thresholds appear in RULES.md ----------------
sys.path.insert(0, SCRIPTS)
from step_metrics_common import THRESHOLDS
rules = open(os.path.join(ROOT, "docs", "RULES.md")).read()
for k, v in THRESHOLDS.items():
    if isinstance(v, float):
        check(f"threshold {k}={v} in RULES.md", str(v) in rules)
    else:
        check(f"threshold {k}={v} in RULES.md", str(v) in rules)

# ---------------- (d) keyframes on a synthetic video ----------------
video = os.path.join(tmp, "ep_001.mp4")
r = run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=size=256x256:rate=20:duration=5",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", video])
check("synthetic test video", r.returncode == 0 and os.path.exists(video), r.stderr[-300:])
r = run([sys.executable, os.path.join(SCRIPTS, "extract_keyframes.py"),
         "--video_dir", tmp, "--labels_csv", labels_path,
         "--metrics_jsonl", os.path.join(ROOT, "sample_data", "metrics.jsonl"),
         "--output_dir", os.path.join(tmp, "frames"), "--dry_run"])
check("keyframes --dry_run", r.returncode == 0 and "would extract" in r.stdout,
      r.stderr[-300:] + r.stdout[-200:])
r = run([sys.executable, os.path.join(SCRIPTS, "extract_keyframes.py"),
         "--video_dir", tmp, "--labels_csv", labels_path,
         "--metrics_jsonl", os.path.join(ROOT, "sample_data", "metrics.jsonl"),
         "--output_dir", os.path.join(tmp, "frames")])
check("keyframes real run", r.returncode == 0, r.stderr[-300:] + r.stdout[-200:])
ep1_frames = sorted(os.listdir(os.path.join(tmp, "frames", "ep_001"))) \
    if os.path.isdir(os.path.join(tmp, "frames", "ep_001")) else []
# ep1: strip every 20 of 100 frames (0,20,40,60,80) + last 99 + min-dist
# step 9 + MID 50 + END 99 -> 8 unique frames
check("ep1 extracted 8 frames", len(ep1_frames) == 8, str(ep1_frames))
check("ep1 has signal frame f0009", "f0009.png" in ep1_frames, str(ep1_frames))

print()
if FAILURES:
    print(f"DRY-RUN FAILED: {len(FAILURES)} check(s): {FAILURES}")
    sys.exit(1)
print("DRY-RUN PASS: all checks green.")
