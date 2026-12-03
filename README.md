# Event-Triggered Frame Extraction and Failure Review Agent for VLA Evaluation

An event-triggered keyframe agent for VLA evaluation: it classifies
failures, extracts the evidence frames, pre-screens them, and sends
only the uncertain episodes to a human. It turns "watch every failed
episode video and decide what went wrong" into a machine-first-pass +
human-only-the-uncertain-ones workflow.

The name covers all four parts, not just extraction: event-triggered
frame extraction, rule-based classification, agent pre-screen, and
human review. Frames are not pulled on a fixed time interval or a
fixed frame rate. They are pulled when a step signal fires: lift
onset, placement onset, minimum gripper-target distance, MID, and
END. A sparse strip is only a backstop; the signal frames are the
evidence the classifier actually used.

## Why it exists

VLA evaluation produces many failed episodes, and failure classification
used to be fully manual: watch each failed video, decide whether the
failure happened in grasp, transport, or placement, one episode at a
time. With thousands of episodes, that does not scale — and different
reviewers judge the same failure differently. So this agent was built:
a deterministic classifier does the first pass from step metrics, key
frames are pulled for the evidence, an agent pre-screens the frames,
and a human only looks at the episodes the machine is unsure about.

## What it does

```
VLA eval run  ──> record step metrics ──> classify episodes ──> extract key frames
   (your             (step_metrics_        (classify_             (extract_
    harness)          common.py)            episodes.py)            keyframes.py)
                                                                    │
                                                    agent pre-screen (docs/agent_review_prompt.md)
                                                                    │
                                                    human review of uncertain only
                                                    (review_log.csv)
```

## Core mechanism

```mermaid
flowchart TD
    Eval[VLA eval run<br/>episodes + videos] --> Record[Record step metrics<br/>step_metrics_common.py]
    Record --> Classify[Classify episodes<br/>classify_episodes.py<br/>certain / uncertain]
    Classify -->|certain| Final[Final labels<br/>step_labels.csv]
    Classify -->|uncertain| Extract[Extract key frames, event-triggered<br/>extract_keyframes.py<br/>lift onset / placement onset / min distance / MID / END]
    Extract --> Prescreen[Agent pre-screen<br/>agent_review_prompt.md<br/>same frames the classifier used]
    Prescreen -->|agrees with classifier| Final
    Prescreen -->|disagrees / still uncertain| Human[Human review<br/>uncertain episodes only<br/>review_log.csv]
    Human --> Final
```

The loop is short on purpose: the classifier decides first, the
frames are pulled only for the episodes that need a second look, the
agent pre-screens those frames, and a human sees only what is still
uncertain. Certain labels never go to a human, and uncertain labels
are never folded into certain headline counts.

1. **Record** (`scripts/step_metrics_common.py`). A per-step recorder
   that plugs into a VLA eval loop: end-effector / target / placement
   positions, gripper action, finger joints. Stdlib only; needs a
   MuJoCo-style sim object at record time. Writes `metrics.jsonl`.
2. **Classify** (`scripts/classify_episodes.py`). Rule-based, CPU,
   stdlib only. Reads `metrics.jsonl` + the official success table and
   labels every episode by stage and subtype: `grasp_slip`,
   `transport_slip`, `placement_drop`, `placement_timeout`,
   `no_contact`, and more — each with `certain` / `uncertain`.
   Official success is never overridden. Writes `step_labels.csv` +
   `step_labels_summary.json`, and optionally a family-agreement check
   against a video classification CSV. Rules: `docs/RULES.md`.
3. **Extract, event-triggered** (`scripts/extract_keyframes.py`).
   Pulls the frames the classifier's signals point to — signal frames
   at lift onset, placement onset, minimum gripper-target distance,
   MID, and END, plus a contact strip (every 20th frame + last) as a
   backstop, and a dense strip (every 10th) only for episodes flagged
   uncertain. Needs ffmpeg. Frame N of the video is step N. Successful
   episodes are not extracted.
4. **Pre-screen** (`docs/agent_review_prompt.md`). The prompt a reviewing
   agent uses on the extracted frames, plus the human review-log format.
   Video wins on disagreement; uncertain is never folded into certain
   headline counts.

## Event triggers

| Trigger | Frame pulled |
|---|---|
| lift onset | first step the target is lifted |
| placement onset | first step the gripper is over the placement target |
| minimum gripper-target distance | closest approach step |
| MID / END | middle and last frames |
| needs_video_review | dense strip, every 10th frame, uncertain episodes only |

No model watches the video to decide what to pull. The trigger comes
from the step metrics; ffmpeg then pulls the exact frame numbers.

## Quickstart (sample data, no sim needed)

```bash
# 1. classify the 5 synthetic episodes
python3 scripts/classify_episodes.py \
  --task_dir sample_data --episodes_csv sample_data/episodes.csv \
  --output_dir /tmp/out
# expect: success / grasp_slip / no_contact / placement_timeout /
#         grasp_slip_uncertain, with episode 4 flagged for video review

# 2. dry-run the whole package (compile + classifier + thresholds +
#    keyframe extraction on a synthetic video)
python3 tests/test_dry_run.py
```

## What it was built for

Built to review failures from VLA evaluation: a classifier first pass
over step metrics, event-triggered key-frame extraction for the
evidence, an agent pre-screen of the frames, and human review of only
the uncertain cases. The same shape works for any VLA eval that records
per-step positions and an official success log — the thresholds in
`docs/RULES.md` are the part you re-derive for your own embodiment
and object scale.

## License

PolyForm Noncommercial License 1.0.0 — see `LICENSE`. Noncommercial
use only. Any commercial use requires the licensor's prior written
permission.

## Limits (read before reusing)

- **Thresholds are task-geometry dependent.** The numbers in
  `docs/RULES.md` §4 were tuned for a ~0.1 m object and this
  embodiment. Porting to a different robot or object scale means
  re-deriving them from pilot traces, not copying them.
- **Stage split assumes a pick-and-place shape.** Lift onset and
  placement onset are the triggers. For a task that is not
  grasp-carry-place (opening a door, pressing a button, peg
  insertion), re-define the stage triggers for that task before
  reusing the classifier; do not force its lift / placement split
  onto a task that has neither.
- **Stage labels are not causal diagnoses.** `grasp_slip` says where
  the failure happened, not what caused it (friction, mass, policy).
  Do not read a stage label as a mechanism.
- **The recorder needs a live sim.** Only the classifier and the frame
  extractor run standalone; recording needs your eval loop to call
  `MetricsStepRecorder` per step.
- **The "agent" is a prompt + workflow, not a service.** The
  pre-screen runs in whatever agent harness you already use; this repo
  gives it the prompt, the evidence frames, and the agreement rules.
- **Low-resolution video limits frame review.** Some details (brief
  lifts, drop direction) cannot be settled from 256x256 frames; log
  the undecidable detail instead of guessing.
