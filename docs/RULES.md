# Failure-stage classification rules: stage split + slip definitions

This is the spec the code implements. `scripts/step_metrics_common.py`
holds the thresholds (single source of truth); this file lists the same
numbers, and the dry-run test asserts they match. Do not change a threshold
after full-cell results exist; at most one logged amendment before that,
if pilot traces show systematic misclassification — and the amendment goes
in the run's parameters + log.

## 0. Scope and precedence

- Scope: one VLA eval cell (e.g. 10 tasks x 5 episodes = 50 episodes), one
  policy, one condition. The rules describe a cell, not a whole benchmark.
- Success is official only: success comes from the official log / episodes
  table, joined by episode index. The recorder and classifier never
  override official success; a successful episode's label is always
  `success` (its stage is still reported).
- Precedence: the video five-class (slip / toppled / stuck / no_contact /
  timeout) is the stage label; the step classifier gives a quantitative
  subtype + stage. On a family disagreement, the video wins, the episode
  is marked `needs_video_review`, and the classifier label is never
  silently used to overwrite the video label.
- Certain and uncertain are counted separately, always. Uncertain is never
  merged into certain headline counts.

## 1. Step signals (recorded per step)

Per step: step, t (relative wall clock), action (full dims), eef_pos
(end-effector body position), finger_qpos_mean / finger_qpos (gripper
finger joints; None + `degraded` when unparseable, never fatal),
target_pos (target body position), placement_pos (placement body
position; None when unparseable), target_eef_dist (target–end-effector
Euclidean distance). Per-episode summary: steps, duration_s,
gripper_action_flips (sign flips of the last action dim), finger_mid_
crossings, target_path_length, max_target_eef_dist, final_target_pos,
final_target_placement_dist, degraded.

## 2. Stage split (per episode, from the step trace; video-reviewed)

Let origin = the median of the first 3 steps that have target_pos
(denoised); all displacements are relative to origin.

- Grasp stage: episode start -> lift_onset (the whole episode, if no lift).
  lift_onset = the first step where target z >= origin_z + 0.02 m for
  5 consecutive steps (debounce; avoids single-step jitter).
- Transport stage: lift_onset -> placement_onset (or episode end).
  placement_onset = the first step after lift where the horizontal
  end-effector–placement distance < 0.10 m (when placement_pos is known;
  otherwise None).
- Placement stage: placement_onset -> episode end.
- phase_reached: lift present -> at least transport; placement_onset
  present -> placement; no lift -> grasp only.

## 3. Slip and failure subtypes (thresholds in §4)

### 3.1 Grasp slip (grasp_slip)
All of: (a) no lift_onset; (b) min_target_eef_dist < 0.05 m (the gripper
reached the target); (c) max_target_displacement < 0.01 m (the target
never left its origin — the quantitative version of "upright and
unmoved"); (d) gripper_action_flips >= 2 (at least one close-open cycle
= tried to grasp and lost it).
- Certainty: flips >= 2 -> certain; flips == 1 (single close, no open)
  -> uncertain, needs_video_review.
- Counter-examples (not grasp slip): no lift but min_target_eef_dist
  >= 0.05 m -> no_contact; reached the target but flips == 0 ->
  grasp_no_attempt (video review, not counted as slip).

### 3.2 Transport slip (transport_slip, transport-stage subtype)
Requires lift_onset, and any of in the transport stage: (a) relative
displacement max ||r_t - r_lift|| > 0.03 m, where r_t = target_pos -
eef_pos and r_lift is r at lift_onset (the target slipped 3 cm relative
to the gripper — not rigid carrying); (b) drop: target z falls > 0.05 m
from the stage maximum; (c) separation: target_eef_dist > 0.08 m
(contact lost).
- Transport slip and grasp slip are counted and reported separately;
  never fold transport slip into a grasp-slip headline.

### 3.3 Placement drop (placement_drop)
Requires placement_onset, and either: (a) target z falls > 0.03 m after
placement_onset (with the gripper opening); (b) final
target_placement_dist > 0.05 m at episode end with the gripper open.
Grasp and transport completed, drop in placement -> placement class,
not slip.

### 3.4 Placement timeout (placement_timeout) and transport hold timeout (transport_hold_timeout)
- placement_timeout: placement_onset + success False + final
  target_eef_dist < 0.08 m (still held at timeout).
- transport_hold_timeout: lift, no placement_onset + success False +
  final target_eef_dist < 0.08 m.
- Anything else unmatched: placement_other / transport_other,
  needs_video_review, never force-classified.

### 3.5 Success episodes
Official success -> label is always `success`; stage (lift / placement
reached) is still reported, for a success-distribution comparison.

## 4. Threshold table (identical to the code constants)

| Quantity | Threshold | Use |
|---|---|---|
| lift z | 0.02 m | lift_onset (§2) |
| lift debounce | 5 consecutive steps | lift_onset (§2) |
| placement radius | 0.10 m | placement_onset (§2) |
| grasp reach distance | 0.05 m | min_target_eef_dist < 0.05 (§3.1) |
| origin-still max | 0.01 m | max_target_displacement < 0.01 (§3.1) |
| grasp flips | >= 2 (certain); == 1 (uncertain) | §3.1 certainty |
| transport relative slip | > 0.03 m | §3.2(a) |
| transport drop | > 0.05 m | §3.2(b) |
| transport separation | > 0.08 m | §3.2(c) |
| placement drop z fall | > 0.03 m | §3.3(a) |
| placement final distance | > 0.05 m | §3.3(b) |
| held-to-timeout distance | < 0.08 m | §3.4 |

## 5. Boundaries and missing data (never crash, never invent numbers)

- placement_pos missing: placement_onset = None; lift + success False +
  still held -> transport_hold_timeout; never invent a placement position.
- finger data missing: flips still work (last action dim); finger
  mid-crossings recorded as None, never as 0; the slip verdict does not
  depend on finger data (target / end-effector / action only), so the
  main label is unaffected.
- steps empty: label no_data, needs_video_review = True, counted in no
  slip / placement number.
- degraded = True: label as usual, but needs_video_review = True
  (incomplete record, video review).
- Step caps are not a classification threshold: timeout is judged by
  "success False + still held", not by step count (policies have
  different step caps; a hard step cutoff mislabels).

## 6. Classification run (per cell, CPU)

1. Run the classifier: read task_dir/metrics.jsonl + episodes.csv
   (or --official_log), joined by episode index on official success.
2. Output: per-episode labels CSV + summary JSON (counts per label,
   certain/uncertain split, per-task breakdown, needs_video_review list).
3. With a video five-class CSV (--video_class_csv, optional): family
   agreement check (grasp/transport slip -> video "slip" family;
   placement drop / placement timeout / transport hold timeout -> video
   "timeout" family; no_contact / grasp_no_attempt -> video "no_contact"
   family); output agreement rate + mismatch list; on mismatch, video wins.
4. Before any headline number is used: label total = episode total;
   success count = official success count; uncertain not merged into
   certain.

## 7. Limitations (travel with every result)

- Thresholds are tuned to the task geometry they were built for (object
  ~0.1 m scale, lift 0.02 m, reach 0.05 m). Porting to a different
  embodiment or object scale means re-deriving them from pilot traces,
  not copying the numbers.
- Stage labels are not causal diagnoses. "Grasp slip" says where the
  failure happened, not what caused it (friction, mass, policy, or
  something else). Do not read a stage label as a mechanism.
- Low-resolution video limits what a frame review can settle (brief
  lifts, drop direction, dark shapes). Note the undecidable detail in
  the review log; it does not change the stage call.
- The classifier only describes the cells it ran on. Do not extrapolate
  to other suites or conditions.
- The stage split assumes a pick-and-place shape (grasp -> transport ->
  placement, with lift_onset and placement_onset as triggers). For a
  task that is not grasp-carry-place, re-define the stage triggers for
  that task before reusing the classifier.
