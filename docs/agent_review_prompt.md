# Agent pre-screen prompt + human review log

This is the "agent" half of the pipeline. The classifier
(`scripts/classify_episodes.py`) is deterministic; this prompt is what a
reviewing agent (or a second human) uses to check the classifier's call
against the extracted frames. The two halves agree by construction: the
agent looks at the same key frames the classifier's signals point to.

## Pre-screen prompt

Copy this into your agent harness. Replace the bracketed parts per episode.

> You are reviewing one failed VLA evaluation episode.
> The classifier's call: [label, e.g. grasp_slip, certain] — see
> step_labels.csv for the signals (lift_onset_step, placement_onset_step,
> min_target_eef_dist, gripper_action_flips).
>
> Frames are in [ep_XXX/]: signal frames at lift onset, placement onset,
> minimum gripper-target distance, MID and END, plus a contact strip
> (every 20th frame + last). If the episode is flagged
> needs_video_review, a dense strip (every 10th frame) is included.
> The frames are event-triggered: the step signals decide which frames
> are pulled, not a fixed time interval.
>
> Classify the failure into exactly one stage class:
> 1. slip-grasp — the gripper contacted/closed on the target but never
>    lifted it for transport;
> 2. timeout-placement-incomplete — the target was lifted and carried,
>    but never placed by the end of the episode (includes held-to-timeout
>    and dropped-during-placement);
> 3. toppled — the target (or a support object) tipped over;
> 4. stuck — no progress for a long stretch;
> 5. no_contact — the gripper never reached / touched the target.
>
> Rules:
> - Stage only. Do not name the object, and do not diagnose a cause
>   (e.g. do not write "friction caused the slip" — a stage label is
>   not a causal claim).
> - If the frames do not settle it, say "uncertain" and say which frame
>   is missing or unclear. Do not guess.
> - If your stage disagrees with the classifier's family, the video
>   wins: report the disagreement, keep the classifier label only as a
>   flagged subtype, and mark the episode needs_video_review.
> - Output one line per episode: episode, your class, certain/uncertain,
>   the frame number your call rests on, one sentence of evidence.
>
> Families for the agreement check (see classify_episodes.py FAMILY):
> grasp_slip / transport_slip -> slip; placement_drop /
> placement_timeout / transport_hold_timeout -> timeout; no_contact /
> grasp_no_attempt -> no_contact; everything *_other / no_data ->
> unclassified (always needs human review).

## Human review log

Uncertain episodes go to a human with the same frames. One row per
episode, appended to `review_log.csv`:

```
episode_index, classifier_label, classifier_certainty, video_class,
agreement (agree/disagree), final_label, evidence_frame, notes
```

Rules for the log:
- `final_label` is the video class when they disagree; the classifier
  label is kept only in the `classifier_label` column.
- `certain` and `uncertain` are counted separately in every summary.
  Uncertain is never merged into certain headline counts.
- Every relabel gets a row and a reason in `notes` (e.g. "dense strip
  shows the target was never lifted"). No silent relabels.
- Official success is never overridden: an episode the official log
  calls a success stays `success` whatever the frames look like.

## Worked example (pattern, not a specific run)

Uncertain episodes go to frame review. In one run of this workflow,
every uncertain episode that reached review was relabelled the same
way — grasp-stage failure with no lift — because the frames showed the
target never left its origin. Each relabel is logged with its reason;
none is silently folded into the certain counts. That is the point of
the uncertain bucket: the machine says "I don't know", a human looks,
and the log keeps the change visible.
