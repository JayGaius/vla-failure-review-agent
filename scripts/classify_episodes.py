#!/usr/bin/env python3
"""Classify step-metric episodes into stage + slip subtypes (CPU, stdlib only).

Rules: docs/RULES.md. Thresholds are imported from
step_metrics_common.THRESHOLDS (single source of truth); the
rules file lists the same numbers and the dry-run asserts they match.

Inputs (per task dir):
  metrics.jsonl  -- from MetricsStepRecorder (same fields).
  episodes.csv   -- official success table (columns: episode_in_task,
                   success, ...). For log-based success, pass
                   --official_log <log> instead: success is parsed
                   from "Success: True/False" lines in task order.
Outputs (in --output_dir, default: <task_dir>):
  step_labels.csv, step_labels_summary.json, and (if --video_class_csv
  given) family_agreement.json.
Success is NEVER overridden: official success=True forces label "success"
(phases still reported). uncertain labels are counted separately and
never merged into certain headline counts.

Labels:
  success, grasp_slip (certain), grasp_slip_uncertain, no_contact,
  grasp_no_attempt, transport_slip, transport_hold_timeout, transport_other,
  placement_drop, placement_timeout, placement_other, no_data.
Families (for video agreement): grasp_slip*/transport_slip -> "slip";
placement_drop/placement_timeout/transport_hold_timeout -> "timeout";
no_contact/grasp_no_attempt -> "no_contact"; success -> "success";
*_other/no_data -> "unclassified" (always needs_video_review).
"""
import argparse
import csv
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from step_metrics_common import THRESHOLDS as T


def _median3(vals):
    vals = sorted(vals)
    return vals[len(vals) // 2]


def _dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def classify_episode(steps, degraded=False):
    """Return (label, certainty, info dict). steps: list of step dicts."""
    info = {"degraded": bool(degraded), "needs_video_review": bool(degraded)}
    if not steps:
        return "no_data", "uncertain", {**info, "needs_video_review": True,
                                        "phase_reached": "none"}
    tps = [s.get("target_pos") for s in steps]
    tps_ok = [p for p in tps if p is not None]
    if not tps_ok:
        return "no_data", "uncertain", {**info, "needs_video_review": True,
                                        "phase_reached": "none"}
    origin = [_median3([p[i] for p in tps_ok[:3]]) for i in range(3)]
    origin_z = origin[2]
    # Lift onset: first step with z >= origin_z + lift_z for debounce steps.
    lift = None
    run = 0
    for i, s in enumerate(steps):
        tp = s.get("target_pos")
        if tp is not None and tp[2] >= origin_z + T["lift_z"]:
            run += 1
            if run >= T["lift_debounce_steps"] and lift is None:
                lift = i - T["lift_debounce_steps"] + 1
                break
        else:
            run = 0
    # Placement position: median over episode (if any).
    pps = [s.get("placement_pos") for s in steps if s.get("placement_pos") is not None]
    plc = [_median3([p[i] for p in pps]) for i in range(3)] if pps else None
    # Placement onset: first step after lift with horizontal eef-placement dist < radius.
    placement = None
    if lift is not None and plc is not None:
        for i in range(lift, len(steps)):
            ep = steps[i].get("eef_pos")
            if ep is not None and math.hypot(ep[0] - plc[0], ep[1] - plc[1]) < T["placement_radius"]:
                placement = i
                break
    dists = [s.get("target_eef_dist") for s in steps if s.get("target_eef_dist") is not None]
    min_dist = min(dists) if dists else None
    max_disp = max((_dist(p, origin) for p in tps_ok), default=0.0)
    acts = [s["action"] for s in steps if s.get("action")]
    flips = 0
    if acts and len(acts[0]) >= 1:
        prev = None
        for a in acts:
            g = a[-1] > 0
            if prev is not None and g != prev:
                flips += 1
            prev = g
    last = steps[-1]
    final_dist = last.get("target_eef_dist")
    final_pd = None
    if last.get("target_pos") is not None and last.get("placement_pos") is not None:
        final_pd = _dist(last["target_pos"], last["placement_pos"])
    info.update({
        "lift_onset_step": lift,
        "placement_onset_step": placement,
        "min_target_eef_dist": min_dist,
        "max_target_displacement": max_disp,
        "gripper_action_flips": flips,
        "final_target_eef_dist": final_dist,
        "final_target_placement_dist": final_pd,
        "phase_reached": ("placement" if placement is not None
                          else "transport" if lift is not None else "grasp"),
    })
    if lift is None:
        if (min_dist is not None and min_dist < T["grasp_reach_dist"]
                and max_disp < T["origin_still_max"]):
            if flips >= T["grasp_flips_certain"]:
                return "grasp_slip", "certain", info
            if flips == 1:
                info["needs_video_review"] = True
                return "grasp_slip_uncertain", "uncertain", info
            info["needs_video_review"] = True
            return "grasp_no_attempt", "uncertain", info
        if min_dist is not None and min_dist >= T["grasp_reach_dist"]:
            return "no_contact", "certain", info
        info["needs_video_review"] = True
        return "grasp_no_attempt", "uncertain", info
    # Transport phase: lift .. placement (or end).
    t_end = placement if placement is not None else len(steps)
    r_lift = None
    seg = steps[lift:t_end]
    for s in seg:
        if s.get("target_pos") is not None and s.get("eef_pos") is not None:
            r_lift = [a - b for a, b in zip(s["target_pos"], s["eef_pos"])]
            break
    max_rel = 0.0
    max_sep = 0.0
    zmax = None
    zmin_after_max = None
    cur_max = None
    for s in seg:
        tp, ep = s.get("target_pos"), s.get("eef_pos")
        if tp is not None and ep is not None:
            if r_lift is not None:
                r = [a - b for a, b in zip(tp, ep)]
                max_rel = max(max_rel, _dist(r, r_lift))
            d = _dist(tp, ep)
            max_sep = max(max_sep, d)
        if tp is not None:
            if cur_max is None or tp[2] > cur_max:
                cur_max = tp[2]
                zmin_after_max = tp[2]
            elif tp[2] < zmin_after_max:
                zmin_after_max = tp[2]
    transport_drop = (cur_max - zmin_after_max) if (cur_max is not None and zmin_after_max is not None) else 0.0
    info.update({"max_transport_rel_displacement": max_rel,
                 "max_transport_separation": max_sep,
                 "transport_drop": transport_drop})
    if placement is None:
        if (max_rel > T["transport_rel_slip"] or transport_drop > T["transport_drop"]
                or max_sep > T["transport_separation"]):
            return "transport_slip", "certain", info
        if final_dist is not None and final_dist < T["held_timeout_dist"]:
            return "transport_hold_timeout", "certain", info
        info["needs_video_review"] = True
        return "transport_other", "uncertain", info
    # Placement phase: placement .. end.
    pseg = steps[placement:]
    pmax = None
    pmin_after = None
    for s in pseg:
        tp = s.get("target_pos")
        if tp is not None:
            if pmax is None or tp[2] > pmax:
                pmax = tp[2]
                pmin_after = tp[2]
            elif tp[2] < pmin_after:
                pmin_after = tp[2]
    pdrop = (pmax - pmin_after) if (pmax is not None and pmin_after is not None) else 0.0
    info["placement_drop"] = pdrop
    if pdrop > T["placement_drop_z"]:
        return "placement_drop", "certain", info
    if final_pd is not None and final_pd > T["placement_final_dist"]:
        # Gripper opened at end is implied by placement phase + final error;
        # a held-to-timeout case has small final_pd (still over target zone),
        # so a large final_pd after placement onset reads as dropped/misplaced.
        # Distinguish: if still held (final_dist small), it is a timeout, not a drop.
        if final_dist is None or final_dist >= T["held_timeout_dist"]:
            return "placement_drop", "certain", info
    if final_dist is not None and final_dist < T["held_timeout_dist"]:
        return "placement_timeout", "certain", info
    info["needs_video_review"] = True
    return "placement_other", "uncertain", info


FAMILY = {
    "grasp_slip": "slip", "grasp_slip_uncertain": "slip",
    "transport_slip": "slip",
    "placement_drop": "timeout", "placement_timeout": "timeout",
    "transport_hold_timeout": "timeout",
    "no_contact": "no_contact", "grasp_no_attempt": "no_contact",
    "success": "success",
    "transport_other": "unclassified", "placement_other": "unclassified",
    "no_data": "unclassified",
}


def parse_success_log(log_path):
    out = []
    with open(log_path) as f:
        for line in f:
            if "Success:" in line:
                out.append("True" in line.split("Success:")[1])
    return out


def main():
    p = argparse.ArgumentParser(description="Classify step-metric episodes (CPU).")
    p.add_argument("--task_dir", required=True, help="dir with metrics.jsonl")
    p.add_argument("--episodes_csv", default=None, help="episodes.csv (official success)")
    p.add_argument("--official_log", default=None, help="official log (Success: lines, task order)")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--video_class_csv", default=None, help="optional video 5-class CSV for agreement")
    p.add_argument("--video_label_col", default="primary_class")
    args = p.parse_args()
    out_dir = args.output_dir or args.task_dir
    os.makedirs(out_dir, exist_ok=True)
    eps = []
    with open(os.path.join(args.task_dir, "metrics.jsonl")) as f:
        for line in f:
            line = line.strip()
            if line:
                eps.append(json.loads(line))
    if args.episodes_csv:
        succ = {}
        with open(args.episodes_csv, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    succ[int(row["episode_in_task"])] = bool(int(row["success"]))
                except Exception:
                    continue
    elif args.official_log:
        vals = parse_success_log(args.official_log)
        succ = {i: v for i, v in enumerate(vals)}
    else:
        raise SystemExit("need --episodes_csv or --official_log (official success source)")
    rows = []
    for ep in eps:
        idx = ep["episode_index"]
        official = succ.get(idx)
        label, cert, info = classify_episode(ep["steps"], ep["summary"].get("degraded", False))
        if official is True:
            label, cert = "success", "certain"
        elif official is None:
            label, cert = "no_data", "uncertain"
            info["needs_video_review"] = True
        rows.append({"episode_index": idx, "official_success": official,
                     "label": label, "certainty": cert, **info})
    with open(os.path.join(out_dir, "step_labels.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["episode_index"])
        w.writeheader()
        w.writerows(rows)
    counts = {}
    for r in rows:
        counts[(r["label"], r["certainty"])] = counts.get((r["label"], r["certainty"]), 0) + 1
    summary = {
        "task_dir": args.task_dir,
        "n_episodes": len(rows),
        "n_official_success": sum(1 for r in rows if r["official_success"] is True),
        "label_counts": {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())},
        "needs_video_review": [r["episode_index"] for r in rows if r["needs_video_review"]],
        "success_join_check": "PASS" if all(r["official_success"] is not None for r in rows) else "FAIL: missing official success",
    }
    with open(os.path.join(out_dir, "step_labels_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    if args.video_class_csv:
        vmap = {}
        with open(args.video_class_csv, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    vmap[int(row.get("episode_in_task", row.get("episode_index")))] = row[args.video_label_col]
                except Exception:
                    continue
        agree = dis = uncl = 0
        mism = []
        for r in rows:
            v = vmap.get(r["episode_index"])
            if v is None:
                continue
            vf = "slip" if "滑移" in str(v) else ("timeout" if "超时" in str(v)
                 else ("no_contact" if "未接触" in str(v) else "other"))
            cf = FAMILY.get(r["label"], "unclassified")
            if cf == "unclassified" or vf == "other":
                uncl += 1
            elif cf == vf:
                agree += 1
            else:
                dis += 1
                mism.append({"episode_index": r["episode_index"],
                             "classifier": r["label"], "video": v})
        with open(os.path.join(out_dir, "family_agreement.json"), "w") as f:
            json.dump({"agree": agree, "disagree": dis, "unclassified_or_other": uncl,
                       "mismatches": mism,
                       "note": "On disagreement, video wins; classifier label is kept only as a flagged subtype."},
                      f, indent=2, default=str)
    print(f"classified {len(rows)} episodes -> {out_dir}/step_labels.csv "
          f"(success_join={summary['success_join_check']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
