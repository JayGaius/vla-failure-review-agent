#!/usr/bin/env python3
"""Shared step-metrics recorder + thresholds (stdlib only, no mujoco/torch).

Used by: the eval-loop wrappers (imported from the wrapper's own directory
at run time; if the import fails, a --record_metrics run must FAIL LOUDLY,
never silently run without metrics), classify_episodes, and the CPU dry-run
tests.

Schema (9 fields per step):
per step: step, t, action, eef_pos, finger_qpos_mean, finger_qpos,
target_pos, placement_pos, target_eef_dist. Per-episode summary: steps,
duration_s, gripper_action_flips, finger_qpos_range, finger_mid_crossings,
target_path_length, max_target_eef_dist, final_target_pos,
final_target_placement_dist, degraded. Success is NEVER recorded here;
it is joined from official logs by episode index afterwards.
A recording failure never kills an episode (all recorder calls in the
wrappers are exception-guarded; inside the recorder, per-field failures
set degraded=True instead of raising).
"""

import json
import math
import os

# Thresholds: single source of truth. docs/RULES.md §4 lists
# the same numbers; the CPU dry-run asserts every literal below appears in
# that file. Do NOT change these after full-cell results exist (see
# docs/RULES.md: at most one logged amendment before that, if pilot traces
# show systematic misclassification).
THRESHOLDS = {
    "lift_z": 0.02,            # m, target z rise above origin for lift_onset
    "lift_debounce_steps": 5,  # consecutive steps satisfying lift_z
    "placement_radius": 0.10,  # m, horizontal eef-placement distance
    "grasp_reach_dist": 0.05,  # m, min target-eef distance for "reached"
    "origin_still_max": 0.01,  # m, max target displacement for "never moved"
    "grasp_flips_certain": 2,  # flips >= 2 -> grasp_slip certain
    "transport_rel_slip": 0.03,  # m, max ||r_t - r_lift|| in transport
    "transport_drop": 0.05,    # m, target z fall within transport
    "transport_separation": 0.08,  # m, target-eef distance = lost contact
    "placement_drop_z": 0.03,  # m, target z fall after placement_onset
    "placement_final_dist": 0.05,  # m, final target-placement distance
    "held_timeout_dist": 0.08,  # m, final target-eef distance = still held
}


class MetricsStepRecorder:
    """Per-episode step recorder. Body ids are resolved by the caller
    (set_bodies / set_bodies_from_model) after the first env reset, when
    the sim exists. record_step takes the raw sim object (robosuite-style:
    sim.data.body_xpos / sim.data.qpos); any per-field failure degrades
    the episode instead of raising.
    """

    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.episodes = []
        self.current = None
        self.ep_index = -1
        self.target_body_id = None
        self.eef_body_id = None
        self.placement_body_id = None
        self.finger_qpos_adr = []

    def set_bodies(self, target_body_id, eef_body_id, placement_body_id, finger_qpos_adr):
        self.target_body_id = target_body_id
        self.eef_body_id = eef_body_id
        self.placement_body_id = placement_body_id
        self.finger_qpos_adr = list(finger_qpos_adr or [])

    def set_bodies_from_model(self, model, target_body_id, target_name, contact_bodies):
        """Resolve eef / placement / finger ids from a MuJoCo model object.

        Tries robosuite-style name2id first (body_name2id / joint_name2id),
        then id2name scans. Every lookup is guarded: unresolvable ids stay
        None / [] (degraded recording, never a crash). target_body_id is
        supplied by the caller (already resolved per-task base); it is not
        re-resolved here.
        """
        eef_id = None
        for cand in ("gripper0_eef", "robot0_eef"):
            for form in (cand, cand + "_main"):
                try:
                    eef_id = model.body_name2id(form)
                    break
                except Exception:
                    continue
            if eef_id is not None:
                break
        if eef_id is None:
            try:
                for i in range(model.nbody):
                    nm = model.body_id2name(i)
                    if nm in ("gripper0_eef", "robot0_eef"):
                        eef_id = i
                        break
            except Exception:
                pass
        plc_id = None
        if contact_bodies:
            first = contact_bodies[0]
            for form in (first, first + "_main"):
                try:
                    plc_id = model.body_name2id(form)
                    break
                except Exception:
                    continue
            if plc_id is None:
                try:
                    for i in range(model.nbody):
                        nm = model.body_id2name(i)
                        if nm in (first, first + "_main"):
                            plc_id = i
                            break
                except Exception:
                    pass
        fadr = []
        for jn in ("gripper0_finger_joint1", "gripper0_finger_joint2"):
            try:
                jid = model.joint_name2id(jn)
                fadr.append(int(model.jnt_qposadr[jid]))
            except Exception:
                continue
        if not fadr:
            try:
                for i in range(model.njnt):
                    nm = model.joint_id2name(i)
                    if nm and "finger" in nm:
                        fadr.append(int(model.jnt_qposadr[i]))
            except Exception:
                pass
        self.set_bodies(target_body_id, eef_id, plc_id, fadr)
        return {"eef_body_id": eef_id, "placement_body_id": plc_id,
                "finger_qpos_adr": fadr}

    def begin_episode(self):
        import time as _time
        if self.current is not None and self.current["steps"]:
            self._flush_current()
        self.ep_index += 1
        self.current = {"episode_index": self.ep_index, "steps": [],
                        "t_start": _time.time(), "degraded": False}

    def record_step(self, action, sim):
        import time as _time
        if self.current is None:
            self.begin_episode()
        try:
            data = sim.data
        except Exception:
            self.current["degraded"] = True
            return
        step = {"step": len(self.current["steps"]),
                "t": _time.time() - self.current["t_start"]}
        try:
            act = action.tolist() if hasattr(action, "tolist") else list(action)
            step["action"] = [float(x) for x in act]
        except Exception:
            step["action"] = None
        try:
            if self.finger_qpos_adr:
                vals = [float(data.qpos[a]) for a in self.finger_qpos_adr]
                step["finger_qpos_mean"] = sum(vals) / len(vals)
                step["finger_qpos"] = vals
            else:
                step["finger_qpos_mean"] = None
        except Exception:
            step["finger_qpos_mean"] = None
            self.current["degraded"] = True
        try:
            if self.target_body_id is not None:
                step["target_pos"] = [float(x) for x in data.body_xpos[self.target_body_id]]
            else:
                step["target_pos"] = None
        except Exception:
            step["target_pos"] = None
            self.current["degraded"] = True
        try:
            if self.eef_body_id is not None:
                step["eef_pos"] = [float(x) for x in data.body_xpos[self.eef_body_id]]
            else:
                step["eef_pos"] = None
        except Exception:
            step["eef_pos"] = None
            self.current["degraded"] = True
        try:
            if step["target_pos"] is not None and step["eef_pos"] is not None:
                step["target_eef_dist"] = math.sqrt(sum(
                    (a - b) ** 2 for a, b in zip(step["target_pos"], step["eef_pos"])))
            else:
                step["target_eef_dist"] = None
        except Exception:
            step["target_eef_dist"] = None
        try:
            if self.placement_body_id is not None:
                step["placement_pos"] = [float(x) for x in data.body_xpos[self.placement_body_id]]
            else:
                step["placement_pos"] = None
        except Exception:
            step["placement_pos"] = None
        self.current["steps"].append(step)

    def _flush_current(self):
        cur = self.current
        steps = cur["steps"]
        if not steps:
            self.current = None
            return
        acts = [s["action"] for s in steps if s.get("action")]
        flips = 0
        if acts and len(acts[0]) >= 1:
            prev = None
            for a in acts:
                g = a[-1] > 0
                if prev is not None and g != prev:
                    flips += 1
                prev = g
        fq = [s["finger_qpos_mean"] for s in steps if s.get("finger_qpos_mean") is not None]
        if fq:
            mid = (min(fq) + max(fq)) / 2.0
            crossings = 0
            prev = None
            for v in fq:
                side = v > mid
                if prev is not None and side != prev:
                    crossings += 1
                prev = side
            fq_range = [min(fq), max(fq)]
        else:
            crossings, fq_range = 0, None
        path = 0.0
        prev_tp = None
        for s in steps:
            tp = s.get("target_pos")
            if tp is not None and prev_tp is not None:
                path += math.sqrt(sum((a - b) ** 2 for a, b in zip(tp, prev_tp)))
            if tp is not None:
                prev_tp = tp
        dists = [s["target_eef_dist"] for s in steps if s.get("target_eef_dist") is not None]
        last = steps[-1]
        final_pd = None
        if last.get("target_pos") is not None and last.get("placement_pos") is not None:
            final_pd = math.sqrt(sum((a - b) ** 2 for a, b in zip(
                last["target_pos"], last["placement_pos"])))
        summary = {
            "episode_index": cur["episode_index"],
            "steps": len(steps),
            "duration_s": last["t"] - steps[0]["t"] if len(steps) > 1 else 0.0,
            "gripper_action_flips": flips,
            "finger_qpos_range": fq_range,
            "finger_mid_crossings": crossings,
            "target_path_length": path,
            "max_target_eef_dist": max(dists) if dists else None,
            "final_target_pos": last.get("target_pos"),
            "final_target_placement_dist": final_pd,
            "degraded": cur["degraded"],
        }
        self.episodes.append({"episode_index": cur["episode_index"],
                              "summary": summary, "steps": steps})
        self.current = None

    def finish(self):
        if self.current is not None and self.current["steps"]:
            self._flush_current()
        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, "metrics.jsonl"), "w") as f:
            for ep in self.episodes:
                f.write(json.dumps(ep, default=str) + "\n")
        with open(os.path.join(self.output_dir, "metrics_summary.json"), "w") as f:
            json.dump([ep["summary"] for ep in self.episodes], f, indent=2, default=str)
        return [ep["summary"] for ep in self.episodes]
