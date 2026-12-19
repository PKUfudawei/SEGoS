"""Evidence-driven workflow retirement; query exposure is replayed, not logged."""
from __future__ import annotations

import hashlib
import json
from segos.evolution import updates as u

POLICY = "workflow-retirement-v1"
STATE_KEY = "segos_workflow_retirement"
NEGATIVE_TASK_MIN = 2
SCALE = 0.5
CONSECUTIVE_ROUNDS = 2


def prepare_retirement(bundle, signals, tasks):
    """Inspect only existing workflow edges on the frozen pre-update graph.

    Successful source-seeded use vetoes negative evidence, including use found
    by browsing. Negative evidence additionally requires replayed bundle exposure.
    An ineligible round breaks a streak; repeated attempts cannot advance it.
    """
    records = u.training_attempts(signals, tasks)
    previous = bundle.get(STATE_KEY, {})
    if previous and previous.get("policy") != POLICY:
        raise ValueError("Unknown workflow retirement state policy")
    identities = []
    for task, trial, _ in records:
        if not trial.get("trial_dir"):
            raise ValueError("Workflow retirement requires identifiable raw attempts")
        identities.append(hashlib.sha256(json.dumps(
            [task, trial.get("source_job", ""), trial["trial_dir"]]
        ).encode()).hexdigest())
    seen = set(previous.get("seen_attempts", []))
    if seen.intersection(identities):
        raise ValueError("Workflow retirement requires fresh attempts; evidence already consumed")
    edges = {u.edge_key(e): e for e in bundle.get("edges", []) if e.get("type") == "workflow"}
    evidence = {k: {"negative": {}, "positive": {}} for k in edges}
    by_source = {}
    for key, edge in edges.items():
        by_source.setdefault(edge["source"], []).append((key, edge["target"]))
    for task, trial, _ in records:
        if (trial.get("reward") or 0) < u.SUCCESS_REWARD:
            continue
        used = set(trial.get("used_skills") or [])
        for query in sorted(set(trial.get("queries") or [])):
            result = u.retrieve_bundle(bundle, query)
            surfaced = {s["name"] for s in result.get("skills", [])}
            seeds = {s["name"] for s in result.get("seeds", [])}
            for source in seeds:
                for key, target in by_source.get(source, []):
                    kind = "positive" if target in used else "negative" if target in surfaced else None
                    if kind:
                        witness = {"task": task, "source_job": trial.get("source_job", ""),
                                   "trial_dir": trial["trial_dir"], "query": query,
                                   "reward": trial["reward"]}
                        evidence[key][kind].setdefault(task, []).append(witness)
    round_number = previous.get("round", 0) + 1
    streaks, scale, remove, events = {}, {}, [], []
    for key, edge in sorted(edges.items()):
        ev = evidence[key]
        qualifies = len(ev["negative"]) >= NEGATIVE_TASK_MIN and not ev["positive"]
        streak = previous.get("streaks", {}).get(key, 0) + 1 if qualifies else 0
        action = "retain"
        if streak >= CONSECUTIVE_ROUNDS:
            remove.append(key)
            action = "remove"
        else:
            streaks[key] = streak
            if qualifies:
                scale[key] = SCALE
                action = "attenuate"
            elif ev["positive"]:
                action = "reset_positive"
        events.append({"edge": key, "round": round_number, "action": action,
                       "negative_tasks": sorted(ev["negative"]),
                       "positive_tasks": sorted(ev["positive"]),
                       "negative_witnesses": [w for ws in ev["negative"].values() for w in ws],
                       "positive_witnesses": [w for ws in ev["positive"].values() for w in ws],
                       "consecutive_negative_rounds": streak,
                       "weight_before": edge.get("weight", 0),
                       "weight_after_attenuation": edge.get("weight", 0) * scale.get(key, 1)
                           if action != "remove" else None})
    state = {"policy": POLICY, "round": round_number, "streaks": streaks,
             "seen_attempts": sorted(seen.union(identities)),
             "negative_task_min": NEGATIVE_TASK_MIN, "scale": SCALE,
             "consecutive_rounds": CONSECUTIVE_ROUNDS,
             "exposure_source": "query_replay_on_pre_update_graph",
             "source_graph_sha256": hashlib.sha256(json.dumps(
                 {k: v for k, v in bundle.items() if k != STATE_KEY}, sort_keys=True
             ).encode()).hexdigest(),
             "history": previous.get("history", []) + events}
    return {"remove": remove, "scale": scale, "state": state, "events": events}
