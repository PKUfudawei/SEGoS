"""Workflow retirement must use fresh, task-distinct, source-conditioned evidence."""
from unittest.mock import patch

import pytest
from segos.evolution import updates as u
from segos.evolution.pipeline import evolve_bundle_serial
from segos.evolution.workflow import STATE_KEY


def graph():
    return {"skills": [{"name": n, "description": n, "skill_dir": n, "inputs": [], "outputs": []}
                       for n in ("a", "b", "c")],
            "edges": [{"source": "a", "target": "b", "type": "workflow", "weight": .6},
                      {"source": "c", "target": "b", "type": "workflow", "weight": .6}]}


def signals(round_no, *, tasks=("t1", "t2"), used=(), reward=1):
    attempts = [dict(task_name=t, trial_dir=f"{t}-{j}", source_job=f"round{round_no}",
                     reward=reward, used_skills=list(used), queries=["q", "q"])
                for t in tasks for j in range(2)]
    return dict(evolution_attempt_policy="all_attempts", expected_attempts_per_task=2,
                attempts=attempts, trials={t: {} for t in tasks})


def evolve(g, s, out=None, *, surfaced=True, seeds=True):
    retrieval = {"seeds": [{"name": "a"}] if seeds else [],
                 "skills": [{"name": "b"}] if surfaced else []}
    with patch.object(u, "retrieve_bundle", return_value=retrieval):
        return evolve_bundle_serial(g, s, set(s["trials"]), "L1L2", out)


def edge(g, source="a"):
    return next((e for e in g["edges"] if e["source"] == source and e["type"] == "workflow"), None)


def test_two_rounds_attenuate_then_remove_and_preserve_other_sources(tmp_path):
    g = graph()
    first = evolve(g, signals(1), tmp_path / "one")
    assert edge(g)["weight"] == .6  # input is immutable
    assert edge(first)["weight"] == .3
    assert edge(first, "c")["weight"] == .6
    second = evolve(first, signals(2), tmp_path / "two")
    assert edge(second) is None
    assert edge(second, "c") is not None
    event = next(e for e in second[STATE_KEY]["history"] if e["action"] == "remove")
    assert event["negative_tasks"] == ["t1", "t2"]
    assert event["weight_before"] == .3
    assert (tmp_path / "two" / "delta_L1L2_workflow_retirement.json").exists()
    # A resumed computation from the same parent is identical, including caches.
    assert evolve(first, signals(2), tmp_path / "two") == second


def test_task_dedup_and_unexposed_or_failed_attempts_do_not_penalize():
    for s, kwargs in [(signals(1, tasks=("t1",)), {}),
                      (signals(1, reward=0), {}),
                      (signals(1), {"surfaced": False}),
                      (signals(1), {"seeds": False})]:
        assert edge(evolve(graph(), s, **kwargs))["weight"] == .6


def test_positive_in_either_attempt_vetoes_negative_and_resets_streak():
    first = evolve(graph(), signals(1))
    s = signals(2)
    s["attempts"][0]["used_skills"] = ["b"]
    second = evolve(first, s)
    assert second[STATE_KEY]["streaks"]["a|b|workflow"] == 0
    assert edge(second)["weight"] > .3
    third = evolve(second, signals(3))
    assert edge(third) is not None
    # Browsed successful use still vetoes, consistent with workflow induction.
    browsed = evolve(first, signals(2, used=("b",)), surfaced=False)
    assert browsed[STATE_KEY]["streaks"]["a|b|workflow"] == 0


def test_no_evidence_breaks_consecutive_streak_and_reuse_is_rejected():
    first = evolve(graph(), signals(1))
    with pytest.raises(ValueError, match="fresh attempts"):
        evolve(first, signals(1))
    gap = evolve(first, signals(2), surfaced=False)
    third = evolve(gap, signals(3))
    assert edge(third) is not None
    assert third[STATE_KEY]["streaks"]["a|b|workflow"] == 1


def test_deleted_edge_can_be_reinduced_without_inheriting_streak():
    removed = evolve(evolve(graph(), signals(1)), signals(2))
    restored = evolve(removed, signals(3, used=("b",)))
    assert edge(restored) is not None
    fourth = evolve(restored, signals(4))
    assert edge(fourth) is not None
    assert fourth[STATE_KEY]["streaks"]["a|b|workflow"] == 1


def test_heldout_feedback_does_not_count():
    s = signals(1, tasks=("t1",))
    s["attempts"] += signals(1, tasks=("heldout",))["attempts"]
    assert edge(evolve(graph(), s))["weight"] == .6


def test_ablation_breaks_streak_and_does_not_enable_retirement():
    first = evolve(graph(), signals(1))
    with patch.object(u, "retrieve_bundle", return_value={"seeds": [], "skills": []}):
        ablated = evolve_bundle_serial(first, signals(2), {"t1", "t2"}, "L2")
    assert ablated[STATE_KEY]["streaks"] == {}
    assert edge(evolve(ablated, signals(3))) is not None


def test_multiround_runner_uses_current_jobs_and_valid_helper_signatures(tmp_path, monkeypatch):
    import json
    import sys
    from unittest.mock import create_autospec
    from benchmarks.skillsbench.evo import multiround_evo as m
    from benchmarks.skillsbench.evo import run_full87_experiments as shared
    from segos.evolution.workflow import POLICY

    for name in ("t1", "t2"):
        (tmp_path / "tasks" / name).mkdir(parents=True)
    base = tmp_path / "base.json"
    base.write_text(json.dumps(graph()))
    seed = tmp_path / m.SEED_TREE / "1000" / "bundle_L1L2L3.json"
    seed.parent.mkdir(parents=True)
    seed.write_text(json.dumps(evolve(graph(), signals(0))))
    monkeypatch.setattr(m, "SKILLSBENCH_ROOT", tmp_path)
    monkeypatch.setattr(m, "build_token_sem_base", lambda *a: base)
    monkeypatch.setattr(m, "job_complete", lambda *a: True)
    jobs = []
    def parse(roots, *args, **kwargs):
        jobs.append(roots[0].name)
        s = signals(len(jobs))
        s["trial_count"] = 2
        return s
    monkeypatch.setattr(m.signals, "parse_jobs", parse)
    generator = create_autospec(shared.generate_tree)
    config = create_autospec(shared.make_config, return_value={})
    monkeypatch.setattr(m, "generate_tree", generator)
    monkeypatch.setattr(m, "make_config", config)
    monkeypatch.setattr(m, "write_yaml", lambda *a: None)
    monkeypatch.setattr(m, "attempt_token_stats", lambda *a: dict(
        T_M=1, token_metric="total", usage_coverage=1, n_missing_usage=0, n_tokens=4))
    monkeypatch.setattr(m, "pooled_reward_stats", lambda *a: dict(R=1, n_scored=4))
    # Exercise runner wiring without launching agent execution or LLM rewriting.
    def run(g, s, tasks, cond, out_dir=None):
        assert g[STATE_KEY]["policy"] == POLICY
        return evolve(g, s, out_dir)
    monkeypatch.setattr(shared, "evolve_bundle_serial", run)
    monkeypatch.setattr(sys, "argv", ["multiround", "--gos-workspace-dir", str(tmp_path),
                                      "--out-root", str(tmp_path / "out"), "--rounds", "2"])
    m.main()
    assert all("workflow-v1-full87-k1" in job for job in jobs)
    assert generator.call_count == config.call_count == 1
    saved = json.loads((tmp_path / "out/1000/round2/bundle.json").read_text())
    assert saved[STATE_KEY]["round"] == 2
    assert edge(saved) is None


def test_static_keeps_retirement_state_unchanged():
    g = evolve(graph(), signals(1))
    assert evolve_bundle_serial(g, {}, set(), "static") == g
