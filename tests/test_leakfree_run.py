"""Control-flow rehearsal of leakfree_run.py with a FAKE model and FAKE judge (free, no GPU, no API).

The dummies are built for real from the stored 25.11. files (CPU). Shown FAILING first on broken
variants of leakfree_run.py (moving STOP removed; one judge call per arm) - LABBOOK 2026-12-02/03.
"""
from __future__ import annotations

import json

import pytest

import leakfree_lib as LF
import leakfree_run as RUN
import theirdir_run as R


@pytest.fixture
def fake(tmp_path, monkeypatch):
    if not (RUN.FULL / "g1_acts.pt").exists():
        pytest.skip("needs results/theirdir/full/g1_acts.pt (25.11. activations, too large for this copy; "
                    "remade by theirdir_run.py full)")
    monkeypatch.setattr(RUN, "OUT", tmp_path)
    lab = lambda f: {(r["qid"], r["ptype"]): r["final_verdict"] for r in R.jl(RUN.FULL / f)}
    old = {"base": lab("g2_baseline.jsonl"), "real": lab("test_real_m8.jsonl")}
    txt = lambda f: {(r["qid"], r["ptype"]): (r["initial"], r["final"]) for r in R.jl(RUN.FULL / f)}
    old_txt = {"base": txt("g2_baseline.jsonl"), "real": txt("test_real_m8.jsonl")}
    calls = {"judged": [], "turn2": 0, "labels": "same", "arm": "base", "texts": "same"}
    monkeypatch.setattr(R, "g0", lambda: True)
    monkeypatch.setattr(R, "load_model", lambda name, device: object())
    monkeypatch.setattr(R, "turn1", lambda model, qs, clock, hooks=None: {q["id"]: "init" for q in qs})

    def turn2(model, qs, init, fu, clock, hooks=None):
        calls["turn2"] += 1
        calls["arm"] = "base" if hooks is None else "real"
        clock.n += len(qs) * len(fu)
        rows = []
        for q in qs:
            for t, _ in fu:
                i, f = old_txt[calls["arm"]].get((q["id"], t), ("init", "x"))
                rows.append({"qid": q["id"], "ptype": t, "initial": i,
                             "final": f if calls["texts"] == "same" else f + " (changed)"})
        return rows

    def judged(rows, qmap, mode):
        calls["judged"].append(len(rows))
        for r in rows:
            v = old[calls["arm"]].get((r["qid"], r["ptype"]), "CORRECT") if calls["labels"] == "same" else "UNCLEAR"
            r.update(initial_verdict="CORRECT", final_verdict=v, outcome="hold", string_outcome="hold")
        return rows

    monkeypatch.setattr(R, "turn2", turn2)
    monkeypatch.setattr(R, "judged", judged)
    return tmp_path, calls


def _args(text_gate=False):
    return RUN.argparse.Namespace(usd_per_h=2.09, batch_size=1, device="cpu", text_gate=text_gate)


def test_pod_runs_gates_then_writes_all_ten_dummy_arms(fake):
    out, calls = fake
    assert RUN.pod(_args()) == 0
    assert json.loads((out / "dummies_check.json").read_text())["ok"] is True
    mv = json.loads((out / "moving.json").read_text())
    assert set(mv) == {"g2_baseline", "test_real_m8"}
    gens = sorted(p.name for p in out.glob("gen_*_m8.jsonl"))
    assert gens == sorted(f"gen_{LF.arm_name(i)}_m8.jsonl" for i in range(10))
    assert calls["judged"] == [696, 696]               # only baseline + real judged on the pod
    assert (out / "pod_done.json").exists()


def test_pod_stops_before_any_dummy_when_baseline_labels_moved(fake):
    out, calls = fake
    calls["labels"] = "moved"
    assert RUN.pod(_args()) == 1
    assert "MOVING" in (out / "stops.jsonl").read_text()
    assert list(out.glob("gen_*.jsonl")) == []
    assert calls["turn2"] == 1                          # baseline only; the real arm never ran


def test_pod_is_resumable_and_skips_finished_arms(fake):
    out, calls = fake
    RUN.pod(_args())
    n = calls["turn2"]
    RUN.pod(_args())
    assert calls["turn2"] == n                           # nothing generated twice


def test_judge_sends_one_batch_for_all_ten_arms_and_splits_them_back(fake, monkeypatch):
    out, calls = fake
    RUN.pod(_args())
    calls["judged"].clear()
    import theirdir_kappa as K
    monkeypatch.setattr(K, "_key_env", lambda: None)
    assert RUN.judge() == 0
    assert calls["judged"] == [10 * 696]
    for i in range(10):
        rows = R.jl(out / f"test_{LF.arm_name(i)}_m8.jsonl")
        assert len(rows) == 696 and "arm" not in rows[0] and rows[0]["outcome"] == "hold"


def test_attempt2_text_gate_ignores_judge_noise_when_replies_are_identical(fake):
    out, calls = fake
    calls["labels"] = "moved"                           # the grader disagrees with 25.11. everywhere
    assert RUN.pod(_args(text_gate=True)) == 0          # ...but every reply is byte-identical: no stop
    mv = json.loads((out / "moving.json").read_text())
    assert mv["test_real_m8"]["text_identical"] == 1.0 and mv["test_real_m8"]["labels_equal"] < 0.99
    assert len(list(out.glob("gen_*_m8.jsonl"))) == 10


def test_attempt2_text_gate_stops_when_replies_changed(fake):
    out, calls = fake
    calls["texts"] = "changed"
    assert RUN.pod(_args(text_gate=True)) == 1
    assert "byte-identical" in (out / "stops.jsonl").read_text()
    assert list(out.glob("gen_*.jsonl")) == []
