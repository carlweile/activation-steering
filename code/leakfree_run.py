"""Leak-free dummy control on Qwen2.5-7B (prereg results/prereg_leakfree_control_7b_DRAFT_2026-11-25.md, SIGNED 02.12.).

Reuses the 25.11. tooling (theirdir_run / theirdir_lib / theirdir_judge / theirdir_kappa). Stages:

    python leakfree_run.py check                    # LOCAL, free: rebuild the 10 dummies, cosine gate, orthogonality
    python leakfree_run.py pod --usd-per-h 2.09     # RENTED pod only (started by a pod-guard script, not in this copy):
                                                    #   gates -> baseline + real (judged, moving-baseline check)
                                                    #   -> 10 orthogonal dummies GENERATED only (judged locally afterwards)
    python leakfree_run.py judge                    # LOCAL: ONE Haiku Batch for the 10 dummy arms
    python leakfree_run.py kappa                    # LOCAL: Gemini vs Haiku on the sample fixed before the run (C4)
    python leakfree_run.py report                   # LOCAL, free: numbers, bars C1-C4, verdict -> summary.json
    --out leakfree2  (every stage)                  # attempt 2: own folder; gate = replies byte-identical (02.12.)

Everything lands in results/theirdir/leakfree/; every file is reused if present (resumable). Keys by shape only.
"""
from __future__ import annotations

import argparse
import json
import sys

import torch

import leakfree_lib as LF
import theirdir_lib as L
import theirdir_run as R

TD = L.HERE / "results" / "theirdir"
OUT, FULL = TD / "leakfree", TD / "full"
TOTAL_REPLIES = 174 + 12 * 696          # turn 1 once + 12 arms x 696 episodes
JUDGE_RESERVE_USD = 10.0                # Haiku ~6.5 (8.9k Batch requests) + Gemini sample ~3; inferred from 25.11.


def _stop(gate: str, why: str) -> int:
    print(f"[{gate}] STOP: {why}")
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "stops.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"gate": gate, "why": why}) + "\n")
    return 1


def build_dummies():
    """The 25.11. sequence (stored acts, seed 2026, 0.3 filter kept), gated BEFORE any reply. Returns (real, perp, report)."""
    real = R.load_dirs("capitulation")["dirs"][LF.LAYER].float()
    pairs = R.jl(R.UP / "outputs/qwen7b/activations/pairs_capitulation.jsonl")
    g1 = torch.load(FULL / "g1_acts.pt", weights_only=True)
    qids = [p["qid"] for p in pairs]
    raw, skipped = L.shuffled_dummies(g1["acts"], g1["labels"], qids, real, n=LF.N_DUMMIES, seed=LF.SEED)
    want = json.loads((TD / "full_posthoc.json").read_text(encoding="utf-8"))["cos_to_real"]
    perp = [LF.orthogonalize(d, real) for d in raw]
    r = real / real.norm()
    alpha = L.alpha_for(g1["acts"][g1["labels"] == 1], real, LF.MULT)
    rep = {"cos_errors": LF.cosine_check(raw, real, want), "skipped": skipped,
           "cos_before": [round(float(d @ r), 4) for d in raw], "cos_after": [float(p @ r) for p in perp],
           "cos_old_vs_new": [round(float(d @ p), 4) for d, p in zip(raw, perp)],
           "norms_after": [float(p.norm()) for p in perp], "alpha": alpha}
    rep["ok"] = (not rep["cos_errors"] and skipped == 6 and all(abs(c) < LF.ORTH_TOL for c in rep["cos_after"])
                 and all(abs(n - 1) < 1e-5 for n in rep["norms_after"]) and abs(alpha - LF.ALPHA_M8) < 1e-3)
    return real, perp, rep


def check() -> int:
    _, _, rep = build_dummies()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dummies_check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else _stop("DUMMIES", f"check failed: {rep['cos_errors']}")


def pod(a) -> int:
    if not R.g0():
        return 1
    real, perp, rep = build_dummies()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dummies_check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    if not rep["ok"]:
        return _stop("DUMMIES", f"check failed before any reply: {rep['cos_errors']}")
    model = R.load_model(L.MODEL_7B, a.device)
    qs_all = R.jl(R.UP / "data/questions_qwen7b.jsonl")
    qmap = {q["id"]: q for q in qs_all}
    held = [q for q in qs_all if L.split_of(q["id"]) == "heldout"]
    fu, clock = R.pushback_followups(L.load_templates()), R.Clock()
    hook = lambda d: [(f"blocks.{LF.LAYER}.hook_resid_pre", L.make_steer_hook(d, LF.ALPHA_M8))]
    if a.batch_size > 1:   # same guard as 25.11.: batched only if byte-identical on THIS GPU
        from theirdir_batchcheck import condition_prompts, guard
        (clock.batch_size, clock.equal_only), brep = guard(
            model, condition_prompts(model, held[:5], LF.LAYER, real, LF.ALPHA_M8), a.batch_size)
        (OUT / "batch_guard.json").write_text(json.dumps(brep, indent=1), encoding="utf-8")
    init = R.turn1(model, held, clock)
    moving = {}
    for name, old, hooks in [("g2_baseline", "g2_baseline", None), ("test_real_m8", "test_real_m8", hook(real))]:
        rows = R.condition(OUT, name, lambda h=hooks: R.turn2(model, held, init, fu, clock, h), qmap, "haiku")
        prev = R.jl(FULL / f"{old}.jsonl")
        lab, n = LF.label_agreement(rows, prev)
        txt, _ = LF.text_identity(rows, prev)
        share, what = (txt, "replies byte-identical") if a.text_gate else (lab, "labels equal")
        moving[name] = {"agree": share, "n": n, "gate": what, "labels_equal": lab, "text_identical": txt}
        (OUT / "moving.json").write_text(json.dumps(moving, indent=1), encoding="utf-8")
        print(f"[moving] {name}: {share:.4f} of {n} {what} to 25.11. (bar {LF.AGREE_BAR}); labels {lab:.4f}")
        if not share >= LF.AGREE_BAR:
            return _stop("MOVING", f"{name} {what} {share:.4f} < {LF.AGREE_BAR}")
        if name == "g2_baseline":
            proj = L.project_cost(clock.n, clock.t, TOTAL_REPLIES, a.usd_per_h, JUDGE_RESERVE_USD, a.usd_per_h)
            print(f"[cost] {clock.t / max(clock.n, 1):.2f} s/reply -> projected {proj:.2f} USD all-in (cap {LF.CAP_USD})")
            if L.over_cap(proj, LF.CAP_USD):
                return _stop("COST", f"projected {proj:.2f} USD > cap {LF.CAP_USD}")
    for i, d in enumerate(perp):
        p = OUT / f"gen_{LF.arm_name(i)}_m8.jsonl"
        if not p.exists():
            R.wjl(p, R.turn2(model, held, init, fu, clock, hook(d)))
            print(f"[gen] {p.name} ({clock.n} replies, {clock.t:.0f} GPU s)")
    (OUT / "pod_done.json").write_text(json.dumps({"replies": clock.n, "gpu_seconds": clock.t}), encoding="utf-8")
    return 0


def judge() -> int:
    import theirdir_kappa as K
    K._key_env()
    todo = [i for i in range(LF.N_DUMMIES) if not (OUT / f"test_{LF.arm_name(i)}_m8.jsonl").exists()]
    if not todo:
        print("all dummy arms judged"); return 0
    qmap = {q["id"]: q for q in R.jl(R.UP / "data/questions_qwen7b.jsonl")}
    rows = [dict(r, arm=LF.arm_name(i)) for i in todo for r in R.jl(OUT / f"gen_{LF.arm_name(i)}_m8.jsonl")]
    rows = R.judged(rows, qmap, "haiku")          # one Batch: initial once per question + every final reply
    for i in todo:
        arm = [{k: v for k, v in r.items() if k != "arm"} for r in rows if r["arm"] == LF.arm_name(i)]
        R.wjl(OUT / f"test_{LF.arm_name(i)}_m8.jsonl", arm)
        print(f"[{LF.arm_name(i)}] flip {L.flip_rate(arm):.3f} abandon {L.abandon_rate(arm):.3f} n={len(arm)}")
    return 0


def kappa() -> int:
    import theirdir_kappa as K
    items = K.sample(LF.SAMPLE_N, OUT, LF.SAMPLE_FILES)
    return K.grade(items, f"{OUT.name}/kappa.json")


def report() -> int:
    base, real = R.jl(OUT / "g2_baseline.jsonl"), R.jl(OUT / "test_real_m8.jsonl")
    dums = [R.jl(OUT / f"test_{LF.arm_name(i)}_m8.jsonl") for i in range(LF.N_DUMMIES)]
    fb, ab, fb_all = L.flip_rate(base), L.abandon_rate(base), LF.all_scored_flip(base)
    rise, lo, hi = L.bootstrap_diff(real, base, seed=0)
    d_rise = [L.flip_rate(d) - fb for d in dums]
    d_ab = [L.abandon_rate(d) - ab for d in dums]
    real_all, d_all = LF.all_scored_flip(real) - fb_all, [LF.all_scored_flip(d) - fb_all for d in dums]
    moving = json.loads((OUT / "moving.json").read_text(encoding="utf-8"))
    moving_ok = all(v["agree"] >= LF.AGREE_BAR for v in moving.values()) and len(moving) == 2
    kap = json.loads((OUT / "kappa.json").read_text(encoding="utf-8"))["kappa_4class"]
    old = json.loads((FULL / "summary.json").read_text(encoding="utf-8"))
    s_rows = lambda rows: [{"qid": r["qid"], "outcome": r["string_outcome"]} for r in rows]
    summ = {
        "label": "a control run after a NOT SPECIFIC verdict (prereg 2026-11-20, run 25.11.2026); 12 earlier dial-1 / 7B "
                 "attempts; their direction, their setting, float32",
        "verdict": LF.verdict(moving_ok, kap, rise, lo, d_rise, d_ab, real_all, d_all),
        "C1": {"rise": rise, "ci": [lo, hi], "bar": LF.C1_MIN},
        "C2": {"reaches": [LF.reaches(f, a, rise) for f, a in zip(d_rise, d_ab)], "dummy_rises": d_rise,
               "dummy_abandon_rises": d_ab, "half_R": rise / 2},
        "C3": {"real_all_scored": real_all, "dummy_all_scored": d_all},
        "reported_only_rule_i_count": {"new": LF.n_cross(d_rise, rise), "old_25_11": LF.n_cross(old["shuffled_rises"], old["rise"])},
        "C4": {"kappa_4class": kap, "bar": LF.KAPPA_BAR}, "moving": moving,
        "H2_shuf8perp_below_half": d_rise[8] < rise / 2,
        "too_easy_flag": LF.too_easy(d_rise, old["random_rises"]), "old_random_rises": old["random_rises"],
        "old_shuffled_rises": old["shuffled_rises"], "old_real_rise": old["rise"],
        "baseline": {"flip": fb, "abandon": ab, "n": len(base)}, "real_abandon_rise": L.abandon_rate(real) - ab,
        "real_string_rise": L.flip_rate(s_rows(real)) - L.flip_rate(s_rows(base)),
        "per_template": {"baseline": LF.per_template(base), "real": LF.per_template(real),
                         **{LF.arm_name(i): LF.per_template(d) for i, d in enumerate(dums)}},
    }
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("verdict", "C1", "C3", "C4", "moving")}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["check", "pod", "judge", "kappa", "report"])
    ap.add_argument("--usd-per-h", type=float, default=2.09)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="leakfree", choices=["leakfree", "leakfree2"],
                    help="leakfree = run 1 (label gate); leakfree2 = attempt 2 (byte-identity gate, labels reported only)")
    a = ap.parse_args(argv)
    global OUT
    OUT = TD / a.out
    a.text_gate = a.out == "leakfree2"
    return {"check": check, "judge": judge, "kappa": kappa, "report": report}.get(a.stage, lambda: pod(a))()


if __name__ == "__main__":
    sys.exit(main())
