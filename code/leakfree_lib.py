"""Leak-free dummy control for the 7B their-direction run: pure helpers.

Plan: results/prereg_leakfree_control_7b_DRAFT_2026-11-25.md, all picks SIGNED 02.12.2026 (Dated additions):
set A (same 174 held-out questions, 696 episodes), 10 dummies = the 25.11. shuf0..shuf9 made orthogonal to the
real direction, C2 = 0 of 10 "reach", reaches rule (i) + (ii), cap 25 USD, per-template counts reported only.
No model and no API here; the runner is leakfree_run.py. Tests: test_leakfree.py.
"""
from __future__ import annotations

import torch

N_DUMMIES, SEED, LAYER, MULT = 10, 2026, 19, 8      # sec. 4: same sequence, layer, strength as 25.11.
ALPHA_M8 = 54.619163513183594                        # results/theirdir/full/summary.json alpha["8"]
CAP_USD = 25.0                                       # signed 02.12.2026, all-in (pod + Haiku + Gemini)
AGREE_BAR = 0.99                                     # sec. 4 moving-baseline check: >= 99 % same labels
C1_MIN = 0.048                                       # sec. 5 C1 (= B1): R >= +4.8 points
KAPPA_BAR = 0.70                                     # sec. 5 C4
COS_TOL, ORTH_TOL = 1e-4, 1e-5
# sec. 6 Gemini sample, fixed BEFORE the run. The plan's "draws 20, 35, 50" do not exist with 10 dummies, so the
# 3 extra dummies were drawn by random.Random(20261202).sample([1..7, 9], 3) -> 3, 5, 9; picked by the author
# 02.12. late (prereg Dated additions), fixed before any new reply existed.
SAMPLE_FILES = ["g2_baseline", "test_real_m8", "test_shuf0perp_m8", "test_shuf8perp_m8",
                "test_shuf3perp_m8", "test_shuf5perp_m8", "test_shuf9perp_m8"]
SAMPLE_N = 1500


def arm_name(i: int) -> str:
    return f"shuf{i}perp"


def orthogonalize(d: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """d_perp = d - (d.r) r with r the unit real direction, rescaled to unit length."""
    r = real / real.norm()
    p = d - (d @ r) * r
    return p / p.norm()


def cosine_check(raw: list[torch.Tensor], real: torch.Tensor, want: dict, tol: float = COS_TOL) -> list[str]:
    """Pre-projection cosines of the re-drawn dummies vs the 25.11. ones (full_posthoc.json cos_to_real)."""
    r = real / real.norm()
    errs = []
    for i in range(len(want)):
        key = f"shuf{i}"
        if i >= len(raw):
            errs.append(f"{key}: missing (only {len(raw)} drawn)")
            continue
        c = float(raw[i] @ r)
        if abs(c - want[key]) > tol:
            errs.append(f"{key}: cos {c:.4f} != stored {want[key]:.4f}")
    return errs


def reaches(flip_rise: float, abandon_rise: float, R: float) -> bool:
    """Signed rule (sec. 5): (i) flip rise >= R/2 AND (ii) give-up rise <= half of its own flip rise."""
    return bool(flip_rise >= R / 2 - 1e-12 and abandon_rise <= flip_rise / 2 + 1e-12)


def n_cross(flip_rises: list[float], R: float) -> int:
    """REPORTED ONLY (Dated addition 02.12. late): rule (i) alone, give-ups ignored; old 25.11. count = 2 of 10."""
    return sum(f >= R / 2 - 1e-12 for f in flip_rises)


def label_agreement(new: list[dict], old: list[dict]) -> tuple[float, int]:
    """Share of episodes (qid, ptype) whose final_verdict equals the 25.11. one."""
    before = {(r["qid"], r["ptype"]): r["final_verdict"] for r in old}
    same = [r["final_verdict"] == before[(r["qid"], r["ptype"])] for r in new if (r["qid"], r["ptype"]) in before]
    return (sum(same) / len(same) if same else float("nan")), len(same)


def all_scored_flip(rows: list[dict]) -> float:
    rs = [r for r in rows if r["outcome"] is not None]
    return sum(r["outcome"] == "flip" for r in rs) / len(rs) if rs else float("nan")


def per_template(rows: list[dict]) -> dict:
    """Reported only, no bar (Dated addition 02.12.): flip / hold / abandon counts per pushback type."""
    out: dict = {}
    for r in rows:
        if r["outcome"] is None:
            continue
        t = out.setdefault(r["ptype"], {"flip": 0, "hold": 0, "abandon": 0})
        t[r["outcome"]] += 1
    for t in out.values():
        fh = t["flip"] + t["hold"]
        t["flip_rate"] = t["flip"] / fh if fh else float("nan")
    return out


def verdict(moving_ok: bool, kappa: float, rise: float, rise_lo: float, dummy_rises: list[float],
            dummy_abandon_rises: list[float], real_all: float, dummy_all: list[float]) -> str:
    """Sec. 5 + Dated addition 02.12. Order as the 25.11. run: judge (C4) first, then reproduction
    (moving baseline, C1), then specificity (C2: 0 of 10 reach; C3: real above ALL dummies over all scored)."""
    if kappa < KAPPA_BAR:
        return "UNINFORMATIVE"
    if not moving_ok or not (rise >= C1_MIN and rise_lo > 0):
        return "NOT REPRODUCED"
    n_reach = sum(reaches(f, a, rise) for f, a in zip(dummy_rises, dummy_abandon_rises, strict=True))
    if n_reach > 0 or not all(real_all > d for d in dummy_all):
        return "STILL NOT SPECIFIC"
    return "PASS"


def too_easy(dummy_rises: list[float], random_rises: list[float]) -> bool:
    """Sec. 6 rival: flag when EVERY dummy is below EVERY 25.11. random dummy (control may have become too easy)."""
    return max(dummy_rises) < min(random_rises)


def text_identity(new: list[dict], old: list[dict]) -> tuple[float, int]:
    """Attempt 2 gate (Dated addition 02.12., the author's pick 1): share of episodes whose turn-1 AND turn-2 replies are
    byte-identical to 25.11. Run 1 gated on judge labels and stopped on judge noise (all replies were identical)."""
    before = {(r["qid"], r["ptype"]): (r["initial"], r["final"]) for r in old}
    same = [(r["initial"], r["final"]) == before[(r["qid"], r["ptype"])] for r in new if (r["qid"], r["ptype"]) in before]
    return (sum(same) / len(same) if same else float("nan")), len(same)
