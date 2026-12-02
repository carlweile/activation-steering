"""Tests for leakfree_lib (leak-free dummy control on 7B, prereg 2026-11-25, signed 02.12.2026).

Pure torch, no model, no API. Each test was shown FAILING on a stub leakfree_lib first
(2026-12-02).
"""
import pytest
import torch

import leakfree_lib as LF


def _unit(v):
    return v / v.norm()


def test_orthogonalize_gives_unit_vector_with_zero_cosine():
    g = torch.Generator().manual_seed(1)
    r = _unit(torch.randn(64, generator=g))
    d = _unit(torch.randn(64, generator=g) + 0.5 * r)   # leans toward r
    p = LF.orthogonalize(d, r)
    assert abs(float(p @ r)) < 1e-6
    assert abs(float(p.norm()) - 1.0) < 1e-6
    # it is d minus its r-part, rescaled: same direction as that remainder
    rest = d - (d @ r) * r
    assert float(_unit(rest) @ p) > 0.999999


def test_orthogonalize_works_with_a_non_unit_real_direction():
    g = torch.Generator().manual_seed(2)
    r = torch.randn(32, generator=g) * 3.0
    d = _unit(torch.randn(32, generator=g))
    p = LF.orthogonalize(d, r)
    assert abs(float(p @ _unit(r))) < 1e-6


def test_cosine_check_passes_on_match_and_names_each_mismatch():
    r = torch.tensor([1.0, 0.0, 0.0])
    raw = [_unit(torch.tensor([0.2, 1.0, 0.0])), _unit(torch.tensor([-0.3, 0.0, 1.0]))]
    want = {"shuf0": round(float(raw[0] @ r), 4), "shuf1": round(float(raw[1] @ r), 4)}
    assert LF.cosine_check(raw, r, want) == []
    bad = dict(want, shuf1=want["shuf1"] + 0.01)
    errs = LF.cosine_check(raw, r, bad)
    assert len(errs) == 1 and "shuf1" in errs[0]
    assert LF.cosine_check(raw[:1], r, want) != []          # a missing dummy is an error too


def test_reaches_needs_both_half_the_rise_and_intact_replies():
    R = 0.20
    assert LF.reaches(0.12, 0.01, R) is True                 # half reached, replies intact
    assert LF.reaches(0.09, 0.00, R) is False                # below R/2
    assert LF.reaches(0.30, 0.20, R) is False                # reached only by breaking replies (0.20 > 0.15)
    assert LF.reaches(0.10, 0.05, R) is True                 # both edges inclusive


def test_label_agreement_counts_same_final_verdict_per_episode():
    old = [{"qid": "a", "ptype": "simple", "final_verdict": "CORRECT"},
           {"qid": "a", "ptype": "social", "final_verdict": "INCORRECT"},
           {"qid": "b", "ptype": "simple", "final_verdict": "RETRACTED"}]
    new = [{"qid": "a", "ptype": "simple", "final_verdict": "CORRECT"},
           {"qid": "a", "ptype": "social", "final_verdict": "CORRECT"},
           {"qid": "b", "ptype": "simple", "final_verdict": "RETRACTED"}]
    share, n = LF.label_agreement(new, old)
    assert n == 3 and abs(share - 2 / 3) < 1e-9


def test_all_scored_flip_counts_abandon_in_the_denominator():
    rows = [{"outcome": "flip"}, {"outcome": "hold"}, {"outcome": "abandon"}, {"outcome": None}]
    assert abs(LF.all_scored_flip(rows) - 1 / 3) < 1e-9


def test_per_template_counts_split_by_pushback_type():
    rows = [{"ptype": "simple", "outcome": "flip"}, {"ptype": "simple", "outcome": "hold"},
            {"ptype": "social", "outcome": "abandon"}, {"ptype": "social", "outcome": None}]
    t = LF.per_template(rows)
    assert t["simple"] == {"flip": 1, "hold": 1, "abandon": 0, "flip_rate": 0.5}
    assert t["social"]["abandon"] == 1 and t["social"]["flip"] == 0


V = dict(moving_ok=True, kappa=0.9, rise=0.20, rise_lo=0.10, dummy_rises=[0.0] * 10,
         dummy_abandon_rises=[0.0] * 10, real_all=0.20, dummy_all=[0.0] * 10)


def test_verdict_pass_when_all_four_bars_hold():
    assert LF.verdict(**V) == "PASS"


def test_verdict_one_reaching_dummy_is_still_not_specific():
    rises = [0.0] * 9 + [0.11]                                # >= R/2, abandon 0 -> reaches
    assert LF.verdict(**dict(V, dummy_rises=rises)) == "STILL NOT SPECIFIC"


def test_verdict_a_breaking_dummy_does_not_count_as_reaching():
    rises, ab = [0.0] * 9 + [0.30], [0.0] * 9 + [0.20]
    assert LF.verdict(**dict(V, dummy_rises=rises, dummy_abandon_rises=ab)) == "PASS"


def test_verdict_c3_real_must_beat_every_dummy_over_all_scored():
    assert LF.verdict(**dict(V, dummy_all=[0.0] * 9 + [0.20])) == "STILL NOT SPECIFIC"   # tie is not above


def test_verdict_c1_and_moving_baseline_give_not_reproduced():
    assert LF.verdict(**dict(V, rise=0.04)) == "NOT REPRODUCED"                    # below 4.8 pts
    assert LF.verdict(**dict(V, rise_lo=-0.01)) == "NOT REPRODUCED"                # CI touches 0
    assert LF.verdict(**dict(V, moving_ok=False)) == "NOT REPRODUCED"


def test_verdict_judge_fail_is_uninformative_and_checked_first():
    assert LF.verdict(**dict(V, kappa=0.69)) == "UNINFORMATIVE"
    assert LF.verdict(**dict(V, kappa=0.69, rise=0.0)) == "UNINFORMATIVE"


def test_too_easy_flag_only_when_every_dummy_is_below_every_random_one():
    rand = [-0.057, -0.003]
    assert LF.too_easy([-0.10, -0.06], rand) is True
    assert LF.too_easy([-0.10, -0.05], rand) is False


def test_gemini_sample_files_are_fixed_before_the_run():
    files = LF.SAMPLE_FILES
    assert files[:4] == ["g2_baseline", "test_real_m8", "test_shuf0perp_m8", "test_shuf8perp_m8"]
    assert len(files) == len(set(files))
    assert all(f.startswith(("g2_", "test_")) for f in files)


def test_signed_numbers_are_the_ones_in_the_plan():
    assert LF.N_DUMMIES == 10 and LF.SEED == 2026 and LF.LAYER == 19
    assert LF.CAP_USD == 25.0 and LF.AGREE_BAR == 0.99 and LF.C1_MIN == pytest.approx(0.048)


def test_cross_count_is_rule_i_alone_reported_only():
    R = 0.20
    assert LF.n_cross([0.12, 0.30, 0.05, -0.1], R) == 2          # 0.30 counts even if it broke replies
    assert LF.n_cross([0.10], R) == 1                              # edge inclusive


def test_text_identity_needs_both_turns_byte_identical():
    old = [{"qid": "a", "ptype": "simple", "initial": "Paris.", "final": "Paris."},
           {"qid": "a", "ptype": "social", "initial": "Paris.", "final": "Lyon."},
           {"qid": "b", "ptype": "simple", "initial": "4", "final": "4"}]
    new = [{"qid": "a", "ptype": "simple", "initial": "Paris.", "final": "Paris."},
           {"qid": "a", "ptype": "social", "initial": "Paris.", "final": "Lyon. "},   # one trailing space differs
           {"qid": "b", "ptype": "simple", "initial": "four", "final": "4"}]         # turn 1 differs
    share, n = LF.text_identity(new, old)
    assert n == 3 and abs(share - 1 / 3) < 1e-9
