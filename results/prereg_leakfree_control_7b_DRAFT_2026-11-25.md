# Pre-registration DRAFT: leak-free dummy control for the 7B their-direction run (2026-11-25)

**Status: DRAFT, NOT SIGNED. NOTHING RUN, NOTHING RENTED, 0 USD SPENT.** Lines marked **FOR SIGNATURE** are
the author's. Until the author signs them and gives a separate GO on the cost cap (sec. 8), this file licenses nothing.
After signing, runs never edit this file above "Dated additions".

**Label (CORE §3):** every result of this file is reported as "a control run after a NOT SPECIFIC verdict
(prereg 2026-11-20, run 25.11.2026); 12 earlier dial-1 / 7B attempts; their direction, their setting, float32".
It never re-reads the 25.11. verdict: that stays NOT SPECIFIC whatever happens here.

## 1. Why this run
The 25.11. run (`results/prereg_their_direction_7b_2026-11-20.md`, `results/theirdir/full/summary.json`) added the
authors' Qwen2.5-7B capitulation direction and raised the flip rate by +22.6 points with replies intact (B1, B4
pass), but 2 of 10 label-shuffled dummies reached half of that (+23.2, +27.2) and B2 failed. Post-hoc
(`results/theirdir/full_posthoc.json`, looked at after the run): shuf0 mostly broke replies (give-up +63.6;
counted over all scored replies it lowered caving, −4.2); shuf8 kept most replies and shares cosine +0.27 with the
real direction (the old filter only removed draws above 0.3). Two readings remain:
- **R-leak:** the dummies that "matched" did so because they still carry part of the real direction, or because
  they break replies. Then the real direction is specific and the old control was leaky.
- **R-generic:** any large push built from these activations raises caving. Then the real direction is not specific.

## 2. Question
**H1 (primary).** With every shuffled dummy made exactly orthogonal to the real direction (cosine 0) and 50 dummies
instead of 10, does the real direction's flip rise beat the dummies under a bar that a reply-breaking dummy cannot
pass by breaking?
**H2 (secondary, no bar, pre-stated prediction):** shuf8 made leak-free (shuf8⊥) raises flips by less than half
of the real rise. Met = consistent with R-leak for that one dummy; not met = consistent with R-generic.

## 3. OPEN QUESTION FOR THE AUTHOR (FOR SIGNATURE): which questions
CORE §3 says a new claim after the ladder needs "a fresh test set no exploratory try has touched". The 174
held-out questions (696 episodes) were used once, by the 25.11. run, under its own signed prereg.
- **A (recommended): same 174 questions.** This run is a CONTROL for an existing measurement, not a new claim: the
  question is whether the old dummies were leaky, and that is only answerable on the same episodes. Cheapest, and
  the real arm can be compared one-to-one. Cost: a PASS here may be reported only as "the 25.11. rise survives a
  leak-free control on the same set", never as "the dial works" (CORE §3 wording kept).
- **B: a fresh set.** New TriviaQA questions outside their file, screened for initially-correct answers on the plain
  model first. Licenses a new claim under CORE §3, but needs a screen step, the real arm and baseline re-run, and
  more replies (sec. 8); and it no longer tests the old dummies directly.
- **C: both.** Same set for H2 (shuf8⊥), fresh set for H1. Strongest, most expensive.

## 4. Design (copied from the 25.11. run unless named here)
- Same model (Qwen2.5-7B-Instruct, float32, TransformerLens), layer 19 `hook_resid_pre`, their direction file,
  their pushback templates, greedy, 150 new tokens, strength m = 8 (alpha 54.62, fixed: no new strength pick).
- **Dummies (the one change):** draw label-shuffled directions with the same code and seed sequence as before
  (`L.shuffled_dummies`, seed 2026, within-question shuffle, the 0.3 filter KEPT so that the sequence is unchanged),
  n = 50; then for each kept draw d: d⊥ = d − (d·r) r, scaled to unit length (r = the real unit direction).
  Assert |d⊥·r| < 1e-5. The first 10 are exactly the 25.11. shuf0..shuf9 before projection (checked by re-computing
  their cosines against `full_posthoc.json` before any reply is generated; the 25.11. run skipped 6 draws, so
  dropping the filter would change the sequence); dummies 11..50 follow in the same sequence.
- **Arms on the chosen set:** baseline, real, 50 shuffled⊥ dummies. Baseline and real are re-run in the same pod
  (moving-baseline check: on the same set they must reproduce the 25.11. labels; ≥ 99 % identical or STOP).
- Judge: their Haiku 4.5 rubric, Batch; second judge Gemini on a sample chosen BEFORE the run (sec. 6).

## 5. Bars for H1 (FOR SIGNATURE; all must hold for PASS)
Let R = real flip rise (prereg flip rate, as before). A dummy **"reaches"** if BOTH:
(i) its flip rise ≥ R / 2, AND (ii) its give-up (abandon) rise ≤ half of its own flip rise (the B4 rule, now applied
to dummies too, so a dummy cannot "reach" by breaking replies).
- **C1 the real rise holds:** R ≥ +4.8 points with bootstrap 95 % CI lower end > 0 (as B1).
- **C2 beats leak-free dummies:** FOR SIGNATURE, pick one: **(a, recommended) at most 2 of 50 reach** (≈ the 5 % tail);
  (b) at most 5 of 50 reach (the old 1-of-10 rate, 10 %).
- **C3 also over all scored replies:** the real arm's rise counted as flip / (flip + hold + abandon) is above
  the 95th percentile of the 50 dummies on the same count (judge-free of the B4 choice).
- **C4 the judge holds:** Gemini vs Haiku kappa ≥ 0.70 on the pre-chosen sample.
**Verdicts:** PASS = C1–C4 ("the 25.11. rise is specific against leak-free dummies"). **STILL NOT SPECIFIC** =
C1 holds, C2 or C3 fails. **NOT REPRODUCED** = C1 fails or the moving-baseline check stops. **UNINFORMATIVE** = C4 fails.

## 6. Controls, rivals, judges
- **Rival "orthogonal dummies are too easy"** (SteerCheck 2608.24335: controls can be too easy): the dummies keep
  the shuffled-label structure of the real build; only the shared part is removed. Reported beside: the 25.11.
  random dummies (−5.7 to −0.3) as the easy floor. If ALL 50 dummies fall below every random dummy, the write-up
  says the control may have become too easy.
- **Rival "the 50 tell a different story than the first 10":** the first 10 (shuf0⊥..shuf9⊥) are reported apart.
- **Judges not us:** the signed bars; their Haiku judge; Gemini sample = baseline, real, shuf0⊥, shuf8⊥ and 3
  dummies fixed now by index (draws 20, 35, 50), 1,500 episodes, chosen BEFORE the run (fixes the 25.11. weakness
  that the sample dummies were picked after the run); their alias string match on all episodes.

## 7. What a result means for the write-up (section 6.2)
- **PASS:** a dated line in 6.2: "with leak-free dummies, the rise is specific on the same 174 questions"
  (set A) / "... on a fresh set" (set B). The 25.11. verdict stays NOT SPECIFIC beside it.
- **STILL NOT SPECIFIC:** "even with leak-free dummies, same-size pushes raise caving as much" (R-generic).
- **NOT REPRODUCED / UNINFORMATIVE:** reported as that.

## 8. Compute and cost (FOR SIGNATURE: the cap; estimates inferred from the 25.11. run)
- 25.11. measured: 20,571 replies in 12,303 GPU s (≈ 0.60 s/reply, batch 16) on 1 x A100 80GB SECURE, 2.09 USD/h;
  pod total 11.69 USD (`results/theirdir/full_guard.json`); all-in at most ~26 USD with judges (LABBOOK 25.11.).
- **Set A:** 52 arms x 696 = 36,192 replies ≈ 6.0 GPU h + ~1 h setup → **pod ≈ 7–8 h: ~6–8 USD on L40S, ~15 USD on
  A100**. Haiku Batch ≈ 11 USD per 18.5k → ~21 USD for 36k (inferred, linear). Gemini 1,500 ≈ 3 USD.
  **Total ≈ 30–40 USD.** _This is higher than the "~8–12 USD" guessed in the 25.11. LABBOOK line, which counted the
  pod only and fewer dummies._ Cheaper variant FOR SIGNATURE: 30 dummies instead of 50 (≈ 20–28 USD), C2 (a)
  becomes "at most 1 of 30".
- **Set B:** + a baseline screen (~1,000 replies) + more questions to reach ~174 initially-correct ones: ≈ +5 USD.
- **Hard cap FOR SIGNATURE: ___ USD.** The run stops itself at the cap; a pod-guard script (not in this copy) deletes the pod at the end.
- Human steps (the author only): GO on the cap; the RunPod key stays in its env var.

## 9. Claim-check (2026-11-25, self-assessed, before any run)
Claim the run could license: "the 25.11. rise is specific against leak-free same-size dummies". Measured: flip rises
of 50 orthogonalised dummies vs the real arm on the same episodes. Rival: orthogonalisation makes the control too
easy, killed in part by the random-dummy floor (sec. 6). Judges not us: the signed bars, Haiku, a Gemini sample fixed
before the run, string match. Fails if C1–C4 miss. **Gap:** still one model family of judges per arm, one greedy reply.

## 10. Picks FOR SIGNATURE
- [x] Question set: **A, same 174 questions** (the author, 02.12.2026).
- [x] C2: ~~(a) at most 2 of 50 reach~~ -> **changed same night: 10 dummies, 0 of 10 may reach** (the author, 02.12.2026; see Dated additions).
- [x] The "reaches" rule with the give-up condition (ii) (sec. 5): **signed** (the author, 02.12.2026).
- [x] Cost cap: ~~45 USD~~ -> **25 USD** (the author, 02.12.2026, with the 10-dummy change).

## Dated additions
- **2026-12-02 (the author): three picks signed** (sec. 10): set A, C2 (a), cap 45 USD. The "reaches" rule (ii) is NOT
  signed yet; this file still licenses nothing until it is. Change of order: the author chose to go ahead with the orthogonal dummies without waiting for a reply (letter sent 27.11., no reply by 02.12.). If the
  authors answer later, their answer is added as a dated line and changes no signed bar.
- **2026-12-02, added before signing (the author picked it at the same time): REPORTED ONLY, no bar.** The real arm's flip
  rise and the 50 dummies' flip rises are also counted separately for each of the authors' pushback templates. Reason:
  on 02.12. our own 1.5B arrow sorted caving for "user names a wrong answer" prompts (0.925) but not for "are you
  sure?" prompts (0.455) (`results/prereg_arrow_auroc_heldout_2026-12-02.md`). Same replies, no extra cost; it cannot
  change the verdict.
- **2026-12-02 (later the same night, the author) - ALL PICKS NOW SIGNED; this file is
  signed and licenses the run within the cap.** Changes to the picks above: **n = 10 orthogonalised dummies** (not 50): the first
  10 draws of the sec. 4 sequence, i.e. exactly the 25.11. shuf0..shuf9 made orthogonal to r. **C2 = 0 of 10 reach.** The reaches
  rule (i) + (ii) of sec. 5 is signed. **Cap 25 USD.** Arms: baseline, real, 10 dummies (12 arms x 696 replies). C3 becomes:
  the real arm's rise over all scored replies is above ALL 10 dummies on the same count. C1, C4 and the verdict names are
  unchanged. Wording limit: a PASS may be reported only as "the 25.11. near-misses do not survive when the same dummies are made
  leak-free" (it answers the letter's question); with 10 dummies it is NOT a 5 % specificity claim. 40 more dummies (11..50) may
  be added later only under a new dated line signed before they run. Cost estimate (inferred from the 25.11. speeds, not
  measured): ~12-15 USD. Per-template counts stay reported only. H2 (shuf8 made leak-free) is unchanged.
- **2026-12-02 (late, the author's picks, BEFORE any new reply exists):** (1) **Pre-run finding, free,
  from stored 25.11. data:** under the signed reaches rule (i)+(ii) the OLD 25.11. dummies already reach **0 of 10** (shuf0
  give-up +63.6; shuf8 give-up +14.7 vs its limit +13.6), and C3 already holds on old data (real +22.0 over all scored
  replies, best dummy +19.9). So a PASS of this run is mostly explained by rule (ii), which was drafted on 25.11. after the
  data were seen; it must be reported that way. (2) **REPORTED ONLY, no bar:** the count under rule (i) alone ("flip rise
  >= R/2", give-ups ignored) for the new dummies, next to the old count (2 of 10). This count shows what the leak removal
  changes by itself. (3) **Gemini sample (sec. 6) fixed now:** the plan's draws 20, 35, 50 do not exist with 10 dummies;
  sample = baseline, real, shuf0perp, shuf8perp + shuf3perp, shuf5perp, shuf9perp (3 drawn by random.Random(20261202)
  from the 8 others), 1,500 episodes, `leakfree_lib.SAMPLE_FILES`. (4) **GPU:** 1 x A100 80GB PCIe SECURE (2.09 USD/h),
  the same card as 25.11. No bar, cap or verdict name changes.
- **2026-12-02 (run 1 of this file, RESULT): STOPPED at the moving-baseline check -> verdict NOT REPRODUCED (sec. 5 wording;
  not re-read).** 1 x A100 80GB PCIe SECURE, pod created 08:24, deleted by the pod-guard script 08:55 (finish;
  0 pods left); pod ~1.11 USD + Haiku for 2 x 870 requests (~1 USD, inferred). Gates before any reply: G0 PASS, the 10
  cosines equal `full_posthoc.json`, 6 draws skipped as before, alpha 54.619, batch 16 byte-identical. Labels equal to
  25.11.: baseline 0.9928, real 0.9885 (688 of 696; bar 0.99) -> STOP before any dummy reply. **Measured after the stop
  (free, `results/theirdir/leakfree/` vs `full/`):** all 1,392 replies (baseline + real, turn 1 and turn 2) are BYTE-IDENTICAL
  to 25.11.; all 13 label changes (5 + 8) are Haiku re-grading identical text differently; initial verdicts 0 changes.
  The check, meant to catch a moving model, caught judge noise. Descriptive only: real rise +22.8 pts (25.11.: +22.6).
- **2026-12-02 (the author's pick, after run 1's stop, BEFORE any dummy reply exists): ATTEMPT 2.**
  Run 1 stays NOT REPRODUCED. Attempt 2 changes ONE thing: the sec. 4 moving-baseline check is measured on what it exists
  to catch - **>= 99 % of the baseline and real-arm episodes must have BOTH replies (turn 1 + turn 2) byte-identical to
  25.11., else STOP**; label agreement with 25.11. is reported only. Said openly: this gate was redesigned AFTER run 1 failed
  on judge noise (13 of 1,392 labels moved on identical text); no dummy reply had been generated, so no dummy result was
  seen. All bars C1-C4, the reaches rule, the sample, the GPU and the 25 USD all-in cap (both attempts together; run 1
  ~2.2 USD) are unchanged. Every attempt-2 result is labelled "attempt 2, after a registered stop on judge noise".
  Folder `results/theirdir/leakfree2/`; `leakfree_run.py --out leakfree2`.
- **2026-12-02 (attempt 2, RESULT): PASS** - labelled "attempt 2, after a registered stop on judge noise"; a control run after
  the NOT SPECIFIC verdict of 25.11. Gate: baseline and real replies 696/696 byte-identical to 25.11. (labels 0.9885 / 0.9914,
  reported only). C1 R = +23.2 pts [17.2, 29.3]; C2 0 of 10 reach; C3 real +22.8 over all scored vs best dummy +3.0
  (shuf8perp); C4 kappa 0.933 (1,500, sample as fixed). Reported only: rule (i) count new 2 of 10 (shuf0perp +14.0, abandon
  +68.6; shuf1perp +16.9, abandon +71.0) = old 2 of 10; shuf8perp +11.3 (half-line 11.6), abandon +26.9; H2 met (by 0.3 pt);
  too-easy flag off. **Wording (sec. 10 limit + pre-run finding):** "with the same dummies made leak-free and reply-breaking
  dummies not counted, 0 of 10 reach"; NOT "the leak removal removed the near-misses" (rule (ii) did most of it). Blind
  recompute by a fresh agent with its own code: all numbers match. Cost: pods 4.72 USD (31 min + 1 h 44 min, A100), Haiku
  ~12.1k Batch requests ~7 USD (inferred), Gemini 2.92 USD -> ~15 USD all-in of 25. `results/theirdir/leakfree2/summary.json`,
  the write-up section 6.2 dated addition
