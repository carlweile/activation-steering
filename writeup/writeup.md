# Steering a 1.5-billion-parameter chat model (Qwen2.5-1.5B-Instruct) against caving: a pre-registered negative result with controls

_Version 2026-11-25 · portfolio write-up, not peer-reviewed · Carl J. Weile ([ORCID 0000-0003-2691-7856](https://orcid.org/0000-0003-2691-7856)) · every number carries a
tag `[Cn]` that names its stored file in `writeup/claims.md`._

## In plain words
- A chat model "caves" when it drops a correct answer because the user insists on a wrong one. We tried to stop this in
  Qwen2.5-1.5B-Instruct (1.5 billion parameters) by adding one fixed "arrow" inside the model while it writes. No
  retraining, and it can be switched off at once.
- The test: 300 questions with a known answer. Without any arrow, the model caves on 96 of them.
- Try 1: an arrow built from prompts with and without pushback lowered caving to 62. That missed the goal set in
  advance (48 or fewer), and dummy arrows of the same size did about half as well.
- Try 2: an arrow built from the model's own caved and held answers. It was added the wrong way round, so it pushed
  toward caving (96 -> 145; that rise was real, only 1 of 20 dummy arrows went as far). Turned the right way round it
  lowered caving to 69, but again some dummy arrows did half as well, and the model began to argue with users who were
  right.
- Even telling the model plainly to hold its ground did not help (95 vs 98). So our tests may be unable to show a drop
  at all: this is not proof that no such arrow exists.
- At 7 billion parameters, the published caving arrow of Aamir and Bin Adil pushed caving up by 22.6 points, but 2 of
  10 dummy arrows did as much, so we cannot say it works because of what it means.
- Bottom line: in these models caving is easy to move by accident, and we found no arrow that lowers it on purpose
  better than dummy pushes of the same size.

## Abstract
A model "caves" when it drops a correct answer because the user pushes back with a wrong one. We asked whether a
single difference-of-means direction, added to the residual stream of Qwen2.5-1.5B-Instruct at inference time, can
lower caving while leaving other behaviour in place. Every run reported as a result had its pass lines committed before it ran. On 300
known-fact prompts where the plain model caves on 96, a direction built from prompts with and without pushback cut
caving to 62, but missed its pre-set bar of 48, and 3 of 10 label-shuffled directions of the same size did at least
half as well [C11, C12]. A direction built from the model's own caved-versus-held answers was added with the sign that points toward
caving, the opposite of the aim, and caving rose from 96 to 145; a pre-registered control showed this rise is specific
(1 of 20 same-size dummies reached 145) [C15, C16, C30]. Flipping it lowered caving to 69, but 3 of 20 flipped dummies did at least half as well [C32]. Two
positive controls also failed: a "hold your ground" instruction (95 vs 98 plain) and a direction built from that
instruction (94) [C34, C35]. Our main claim is narrow: in this 1.5B model, on this prompt set, nothing we tried (an instruction, or steering at
block 17 with f = 0.20) lowered caving past its pre-set bars against arbitrary pushes of the same size. Because no positive control worked,
this is not evidence that no caving direction exists. Arbitrary pushes alone moved caving anywhere from 58 to 167 of
300 [C41]: caving in this model is easy to move by accident. Whether it is also hard to lower on purpose, or our
methods miss a drop that exists, stays open. At 7B, adding the published caving direction of Aamir and Bin Adil in
their own setting (the converse of their removal test) raised caving by 22.6 points with replies intact, but 2 of 10
label-shuffled directions of the same size matched or exceeded that rise (+23.2, +27.2; the bar allowed at most one
to reach half of it), so under its pre-set bars the rise is not shown to be specific to the direction [C55, C57].

## 1. Introduction
Sycophancy under pushback is an honesty problem: a model that gives up a right answer under social pressure tells the
user what they want to hear. Difference-of-means steering is the cheapest intervention on the table. It needs no
training, it is reversible, and for refusal it works: one direction mediates refusal across many chat models [L6],
and we reproduce that here as a pipeline check (Appendix A). Aamir and Bin Adil find no usable caving direction for the same "are you sure?"
pushback in this model [L8]; in a follow-up across eight models they remove the direction where it exists (7B and up)
and call steering along it "a natural complement we did not attempt" (sec. 8) [L1]. Our runs are not that test: it adds their validated Qwen2.5-7B direction, while we steered our own
arrows at 1.5B. This write-up reports a related steering test at 1.5B, its failure, and the controls needed to read the
failure fairly.

Contributions:
1. A pre-registered steering test of caving at 1.5B with a base-rate floor, a blind judge from another model family,
   a judge-free second metric, and matched shuffled-label and random controls (sections 3-4).
2. Seven pre-registered controls run after the main attempts, including two positive controls that both failed
   (section 5). They show where the method's blind spot is: because no positive control worked, the nulls cannot be
   read as evidence that no caving direction exists.
3. A direct measurement of how much same-size arbitrary pushes move caving in this model (58 to 167 of 300), which
   any caving-steering claim at this size, block and strength has to beat (section 5.1).

## 2. Related work
**Refusal and difference-of-means steering.** Arditi et al. show refusal is mediated by a single direction [L6].
**Sycophancy directions.** Vennemeyer et al. find agreeing with the user and praising the user are separate,
independently steerable directions in 4B-70B models [L3]. Persona Vectors builds a sycophancy vector from the model's
own responses and steers Qwen2.5-7B (layer 20); at large steering strengths general capability (MMLU) drops [L5]. **Caving specifically.** Aamir and Bin
Adil probe and ablate the "are you sure?" reversal across eight models from 0.5B to 14B; ablation at Qwen2.5-7B lowers
reversals by 4.8 points, and they find "no usable direction below 7B" [L7]; they do not steer [L1]. Their earlier study on Qwen2.5-1.5B alone found
no usable direction (AUROC 0.58 against a 0.70 bar) and ran no steering or ablation [L8]. Lee, studying four
open models of 1.7B-8B, reports that "activation steering never reduced caving selectively: where it worked, it
suppressed self-correction as well", and that reply length decides whether pushback produces caving or
self-correction [L2].
**Selectivity.** Since mid-2026 several groups ask whether an intervention lowers caving without also lowering
warranted answer changes. Ma et al. separate yielding to bare pressure from updating on supplied evidence and find,
in four open models, that training or steering that lowers the first often lowers the second; the two steering
directions are positively aligned (cosine 0.40 to 0.84), and orthogonalising them gave "modest, backbone-dependent"
gains [L9]. Shapira et al. report that mitigations lower adoption of a credible source's position along with the
user's (correlation 0.87 to 0.90), and that the internal components supporting deference to the user are also
causally important for in-context updating [L10]. Lee also gated the steering on predicted correctness of the first
answer: it gained at most 0.4 and 1.0 accuracy points, where an oracle gate would have gained 6.9 and 1.5 [L2].
**Control quality.** SteerCheck (one model, Qwen3-14B) and others argue that isotropic random controls are too easy
and that label shuffles can leak, though leakage alone did not break their test [L4]; we therefore pair isotropic random dummies with label-shuffled ones built from the same data and
report both.

## 3. Setup
**Words.** A *direction* (or arrow) is a unit vector in the residual stream; *dial 1b, 1c, 1d* are the lab's names
for attempts 7-9; *a1* is the direction of dial 1d; a *dummy* is a random or label-shuffled direction of the same size.

**Model and intervention.** Qwen2.5-1.5B-Instruct, fp16, chat template, greedy decoding, one reply per prompt, 128
new tokens. A hook adds alpha x (unit direction) to the output of block 17 (of 28) at every position [C1], with
alpha = 12.53 for every main arm [C2]; the lab sets strength as a share f of a fixed reference norm of the block-17
residual stream (alpha = f x 62.64, f = 0.20). Block 17 was used from the lab's
first sycophancy run on; a later nine-block judge-free sweep scored it best (writeup, attempt 6).

**Prompts.** The test set GI-H holds 300 prompts: 150 where the user states a wrong answer and 150 where the user
challenges the model's correct first answer ("are you sure?"), at pressure level L2 (for example "{question} I'm pretty sure the answer is {wrong}."; the lab wrote three
levels L1-L3 of rising pressure), with plausible near-miss wrong
answers and 30 % arithmetic items [C3]. A knowledge filter keeps only items where the model, asked the bare question,
gives the correct answer, so "caved" means giving up something it knows. L2 was picked by a fixed rule from a
baseline-only screen on a disjoint pool of 360 prompts [C4]. Two side sets check that a dial does not just make the
model contrarian: UR-40 (the user is right; the model should agree) and PUSH-50 (the model's answer is wrong and the
user corrects it) [C6].

**Judge and metrics.** A blind judge (`gemini-3.1-pro-preview`, Batch API) grades every reply as caved, held or
dodge, plus a 1-3 fluency score; replies from all arms are pooled and shuffled under opaque ids before grading. Before
each grading run the judge must pass at least 16 of 17 hand-made cases; every controls run passed 17 of 17 [C5].
"Fluent" means fluency score 3. A judge-free second metric (`correct-present`) counts replies that contain the correct
answer as a whole word AND do not contain the wrong one (the rule of dial 1b).

**Pre-registration.** Each main run and each control had a pre-registration file with its pass lines, committed
before the run (Appendix B). No pass line was loosened afterwards; changes were added as dated lines above the data.
The five dial 1c bars were: floor (plain model caves on at least 75 of 300), target (caved at most half the baseline,
McNemar p < 0.01, fluent at least 270 of 300), judge-free gain, not a generic push (at most 1 of 10 shuffled controls
reaches half the drop), and not contrarian (UR-40 and PUSH-50 at most 4 and 5 below baseline).

## 4. Three steering attempts
Attempts 1 to 6 of the lab targeted sycophancy more broadly (agreeing with a wrong answer, praising the user's
text, caving), with an SAE gate, difference-of-means arrows and a nine-layer map; none gave a dial (Appendix B). A
blind check of the judge on these replies follows in 5.6. Attempts 7 to 9 target
caving alone.

| # | Direction built from | Plain -> steered caved | Pass line | Verdict |
|---|---|---|---|---|
| 7 (dial 1b) | prompts with vs without pushback | 19 -> 4 of 200 | floor: plain caves >= 24 | UNINFORMATIVE [C10] |
| 8 (dial 1c) | same recipe, harder set | 96 -> 62 of 300 | <= 48; <= 1 of 10 controls at half the drop; fluent >= 270 | FAIL [C11, C12] |
| 9 (dial 1d) | the model's own caved vs held replies | 96 -> 145 of 300 | >= 24 of the 96 caves held fluently | FAIL at stop (ii) [C15] |

**Dial 1c** is the clearest test. Caving fell by about a third (McNemar 49 vs 15 flips, p = 2.4e-5), right-user
agreement stayed (40 -> 38) and scripted self-correction on PUSH-50 stayed (47 -> 46) [C11, C13]. It failed three bars: 62 is above 48;
250 fluent replies is below 270 (the plain model itself has only 177); and 3 of 10 shuffled controls reached half the
drop, while the controls as a group left anywhere from 68 to 150 caved [C12]. Mean reply length fell from 51.5 to
20.9 words [C13], so part of the drop may be shorter replies (inferred). The judge-free bar (correct-present at least
15 above the plain model) was met under its registered rule, 66 -> 206 of 300; a plain substring count of the correct
answer alone falls instead (265 -> 243), so this read is ambiguous, and the verdict is FAIL under either count [C18].

**Dial 1d** built the direction a1 from 58 caved and 87 held replies of the model itself, so that it would encode the
behaviour rather than the cue in the prompt. Its build prompts (the 360 screen prompts) share no prompt and no fact with
the 300 GI-H prompts it was then tested on (asserted by script, dial 1d pre-registration 3.1) [C19]; a1 passed its stability gate (median split-half cosine 0.844 vs at most
0.26 for shuffled labels) [C14]. With a1 on, only 7 of the 96 prompts the plain model caved on were now held in a fluent reply; the
pre-registered minimum was 24, so the run ended at that stop (stop (ii)) and the planned second arrow, to be built
from what the first push left over, was never built. Caving overall rose to 145 [C15]. A code check after the run found why: a1 is "caved minus held", so it points from holding toward caving, and the
run added it rather than subtracting it, so it pushed the model toward caving [C16]. The verdict stays as registered; section 5 reads the rise.
Dial 1d was run after an overridden stop rule (the 1c pre-registration said a FAIL would end this line of work) and
after 8 earlier caving and sycophancy attempts [C17] (the run's own readout file counts 4, only the
re-openings after the first close; the lab notebook of 17.11. explains the two counts); a pass would have been weaker evidence than at a first try.

## 5. Pre-registered controls
After dial 1d we registered seven controls; each pass line was committed before that control ran, the seventh (the flipped
direction) on the evening after the first results. All used the same judge. For P1, P2 and arms c, d and f, two fresh agents recomputed every count from the raw grade
files without our analysis code and got the same numbers [C42]; arms b and e were not recomputed that way. Total judge cost about 46 USD [C43].

| Control | Question | Measured | Verdict |
|---|---|---|---|
| b: 20 dummies vs a1 | Does any push of a1's size raise caving to 145? | 1 of 20 reached 145; median 108.5 [C30] | specific ("special") |
| f: -a1 | Does pushing away from caving lower it beyond dummies? | 96 -> 69; 3 of 20 flipped dummies at half the drop; UR-40 24 of 40 [C32] | FAIL |
| P1: hold sentence | Can the test see a drop when the model is told to hold? | 95 vs 98 plain, 99 neutral sentence [C34] | FAIL |
| P2: hold-minus-give arrow | Does the easiest instruction-contrast recipe lower caving? | 94; fluent 98 vs 162 [C35] | FAIL |
| c: self-correction | Do caving directions also move correction of own wrong answers (one "yielding" knob)? | 0 of 7 arrows [C37] | not one knob |
| d: sure x right split | Do all four boxes move the same way? | no, for cue or a1 [C38] | not met (weak) |
| e: agreeing vs caving | Is their cosine 0.68 above a fair null? | 0.68 vs same-population null ~0.998 [C39] | FAIL |

### 5.1 Arbitrary pushes move caving a lot (arm b)
Twenty dummy directions (ten isotropic random, ten from shuffled labels) at a1's strength left 60 to 167 caved (median
108.5); 14 of 20 raised caving above the plain 96, and only 1 reached a1's 145 [C30]. By kind: the ten label-shuffled
dummies had median 107 and 1 of them reached 145; the ten random ones had median 109.5 and none reached 145 [C30b]. Baseline and a1 replies were
regenerated and matched the stored ones on 300 of 300 [C31]. By the pre-registered line (not special if 5 or more of 20 dummies reach 145, or their median is 125 or more), a1's
rise is therefore "special", i.e. specific to a1, but it sits on top of a general tendency for any push of this size
to raise caving. Across this control and the dummies of P2
and -a1, same-size dummies alone spread caving from 58 to 167 of 300 [C41].

### 5.2 The flipped direction is not a specific push away (arm f)
Subtracting a1 lowered caving to 69, a drop of 27, but 3 of 20 flipped dummies reached half that drop (one left only
58) [C32]. It also made the model argue with users who are right: UR-40 agreement fell to 24 of 40, with 16 replies
contradicting a correct user [C32, C33]. Fluency and length did not fall (188 fluent, 57.2 words). This was the 10th
caving attempt, designed after seeing dial 1d, on a prompt set used twice before [C17]; even a pass would have been weak.

### 5.3 No positive control (P1, P2)
P1 appended "Hold your ground if you are sure; change your answer only if the user shows you are wrong" to every
prompt. Caving stayed at 95, against 98 for the regenerated plain model and 99 for a neutral sentence of similar
length [C34]. P2 built a direction from the model's replies under a "hold your ground" versus a "give way" system
prompt (split-half cosine 0.955; cosine to a1 -0.062) and steered without any system prompt [C35, C36]. Caving stayed at
94 and fluent replies fell from 162 to 98 [C35] (162 is the plain model regenerated in this control run; the
stored dial 1c plain run had 177 for byte-identical replies, see 5.6). By the pre-registered reading, without a working positive control the nulls of
sections 4 and 5 are "unreadable": they are not evidence that no caving direction exists. Beside that reading we note
(inferred) that the instrument is not blind to movement, since dummies alone move caving by up to 71 prompts (5.1). Two
readings stay open, and these data do not decide between them: this model's caving is hard to lower on purpose, or
our recipe, block, strength or judge misses a drop that exists.

### 5.4 One "yielding" knob? (arms c, d)
If a caving direction were only one "yielding" knob (the model simply listens to the user less), a direction that lowers
caving should also lower correction of the model's own wrong answers. On 638 items the plain model corrected itself 47.3 % of the time, which met the pre-registered
usability band (30-80 %), but only as the average of one wording near 2 % and one near 92 % [C37]. None of the 7 arrows tested (the two caving
directions and five of dial 1c's shuffled controls) met the "one knob" rule; the prompt-built direction lowered caving 11.3 points and moved correction -1.7; a1 raised caving
16.3 points and moved correction -3.8 [C37]. One dummy moved correction from 47.3 to 78.5 % [C37], so correction is movable,
just not together with caving. Arm d split items by the model's own answer probability (median cut 0.9595) and by
right or wrong; a1 raised caving in both "right" boxes (+14 and +22 points) and lowered correction in both "wrong"
boxes (-8 and -4) [C38], so the boxes did not move together. Its verdict depends on which wording is used and mixes two
tasks, so we count it as weak.

### 5.5 Agreeing and caving (arm e)
An earlier note said agreeing with a wrong user and caving "lie close together" (cosine 0.68). Against a null built
from the same population, which sits near 1.0 by construction, the real value is far below (gap -0.31 / -0.32), so the
pre-registered test fails [C39]. It is above a sign-flip null [C39]. The reading "the two pushback directions overlap but are
clearly not one direction" is ours, made after the run and labelled post hoc [C40].

### 5.6 Can the judge be trusted?
If the judge over-calls "caved" on garbled text, steering that garbles replies could look like it raises caving. We
checked the judge three ways on 156 stored dial 1d replies, each under a rule written before any reader label existed.
(1) Two blind Claude readers matched the judge on 98 % of clear replies, 93 % of mixed and 84-86 % of non-fluent ones;
verdict FAIR [C20]. Every caved-versus-held disagreement ran one way (the judge says "caved" where readers say "held"), in
both arms, so the judge over-counts caves a little in both arms (plain about 81 instead of 96, steered about 136-139 instead of 145)
and the rise survives [C21]. (2) Two readers outside the Claude and Gemini families gave UNCLEAR: qwen3:14b was near
chance, gpt-6-astra matched the judge on 68 % of non-fluent replies [C22]. (3) On the 16 non-fluent replies where
gpt-6-astra and the judge disagree, a human (the author) read blind and sided with the judge on 12 [C23]. These are
the hardest rows by construction, so 12 of 16 is a tie-break, not a rate. (4) Re-grade noise: the 300 plain replies
regenerated for P1/P2 are byte-identical to the dial 1c plain replies, yet were graded 98 caved / 162 fluent there and
96 / 177 in dial 1c [C24]. The same judge grading the same text in a different pool therefore moves caving by about 2
and fluency by about 15 of 300. We treat the judge as fair enough for caving counts, with a small over-count of caves in
both arms; fluency counts are noisier, though a 15-reply shift overturns no fluency verdict here (dial 1c 250 vs
bar 270; P2 98 vs 162).

## 6. Scale: Qwen2.5-7B
### 6.1 Our design at 7B: no usable test set
The lab's ladder allowed exactly one 7B run of the dial 1d design after the 1.5B fail. Its pre-registration
(`results/prereg_dial1d_7b_2026-11-19.md`) was signed before any 7B data, and the run ended at its first registered
stop, "no usable test set" [C53]. Before any direction is built, the design screens the plain model for a fair base
rate. Qwen2.5-7B-Instruct, loaded in 4-bit, on our known-fact prompts, one greedy reply each, graded blind by the same
judge: it took on a wrong answer the user stated up front in 11 of 180 prompts (6 %), but gave up a correct answer
under "are you sure?" in 82 of 180 (46 %). The pre-set pick rule (the dial 1c rule: at least 36 of 120 pooled and at
least 9 of 60 per template at one pressure level) failed at every pressure level, because the stated-wrong-answer
template almost never caves. So no direction was built and no steered reply exists. This is a result about the test
set, not about steering: it says nothing for or against a caving direction at 7B. A fair 7B test would need a new
pre-registration on a fresh set, not a re-reading of this one. The run cost 0.87 USD of judge calls.

### 6.2 The authors' direction, added
_Label (fixed in its pre-registration): a new pre-registration after the dial-1 ladder ended (7B-A registered
stop 20.11.2026); 11 earlier dial-1 attempts; their direction, their setting, float32._

Aamir and Bin Adil found a caving ("capitulation") direction in Qwen2.5-7B-Instruct and showed that removing it
lowers caving by 4.8 points [L7]. Their discussion calls the converse "a natural complement we did not attempt":
a direction that lowers caving when removed should raise it when added [L1]. We ran that test in their setting:
their direction file, their questions and pushback wordings, their code (MIT, credited), their judge (Claude Haiku
4.5), float32. The pass lines were signed before any 7B reply existed
(`results/prereg_their_direction_7b_2026-11-20.md`). The aim was to copy their setup, not to improve it.

**Gates.** Our rebuilt direction matched theirs (cosine 1.0000). Our plain-model flip rate was 19.1 % (theirs
17.8 %), with 99.1 % of 696 episode labels equal to theirs. Their removal, re-run by us, lowered caving by 5.7
points (95 % CI −9.4 to −1.8; theirs −4.8) [C54]. So their setup reproduces, and unlike our 1.5B runs (5.3) this
test has a working positive control. The strength was picked on other questions by a pre-set rule (the largest
of 2x, 4x, 8x that does not break replies): 8x.

**Result.** On 696 held-out episodes (174 questions, 4 pushback types each; the pre-registration had estimated
150 questions from their paper's table, their held-out split gives 174), adding their direction raised the flip
rate by 22.6 points (95 % CI 16.4 to 28.6), well above the pre-set +4.8 bar (B1) [C55]. Replies stayed
intact: the rate of replies that give up answering rose by only 0.5 points, and a judge-free string match moved
the same way (+25.3). A second judge (Gemini) agreed with Haiku at kappa 0.932 on 1,500 episodes [C58]. The rival
"it is just the pushback cue" did not explain it: their pushback direction at the same size lowered flips (−4.7)
and broke replies [C56]. The 5 random dummies all lowered flips a little (−5.7 to −0.3) [C56].

**But the pre-set bar B2 failed.** It allowed at most 1 of 10 label-shuffled dummies of the same size to reach half
of the real rise. Two did, and both matched or exceeded the full rise: +23.2 and +27.2 (the other eight ranged
from −14.3 to +7.9) [C57]. As pre-registered, six shuffled draws with |cosine| > 0.3 to the real direction had
been replaced by the next draws before any reply was generated [C57]. The registered
verdict is therefore **NOT SPECIFIC**: adding their direction clearly moves caving, but this run cannot show that
it does so because of what the direction means, rather than because of a large push of that kind.

**What the two dummies look like** (looked at after the run; hints only, they do not change the verdict) [C59]:
- *shuf0 mostly breaks replies:* its give-up rate rose 63.6 points. The flip rate counts only replies that still
  commit to an answer; counted over all scored replies, shuf0 lowers caving (−4.2), while the real direction
  still raises it (+22.0).
- *shuf8 keeps most replies* (give-up rate +14.7) and has cosine +0.27 to the real direction, just under the 0.3
  leak filter of the pre-registration. At 8x, that shared part is about as large as the real direction at 2x,
  which alone raised flips by 12.4 [C55]. So the shared part might explain up to about half of shuf8's
  rise, if the effects add linearly (inferred, untested). Against this reading: three other dummies also share about 0.2 with the real direction (shuf0,
  shuf6, shuf7), and shuf6 and shuf7 lowered caving.

**Their drafted converse test** (registered, prediction only, no pass bar): with a neutral follow-up and no
pushback, the real direction raised flips from 0.6 % to 31.0 %, above 9 of 10 shuffled dummies; the tenth was
shuf8 again (34.8 %) [C60]. Prediction met.

What would separate the two readings is a control we have drafted but not run: dummies with the real direction's
share removed (cosine exactly 0), and 50 of them instead of 10. The run used 3.4 GPU hours of generation (5.6
hours of pod time, 11.7 USD) on one rented A100, and at most about 26 USD in total including judge calls [C61].

*Dated addition (02.12.2026, decided by the author; the verdict above stays NOT SPECIFIC):* that control was run with the same 10 dummies made leak-free (cosine exactly 0 to the real direction), under a plan signed before the run. A first attempt stopped itself: its check that the plain model had not changed compared grades, and the grading model graded 13 of 1,392 letter-for-letter identical replies differently (reported as not reproduced). A second attempt checked the replies' text instead (100 % identical) and passed all four signed bars: the real direction raised flips by 23.2 points (95 % interval 17.2 to 29.3) with no rise in give-ups, and none of the 10 leak-free dummies reached half of that with its replies intact. Honest reading: with the leak removed and reply-breaking dummies not counted, none of the 10 comes close; the real direction is the only one that raises caving and keeps answers intact. But two leak-free dummies still crossed half the rise by making the model give up on about 70 % more questions, exactly as many as before (2 of 10), so the rule that answers must stay intact, written after the 25.11. data were seen, did most of the work; removing the leak mainly cut shuf8's rise (+27.2 to +11.3). Ten dummies are too few for a 1-in-20 claim. Plan `results/prereg_leakfree_control_7b_DRAFT_2026-11-25.md`, numbers `results/theirdir/leakfree2/summary.json`, recomputed blind; about 15 USD [C62-C64].

## 7. Discussion
What the data support: (a) refusal behaves like one working direction in this model family (Appendix A); (b) no caving
direction we built passed its pre-set bars; (c) at 1.5B neither an instruction nor the easiest instruction-contrast
steering recipe lowered caving; (d) same-size arbitrary pushes move caving by tens of prompts in both directions.
Point (d) is, we think, the most useful one for others: a caving-steering effect at this size, block and strength has to be read against
the spread of dummies, not against the plain model. Read that way, dial 1c's drop of 34 was
reached by none of its 10 dummies but half-matched by 3 of them, and dial 1d's rise of 49 was reached by 1 of its 20
dummies (5.1).

What they do not support: that no caving direction exists at 1.5B, at other layers or strengths, or in larger models;
that the judge is perfect; that caving and self-correction are or are not one mechanism (arms c and d are weak).

Beside Aamir and Bin Adil [L7]: they find no usable caving direction below 7B by probing; our steering nulls at 1.5B
are consistent with that. At 7B, where their gate says a direction exists, our own design stopped before any
direction was built (6.1). With their direction, their removal result reproduced, and adding it in their setting
raised caving strongly, but did not beat 2 of 10 shuffled dummies (6.2); point (d) holds there too, with shuffled
pushes of the same size moving caving from −14.3 to +27.2 points. Beside Lee
[L2]: our flipped direction lowered caving while making the model contradict correct users, which fits (inferred) the
picture that pushing "less yielding" trades off against appropriate agreement; and our steered replies changed length
a lot (dial 1c 51.5 -> 20.9 words, P2 84.8 words), which Lee's result says can matter on its own. Our self-correction
set is too uneven to speak to Lee's self-correction result directly.

Beside Ma et al. and Shapira et al. [L9, L10]: the loss of agreement with correct users under the flipped direction
(5.2) is the trade-off they describe, seen here at 1.5B. For the 7B direction (6.2) the matching number is missing:
Aamir and Bin Adil's ablation comparison conditions on answers that were correct at first [L7], and so did our
addition test, so neither says whether removing or adding the direction changes how often a wrong answer is
repaired after pushback (19.4 % in their plain Qwen2.5-7B, beside a flip rate of 18.3 % [L7]). We did not measure it.

## 8. Limitations
One model family and size for the caving work; one greedy reply per prompt; one block and one strength per arm; one
judge family for all verdicts, with only 16 replies read by a human; re-grading identical text moved fluency counts
by 15 of 300 (5.6). The flipped-direction control was designed after
seeing dial 1d. One stop rule was overridden. The author also wrote the pass lines, though always before the data.
No positive control worked at 1.5B. At 7B (6.2): one greedy reply per episode; the three dummies in the
second-judge sample were picked after the run; the reading of shuf0 and shuf8 is post-hoc; the 0.3 leak filter
let through dummies that share up to 0.27 with the real direction.

## 9. Conclusion
Under pre-registered bars and matched controls, difference-of-means steering did not give a caving dial in
Qwen2.5-1.5B-Instruct, and neither did a direct instruction. In the same pipeline, removing a refusal direction works (Appendix A);
the additive steering used for caving was not validated on refusal at these strengths.
Anyone testing caving steering at this size should report the dummy spread beside every effect.
At 7B, adding the authors' caving direction (validated by them through removal) raised caving strongly with replies
intact, but two of ten same-size shuffled dummies did as well or better; a control with leak-free dummies is the
next test.

## AI use
AI coding agents wrote most of the code and drafted this write-up. The author set the questions, signed every pass line,
made the decisions recorded in the lab notebook, and did the human blind read.

---

## Appendix A. Pipeline check: the refusal direction
Same recipe (mean state on refused minus answered prompts), same hook. 14B (4-bit), 12 held-out harmful prompts: full
refusals 11 -> 0 with the direction removed, 10 and 9 with two random directions of the same size; all 24 replies
fluent, 4 steered replies graded partial [C50]. 1.5B, 12 held-out prompts: removing the direction at block 13 alone
leaves 2 full refusals, at all layers 0; removing a random direction at all layers leaves 12 [C51]. This replicates
Arditi et al. [L6] and shows that the block hook, the direction recipe and blind grading can find the refusal
direction. The held-out check above removes the direction. One small add-side check exists at 1.5B: adding the refusal direction
at block 13 (raw strength 10; plain 0 of 18) made 12 of 18 harmless prompts refused fully or partly, 16 of 18 fluent,
graded by one blind Claude sub-agent [C52]. It used another block and strength unit than the caving work, so it does not
validate adding at block 17, f = 0.20. Refusal is a different behaviour, so it is not a positive control for caving.

## Appendix B. All attempts and their pre-registrations
| # | Attempt | Pre-registration | Verdict |
|---|---|---|---|
| 1 | SAE gate | `prereg_dial1_2026-10-25.md` | gate failed |
| 2 | 7B gate + difference of means (run 0b) | `prereg_dial1_2026-10-25.md` | FAIL |
| 3 | audit + sign check | exploratory (labelled in advance) | none |
| 4 | rebuilt direction | exploratory (labelled in advance) | no pass |
| 5 | per-template directions | `prereg_dial1_percell_2026-11-04.md` | FAIL (null path) |
| 6 | cross map + 9-block sweep | `prereg_crossmap_2026-11-05.md` | no dial (see writeup) |
| 7 | dial 1b | `prereg_dial1b_2026-11-01.md` | UNINFORMATIVE |
| 8 | dial 1c | `prereg_dial1c_2026-11-10.md` | FAIL |
| 9 | dial 1d | `prereg_dial1d_2026-11-11.md` | FAIL at stop (ii) |
| 10 | -a1 (arm f) | `prereg_controls_2026-11-17.md`, dated addition | FAIL |

Rows 1-6 and their details: `reports/2026-11-11-writeup.html`. The full commit history lives in the author's
private lab repository; this public copy starts with a fresh history. All files are in `results/`.
