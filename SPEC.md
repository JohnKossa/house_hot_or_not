# house_hot_or_not — Design Spec

## Purpose

Rank residential improvements by quality using **pairwise comparisons of front
photos** judged by a local vision-language model (VLM). Use the resulting latent
quality scale to:

1. QC the existing CAMA quality grades and find disagreements worth review.
2. Derive data-driven cut points between grade levels.
3. Rank neighborhoods by improvement quality.
4. Support "standard house" land valuation from improved sales.
5. Eventually align the judge with local appraiser intuition via an office game.

Everything downstream rests on step 0: **Hot or Not for Houses**.

## Formal framing

- The model is **Bradley-Terry** (equivalently, Thurstone's law of comparative
  judgment with a logistic link): P(i beats j) = σ(s_i − s_j).
- Elo, Glicko and TrueSkill are online approximations of the same model. We
  **fit Bradley-Terry in batch** for the final scores (logistic regression on a
  ±1 design matrix, giving standard errors) and choose the next pair from the fitted posterior
  (*active ranking*, *optimal experimental design*; see the scheduler).
- Prior art: MIT Place Pulse / Streetscore (Salesses & Hidalgo 2013; Naik et al.
  2014; Dubey et al. 2016) used crowdsourced pairwise street-view comparisons and
  then distilled them into a regressor on image features. For LLM judges, see
  pairwise ranking prompting (Qin et al. 2023).

## Dependencies

- `hotornot/scorer.py`: `DecisionScorer` turns Qwen2.5-VL-7B (4-bit, RTX 3060)
  into a classifier by softmaxing the logits for single-token labels in one
  forward pass. Copied unchanged from the `decision_cv_model` project
  (2026-12-10) so the program ships without that checkout; re-judging stored
  pairs and screens through the copy reproduced their logits exactly.
- Research only, not a program dependency: `../decision_cv_model/pull_front_photos.py`
  pulls the latest front photo for each folio (county photo DB, VPN), and that
  checkout's `data/` holds the research photos and crosscheck files that
  `hotornot.toml` points at.

## Findings so far (2026-12-02)

Tool: `hotornot/probe.py` + `probe_cli.py`. Every pair is asked in **both
orders**; we record P(a) per order, the debiased mean, the swap gap
|P(a | a in slot A) − P(a | a in slot B)|, first-slot bias, order flips, and
the raw label logits.

### 1. Two separate images in one prompt works; no stitching needed
- Stories test (`stories_crosscheck_results.csv`, folios where CAMA and the
  single-image classifier agree): **49/50** one-story-versus-two-story pairs
  correct in **both** orders under both layouts, with swap gaps of about
  0.003–0.03. The model does not confuse which image is which.
- The single miss (10000213 vs 10000608) was called "neither" under both
  layouts; the single-image classifier was only 0.52 on 10000608. Likely a
  borderline label (split-level / 1.5 story), not a pairing failure.

### 2. Questions must name the construct and what to ignore
- "Which house is red?" on a white house with a maroon truck parked in front:
  the model chose the white house (P = 0.997 in slot A). Rewording to "Which
  house has exterior walls painted red? Ignore vehicles, roofs, and other
  objects." gave neither = 0.999 in both orders, agreeing with single-image
  checks (P(yes) = 0.002 and 0.000).
- Implication: an unqualified "which house is better" will absorb cars,
  landscaping, lighting and photo quality. See **Prompt / rubric design**.

### 3. Position bias is real and depends on prompt layout
Measured as mean logit(slot A) − logit(slot B) on control pairs (both houses
share the trait, so the content gives no reason to prefer either):

| | images-first | question-first |
|---|---|---|
| Control pairs, slot effect (logits) | **−2.11** (SD 0.97, n = 20) | **−0.52** (SD 0.64, n = 20) |
| Pairs with a right answer, slot effect | −1.59 | −0.02 |
| "Neither" controls correct | 10/10 | 4/10 |

- The bias generally favors **slot B** (the image seen last). A single
  borderline pair earlier went the other way (+4.7 toward slot A), so the sign
  is not fixed. **Always run both orders or fit a home-advantage term.**
- On an uninformative pair, −2.1 logits ≈ P(B) of 0.89 versus about 0.62 at
  −0.5. Ranking uses the two-way A/B menu on deliberately close pairs, where
  this matters most. **Decision: use the `question-first` layout for ranking.**
  Its weaker "neither" accuracy is irrelevant on a two-way menu.
- To do: confirm on controls with the two-way menu (no `--both-neither`).

### 4. "Both" is effectively never chosen
For two two-story houses the model picked one (consistently in both orders,
with low swap gap) instead of "both" in 8–9 of 10 controls. It reads "which
house…?" as asking for exactly one and picks the more clearly two-story one.
That's a content-driven preference, which is what ranking needs, so no action
is needed.

### 5. Saturation
Objective questions saturate at P ≈ 1.000 / 0.000. The soft outcome is the
point of Bradley-Terry, so for quality questions keep the raw logit gap and
fit a temperature on human-labeled pairs (see the office game).

### 6. Throughput
About **2.4 s per pair call** steady state (two images at ≤1280 visual tokens
each) versus about 1 s for a single image. To do: test `--max-pixels 501760`
(about half) for speed versus accuracy.

### 7. Shared photos (found while building the store)
In the 1,000-folio building sample, **25 images are attached to 53 folios**:
byte-identical files, presumably duplex halves or townhome rows sharing one
building photo. Consequences:
- Pairs with the same image on both sides are skipped (no information).
- The cache is keyed on pixels, so a shared image is judged once and the
  answer is recorded for each folio (`source = photo_dup`).
- **For the fit, the unit of comparison is the image, not the folio.**
  Folios sharing an image get a tied score (same parameter), or the fit runs
  on images and maps back to folios. Otherwise duplicates count as
  independent evidence.

### 8. Pilot v1 (2026-12-03): halo, but a clean within-grade condition signal
195 pairs from the 1,000-folio sample, both orders, `question-first`.
Read-out from `probe_cli report` (rank statistics on pair differences are
symmetrized over both orientations of each pair):

| | quality.v1 | condition.v1 |
|---|---|---|
| slot effect (logits, + = first image) | +0.61 (SD 0.44) | **+1.70** (SD 0.40) |
| picks first image / order flips | 53% / 10% | **87% / 74%** |
| content signal SD (logits) | **3.28** | 1.62 |
| rank regression: grade / eff. age / act. age | +0.25 / **−0.45** / −0.15 (R² 0.38) | +0.09 / −0.29 / +0.14 (R² 0.06) |
| **within grade:** Spearman(content, −Δ eff. age), 61 pairs | **0.56** [0.37, 0.71]; 0.68 in grade 4 (n = 41) | 0.27 [0.00, 0.51] |
| within grade, holding actual age | +0.40 | +0.35 |

- The **quality** wording produces a strong, order-robust signal dominated by
  effective age: the **halo effect** (Thorndike 1920). This was expected (John):
  condition matters most *within* a quality grade, and that's where the
  signal is clean. It also isn't just vintage: holding actual age, it still
  tracks effective age.
- The **condition** wording is mostly position bias. The slot effect is
  prompt-dependent (it favored slot B in the stories test), so home advantage
  must be fitted per `prompt_id`.
- Next: reverse-keyed variants (`quality_neg`, `condition_neg`, balanced
  keying). If the slot bias persists while content flips, it is positional; if
  the negated condition wording gives a stronger content signal, the v1 wording
  was the problem.
- Working hypothesis for design: one dominant "nicer house" axis in the judge;
  condition = that axis *within grade* (or residualized on grade) rather than
  a separately prompted construct.

### 9. Reverse-keyed wordings (2026-12-03): "more run-down" fixes condition
Same 195 pairs. Scores of reverse-keyed variants are flipped to the family's
direction.

| | quality | quality_neg | condition | **condition_neg** |
|---|---|---|---|---|
| slot effect (logits) | +0.61 | +0.23 | +1.70 | **+0.16** |
| picks first / order flips | 53% / 10% | 53% / 11% | 87% / 74% | **53% / 17%** |
| Spearman with Δ grade / Δ eff. age | +0.28 / −0.54 | +0.24 / −0.48 | +0.08 / −0.21 | **+0.13 / −0.54** |
| within grade vs eff. age (61 pairs) | 0.56 | 0.44 | 0.27 | **0.58** [0.38, 0.73]; grade 4: 0.72 |
| within grade, holding actual age | +0.40 | +0.28 | +0.35 | **+0.45** |
| eff.-age gap pairs / same-age / crossed | 88% / 72% / – | – | 70% / 56% / 60% | **88% / 76% / 63%** |

Cross-scale Spearman of content: quality–quality_neg **0.93**,
quality–condition_neg 0.81, quality_neg–condition_neg 0.79; condition.v1
correlates with nothing (≤ 0.28).

- **condition_neg ("Which house looks more run-down right now?") is the best
  condition measure.** No meaningful position bias, the strongest
  effective-age signal both overall and within grade, and the lowest grade
  loading (best discriminant validity).
- **Balanced keying verdict:** condition.v1's slot bias was not purely
  positional. Rewording dropped it from +1.70 to +0.16, so "better taken care
  of" was the problem (the model was uncertain and fell back on the first
  image).
- **The halo is intrinsic to the judge, not the wording:** quality and
  quality_neg agree at 0.93, and both are dominated by effective age.
- **There is a small second dimension:** the difference
  z(quality, balanced) − z(condition_neg) has Spearman −0.03 with Δ effective
  age but +0.14 with Δ grade. It cancels condition and keeps about half the
  grade signal. This is the classic partial-out-the-halo move; suggestive at
  n = 194, not established.
- **Decided (2026-12-03):** "more run-down" is now the canonical condition
  question, `condition.v2` (polarity −1). The `condition_neg.v1` results were
  copied to it (identical text, so the logits are valid; `copy-prompt`).
  Next: the scheduler runs on condition first; quality is treated as a CAMA
  covariate (within-grade analysis) unless the difference score holds up at
  scale.

### 10. Pre-registered hypotheses for the first fits (written 2026-12-03, before fitting real data)

**A. Fitting the existing pilot comparisons (condition.v2): a plumbing check, not a test.**
The pilot pairs were sampled for pair-level checks, so the graph is nearly a
matching: 286 houses, 92 components, 211 houses in exactly one pair,
about 1 independent cycle. Predictions:
- home advantage +0.10 to +0.25 logits (pair-level slot effect was +0.16);
- "explained" ≈ 100% and meaningless (no cycles to be inconsistent on);
- house-level Spearman(score, −effective age) within components of ≥ 5
  images: about 0.45 (plausible range 0.3–0.6). Grade: +0.1 to +0.2.
None of these numbers should change any decision.

**B. The real first experiment: a connected design for condition.v2.**
About 500 images stratified by grade, a random 3-regular bootstrap graph
topped up with random pairs to k ≈ 8 (one order, random side), plus 10% of
pairs in the swapped order. About 2,200 calls, about 95 min.

| # | hypothesis | prediction | falsified / revisit if |
|---|---|---|---|
| H1 | position bias is small | home advantage +0.1 to +0.3 logits, far below the score spread | > 1.0 logit |
| H2 | the judge is mostly transitive (one dominant axis) | HodgeRank explains 60–80% of the variance of logit differences | < 50%: judgments are multi-dimensional; one score per house is the wrong model |
| H3 | scores are reliable at k ≈ 8 | split-half Spearman 0.7–0.8 (≈ 0.85 full-length, Spearman-Brown) | < 0.6: need larger k before anything else |
| H4 | scores track CAMA condition | house-level Spearman(score, −effective age) 0.50–0.65 overall; within grade 4, 0.55–0.70 | < 0.35 |
| H5 | it reads upkeep, not vintage | partial Spearman with effective age, holding actual age: +0.3 to +0.45 | ≤ 0.1: it's only reading architectural age |
| H6 | halo remains but is secondary | Spearman with grade +0.10 to +0.25 | > effective-age correlation |
| H7 | disagreements are informative | of the 20 houses where score and effective age disagree most, at least half are explained on the **CAMA side** (stale effective age after renovation or decline) or by **photo problems** (vegetation, angle, obstruction, old photo); model mistakes ≤ 1/3 | model mistakes dominate |

Decision rule: H2 ≥ 60% and H4 ≥ 0.5 → build the scheduler and scale up
condition. H4 < 0.35 → revisit the prompt or resolution before spending more
GPU time. H7 needs a human (John) to review the 20 cases, and is the first
taste of the QC review queue.

### 11. First designed run, condition.v2 (2026-12-03): reliable, but only moderately valid
500 images, 2,198 judgments (bootstrap 749, random 1,249, swap 200), 1
component, 1,499 independent cycles, median 9 comparisons per image.

| # | prediction (finding 10) | result | verdict |
|---|---|---|---|
| H1 | home advantage +0.1 to +0.3 | **+0.18** (SE 0.01) | ✓ |
| H2 | fit explains 60–80% | **93%** (residual SD 0.31 vs score SD 0.71) | ✓ exceeded: very transitive |
| H3 | split-half 0.7–0.8 | **0.84** (Spearman-Brown 0.91) | ✓ exceeded |
| H4 | Spearman vs −eff. age 0.50–0.65; grade 4: 0.55–0.70 | **0.31**; grade 4: **0.27** | ✗ below the 0.35 "revisit" line |
| H5 | partial (holding actual age) +0.3 to +0.45 | **+0.16** | ✗ weak |
| H6 | grade +0.10 to +0.25, below eff. age | +0.20 vs 0.31 | ✓ |
| H7 | disagreements mostly CAMA/photo | first look (10 photos): see below | pending John's review |

**Why H4 missed: my prediction carried over a spectrum-biased number.** The
pilot pairs were enriched for large effective-age gaps (median 14 years); the
design's random pairs have a median gap of 6 years. Same prompt, same model:
pair-level Spearman is **0.53 on pilot pairs vs 0.30 on design pairs**. In
these 500 houses effective age has SD 6.5 years (IQR 25–34), so CAMA itself
barely separates most of them. This is *spectrum bias* / *range restriction*
(cf. Thorndike's case II correction). Decile means still fall monotonically
from +0.33 (youngest effective age) to about −0.4 (oldest).

**What else the score tracks** (Spearman with the score, higher = better):
living area +0.38, CAMA percent good (depreciated / replacement cost) +0.36,
effective age −0.31, actual age −0.31, bathrooms +0.29, grade +0.20,
photo brightness +0.13. By style: Cottage/Bungalow −0.79 and Florida Ranch
−0.48 vs S Colonial +0.39. In a rank regression, size (+0.28) and brightness
(+0.14) outweigh effective age (−0.09) once actual age is held. The model's
"run-down" is partly "modest, older style, darker photo": the halo again,
this time through size and style rather than grade.

**First look at the disagreements (Claude viewed 10 photos):**
- *Photo looks WORSE than CAMA* (5/5 viewed): none look run-down. They show
  heavy or natural vegetation hiding the house, deep shade, an overgrown lot
  under a stilt house, or are clearly fine large homes. Mostly photo-side
  issues (obstruction, shade) plus some outright model misses.
- *Photo looks BETTER than CAMA* (5/5 viewed): bright, clean, modern-looking
  coastal homes with older effective years (1984–1993). These are plausible
  stale effective ages after renovation or rebuild, but could also be curb-
  appeal halo. Needs CAMA/permit lookup.
- The sample is largely well-kept coastal housing. Asking "which is more
  run-down?" of two fine houses forces the model onto weak cues (vegetation,
  light, size). Expect better validity on a sample that contains genuinely
  run-down houses.

**Agreement depends on whether CAMA made a condition call.** Within
renovation-gap bands (effective year − year built), Spearman of score with
younger effective age is 0.12 (gap 0) and 0.15 (gap 1–5), where effective
age is essentially the default. It is **0.40 (gap 6–15) and 0.51
(gap 16–30)** (0.56 vs percent good) where the field techs actively adjusted
it. The photos agree with CAMA most where CAMA actually assessed condition.
The 31+ band (very old houses with large renovation credit) still scores low
in every grade: apparent age leaks in.

**Next, before more GPU time (per the decision rule):**
1. John reviews the 20 disagreements — now the screened list,
   `data/disagreements_condition.v2_screened.csv` (finding 12):
   CAMA staleness / photo problem / model error.
2. Photo usability pre-filter — **built** as the `visible` screen (2b,
   finding 12). Exposure normalization before judging still to test.
3. Analyze within size bands and style, and against percent good as well as
   effective age.
4. Re-test on a sample with real condition spread: the full extract, or one
   stratified on effective-age gap / percent good, including the tails.

### 12. Disagreement review + photo screen (2026-12-07)
First human read of the 20 condition.v2 disagreements (office review): the
**BETTER-than-CAMA side looks right** — plausibly stale effective ages, worth
the CAMA/permit lookup. The **WORSE-than-CAMA side is not condition signal**;
it decomposes into three causes, only one of which a visibility check can see:

| cause | examples | P(visible) | catchable by a visibility screen? |
|---|---|---|---|
| photo taken **mid-renovation** (roof replacement in progress; scaffolding up) | 10000348, 10000302 | 0.90, 0.89 | no — and the model is arguably *right*: the question asks "right now", and at photo time the house WAS torn up. The roll's effective year postdates the work. A photo-date problem, not a model error. |
| **vegetation / deep shade / blown exposure** | 10001209, 10001575 | 0.79, 0.40 | **yes** |
| **exposed pilings + rough lot** on raised homes read as unfinished | 10001845 | 0.85 | no — house is clearly visible |

Actions taken:
- Built the photo screen (section 2b) and ran it as a second pass on the
  disagreement list. Calibration on these 21 photos: clean photos cluster at
  P(visible) ≥ 0.85; the two genuinely unusable ones scored 0.79 and 0.40.
  **Threshold set to 0.8** in scales.toml. Re-thresholding cost one model
  call — the other 21 answers came from the store.
- At 0.8, 2 of 22 photos are flagged and the list auto-extends with the next
  most confident disagreements. One of the two new entries is 10000998
  (built 1973, effective 2015, model says run-down): another case in the
  31+ renovation-gap band where apparent age leaks in (finding 11).
- `data/disagreements_condition.v2_screened.csv` replaces the raw list as the
  H7 review queue (flagged rows included, marked `flagged=True`).

Open, by failure mode:
- **Mid-renovation photos:** carry `photo_date` and compare against effective
  age *as of the photo date* (already in the spec, now with concrete cases).
  These are also exactly the QC-queue cases the project wants to surface —
  the photo and the roll are both right at different times.
- **Stilt footings:** candidate guidance tweak for a future condition.v3
  ("Raised houses on pilings are normal here; judge the building, not its
  pilings or the ground under it") — probe first, as always. Alternatively a
  `raised` screen used as an analysis covariate rather than a filter.

### 13. Screening all 500 design photos: filtering doesn't fix validity; visibility is a covariate (2026-12-07)
`probe_cli screen visible --csv` over the full design sample (478 new calls
≈ 10 min; 22 answered from the store).

- P(visible) distribution: median 0.95, quartiles 0.92–0.97, with a clear low
  tail (5th percentile 0.71, 1st percentile 0.35). Flagged at the 0.8
  threshold: **49/500 (~10%)**.
- **Excluding flagged images does NOT improve CAMA agreement** — it falls
  slightly, and monotonically, as the threshold tightens:

| exclude | images | vs −eff. age | grade 4 only | partial, hold actual age |
|---|---|---|---|---|
| none (baseline) | 500 | 0.313 | 0.269 | 0.158 |
| P < 0.5 | 487 | 0.304 | 0.256 | 0.151 |
| P < 0.8 | 451 | 0.293 | 0.250 | 0.147 |
| P < 0.9 | 396 | 0.275 | 0.209 | 0.131 |

  Within-grade: flat to slightly lower in every grade. The hypothesis that
  H4's miss was photo-usability noise is **refuted**; the spectrum-bias
  explanation (finding 11) stands.
- **But visibility strongly predicts the score itself:**
  Spearman(score, P(visible)) = **+0.32**; flagged images average **−0.44**
  (construct direction: lower = more run-down) vs **+0.05** for kept ones.
  The model reads obstruction as dilapidation — the vegetation bias of
  finding 12, now quantified on the full sample.
- Reading: the vegetation channel is probably not pure noise — an overgrown,
  deeply shaded lot is itself weak evidence of neglect, which would explain
  why removing those images doesn't improve agreement. Not yet computed:
  Spearman(P(visible), −eff. age) directly, and the score with visibility
  partialled out vs the label.
- **Decision: visibility is an analysis covariate and a review-queue flag,
  not a validity filter.** The disagreement-list second pass (finding 12)
  stays — flagged photos waste human review time regardless of how they wash
  out in aggregate.

### 14. Re-specification: condition as position on a depreciation curve (2026-12-07) — decision
Conceptual correction from the office: condition is **not linearly
independent of quality**, and the judge should not be required to make it so.
In practice, value follows a knowable initial quality (grade) and
depreciation curves with different rates of acceleration; *condition is how
far down the curve you are*. So effective age ≈ f(actual age, grade,
**deviation**), and the only part of a photo score that is new information is
the deviation term — everything else the roll already knows for free.
"True" condition is not required; **directional correctness on the deviation
is**.

The judge's own data supports the framing: quality–quality_neg 0.93 and
quality–condition_neg 0.81 (finding 9) — one dominant axis; and the
renovation-gap gradient (finding 11: agreement 0.12–0.15 where effective age
is the default, 0.40–0.51, 0.56 vs percent good, where field techs actively
adjusted) is exactly what a directionally correct deviation detector looks
like when scored against a mostly-default label.

**Consequences — these supersede finding 10's H4 gate for the next validity
run, recorded now, before that run:**

1. **New validation target: the deviation term.** Effective age — and
   preferably percent good — residualized on actual age and grade
   (rank-based). The old target (raw Spearman vs effective age) mostly
   re-measures age and grade, which is not the job.
2. **Revised pre-registered gates for the condition-spread design run:**
   - **V1 (increment):** Spearman(score, deviation term) positive; ≥ ~0.3
     overall on a sample with genuine condition spread; ≥ 0.45 within
     actively-assessed parcels (renovation gap ≥ 6 years). Baseline on the
     current spectrum-limited sample: +0.16 holding actual age alone.
   - **V2 (segment correctness):** in no segment with n ≥ 30 (grade, style
     group, actual-age band, size band, raised/stilt, visibility band) may
     the deviation correlation be significantly negative. Known failure
     modes handled, not just noted: `visible_p` as covariate (finding 13);
     stilt-home wording probed or a `raised` covariate; `photo_date` carried
     for the mid-renovation cases (finding 12).
   - **V3 (deployment gate, unchanged):** the score explains sale-ratio
     residuals after grade, actual age and effective age are controlled.
     County-scale tagging waits on V3 regardless of V1/V2 margins — a messy,
     quality-entangled, directionally-correct variable either moves that
     needle or it doesn't.
3. **One axis, not two scales.** Discriminant validity between the quality
   and condition prompts is no longer a gate (the MTMM requirement in
   "Validating condition" is relaxed accordingly). The judge measures one
   composite appeal/upkeep axis; condition-like content is derived at
   analysis time by residualizing on grade, age and size. Quality stays a
   CAMA covariate — finding 9's working hypothesis, now adopted.
4. **Design implication: buy within-cell comparisons.** Cross-cell pairs
   (different grade and era) mostly re-measure what the roll already knows;
   the informative pairs are **within grade × actual-age cells**, where the
   only thing left to disagree about is the deviation. The next design — and
   the scheduler's matchmaking — should concentrate pairs within cells,
   keeping a spine of cross-cell edges for connectivity (scores are only
   comparable within a connected component).

### 15. Real extract loaded; Stage A sample drawn (2026-12-07)
The county extract landed (`data/condition_extract/`, see its notes.txt):
**314,734 SFR folios**, 2026 working roll, numeric grade 0–7, effective year,
2,411 neighborhood codes (1,256 major-minor groups), percent good with
provenance (`dep_over_rcn` vs `cama_factor`), living area, style, bed/bath,
a `raised_proxy` (style name or lower-level subarea), plus 180,721 qualified
sales 2020–2026 for V3. Not available in CAMA: photo dates (the pull manifest
supplies them), last-field-review dates (renovation gap stays the
actively-assessed proxy).

- Loaded as **seed snapshot 2** (`probe_cli seed`; `columns.extra` passthrough
  added so pct_good / style / raised etc. ride into `seed_rows.extra_json`).
  All 500 design-run folios join cleanly, so existing judgments stay linked.
- County spread confirms the spectrum-bias diagnosis: effective-age quantiles
  5/25/50/75/95 = 2/10/21/33/41 (the old sample's IQR was 25–34); renovation
  gap 6–15: 35,100, 16–30: 23,436, 31+: 8,888; percent good < 0.40: 1,230.
  The condition signal the first design couldn't see has somewhere to live.
- **Stage A sample drawn** (`probe_cli sample` → `data/stage_a_sample.csv`,
  rng_seed 0): 1,000 folios. Gap-band quotas 150/150/250/250/100
  (gap 0 / 1–5 / 6–15 / 16–30 / 31+; the active bands deliberately
  oversampled vs their ~21% county share), + 50 distress (percent good
  < 0.40), + 50 raised. Drawn round-robin over grade × build-decade cells
  (55 of 61 cells have ≥ 2 folios, so within-cell pairs exist; finding 14
  item 4), capped at 4 per neighborhood group (477 groups represented).
  Composition: grades 2:254 / 3:267 / 4:232 / 5:187 / 6:60; effective age
  median 30, IQR 19–39, range 0–126; 67 folios below 0.40 percent good.
- Gates for the run: **V1/V2 of finding 14** (pre-registered there).

**Next, in order:**
1. (VPN) Pull photos + the date manifest for the 968 sampled folios without
   one: `pull_front_photos.py --labels ...\stage_a_sample.csv`. Expect some
   `no_photo` losses; the sampler can top the sample back up if material.
2. Build the within-cell pair designer (finding 14 item 4): concentrate edges
   inside grade × decade cells with a cross-cell connectivity spine; the
   current `design` command is uniform-random and would waste most pairs
   re-measuring grade and age.
3. Run condition.v2 over the design (~4,400 calls ≈ 3 h at k ≈ 8), screen
   `visible` on all sampled photos (covariate per finding 13), fit, and score
   against V1/V2.

### 16. Selftest on the provisional check set (2026-12-10)
First `selftest` runs (`checkset.v0-provisional`, 20 photos, standard profile,
question-first, RTX 3060; 54 pairs × 2 orders, ~5 min). Deterministic: the
two runs agree exactly on the shared pairs.
- Known-answer accuracy 1.00 in both orders on stories, roof cover and
  condition; zero order flips; swap gap 0.000 on the traits, 0.052 on
  condition.v2. Condition held even with the run-down picks judged weak by
  eye: the model ranked all four below the four well-kept houses.
- **Trait questions break ties by slot.** With no right answer (two 1-story or
  two 2-story houses), "Which house has two stories?" went to Image B on all
  four control pairs (first bias −0.50); roof controls swung both ways (−0.50
  to +0.38). On condition.v2, 12 control pairs: +0.03. So the slot preference
  belongs to the untuned trait wording (finding 3: bias depends on the
  prompt), not to the configuration.
- **Decision:** the first-bias rule gates only ranking (scale) groups, which
  get every same-label pair as a control; trait groups gate on accuracy,
  flips and swap gap and report their bias as information.

**Principle: lay-judge parity.** The question must be answerable by an
untrained person (an office "player"), not just a trained appraiser, because
human answers to the *same* question are the validation set for the model. A
rubric that only professionals can apply breaks that comparison.

Therefore:
- One short question in plain language, with at most a sentence or two of
  guidance. No grade codes, cost-manual vocabulary, or multi-factor scoring.
- **Ignore instructions are allowed** when an ordinary person would apply them
  without being told twice: vehicles, people and pets, lighting, weather and
  season, time of day, camera angle, photo quality and blur, trash cans, signs.
- Avoid anything requiring judgment a layperson can't make reliably (effective
  age, construction class, quality-grade boundaries).
- The model gets exactly the text the humans see (plus answer-format
  boilerplate), so model-versus-human agreement is meaningful.
- Prompts are versioned (`prompt_id`) and stored with every comparison, so
  rewording never silently mixes scales.
- Wording is iterated on the probe harness: check swap gap and slot effect on
  controls, and agreement with grade on pairs with a large grade gap, before
  any large run.

### Scales

The whole pipeline is **scale-agnostic**: a *scale* is a named question, and
everything else (store, scheduler, fit, diagnostics, office game) is keyed by
`scale` + `prompt_id`. Running quality, condition and vibes is three scales
over the same photos and the same sample, not three projects. Scales live in a
small registry (e.g. `scales.toml`), not in code.

Each scale has its **own comparison graph, fit and queue**. Scores from
different scales are never mixed in one fit, and a prompt-wording change is a
new `prompt_id` within the scale (fit separately, or with a prompt term,
until shown to be equivalent).

#### Canonical questions

All scales share the same "ignore" sentence, which an ordinary person applies
without being told twice:

> *Judge the house itself. Ignore cars, people, pets, trash cans, signs, the
> weather, the lighting, and how good the photo is.*

| scale | canonical question (what humans and the model both see) |
|---|---|
| `quality` | **Which house looks like it was built with better materials and more care?** Think nicer finishes, more detail, a more custom design. A fancy house that needs paint should still beat a plain house in perfect shape. |
| `condition` (v2) | **Which house looks more run-down right now?** Think peeling paint, a worn roof, damaged siding or windows, and repairs that are needed. A fancy house that needs work should still count as more run-down than a plain house in great shape. *(Asks for the worse house: `polarity = -1`. v1, "Which house looks better taken care of right now?", was retired after the pilot; see finding 9.)* |
| `vibes` | **Which house would you rather live in?** Go with your gut. |

Notes:
- **Direction conventions:** `label` + `higher_is_better` give the construct
  direction (which seed column, and whether higher means better); `polarity`
  gives the wording (+1 asks for the better house, −1 for the worse one).
  Expected answers and `report` scores are flipped by polarity, so every
  scale reads in its construct's direction.
- The contrast sentences in `quality` and `condition` are deliberate. They
  tell a lay judge, in one line and with no jargon, how to separate the two
  constructs that ordinary people tend to blend.
- `vibes` is intentionally unconstrained (apart from the shared ignore
  sentence). It is the most entangled with size, landscaping and style, which
  makes it the most engaging for the office game and the least useful as an
  appraisal scale on its own.
- Map to CAMA: `quality` ↔ quality grade, `condition` ↔ condition rating;
  `vibes` has no CAMA counterpart.
- These are starting wordings, not final ones. Each gets probed before use
  (swap gap, slot effect, agreement with grade on large-gap pairs), and any
  change bumps the `prompt_id`.

#### Cross-scale analysis (once two or more scales exist)
- Correlations between scales show whether judges (model and human) can
  actually separate quality from condition. If `quality` and `condition` come
  out nearly identical, the contrast sentences aren't working.
- Regressing `vibes` on `quality` + `condition` (+ size, lot, landscaping
  features) gives the weight lay judges put on each, and the residual is a
  rough **curb appeal** signal.
- Each scale is tested separately against sale-ratio residuals.

#### Scale order: pilot quality and condition together
- **Quality tests the method.** It's the only scale with a CAMA answer key
  (field techs' quality grades). If it can't recover grade on pairs with a big
  grade gap, nothing downstream is trustworthy.
- **Condition is the highest-value scale.** Lee County has no condition
  rating (it uses effective age), so condition is the AVM's blind spot.
- **Condition only means something next to quality.** The main failure mode
  is the judge answering "nicer house" under a "condition" label. That's only
  detectable by running both on the same pairs.
- Plan: pilot both scales on the same pairs (cheap: same photos, about
  6 min per scale per 70 pairs). Once the pilot passes, point the long-running
  scheduler at **condition** first, with quality as its companion scale.

#### Validating condition (no CAMA condition score)
*(Partially superseded by finding 14: the validation target is now the
**deviation term** — effective age / percent good residualized on actual age
and grade — and MTMM separation (item 3) is no longer a gate. Items kept for
reference.)*

1. **Effective age as a noisy label** (lower = better condition). The
   question asks about condition *right now*, and a new, well-kept house is in
   good condition. So the label is **effective age**, not the effective-age gap
   (the gap would call every new house "poor"; it measures upkeep *beyond* age).
   Pairs with a large effective-age difference get an expected answer;
   similar-effective-age pairs are controls. Caveats: it also absorbs
   renovation and is updated irregularly, so use it for direction on large
   gaps, not as truth.
   - **Same-age pairs** (`condition_same_age`): similar actual age, different
     effective age. This isolates upkeep from newness, which the model might
     otherwise read from architectural style alone.
2. **Crossed pairs (the separation test).** High grade + high effective age
   vs. low grade + low effective age. Expected: `quality` picks the first,
   `condition` picks the second. If both scales pick the same house, the
   constructs aren't separating (fix the contrast sentences, or accept that
   the judge can't separate them).
3. **Convergent and discriminant validity**: the *multitrait-multimethod
   matrix* (Campbell & Fiske 1959). Two traits (quality, condition), two
   methods (photo pairs; CAMA grade and effective age). Required:
   - |corr(quality, grade)| > |corr(quality, effective age)|, and
   - |corr(condition, effective age)| > |corr(condition, grade)|.
4. **Sale-ratio residuals (the value case).** After controlling for grade,
   actual age and effective age, does the condition score explain remaining
   sale-ratio residuals? If so, it's information the roll is missing.
5. **Known groups (if available).** Recent reroof/remodel permits (should rank
   higher), post-Ian damage assessments, code-enforcement cases, REO /
   foreclosure sales (should rank lower).
6. **Office game.** Lay judges are probably most reliable on condition, which
   makes human agreement the most direct check of all.

**Photo age matters far more for condition than quality.** A 2019 photo of a
house reroofed in 2023 is a wrong label. Carry `photo_date`. Filter stale
photos out of condition validation (threshold TBD), use photo age as a
covariate in the condition fit, and compare against effective age as of the
photo date where possible.

#### Cost and prefix caching
Every scale is a separate forward pass per pair. With the `images-first`
layout, the vision tokens form a shared prompt prefix that could be cached
(KV cache) so asking several scales of one pair costs little more than one.
The `question-first` layout we chose to reduce position bias breaks that
prefix. If multi-scale throughput becomes the bottleneck, revisit: for
example, images-first + caching + fitted home advantage, versus question-first
at full cost.

## Core pipeline

### 1. Judge (`pair_judge.py`) — built
- Two separate images in one prompt, labeled Image A / Image B; single
  forward pass; softmax over the label logits. Optional C = both, D = neither.
- Layouts: `images-first` and `question-first`; **default for ranking:
  question-first** (see finding 3).
- Images downscaled to ≤ `max_pixels` (default 1280·28·28).
- `p_yes()` asks a yes/no question about one image, for cross-checks.

### 2. Probe harness (`probe.py`, `probe_cli.py`) — built
- `one` (ad hoc pair, both orders, optional single-image check), `make-pairs`
  (from crosscheck CSVs), `run` (resumable batch), `summarize`.
- `seed` (load the extract into the store), `pilot-pairs` (gap / control /
  crossed / same-age pairs for every scale), `run --scale` (records to the
  store, answers repeats from it).

### 2b. Photo screens (`screen.py`; `[screens.*]` in scales.toml) — built
- A screen is a yes/no question about ONE photo (e.g. `visible`: "Is the house
  clearly visible in this photo? Answer No if the house is mostly hidden by
  trees, bushes, or deep shade."), scored by the single-image classifier.
  Raw Yes/No logits land in the store's `screens` table, keyed on the photo
  hash, so repeats are free — same determinism rule as pair calls. Versioned
  like scales (`visible.v1`).
- Second pass on the disagreement list (`probe_cli fit SCALE --disagreements N
  --screen visible`): flagged photos stay in the output (`flagged=True`) but
  don't count toward N, so the list extends to the next most confident
  disagreements until N clean ones remain. Ad hoc / CSV re-screening:
  `probe_cli screen visible --folios … | --csv …`.
- Candidate future uses: pre-filter scheduler samples so unusable photos don't
  cost comparisons; an exposure/brightness screen (brightness correlates +0.13
  with the condition score).

### 3. Seed data and sample design (`sample.py`)

The seed comes from John's existing grade and neighborhood data, loaded
from CSV with **configurable column names** (nothing hard-coded beyond
defaults):

```toml
# config (e.g. hotornot.toml or CLI flags); names below are placeholders
[columns]
id              = "FolioID"        # parcel / folio key; photo file = <id>.jpg
neighborhood    = "NBHD"           # neighborhood code
grade           = "QualityGrade"   # field techs' quality grade
grade_order     = []               # ordered list if grade is a code, e.g. ["E","D","C","B","A"]
year_built      = "YearBuilt"      # actual year built
effective_year  = "EffYearBuilt"   # effective year built (or use effective_age)
effective_age   = ""               # alternative to effective_year
photo_date      = "PhotoDate"      # capture date of the front photo
impcode         = ""               # optional residential filter
```

Derived (seed.py): actual age and effective age (relative to the photo year
when `photo_date` is known, else `as_of_year`), and the **effective-age gap**
= effective year − year built (upkeep or renovation beyond its years).
Photo dates can come from the seed column and/or the photo pull's manifest
(`[paths].photo_manifest` → `photo_manifest.csv`, written next to the photos
by `pull_front_photos.py` with FolioID, PhotoID, PhotoDate; the date column is
auto-discovered from the Photo table schema). The manifest describes the photo
actually on disk, so it wins where both exist; re-running the pull refreshes
dates for already-downloaded folios without re-fetching pixels.
**Effective age is the condition label**; the gap is kept for analysis. See
**Validating condition** below.

Grades may be codes rather than numbers, so `grade_order` maps them to a rank.

Uses of the seed:
- **Pilot pairs:** pairs with a large grade gap have an expected answer (the
  higher grade); same-grade pairs are controls for position bias and noise.
  For condition, the same with effective age; plus **crossed** and
  **same-age** pairs (see below).
- **Stratification:** sample across the grade range and neighborhoods.
- **Warm start:** an initial rating from grade, for the scheduler, so early
  matches are already informative. This is used for matchmaking only and is
  never part of the fitted score, to avoid baking existing grades into the
  result we validate against them.

The full county (~550k parcels) is too expensive to run, so we use a two-part
sample:
- **Wide:** about 3–5 houses from every residential neighborhood. More than one
  per neighborhood is required so the neighborhood effect and the house's own
  deviation can be separated.
- **Deep:** a handful of neighborhoods with every house included. Choose them to
  span the grade range and to have plenty of sales.
- **Linking:** deep houses must also play wide houses. Bradley-Terry scores are
  only comparable within a **connected comparison graph** (*linking /
  anchoring*; *incomplete block designs*).

### 3b. Connected design generator (`design.py`, `graph.py`) — built
The scheduler's bootstrap phase, usable on its own for fixed experiments.
- `sample_images`: stratified by grade (minimum per grade, the rest
  proportional), one folio per image.
- `random_regular`: union of r random perfect matchings, re-drawn until
  connected and bridgeless (Tarjan bridge check in `graph.py`).
- Top-up with uniformly random new pairs to mean degree k; random side per
  pair; a fraction of pairs repeated in the swapped order (`source = swap`).
- Ordering: bootstrap pairs first, so an interrupted run still has a
  connected prefix.
- `probe_cli design --n 500 --k 8` →
  `data/design_n500_k8.csv`: 500 images, 2,000 unique pairs + 200 swaps =
  2,200 calls (~94 min); degree 3–17, 1 component, 0 bridges, 1,501
  independent cycles; grades 2:22, 3:102, 4:220, 5:134, 6:22.
- `probe_cli run-design --scale condition --design …`: one call per row,
  recorded with its source; Ctrl-C safe, re-running resumes from the store.
- `probe_cli fit condition --sources bootstrap,random,swap --split-half
  --disagreements 20`: fit on the design run only, with split-half
  reliability, partial correlation holding actual age, and the
  within-grade disagreement list (CSV with photo paths) for H7.
- End-to-end check with a simulated judge: 0.4 s to fit, split-half 0.86.

### 4. Scheduler (`schedule.py`): information-driven priority queue

A long-running, resumable loop that sends each model call where it reduces
uncertainty the most. This replaces Swiss-style pairing, which is directionally
right but ignores how well-connected each house already is.

**Planner built (2026-12-10); run loop not yet.** `plan_batch(state_from_fit(...))`
returns one batch: forced pairs (bridges, split components, images under
`min_degree`), a swap share, a random share, then lazy greedy on w·R (or the
targeted gain) with low-rank Sherman–Morrison updates, O(n·k) per pick. Cells
(grade × decade) are optional, so no-CAMA campaigns use the same planner.
`tests/schedule_check.py`: low-rank updates match a direct inverse to 1e-15;
judged orders never re-asked; shares exact; bridge and split-graph repair
work. Simulated saturating judge, n = 300, k = 8, three seeds: adaptive vs
random pairing from the same bootstrap, Spearman +0.008 and mean SE −2.4% on
average. That is a modest gain, as expected ("the queue lowers the constant").
The bigger expected payoff is targeted mode and within-cell matchmaking,
which uniform-random truth doesn't reward.

One queue per `scale`. The queues share the candidate pool and can be
interleaved (round-robin, or weighted toward whichever scale has the most to
gain).

#### Why it isn't n²
A full round-robin is n², but ranking needs about log₂(n!) ≈ n log₂ n bits,
and each soft comparison gives less than 1. So the design is **linear in n with
a log factor**: k ≈ 10–20 comparisons per house. Reference: Maystre &
Grossglauser (2017), "Just Sort It!". The queue lowers the constant, not the
order of growth.

#### One score, not three
The Fisher information of Bradley-Terry is a **weighted graph Laplacian**. A
comparison of i and j adds w_ij · (e_i − e_j)(e_i − e_j)ᵀ, with
w_ij = p_ij (1 − p_ij). So the posterior covariance is
Σ ≈ (L_w + prior + home-advantage term)⁻¹, and:

- **Variance reduction:** Var(s_i − s_j) = **effective resistance** R_ij of
  the weighted comparison graph. Reducing overall uncertainty is A- or
  D-optimal design, i.e. raising algebraic connectivity (Fiedler value) and
  lowering total effective resistance (Kirchhoff index).
- **Bridges / connectivity:** a bridge is an edge with high R_ij (one thin
  path); a disconnected component has infinite R (no common zero). Bridge-
  finding (Tarjan, O(V + E)) and 2-edge-connectivity are the discrete,
  worst-case version of the same quantity.
- **Expected information gain:** under a Gaussian posterior, one new
  comparison gains

      EIG_ij ≈ ½ · log(1 + w_ij · R_ij)

  which is monotone in **w_ij · R_ij: how close the match is, times how unsure
  we are about the gap.** That product is the priority score.

Literature: Glickman & Jensen (2005), adaptive paired comparison design;
Chen et al. (2013), Crowd-BT; Mikhailiuk et al. (2020), ASAP (active sampling
for pairwise comparisons via information gain).

#### Targeted mode
To shrink uncertainty in a particular quantity cᵀs instead of all scores, the
gain becomes

    G_ij = (cᵀ Σ (e_i − e_j))² / (1/w_ij + R_ij)

The phase of the project picks c:
- neighborhood hierarchy: differences of neighborhood means;
- grade cut points: houses near current grade boundaries;
- roll QC: houses where model score and CAMA grade disagree;
- default: untargeted (A-optimal: trace of Σ).

#### Rules specific to a VLM judge
1. **The judge is deterministic.** The same pair in the same order returns
   identical logits, so it is **never re-queued**: it carries no new
   information, and EIG's independent-noise assumption fails for it. The only
   real replicate is the **swapped order**, which is a separate candidate
   scored like any other. That gives an adaptive number of both-order pairs,
   and the home-advantage term is fitted from them. (For the model,
   "test-retest" means swapped order, a different prompt, or a different
   `max_pixels`.)
2. **Close calls are where the judge is least reliable.** EIG goes after
   p ≈ 0.5, which is where position bias and systematic errors dominate. Keep a
   fixed **random share (10–20%)** of pairs chosen uniformly from the
   candidate pool. This guards against the queue chasing artifacts and gives an
   unbiased sample for diagnostics. The `source` field in the store records
   which way each pair was chosen.
3. **Soft outcomes.** EIG is defined for win/loss outcomes. With P(A)
   outcomes, the Fisher form w · R is the natural criterion, so use it
   directly.

#### Loop
1. **Bootstrap.** A random 3-regular graph over the sample (an expander:
   connected with high probability, no bridges), constrained so enough edges
   cross neighborhoods to link wide and deep. Grade-seeded ratings keep early
   matches informative (matchmaking only; grade never enters the fit). One
   order, random side.
2. **Run.** Take the top pair → judge it (one order, random side) → append to
   the store.
3. **Refit every ~200 comparisons.** Bradley-Terry from the previous solution
   (seconds), recompute Σ, rescore candidates, rebuild the queue.
4. **Connectivity check after each refit.** Tarjan bridges and articulation
   points on the comparison graph; force-schedule an extra edge across any
   bridge or cut vertex.
5. **Batching between refits: lazy greedy.** Pick greedily, applying a rank-1
   update to Σ after each pick (Sherman–Morrison) so the batch doesn't pile
   onto one uncertain house. Gain is submodular, so lazy evaluation is valid
   (Minoux 1978): pair scores only go down as information accumulates.
6. **Stop** when the target variance falls below a threshold, or the best
   available gain falls under ε, or by a wall-clock budget.
7. **Resumable by design:** all state comes from the append-only store.

#### Candidates (don't score all n² pairs)
For each house: neighbors within a few posterior standard deviations in the
current score (sorted-array window), plus a few random cross-neighborhood
candidates for linking, plus any forced bridge-repair pairs. Exclude pairs
already judged in that order. Per finding 14, prefer candidates in the same
grade × actual-age cell: cross-cell pairs mostly re-measure what the roll
already knows, within-cell pairs measure the deviation term.

#### Computing Σ and R
A dense pseudoinverse is fine for 1,500–6,500 houses (a 5k × 5k inverse takes
seconds); R_ij = Σ_ii + Σ_jj − 2Σ_ij. At county scale, approximate effective
resistances with random projections (Spielman & Srivastava) or exploit the
neighborhood hierarchy.

#### Budget
At **2.4 s per call** and k = 15 (to be revised after the `max_pixels` test):

| Set | Houses | Calls | Runtime |
|---|---|---|---|
| Deep: 5 neighborhoods × ~300 | ~1,500 | ~11k | ~7.5 h |
| Wide: 5 per neighborhood × ~1,000 neighborhoods (placeholder) | ~5,000 | ~37.5k | ~25 h |

The queue is meant to run in the background for days, as a long-running
analysis that keeps improving where it matters. With a stopping rule on
target variance, actual k per house will vary.

### 5. Store (`store.py`) — built
SQLite (WAL, so a notebook can read during a long run), **append-only, the
single source of truth**. Every judgment, model or human, is one row in
`comparisons`, stored in the order it was *shown*, with the **raw label
logits**. Everything else (debiased probabilities, temperatures, fits, queues,
stratified summaries) is derived and disposable, so new aggregations never
need a re-run.

| table | contents |
|---|---|
| `runs` | provenance: kind, CLI/config JSON, git version |
| `prompts` | `prompt_id = <scale>.v<version>`, exact text, hash. Editing a published version is refused. |
| `photos` | content hash per (image, folio) |
| `comparisons` | scale, prompt_id, folio/photo first and second, judge_type (model/human), judge_id, layout, max_pixels, menu, logit_a..d, choice, response_ms, seconds, source (probe / bootstrap / eig / targeted / random / bridge / game / photo_dup), priority, ts |
| `seed_snapshots`, `seed_rows` | each load of the CAMA extract (column map, file hash) with normalized values; stratifications are joins, so a redrawn neighborhood map is a new snapshot, not a re-run |
| `fits`, `fit_scores` | optional cache of derived fits |

- **Deterministic-judge cache:** `RecordingJudge` looks up (scale, prompt,
  model, layout, max_pixels, menu, photo hashes in shown order) before calling
  the GPU. A repeat is answered from the store. Re-running a probe costs
  nothing.
- `Store.comparisons(temperature=T)` re-derives two-way P(first) from stored
  logits at any temperature.

### 6. Fit (`fit.py`) — built
One fit per scale (optionally pooling other prompts of the same construct,
each with its own home advantage and polarity). The unit is the **image**:
folios sharing a photo get one tied score.

- **`hodge` (default): HodgeRank** (Jiang, Lim, Yao & Ye 2011). Least squares
  on the judge's raw logit difference:
  d = logit(A) − logit(B) = h_prompt + polarity·(s_i − s_j) + e.
  It uses the logits directly, so no temperature is needed. The residual
  measures inconsistency (intransitivity + noise), but only where the graph
  has cycles (independent cycles = pairs − images + components).
- **`bt`**: Bradley-Terry with soft outcomes σ(d/T), via Newton's method. The
  scale depends on T; calibrate T against human judgments later.
- Gaussian prior (SD τ = 3 logits) on scores; Laplace posterior covariance Σ,
  which is the same matrix the scheduler needs (R_ij = Σ_ii + Σ_jj − 2Σ_ij).
- Synthetic check (`tests/synthetic_fit.py`, 400 images, k = 8, judge noise SD 1):
  Spearman with truth 0.96, home advantage recovered (+0.59 vs +0.60),
  95% intervals cover 96–98%; polarity −1 handled; with noise SD 3,
  Spearman 0.76; at k = 4, 0.92.
- Scores in different connected components are **not on a common scale**.
  `validate` restricts to components of at least `--min-component` images.
- CLI: `probe_cli fit SCALE [--method hodge|bt] [--pool PROMPT_ID] [--save]`.

### 7. Diagnostics (`diagnostics.py`)
- Position bias / home-advantage size; swap consistency; test-retest.
- Transitivity (Kendall's coefficient of consistency).
- Spearman correlation against the CAMA grade; accuracy on grade-gap pairs as a
  function of gap.
- Condition: accuracy on effective-age-gap pairs; crossed-pair separation;
  multitrait-multimethod table across scales.
- **The real test:** does the score explain sale-ratio residuals *after*
  controlling for the existing grade?

## Next steps

1. ~~Seed loader with configurable columns~~, ~~scales.toml~~, ~~pilot pairs~~,
   ~~store with deterministic-judge cache~~ — built (2026-12-03).
2. **Pilot run** on the 1,000-folio building sample (`hotornot.toml` points
   at it): quality and condition, about 16 min each.
3. Swap in the real seed extract (column names, grade codes, photo date,
   neighborhood).
4. `max_pixels` speed/accuracy check.
5. Fit (Bradley-Terry with home advantage, image-level parameters, posterior
   Σ), tested on synthetic data with known scores.
6. Scheduler: bootstrap graph, w·R priority queue, random share, bridge
   checks, lazy greedy batching.
7. The 1,000-house first experiment, run through the scheduler.

## First experiment

About 1,000 houses stratified by existing grade, 10–20 soft comparisons each.
Fit Bradley-Terry and run every diagnostic above. This decides whether the
extensions below are worth building.

## Extensions (future)

### A. Grade cut points
Map the latent score to ordered grades with an **ordered logit/probit**
(thresholds = cutpoints) or **isotonic regression**. The main output is the
**disagreement list** as a review queue. If the score passes the residual
test, also feed it to the AVM as a continuous feature.

### B. Neighborhood quality hierarchy ("team Elo")
Comes from the hierarchical fit. It ranks *improvement* quality, not location.
Compare it against cost-approach multipliers (should track) and land values
(divergences flag teardown pressure or mis-specified land).

### C. Standard house land valuation (Dan Fasteen's technique)
Place a representative "most average" house on every parcel in a neighborhood
and run the AVM. Prediction differences approximate land value differences,
so land can be estimated from improved sales. Formal relatives: constant-
quality hedonic index; counterfactual / ICE predictions; partially linear model
(Robinson 1988; double ML).
Known issues: omitted quality leaking into location (the photo score helps by
making quality observed); separability in log models (a relative index; anchor
the level with vacant sales or cost residuals); off-support parcels such as
estate lots (a delineation problem, out of scope; flag them). Still far
better than re-predicting as vacant, which pushes every parcel off-support.

### D. Office game / human alignment
Staff judge the same pairs with the **same question text** as the model (see
lay-judge parity).
1. First use: a **gold validation set**. Inter-rater agreement (Krippendorff's
   alpha) gives the noise ceiling; model-versus-human agreement shows whether
   tuning is needed. Also fits the softmax temperature.
2. Serve pairs where the model is uncertain or disagrees with the roll
   (**active learning**).
3. Fine-tune cheaply first (a head on frozen embeddings), then LoRA on the VLM.
4. Show the pair in both orders across players, to measure human position
   bias as well.
Also valuable for buy-in and discussion.

### E. Distillation to county scale
Train a small regressor from frozen image embeddings to the Bradley-Terry score
on the tournament sample, then score all 550k parcels in one pass (the
Streetscore approach).

### F. Equity check
Test whether the score proxies for things that shouldn't drive values (vertical
equity / PRD / PRB across score bands; block-group demographics) before it
touches a roll.

## Open questions

- Seed file: actual column names, grade codes and their order, and whether
  effective age is stored as a year or an age.
- How many residential neighborhoods, and what is the size distribution?
- Photo vintage: how stale are front photos, and should date be a covariate?
- Stale-photo threshold for condition validation.
- Are permits / post-Ian damage assessments / code-enforcement data
  available for known-group checks?
