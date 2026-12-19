# Predeclared notes for later phases (written before Phase 4)

- Phase 4 reports evaluation stream 3 results both including and excluding 2024-06-13.
- Cross-stream summaries use normalized recall@10%; raw recall@10% is reported per stream alongside it.
- Weekend days remain in the analysis; use equal-day weighting as in the manuscript.
- These notes are not the Phase 4 PREREGISTRATION.md. That file must be finalized and locked before Phase 4 evaluation.

## Phase 1 monitoring gate (declared before GUIDE execution)
- Select window W and interval method using **T_last**, the most recent released review day's true recall, on development stream only.
- T_pool is descriptive; T_now measures delayed-monitoring error and cannot be policy-visible.
- E0 is naive reviewed-only recall. E1 is descriptive, not a gate comparator.
- Gate A: E2 MAE strictly below E0 MAE at **every** 5%, 10%, 20%, 40% audit share and **both** histories for the selected W.
- Gate B: absolute E2 bias against T_last at most 0.02 for shares >=10%, both histories.
- Gate C: 90% E2 interval coverage against T_last at least 0.80 for shares >=10%, both histories.
- Bootstrap uses 2,000 resamples; windows W=1,3,5 released days; delay=2 days.
- No evaluation-stream metrics are inspected during Phase 1.

## Phase 1 second-revision selection order (fixed before any GUIDE run)
- E2 candidates are the Cartesian product W in {1,3,5} and interval method in {bootstrap, analytic}.
- First retain candidates with absolute mean bias versus T_last <= 0.02 AND 90% interval coverage versus T_last >= 0.80 at each audit share >= 10% in both short and expanded histories. Coverage includes all rows, including n_audit_positives < 5.
- Next require E2 MAE strictly less than E0 MAE at every share {5%,10%,20%,40%} and both histories for the candidate W.
- Among survivors select lowest mean E2 MAE versus T_last; ties resolve to smaller W, then narrower mean interval.
- If no candidate survives, Phase 1 status is BLOCKED. Report the best candidate by bias, coverage, and MAE separately; do not freeze a policy.
- T_pool is descriptive; T_now is lag diagnostic. E1 remains descriptive only.

## Accepted Phase 1 decisions (2026-11-16; recorded before Phase 2 GUIDE run)
- Frozen monitoring signal for Phase 3: E2 stratified HT ratio, W=1 released review day, analytic 90% interval. Accepted configuration SHA-256 prefix `15a34f59`, suffix `a541` (full hash retained in the user's frozen Phase 1 configuration).
- Adaptive audit floor is 10% (raised from 5% based on development evidence); ceiling remains 50%. At 5%, approximately half of days had fewer than five audited positives; unflagged coverage was 0.65–0.76.
- E3 lift is an ablation only: its development correlation with true normalized recall was −0.48 to +0.08 for short-history models.
- Monitoring lag: E2 measures the last released review day (t−2), never current-day ground truth.
- Headline monitoring result for reporting: naive E0 overstated recall by 56–72 percentage points; E2 absolute bias was at most 1.5 percentage points at audit shares >=10%.
- The Phase 2 training regimes, seeds, organization coverage filter, and gate are defined in `configuration/phase2_regimes.json` before any GUIDE Phase 2 run. Phase 2 accesses only the development stream for scoring.

## Phase 2 pre-run specification correction (2026-11-16)
- Supervisor corrected the c=0 coverage filter before any Phase 2 GUIDE run. H contains organizations with any June 4–16 incident across all streams, constructed using only org_key and ts.
- History eligibility at coverage c: org not in H OR SHA-256(cov|org_key) mod 100 < c.
- N_cov is min(10,000, smallest eligible history pool across the five coverage levels); all R-coverage draws use exactly N_cov. If c=0 lacks both classes, STOP without substitution.
- Evaluation-stream labels and features must never be accessed; only org_key and ts may be inspected to form H.
- The revised configuration hash supersedes the previous Phase 2 pre-run hash.

## Phase 2 pre-run rule (supervisor, 2026-11-16, before GUIDE run)
- If N_cov >= 2,000: R-coverage is analysed as planned.
- If 500 <= N_cov < 2,000: R-coverage is reported as underpowered;
  its AUROC differences are descriptive only, and the gate requires
  only that all five levels fit.
- If N_cov < 500 or the c=0 pool lacks both classes: R-coverage is
  declared infeasible on GUIDE; no substitute pool is constructed;
  Phase 2 is re-run with R-coverage removed, and this is reported as a
  limitation.
- Coverage regimes are retrospective experimental constructions (they
  use evaluation-period organization identifiers) and are not presented
  as operational training-selection policies.

## Phase 2 gate interpretation (supervisor, 2026-11-16, before any Phase 2 output was reviewed)
- "Some regime with dev AUROC <= 0.60" is evaluated on the mean across draws of
  each regime x level (mean of per-draw 13-day mean AUROC). Draw-level minima are
  reported descriptively only. The runner's draw-level check is superseded.
- If R-coverage is declared infeasible under the pre-run rule, the weak-regime
  criterion is evaluated without R-coverage levels.
- Feasibility spread (not a gate): primary = max minus min of level-mean
  normalized recall@10% across all fitted regime x level cells; draw-level spread
  is reported descriptively. Comparator = 2 x 0.1044 (Phase 1 E2 W=1 analytic
  20%-share mean half-width, both histories) = 0.209.
- The N_cov pre-run rule is applied by the supervisor; the runner does not enforce it.

## Phase 2 outcome and Phase 2b declaration (supervisor, 2026-11-16, after Phase 2 dev results)
- Phase 2 (config 1426eb72…2ea0a) gate: FAIL. N_cov=369 <500 → R-coverage infeasible
  (limitation; no substitute pool). Excluding R-coverage: no regime ≤0.60 (min draw 0.725);
  0 separated R-size levels. Verdict stands and is reported.
- Phase 2b is a NEW development-only experiment, declared after seeing Phase 2 dev results.
  Rationale: the original manuscript's weak regime arose at ~1.3k training incidents (1/12 sample).
  Thresholds unchanged. One attempt only; if Phase 2b fails, proceed without a weak regime (option B).
- R-small: uniform random draws from pre-2024-06-04 history, N ∈ {100, 250, 500, 1000, 2000},
  seeds 11,23,47,59,71 (5 draws). Anchors reused unchanged: R-size 5% (N=3747) and 100%.
- Gate (level means across draws): some R-small level ≤0.60; ordered ladder
  {100,250,500,1000,2000,3747,74958}: ≥2 interior levels each ≥0.03 from both neighbours;
  every draw has both classes (a draw lacking a class → STOP, no substitution).
- Feasibility (not gate): level-mean normalized-recall spread vs 0.209; also report spread of
  level-mean AUROC and day-level variance vs between-level variance.

## Phase 2b outcome and Option B declaration (supervisor, 2026-11-16, after Phase 2b dev results)
- Phase 2b (config 97cc8e53…c7a3) gate: FAIL. (a) weak level PASS (N=100 mean AUROC 0.545);
  (b) FAIL: only 1 separated interior level (250) of 2 required; (c) PASS (31/31 binary).
  Phase 2 no-coverage identity: PASS (27 quality, 351 daily rows). No further Phase 2 attempts.
- Per the Phase 2b declaration, Option B applies: the paper does not claim performance
  "across weak, intermediate and strong starting models". Phase 2b is reported only as a
  descriptive learning curve; no Phase 2b level is used as a Phase 3/4 regime.
- Revised central hypothesis: a quality-aware adaptive audit policy, calibrated only on
  development data, performs close to the best fixed audit share and beats a development-tuned
  decay schedule under natural within-window temporal drift, for the two starting histories
  of the original manuscript, while giving reliable monitoring from delayed, selective labels.
- Phase 3/4 starting models: the two histories already used in Phase 1 (short: pre-2024-06-03;
  expanded: pre-2024-06-04), unchanged. Chosen by the original design, not by Phase 2/2b results.
- Drift is within known organizations (unseen-org incident share 2–6%); the Phase 4 drift test
  will be defined on the development stream and frozen in PREREGISTRATION.md before Phase 4.

## Phase 3 declaration (supervisor, 2026-11-16, before any Phase 3 code or run)
Scope: development stream only; tune and freeze policies. No evaluation-stream access.
Environment: accepted Phase 1 replay unchanged (SGD_original, budget 8% of daily incidents,
  delay 2 days, labels usable on review day + 2, histories short <2024-06-03 and expanded
  <2024-06-04, seeds 11,23,47,59,71,83,97,109,127,149). Only addition: per-day audit share s_t.
Policies (day index t = 0..12):
- Fixed: 0% = pure priority review (no audit stratum); 10%, 20%, 40% = priority_audit;
  100% = pure random review. (select_review forces >=1 audit slot, so 0%/100% must not use it.)
- Decay (48 configs): s_t = 0.10 + (a0-0.10)*d(t), a0 in {0.20,0.30,0.40,0.50},
  T in {2,4,6,9,13,20}; linear d=max(0,1-t/T); exponential d=exp(-t/T). No change cap.
- Adaptive (48 configs): target s*_t = clip(0.10 + kappa*max(0, tau - S_t), 0.10, 0.50);
  s_t = s_{t-1} + clip(s*_t - s_{t-1}, -0.10, +0.10); s_0 = s_1 = 0.50 (no released labels).
  tau in {0.15,0.25,0.35,0.45}, kappa in {0.5,1,2,4}. Signal S_t from labels released by t only:
  (i) E2 point (frozen Phase 1: W=1, i.e. review day t-2); (ii) EWMA, beta=0.5 fixed,
  S = 0.5*E2_t + 0.5*S_prev, initialized at first E2; (iii) analytic 90% lower bound of E2.
- Oracle diagnostics (never selectable): selected adaptive (tau,kappa) fed (O1) true recall of
  day t-2 (noise-free, same lag); (O2) true recall of day t (no lag).
Objective J (selection): mean over 2 histories x 10 seeds of the 13-day equal-weight mean of
  daily population normalized recall@10% of the model deployed that day.
Selection: best fixed, best decay, best adaptive = argmax J within each family-set; ties
  (|dJ|<1e-12) -> lower mean daily share, then config id. Selected configs are frozen with a
  SHA-256 before Phase 4. A selection on a grid edge is reported; the grid is not extended.
Reported, not optimized: immediate detection yield (positives among reviewed / budget),
  raw recall@10%, AUROC, daily share trajectories, seed-paired dev differences (descriptive).
E3 lift adaptive variant dropped (Phase 1: lift does not track recall).
Phase 3 has no performance gate. Integrity checks: all configs x histories x seeds complete;
  zero labels used before release; adaptive shares within [0.10,0.50] and |change|<=0.10;
  fixed 0% has no audits and 100% is fully random; oracle arms labelled diagnostic.
Deferred to PREREGISTRATION.md (before Phase 4): drift-test definition (dev only), Phase 4
  metrics, paired-difference analysis, matched controls, stream-3 rule.

## Phase 3 amendment D1: undefined monitoring signal (supervisor, 2026-11-16, before any Phase 3 code or run)
- E2 is undefined exactly when its estimated positive total is 0 (no positive among the
  released day's reviewed incidents); the analytic interval is undefined only in the same case.
- Rule (part of the policy definition; also applies in Phase 4): if the signal for day t is
  undefined, HOLD: s_t = s_{t-1}; no cap or bound computation is needed. The EWMA state is not
  updated; EWMA initializes at the first finite E2 and holds until then. The LCB variant holds
  identically. Oracle arms apply the same hold if true recall is undefined (day without positives).
- No STOP and no numerical substitution. Each arm reports the count and days of held signals;
  this is descriptive and never triggers a re-run or a change of policy.

## PREREGISTRATION.md locked (supervisor, 2026-11-16, before any evaluation-stream access)
- PREREGISTRATION.md = v0.2, SHA-256 a42365dae73b80281a0d734dad40cd1a4099bd85f11b4674e058d4150f3b0b0b
  (13,310 bytes; the "DRAFT" status line is part of the locked bytes; locking is by this hash).
- Any later change is a logged deviation in §11 with a new hash, approved before evaluation.
- Implementation clarifications (not changes): adaptive-random is identical by definition to
  fixed_100 and is executed once (C4 = fixed_100 − frozen-random); an undefined primary metric
  on any stream-day is an integrity STOP (no substitution).
