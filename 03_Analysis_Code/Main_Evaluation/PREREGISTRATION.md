# PREREGISTRATION — Phase 4 held-out evaluation (DRAFT v0.2, 2026-11-16)

Status: **DRAFT for supervisor approval. Not locked.** When approved, the file is locked by recording its SHA-256 in PREREG_NOTES.md and in the Phase 4 configuration. No evaluation-stream feature or label has been read in Phases 0–3. This document is written using development-stream results only (Phases 1–3).

## 1. Purpose and relation to the manuscript

The manuscript ("Random Audit Benefits Across Initial Model Quality Levels in Security Incident Triage") made three claims on a 1/12 GUIDE sample:
1. The benefit of a 20% random-audit share depends on starting-model quality (large for near-chance models, near zero for AUROC ≈ 0.75–0.78).
2. Matched-review controls show that updating on selectively reviewed, delayed labels improves ranking (C1, C4), and review selection alone does nothing (C5 = 0).
3. Reviewed-only monitoring is strongly biased under priority review (H1).

On full GUIDE, the preregistered tests of claim 1 failed twice (Phase 2, Phase 2b: training size and recency produce at most one separated intermediate quality level). The revision therefore reframes the main question around audit-share policies under natural within-window drift (Option B, PREREG_NOTES), while re-testing claims 2 and 3 on held-out data, and reporting what full data imply for claim 1.

### Research questions
- **RQ1 (primary).** Does a quality-aware adaptive audit policy, frozen on development data, (a) remain non-inferior to the best fixed audit share and (b) outperform the best development-tuned decay schedule, on organization-disjoint held-out streams?
- **RQ2.** What is the trade-off between future ranking quality and immediate detection yield across audit policies?
- **RQ3.** Is there natural temporal drift in the held-out streams, and does the adaptive policy's advantage over decay concentrate in the drift period?
- **RQ4 (manuscript claim 1 on full data).** Does the effect of a 20% audit share (vs priority only) differ between the two starting histories?
- **RQ5 (manuscript claim 2).** Matched-review contrasts C1, C4 and the negative control C5 on held-out streams.
- **RQ6 (manuscript claim 3 and Phase 1).** Reviewed-only monitoring bias (H1; E0) and E2 monitoring reliability on held-out streams under fixed and adaptive shares.

## 2. Frozen inputs (must match exactly, else STOP)

| Item | Value |
|---|---|
| Phase 0 assignment | sha256(OrgId) first 8 bytes mod 6; bucket 0 = dev; buckets 1–5 = evaluation streams labelled `0`–`4`; full source SHA-256 `3d6c286e…47b8c3` |
| Phase 1 monitoring | E2 stratified HT ratio, W=1 released review day, analytic 90% interval; config prefix `15a34f59`, suffix `a541` |
| Phase 3 config | `49adbee4a07853a30313e13cea083863e2014abf30c22299c1ca377eac9e82d3` |
| Phase 3 selections | `selected_policies.json`, selection SHA-256 `66d52f9ce2929df31873805b72b381d182191b267bf3435ead1d19396e7078ac` |
| Selected fixed | `fixed_100` (pure random review); dev J 0.49558; mean share 1.000; grid edge (inherent to fixed set) |
| Selected decay | `decay_linear_a50_T06`; dev J 0.49303; mean share 0.208; grid edge (a0 = 0.50) |
| Selected adaptive | `adaptive_EWMA_tau35_k2p0`; dev J 0.49496; mean share 0.280; interior |
| Phase 3 integrity | 2,060 trajectories; 0 label-release violations; 0 D1 HOLD events; Phase 1 identity PASS (780/660 rows) |
| Replay | SGD_original (α=1e-4, random_state 99); budget 8%; delay 2 days; escalation k = ceil(0.10 n); histories short (<2024-06-03) and expanded (<2024-06-04); seeds 11,23,47,59,71,83,97,109,127,149 |

No policy parameter, grid, tie-break, signal or selection is changed in Phase 4.

## 3. Data

- Evaluation streams `0`–`4`: incidents of 4–16 June 2024 (13 days) whose organization hashes to buckets 1–5. Stream sizes 74,682–129,277 incidents; prevalence ≈9.6% (stream 3) to ≈36% (stream 2).
- Each stream is replayed independently: the model is trained on the full pre-cutoff history (all organizations, as in Phases 1–3), then updated only with released labels from that stream.
- No cross-stream information, organization identity, absolute calendar date, evaluation-stream identifier, future label, or future population outcome reaches any selectable policy decision. The prespecified relative replay day index t = 0,…,12 is permitted for decay schedules, adaptive initialization, and delayed-label release accounting.

## 4. Arms (each × 5 streams × 2 histories × 10 seeds)

**Policy arms (RQ1–RQ3):**
- **P-sel:** the three selected policies above.
- **P-ref:** all five fixed shares (0%, 10%, 20%, 40%, 100%), run because the fixed set is fully prespecified, needs no selection, and is needed for RQ2 and RQ4. Only `fixed_100` is the RQ1 comparator. `fixed_100` is shared with P-sel and is executed once, not duplicated.
- **Oracle diagnostics O1/O2** with the selected adaptive (τ, κ), labelled diagnostic and never used for claims of attainability. There are seven unique selectable policy configurations (five fixed, one selected decay, one selected adaptive) and two additional, nonselectable diagnostic oracle configurations.

**Matched-review arms (RQ5; manuscript definitions, 20% audit):**
- fixed-priority, frozen-priority, fixed-audit, frozen-audit, adaptive-random, frozen-random.
- Selector = frozen starting model f0. A frozen learner never updates.

**Classifiers:**
- Primary: SGD_original.
- Secondary (descriptive transfer of frozen policies, not used for RQ1 decisions): SGD_regularized and MultinomialNB, as in the manuscript.

## 5. Outcomes

For each (stream s, history h, seed r, day t):
- **Primary:** population normalized recall@10% of the model deployed that day, NR = recall / min(1, k/P). This is the same quantity as the Phase 3 objective J.
- **Key secondary:**
  - AUROC;
  - immediate detection yield (positives among reviewed / budget).
- **Secondary:**
  - raw recall@10%;
  - average precision;
  - precision@k;
  - daily audit share;
  - E2 estimate, interval and T_last;
  - reviewed-only and population TPR at 0.5 (H1).

Summaries per stream: the equal-day mean over 13 days, of means over seeds and histories (the pooled primary) or over seeds (per-history results).

## 6. Estimands, hypotheses and decision rules

Let D_s(A,B) be the stream-s equal-day mean of the paired daily difference A−B, averaged over seeds and both histories. The across-stream estimate is the mean of the five D_s. Its interval is a two-sided 95% t-interval with df = 4 (stream as the independent unit, since streams are organization-disjoint). Two primary hypotheses, each at one-sided α = 0.025:

- **P1, non-inferiority:** adaptive vs `fixed_100` on NR. The margin is δ = 0.010, an absolute difference of 0.010 in population normalized recall@10% (one percentage point on its 0–1 scale). This defines the maximum tolerated loss of ranking performance for the potential gain in immediate detection yield, as a pre-evaluation operational trade-off judgment; it is not a measured guarantee of operational acceptability. The margin is about half the dev gap between priority-only and the best fixed share (0.0195), which provides context but does not independently validate its practical acceptability. It is fixed here, before evaluation. The ranking–detection-yield trade-off is reported whether P1 succeeds or fails. **Non-inferior** if the lower 95% bound > −0.010.
- **P2, superiority:** adaptive vs decay on NR. **Superior** if the lower 95% bound > 0.
- **Reporting:**
  - Always report the point estimate, interval, the 5 stream-level D_s, and the number of streams with D_s > 0.
  - If a criterion is not met, the claim is "not established". No secondary analysis can rescue a failed primary.
  - Superiority of adaptive over `fixed_100` is a secondary test (lower bound > 0). It is not assumed: on dev, adaptive was 0.0006 below `fixed_100`.

**Secondary estimands** (same interval method, descriptive, no claims of significance):
- **S1, the trade-off (RQ2):**
  - D(adaptive, fixed_100) and D(adaptive, decay) for yield and AUROC;
  - the NR–yield and AUROC–yield attainable frontier across the seven unique selectable policy configurations; the two diagnostic oracle configurations are displayed separately as unattainable references;
  - regret in NR vs `fixed_100`, and vs the per-stream best-in-hindsight fixed share (labelled hindsight).
- **S2, the audit-history interaction (RQ4):**
  - D(fixed_020, fixed_000) per history;
  - the history difference (expanded − short) of that contrast.
- **S3, the matched controls (RQ5):**
  - C1 = fixed-priority − frozen-priority, and C4 = adaptive-random − frozen-random, per history and classifier;
  - **C5 = frozen-audit − frozen-priority must be exactly 0 for population ranking outputs** (normalized recall@10%, raw recall@10%, AUROC, average precision and precision@k) computed from identical frozen deployed model scores, with |Δ| ≤ 1e-12 for each applicable metric on every stream, day, seed, history and classifier. Immediate detection yield, audit selection and monitoring estimates are not subject to the C5 zero-effect invariant and may differ even without model updates. Any violation of the ranking invariant is an integrity failure: STOP, and no results are reported until it is resolved.
- **S4, monitoring (RQ6):**
  - H1 gap (reviewed-only − population TPR) under priority vs random review;
  - E2 and E0 bias, MAE and 90% interval coverage vs T_last at fixed 10/20/40% and under the adaptive arm, per stream.
  - The Phase 1 acceptance thresholds (|bias| ≤ 0.02, coverage ≥ 0.80) are applied descriptively to state whether monitoring reliability transfers.

## 7. Natural-drift analysis (RQ3), defined from development data

- **Drift indicator, per stream × history:** ΔAUC_drift = mean AUROC of the frozen starting model on days 10–13 minus days 1–4.
  - Dev reference: expanded history −0.105.
  - **Drift is present** in a cell if ΔAUC_drift ≤ −0.03. That is the Phase 2 separation threshold, reused rather than tuned.
- **Late-window contrast:** D_late(adaptive, decay) and D_late(adaptive, fixed_100) over days 7–13. That's where the selected decay schedule sits at its 10% floor (T = 6).
  - Reported against D_early (days 1–6), pooled and restricted to drift-present cells.
  - Dev reference for adaptive − decay: early +0.0009, late +0.0028.
- **Mechanism check:** adaptive mean share on days 7–13 vs decay (0.10). Dev reference: 0.19 expanded, 0.26 short.
- **Cumulative loss:** the sum over days of NR regret vs `fixed_100`, and vs per-stream best-in-hindsight.
- **Recovery time is not estimated.** Dev drift is gradual with no discrete onset, so recovery time is undefined. It is reported as dropped, with this reason.
- **Limitation, stated in advance:** late-window NR converges across arms on dev (about 0.35 for every policy), because prevalence falls. AUROC is therefore reported alongside NR for every drift contrast.

## 8. Sensitivity and variability (all prespecified, all reported)

- **Stream 3 and 13 June:** the primary analysis includes 13 June. A sensitivity analysis repeats P1, P2, S1–S3 with stream 3 restricted to 12 days (the 13 June burst: 21,495 incidents, one organization 31%).
- **Per-history results** for P1 and P2 (descriptive).
- **Leave-one-stream-out** and **leave-one-day-out** ranges for P1 and P2.
- **Block bootstrap:** a circular moving-block bootstrap over days within each stream (block 3, 2,000 resamples, stratified by stream), as a dependence-aware companion interval to the t-interval. It is not a decision rule.
- **Variance components** of daily paired differences: stream, day within stream, seed, history (descriptive).
- **Raw recall@10%** reported per stream alongside NR (PREREG_NOTES). Equal-day weighting; weekends included.

## 9. Execution protocol

1. The Phase 4 code is reviewed and approved by the supervisor before any evaluation-stream read:
   - an identity test reproduces the Phase 3 dev trajectories exactly for the selected arms;
   - the C5 zero test passes on dev and synthetic data;
   - the analysis script is run end to end on dev data.
2. This file's SHA-256 and all frozen hashes in §2 are embedded in the Phase 4 config. The runner verifies them before opening the evaluation streams.
3. **One authorized evaluation run.** A crash may be re-run only if outputs are byte-identical to all completed checkpoints. Any other re-run requires a logged deviation approved before the re-run.
4. Outputs are hashed. The analysis script produces every estimand in §§6–8 from the hashed outputs, with no manual steps.
5. All results are reported, positive or negative, in the manuscript or its supplement.

## 10. Manuscript consequences fixed in advance

- The title and abstract must no longer state that audit benefits depend on initial model quality. That is reported as not reproduced on full GUIDE (Phase 2/2b), with the full-data learning curve as descriptive evidence.
- Claims about adaptive auditing are limited to the outcomes of P1/P2 and their stated scope: one dataset, 13 days, five organization-disjoint streams, simulated review.
- Phase 3 dev results are described as tuning results, never as evidence.

## 11. Deviations log
(empty)
