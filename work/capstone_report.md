# Capstone Report — Refresh / Content Opportunity Scoring

- **Author:** Hassan Khalid
- **Lane:** Refresh / Content Opportunity Scoring
- **Repo:** https://github.com/HassanKhalid8/ml-starter-fr
- **Paper:** https://hassankhalid8.github.io/ml-starter-fr/
- **Date:** October 2026

Every number below is produced by `work/notebooks/capstone.ipynb` (receipts:
`work/outputs/capstone_metrics.json`). Longer workings live in the weekly notebooks `w01`–`w07`.

## 0. Abstract

Content teams can review only a limited number of pages per cycle, so the question is which visible
pages are about to fall behind their own site over the next 30 days. Using the FlyRank ML Internship
starter release (30,000 pseudonymized pages from 32 sites), I rebuilt three non-overlapping 30-day
windows from the 90-day totals and labelled a page positive when it kept less than 80% of what its own
site kept in the final window. A logistic regression on 28 window-safe features was compared with three
transparent rules on the same client-grouped split, then re-checked by training only on the previous
month's transition. On held-out sites it reached Precision@100 of 0.67 (base rate 0.45, best rule 0.49)
and ROC AUC 0.65, and 0.72 / 0.63 in the strict train-on-the-past test, while the 90-day totals used by
the reference approach inflated AUC to 0.86 by overlapping the outcome window. The output is a
reason-coded review queue for deciding which pages a person looks at first — decision support, not
evidence that refreshing a page changes its outcome.

## 1. Problem framing

- **Decision:** which pages a content lead's team reviews first this cycle, across many client sites.
- **Unit:** one page (content item). **Output:** a ranked queue — risk score, one suggested action,
  reason codes, confidence.
- **Action:** a person reviews the page (refresh, snippet, engagement, watch, protect, monitor).
- **Cost of a wrong call:** a false alarm wastes review time; a miss lets a visible page keep slipping.
  Hence precision at the top of the list, always next to the base rate.
- **Why ML:** single rules sit near a coin flip (biggest-first AUC 0.45, already-falling AUC 0.55); the
  signal is many weak, interacting cues (impressions vs clicks, momentum vs the site's own momentum, age).

## 2. Data safety

- **Data:** the anonymized starter slice only (`data/raw/content_refresh_anonymized.csv`, 30,000 × 44,
  32 clients); no warehouse tables, no exports, nothing added to the repo.
- **Windows:** W1 = 90d − last30 − prev30 (days 61–90 back), W2 = prev30, W3 = last30 — verified
  non-negative and summing to the 90-day totals for every row.
- **Excluded (with reasons, `C.EXCLUDED`):** `trend_direction`/`trend_pct` (label window); every 90-day
  total and rate, `days_with_*` and the tiers built from them (contain W3); `days_since_last_update` /
  `freshness_tier` (measured at export, 68% of pages updated inside W3); `provider_used`/`model_used`;
  `content_id`/`client_id` (grouping and splitting only).
- **Public safety:** only aggregates and truncated pseudonymized IDs appear in the paper; no client
  names, domains, URLs or queries exist in the data or anywhere in `work/`. CSV exports are gitignored.

## 3. Baseline

Three transparent rules on the identical population, label and folds:

| Rule | ROC AUC | P@20 | P@100 |
|---|---:|---:|---:|
| Volume (biggest pages first) | 0.45 | 0.35 | 0.30 |
| Momentum (already falling first) | 0.55 | 0.30 | 0.43 |
| Refresh rule (starter score, window-safe: 0.40 visibility + 0.30 age + 0.25 already-falling + 0.05 depth gap) | 0.43 | 0.40 | 0.49 |

Base rate 0.452. The starter refresh score is the fair comparison — it is the repo's own transparent
rule, with position and days-since-update replaced because they are not knowable on the decision day.

## 4. Model / analysis

- **Label (one sentence):** 1 when `page W3/W2 < 0.8 × site W3/W2` — the page kept less than 80% of what
  its own site kept (base rate 45.2%; the plain −20% rule is the secondary label, 61.6%).
- **Population:** pages with ≥ 100 impressions in W2 → 18,010 pages, 30 clients (filter uses W2 only).
- **Features (28):** W1/W2 impressions, clicks, sessions (log1p); momentum W1→W2 for each; CTR per window;
  site momentum and page-minus-site momentum; age on the decision day; search volume, competition, CPC,
  word count with has-data flags; content type; intent.
- **Model:** standardized logistic regression (C = 0.5); challenger: shallow HistGradientBoosting.

## 5. Evaluation

- **Main split:** GroupKFold(5) by client on the time-forward frame (features W1+W2, label W3).
- **Strict split:** train on the past transition (W1 features → W2 label) for training clients; score
  held-out clients from W2 against W3.
- **Memorization check:** random 5-fold.

| Method | ROC AUC | Avg precision | P@20 | P@50 | P@100 | P@500 |
|---|---:|---:|---:|---:|---:|---:|
| Best rule (momentum) | 0.55 | 0.50 | 0.30 | 0.50 | 0.43 | 0.49 |
| Gradient boosting | 0.63 | 0.55 | 0.50 | 0.60 | 0.59 | 0.60 |
| **Logistic regression** | **0.65** | **0.57** | **0.55** | **0.66** | **0.67** | **0.64** |
| Strict time-forward (logistic) | 0.63 | 0.57 | 0.85 | 0.78 | 0.72 | 0.70 |
| Random split (not honest) | 0.69 | 0.62 | 0.65 | 0.76 | 0.75 | 0.73 |

Per-fold ROC AUC of the logistic model: 0.63–0.68. **Error analysis:** 33 of the top 100 are false
alarms; skill rises with page size (AUC 0.59 smallest quartile → 0.70 largest); no skill on comparison
and feed articles (AUC 0.45 / 0.48, ~1% of pages each) — the queue marks them low-confidence.
Calibration is good up to ~0.6, then flattens (top decile predicted 0.71, observed 0.61).
**Leakage hunt:** planted label → 1.00 (harness works); + `trend_pct` → 0.90; + 90-day totals → 0.86;
+ `avg_position` → 0.654 (sensitivity only).

## 6. Interpretation

- **Impressions without clicks** are the clearest risk signal: holding clicks fixed, more recent
  impressions means more risk; more clicks means less. New, click-poor impressions are the ones that leave.
- **Age runs opposite to the usual assumption:** pages under 180 days fall behind their site most often
  (52–57%); pages over a year least (30%). Within-site the gap shrinks, but 365+ still sits ~7 points below
  its site's average. Page-one pages aged 180+ days fell *less* often than younger ones (51.8% vs 61.7%).
- **Negative results:** search volume does not track visibility (r = 0.0012); word count does not separate
  growing from declining pages (median 2,848 vs 2,909); the staleness rule fires on only 17 pages.
- **The reference trap:** 90-day totals overlap the label window and inflate AUC to 0.86 — headline
  numbers built that way mix forecast with hindsight.

## 7. Recommendation

Live queue (fit on W1+W2→W3, scored from W2+W3 for the coming 30 days; 16,299 pages, 1,627 at or above
the 0.60 risk gate). Ordering: risk gate, then exposure (backtest P@100 0.70; its top 500 caught ~2.6× more
of the impressions actually lost than risk-only ordering).

1. **Refresh review** (879 pages) — at-risk and falling; check main queries before editing.
2. **Snippet review** (467) — CTR under half its position tier's; title / meta / intent first.
3. **On-page engagement review** (7) — engagement < 30%, not falling; route to UX/content.
4. **Watch — recent gain may unwind** (274) — at risk but just rose; not a refresh job.
5. **Monitor — post-spike normalisation** (906) — leave alone one cycle.
6. **Protect** (578) — large growing pages; no structural edits.

Confidence: a high-risk page falls behind its site roughly 6 times in 10. Human checks: main queries,
sibling-page cannibalisation, known site events. Never automated: rewrites, deletes, merges, redirects,
bulk title changes, de-indexing, or causal credit for a recovery. Retrain triggers: base rate ±10 points,
gate share ±5 points, a shipped queue's P@100 < 0.55, a new content-type mix, top-decile calibration off by
> 10 points (reference values in `work/outputs/monitoring_reference.json`).

## 8. Reproducibility

```bash
git clone https://github.com/HassanKhalid8/ml-starter-fr.git
cd ml-starter-fr
pip install -r requirements.txt nbclient ipykernel
jupyter nbconvert --to notebook --execute --inplace work/notebooks/capstone.ipynb
```

- Seed 42 everywhere (`C.SEED`); Python 3.11, pandas 3.0.6, scikit-learn 1.9.1, numpy, matplotlib.
- Shared code: `work/scripts/capstone_lib.py` (windows, labels, features, rules, models, metrics, queue).
- **Sealed/strict evaluation receipts:** the frame builder is `C.strict_time_forward()` and
  `C.backtest_frame()`; its metrics are in `work/outputs/validation_metrics.json` and
  `work/outputs/capstone_metrics.json`.
- The paper's charts read `docs/assets/paper_data.js`, written by the capstone notebook.
- The reference pipeline in `scripts/` is untouched.

## 9. Acknowledgments & data credit

Built on the [FlyRank ML Internship dataset](https://flyrank.ai) — a pseudonymized release of real
content-performance data prepared by FlyRank for its Applied Search Intelligence internship, used under
the internship's data-use terms.
