"""Shared code for my capstone: a window-safe early-warning score for page-specific decline.

Lane: Refresh / Content Opportunity Scoring.

The starter CSV gives every page three totals per metric (90d, last 30d, previous 30d). Subtracting
gives three consecutive, non-overlapping 30-day windows:

    W1 = days 61-90 back   (90d - last30 - prev30)
    W2 = days 31-60 back   (prev30)
    W3 = days  1-30 back   (last30)

Backtest (what the paper evaluates): stand at the start of W3, use only W1 + W2 + static metadata,
and predict what happens in W3. Live queue (what the playbook ships): stand at export day, use
W2 + W3 + static metadata, and score the upcoming 30 days.

Every notebook in work/notebooks imports this module, so all numbers come from one place.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "content_refresh_anonymized.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/HassanKhalid8/ml-starter-fr/main/"
    "data/raw/content_refresh_anonymized.csv"
)
OUT_DIR = ROOT / "work" / "outputs"
FIG_DIR = ROOT / "work" / "figures"
PAPER_ASSETS = ROOT / "docs" / "assets"

# Policy choices (written down once, defended in the paper).
VOLUME_FLOOR = 100        # impressions in the window we stand on; below this a 20% swing is noise
DECLINE_MARGIN = 0.80     # "material decline" = keeps < 80% of what it had (FlyRank's down rule)
RISK_GATE = 0.60          # queue policy: model decides IF a page is at risk, exposure decides WHICH first
N_FOLDS = 5

CONTENT_TYPES = ["keyword article", "feedly article", "comparison article"]
INTENTS = ["informational", "transactional", "commercial", "navigational"]
METRICS = {"imp": "impressions", "cli": "clicks", "ses": "sessions"}


# --------------------------------------------------------------------------- data
def load_raw() -> pd.DataFrame:
    """The anonymized starter slice: local copy if the repo is checked out, else the repo's raw URL."""
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)
    return pd.read_csv(DATA_URL)


def add_windows(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the three non-overlapping 30-day windows for impressions, clicks and sessions."""
    df = df.copy()
    for short, full in METRICS.items():
        df[f"{short}_w1"] = df[f"{full}_90d"] - df[f"{full}_last_30d"] - df[f"{full}_prev_30d"]
        df[f"{short}_w2"] = df[f"{full}_prev_30d"]
        df[f"{short}_w3"] = df[f"{full}_last_30d"]
        if (df[f"{short}_w1"] < 0).any():
            raise ValueError(f"negative W1 for {full}: the window arithmetic does not hold")
    return df


def load() -> pd.DataFrame:
    return add_windows(load_raw())


def client_ratio(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    """Each client's portfolio-level impression ratio window b / window a, mapped onto its pages."""
    sums = df.groupby("client_id")[[f"imp_{a}", f"imp_{b}"]].sum()
    ratio = sums[f"imp_{b}"] / sums[f"imp_{a}"].replace(0, np.nan)
    return df["client_id"].map(ratio)


def page_ratio(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    return (df[f"imp_{b}"] + 1) / (df[f"imp_{a}"] + 1)


# --------------------------------------------------------------------------- labels
def label_page_specific_decline(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    """1 when the page kept < 80% of what its own site kept from window a to window b.

    A whole-site drop (seasonality, tracking, a site-wide shift) is not something a single page
    refresh fixes, so the label measures the page against its own portfolio.
    """
    return (page_ratio(df, a, b) < DECLINE_MARGIN * client_ratio(df, a, b)).astype(int)


def label_absolute_decline(df: pd.DataFrame, a: str, b: str) -> pd.Series:
    """1 when impressions in b < 80% of a (the same rule as FlyRank's trend_direction == 'down')."""
    return (df[f"imp_{b}"] < DECLINE_MARGIN * df[f"imp_{a}"]).astype(int)


# --------------------------------------------------------------------------- features
def _static(df: pd.DataFrame, age_shift: int) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    X["age_days"] = df["content_age_days"] - age_shift          # age on the decision day
    X["has_keyword_data"] = df["search_volume"].notna().astype(int)
    X["log_search_volume"] = np.log1p(df["search_volume"].fillna(0))
    X["competition"] = df["competition"].fillna(-1)
    X["cpc"] = df["cpc"].fillna(-1)
    X["has_word_count"] = df["word_count"].notna().astype(int)
    X["word_count"] = df["word_count"].fillna(-1)
    ct = df["content_type"].fillna("unknown")
    for v in CONTENT_TYPES:
        X[f"type_{v.split()[0]}"] = (ct == v).astype(int)
    it = df["main_intent"].fillna("unknown")
    for v in INTENTS + ["unknown"]:
        X[f"intent_{v}"] = (it == v).astype(int)
    return X


def make_features(df: pd.DataFrame, a: str, b: str, age_shift: int) -> pd.DataFrame:
    """Two-window feature vector: window a (older) and window b (most recent before the decision).

    Backtest: make_features(df, "w1", "w2", age_shift=30). Live: make_features(df, "w2", "w3", 0).
    Names are window-agnostic (prev / cur) so one fitted model scores both.
    """
    X = pd.DataFrame(index=df.index)
    for short in METRICS:
        X[f"log_{short}_prev"] = np.log1p(df[f"{short}_{a}"])
        X[f"log_{short}_cur"] = np.log1p(df[f"{short}_{b}"])
    X["mom_imp"] = np.log((df[f"imp_{b}"] + 10) / (df[f"imp_{a}"] + 10))
    X["mom_cli"] = np.log((df[f"cli_{b}"] + 1) / (df[f"cli_{a}"] + 1))
    X["mom_ses"] = np.log((df[f"ses_{b}"] + 1) / (df[f"ses_{a}"] + 1))
    X["ctr_prev"] = df[f"cli_{a}"] / df[f"imp_{a}"].clip(lower=1) * 100
    X["ctr_cur"] = df[f"cli_{b}"] / df[f"imp_{b}"].clip(lower=1) * 100
    X["site_mom"] = np.log(client_ratio(df, a, b).fillna(1).clip(lower=1e-3))
    X["mom_vs_site"] = X["mom_imp"] - X["site_mom"]
    return X.join(_static(df, age_shift))


def make_one_window_features(df: pd.DataFrame, w: str, age_shift: int) -> pd.DataFrame:
    """Single-window vector for the strict time-forward backtest (train W1->W2, test W2->W3)."""
    X = pd.DataFrame(index=df.index)
    for short in METRICS:
        X[f"log_{short}"] = np.log1p(df[f"{short}_{w}"])
    X["ctr"] = df[f"cli_{w}"] / df[f"imp_{w}"].clip(lower=1) * 100
    return X.join(_static(df, age_shift))


# Features I refused, with the reason (printed in the leakage notebooks and the paper).
EXCLUDED = {
    "trend_direction, trend_pct": "computed from last-30 vs prev-30 impressions - that IS the label window",
    "impressions_90d, clicks_90d, sessions_90d (+ users, pageviews, engaged, ai, scroll totals)":
        "90-day totals contain W3, the outcome window (used only after subtracting W2 and W3 out)",
    "ctr, avg_position, engagement_rate, scroll_rate, ai_traffic_pct":
        "90-day rates that include the outcome window; position is tested as a sensitivity only",
    "days_with_impressions, days_with_sessions": "counted over 90 days, so they include W3",
    "impression_tier, position_tier": "bucketed from the 90-day totals / position above",
    "days_since_last_update, freshness_tier":
        "measured at export; 68% of pages were updated inside W3, so it is future information",
    "content_id, client_id": "pseudonyms - grouping and splitting only, never features",
    "provider_used, model_used": "generation metadata, not a search signal (data dictionary: not a feature)",
}


# --------------------------------------------------------------------------- frames
def backtest_frame(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Population, features and label for the backtest (decision point = start of W3)."""
    df = load() if df is None else df
    pop = df[df["imp_w2"] >= VOLUME_FLOOR].copy()
    # Ratios use every page of the client (the site), not only the eligible ones.
    pop["site_ratio_32"] = client_ratio(df, "w2", "w3").loc[pop.index]
    pop["site_ratio_21"] = client_ratio(df, "w1", "w2").loc[pop.index]
    X = make_features(df, "w1", "w2", age_shift=30).loc[pop.index]
    y = label_page_specific_decline(df, "w2", "w3").loc[pop.index]
    pop["y"] = y
    pop["y_abs"] = label_absolute_decline(df, "w2", "w3").loc[pop.index]
    pop["y_past"] = label_page_specific_decline(df, "w1", "w2").loc[pop.index]
    # Impressions the page lost beyond its site's own trend (the value at stake in W3).
    pop["excess_loss"] = (pop["imp_w2"] * pop["site_ratio_32"] - pop["imp_w3"]).clip(lower=0)
    return pop, X, y


def live_frame(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Population + features for the forward-looking queue (decision point = export day)."""
    df = load() if df is None else df
    pop = df[df["imp_w3"] >= VOLUME_FLOOR].copy()
    X = make_features(df, "w2", "w3", age_shift=0).loc[pop.index]
    pop["site_ratio_32"] = client_ratio(df, "w2", "w3").loc[pop.index]
    return pop, X


# --------------------------------------------------------------------------- models + rules
def readable_model():
    """The capstone model: standardized logistic regression (coefficients are the explanation)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=5000))


def boosted_model():
    """Comparison model: shallow, regularized gradient boosting."""
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
        l2_regularization=1.0, random_state=SEED,
    )


def pct(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def rule_refresh_score(pop: pd.DataFrame, X: pd.DataFrame) -> pd.Series:
    """Transparent rule baseline: the starter's refresh score, re-coded so it is window-safe.

    Starter: 0.40 visibility + 0.30 freshness risk + 0.25 position opportunity + 0.05 depth gap.
    Mine:    0.40 visibility + 0.30 age-at-decision + 0.25 already-falling + 0.05 depth gap.
    Position (90d) and days_since_last_update (export day) are not knowable at the decision
    point, so age and observed momentum stand in for them.
    """
    visibility = pct(X["log_imp_cur"])
    age_risk = pct(X["age_days"])
    falling = pct(-X["mom_imp"])
    wc = X["word_count"].where(X["word_count"] > 0)
    depth_gap = (1 - pct(wc)).fillna(0.5) * visibility
    return 0.40 * visibility + 0.30 * age_risk + 0.25 * falling + 0.05 * depth_gap


def rule_reason_codes(X: pd.DataFrame) -> pd.Series:
    """Window-safe re-code of the starter reason codes (30-day thresholds = 90-day ones / 3)."""
    codes = []
    for _, r in X.iterrows():
        c = []
        if r["mom_imp"] < np.log(DECLINE_MARGIN):
            c.append("already_falling")
        if r["age_days"] >= 180 and np.expm1(r["log_imp_cur"]) >= 170:
            c.append("aging_visible_page")
        if 0 < r["word_count"] < 1200 and np.expm1(r["log_imp_cur"]) >= 85:
            c.append("thin_visible_page")
        if np.expm1(r["log_imp_cur"]) >= 170 and r["ctr_cur"] < 0.5:
            c.append("low_ctr_visible_page")
        codes.append("|".join(c) if c else "general_review")
    return pd.Series(codes, index=X.index)


RULES = {
    "Volume rule (biggest pages first)": lambda pop, X: X["log_imp_cur"],
    "Momentum rule (already falling first)": lambda pop, X: -X["mom_imp"],
    "Refresh rule (starter score, window-safe)": rule_refresh_score,
}


# --------------------------------------------------------------------------- evaluation
def precision_at_k(y, score, k: int) -> float:
    y = np.asarray(y); order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(y[order].mean())


def loss_captured_at_k(loss, score, k: int) -> float:
    loss = np.asarray(loss); order = np.argsort(-np.asarray(score), kind="stable")[:k]
    return float(loss[order].sum() / loss.sum())


def summarize(y, score, loss=None, ks=(20, 50, 100, 500)) -> dict:
    y = np.asarray(y); score = np.asarray(score, dtype=float)
    out = {
        "n": int(len(y)), "base_rate": round(float(y.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "avg_precision": round(float(average_precision_score(y, score)), 4),
    }
    for k in ks:
        out[f"p_at_{k}"] = round(precision_at_k(y, score, k), 4)
    out["lift_at_100"] = round(out["p_at_100"] / out["base_rate"], 2)
    if loss is not None:
        out["loss_captured_at_500"] = round(loss_captured_at_k(loss, score, 500), 4)
    return out


def oof_scores(model_fn, X, y, groups, splitter=None) -> np.ndarray:
    """Out-of-fold probabilities. Default splitter: GroupKFold by client (unseen sites)."""
    splitter = splitter or GroupKFold(n_splits=N_FOLDS)
    y = np.asarray(y); oof = np.zeros(len(y))
    split_args = (X, y, groups) if groups is not None else (X, y)
    for tr, te in splitter.split(*split_args):
        m = model_fn().fit(X.iloc[tr], y[tr])
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]
    return oof


def fold_aucs(model_fn, X, y, groups) -> list[float]:
    y = np.asarray(y); res = []
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        m = model_fn().fit(X.iloc[tr], y[tr])
        res.append(round(float(roc_auc_score(y[te], m.predict_proba(X.iloc[te])[:, 1])), 4))
    return res


def random_kfold():
    return KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def strict_time_forward(df: pd.DataFrame, pop: pd.DataFrame, model_fn=readable_model) -> np.ndarray:
    """Train on the PAST (W1 features -> W2 label) for training clients; score held-out clients'
    W2 features against their W3 label. Time-forward AND client-holdout at once."""
    Z_past = make_one_window_features(df, "w1", age_shift=60).loc[pop.index]
    Z_now = make_one_window_features(df, "w2", age_shift=30).loc[pop.index]
    y_past = pop["y_past"].values; y = pop["y"].values; out = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(Z_past, y, pop["client_id"].values):
        m = model_fn().fit(Z_past.iloc[tr], y_past[tr])
        out[te] = m.predict_proba(Z_now.iloc[te])[:, 1]
    return out


# --------------------------------------------------------------------------- playbook
def queue_priority(p, impressions) -> np.ndarray:
    """Risk-gated exposure: every page with p >= RISK_GATE outranks every page below it; inside
    each group, more impressions first. A single sortable number for evaluation and the queue."""
    p = np.asarray(p, dtype=float); imp = np.asarray(impressions, dtype=float)
    return np.where(p >= RISK_GATE, 1.0, 0.0) * 1e12 + imp


def lifecycle_state(df: pd.DataFrame) -> pd.Series:
    """Observed W1 -> W2 -> W3 impression pattern, in words a reviewer understands."""
    r21 = page_ratio(df, "w1", "w2"); r32 = page_ratio(df, "w2", "w3")
    state = np.select(
        [
            (r21 < 0.9) & (r32 < 0.9),
            (r21 > 1.5) & (r32 < DECLINE_MARGIN),
            (r21 < DECLINE_MARGIN) & (r32 > 1.2),
            (r32 > 1.2) & (r21 >= 1.0),
            r32 < DECLINE_MARGIN,
        ],
        ["sustained_erosion", "post_spike_normalising", "recovering", "growing", "new_drop"],
        default="stable",
    )
    return pd.Series(state, index=df.index)


def tier_ctr_benchmark(df: pd.DataFrame) -> pd.Series:
    """Weighted 90-day CTR (%) per position tier, used only as display context in the live queue."""
    g = df[df["position_tier"] != "no_data"].groupby("position_tier")[["clicks_90d", "impressions_90d"]].sum()
    return g["clicks_90d"] / g["impressions_90d"] * 100


def action_queue(pop: pd.DataFrame, X: pd.DataFrame, p: np.ndarray, bench: pd.Series) -> pd.DataFrame:
    """Rank, attach reason codes, map each page to one primary action + a confidence level."""
    q = pop[["content_id", "client_id", "content_type", "imp_w2", "imp_w3", "cli_w3", "ses_w3", "content_age_days",
             "word_count", "avg_position", "position_tier", "engagement_rate", "sessions_90d"]].copy()
    q["p_decline"] = p
    q["priority"] = queue_priority(p, q["imp_w3"])
    q["state"] = lifecycle_state(pop)
    q["ctr_w3"] = q["cli_w3"] / q["imp_w3"].clip(lower=1) * 100
    q["tier_ctr"] = q["position_tier"].map(bench)
    page_vs_site = X["mom_vs_site"]
    reasons, actions, conf = [], [], []
    for i, r in q.iterrows():
        rc = []
        if r.p_decline >= RISK_GATE: rc.append("model_decline_risk")
        if r.imp_w3 >= 1000: rc.append("high_exposure")
        if r.state in ("sustained_erosion", "new_drop"): rc.append(r.state)
        if r.state == "post_spike_normalising": rc.append("post_spike")
        if page_vs_site.loc[i] < np.log(DECLINE_MARGIN): rc.append("falling_faster_than_site")
        if r.content_age_days < 180: rc.append("young_page")
        ctr_gap = (r.imp_w3 >= 300 and pd.notna(r.tier_ctr) and r.position_tier in ("top_3", "page_1", "striking")
                   and r.ctr_w3 < 0.5 * r.tier_ctr)
        if ctr_gap: rc.append("ctr_below_tier")
        weak_eng = r.sessions_90d >= 30 and 0 < r.engagement_rate < 30
        if weak_eng: rc.append("weak_engagement")
        recent_gain = r.state in ("recovering", "growing")
        if r.p_decline >= RISK_GATE and recent_gain: rc.append("recent_gain")
        # Backtest: no skill outside keyword articles (ROC AUC < 0.5 on the two small types).
        weak_type = r.content_type != "keyword article"
        if weak_type: rc.append("model_weak_for_type")
        if r.p_decline < RISK_GATE and r.state == "post_spike_normalising":
            act = "Monitor - likely post-spike normalisation"
        elif r.p_decline >= RISK_GATE and recent_gain:
            act = "Watch - recent gain may unwind"
        elif r.p_decline >= RISK_GATE and ctr_gap:
            act = "Snippet review - title / meta / intent match"
        elif r.p_decline >= RISK_GATE and weak_eng and r.state not in ("sustained_erosion", "new_drop"):
            act = "On-page engagement review"
        elif r.p_decline >= RISK_GATE:
            act = "Refresh review - content update"
        elif r.state == "growing" and r.imp_w3 >= 1000:
            act = "Protect - do not disturb a growing asset"
        else:
            act = "Monitor"
        reasons.append("|".join(rc) if rc else "none")
        actions.append(act)
        conf.append("low" if weak_type
                    else "high" if (r.p_decline >= 0.65 and r.imp_w3 >= 500)
                    else "medium" if r.p_decline >= RISK_GATE else "low")
    q["reason_codes"] = reasons; q["action"] = actions; q["confidence"] = conf
    q = q.sort_values("priority", ascending=False, kind="stable").drop(columns="priority").reset_index(drop=True)
    q.index = q.index + 1; q.index.name = "rank"
    return q


# --------------------------------------------------------------------------- receipts
def save_json(name: str, payload: dict) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_json(name: str) -> dict:
    return json.loads((OUT_DIR / name).read_text())
