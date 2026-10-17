"""Hourly-audit productivity study: clean -> EDA -> features -> models -> evaluation -> results.json"""
import os; os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))  # ~physical cores; avoids joblib's wmic core-count traceback on Win11
import json, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore"); RNG = np.random.default_rng(0)
import os, glob
# place your CSV next to this file (or set AUDIT_CSV); matches the emoji or underscore filename variants
SRC = os.environ.get("AUDIT_CSV") or next(iter(sorted(glob.glob("2026-Hourly-Audit*Q1-Q2.csv"))), "2026-Hourly-Audit______-_Q1-Q2.csv")
OUT = "./"
CATS = ["Sleep","College","Learning/Study","Hobbies","Work/Projects","Exercise","Friends/Family",
        "Relaxation/Leisure","Chores/Errands","Side Hustle","Maintenance","Misc/Travel"]
PROD = [1, 2, 4, 9]  # "productive" = College, Learning, Work/Projects, Side Hustle (configurable)

# ---------- 1. CLEAN ----------
raw = pd.read_csv(SRC, header=None)
d = raw.iloc[10:].copy(); d.columns = raw.iloc[9].tolist(); d = d.dropna(subset=["Date"])
d["date"] = pd.to_datetime(d["Date"], format="%d/%m/%y")
assert (d["date"].dt.strftime("%a").str.upper() == d["Day"]).all(), "weekday label mismatch"
assert d["date"].diff().dropna().eq(pd.Timedelta("1D")).all(), "gaps in dates"
M = d[[c for c in d.columns if ":" in str(c)]].apply(pd.to_numeric, errors="coerce").values.astype(float)
M[(M < 0) | (M > 11)] = np.nan                       # invalid codes -> missing
nd = len(d); logged = (~np.isnan(M)).sum(1)
full = logged >= 20
print(f"days={nd} cells={M.size} logged={int((~np.isnan(M)).sum())} ({(~np.isnan(M)).mean():.0%}) full_days={int(full.sum())}")
print("legend 'Days Tracked' says 253 but file has", nd, "rows -> sheet avg/day is understated")

# ---------- 2. EDA ----------
L = pd.DataFrame({"date": np.repeat(d["date"].values, 24), "hour": np.tile(range(24), nd), "cat": M.ravel()})
L["t"] = np.arange(len(L)); L["day"] = L["t"] // 24
L["prod"] = L["cat"].isin(PROD).astype(float).where(L["cat"].notna())
L["dow"] = pd.to_datetime(L["date"]).dt.dayofweek
R = {"meta": {"days": nd, "start": str(d["date"].iloc[0].date()), "end": str(d["date"].iloc[-1].date()),
              "logged_pct": round(float((~np.isnan(M)).mean()) * 100, 1), "full_days": int(full.sum()),
              "prod_cats": [CATS[i] for i in PROD], "prevalence": round(float(L["prod"].mean()) * 100, 2)}}
R["cats"] = CATS
R["cat_hours"] = [int((L["cat"] == i).sum()) for i in range(12)]
g = L.dropna(subset=["prod"]).groupby("hour")["prod"].agg(["mean", "count"])
R["by_hour"] = [round(float(x) * 100, 2) for x in g["mean"]]
R["by_hour_n"] = [int(x) for x in g["count"]]
R["by_dow"] = [round(float(x) * 100, 2) for x in L.dropna(subset=["prod"]).groupby("dow")["prod"].mean()]
L["week"] = L["day"] // 7
wk = L.groupby("week").agg(logged=("cat", lambda s: s.notna().mean()), prod=("prod", "mean"))
R["weekly"] = {"logged_pct": [round(float(x) * 100, 1) for x in wk["logged"]],
               "prod_pct": [round(float(x) * 100, 2) if x == x else None for x in wk["prod"]]}
pairs = pd.DataFrame({"a": L["cat"].values[:-1], "b": L["cat"].values[1:]}).dropna().astype(int)
T = pd.crosstab(pairs["a"], pairs["b"]).reindex(index=range(12), columns=range(12), fill_value=0)
R["transitions"] = (T.div(T.sum(1).replace(0, np.nan), axis=0).fillna(0) * 100).round(1).values.tolist()
R["heatmap"] = {"dates": [str(x.date()) for x in d["date"]], "grid": np.nan_to_num(M, nan=-1).astype(int).tolist()}
# day-level: sleep vs productivity (full days only), and day archetypes
DH = np.stack([(M == c).sum(1) for c in range(12)], 1).astype(float)
prod_h = DH[:, PROD].sum(1); sleep_h = DH[:, 0]
ok = full[:-1] & full[1:]
rs = spearmanr(sleep_h[:-1][ok], prod_h[1:][ok]); rs0 = spearmanr(sleep_h[full], prod_h[full])
R["corr"] = {"sleep_vs_same_day_prod": [round(rs0[0], 3), round(rs0[1], 3), int(full.sum())],
             "sleep_vs_next_day_prod": [round(rs[0], 3), round(rs[1], 3), int(ok.sum())]}
share = DH[full] / DH[full].sum(1, keepdims=True)
best = max(((silhouette_score(share, KMeans(k, n_init=10, random_state=0).fit_predict(share)), k) for k in (2, 3, 4, 5)))
km = KMeans(best[1], n_init=10, random_state=0).fit(share); R["clusters"] = []
for k in range(best[1]):
    mu = DH[full][km.labels_ == k].mean(0); top = np.argsort(-mu)[:2]
    R["clusters"].append({"name": " + ".join(CATS[i] for i in top), "days": int((km.labels_ == k).sum()),
                          "hours": [round(float(x), 1) for x in mu], "prod_h": round(float(mu[PROD].sum()), 2)})
R["meta"]["k_silhouette"] = [best[1], round(float(best[0]), 3)]

# ---------- 3. FEATURES (all lag-based: no leakage from the target hour) ----------
X = pd.DataFrame(index=L.index)
X["h_sin"] = np.sin(2 * np.pi * L["hour"] / 24); X["h_cos"] = np.cos(2 * np.pi * L["hour"] / 24)
X["dow"] = L["dow"]; X["weekend"] = (L["dow"] >= 5).astype(int); X["week"] = L["day"] / 7
for k in (1, 2, 3):
    for c in range(12): X[f"lag{k}_{c}"] = (L["cat"].shift(k) == c).astype(int)
X["prod_24h"] = L["prod"].shift(1).rolling(24, min_periods=12).sum()
X["prod_168h"] = L["prod"].shift(1).rolling(168, min_periods=48).mean()
X["sleep_24h"] = (L["cat"] == 0).astype(float).where(L["cat"].notna()).shift(1).rolling(24, min_periods=12).sum()
for name, cond in (("since_prod", L["prod"] == 1), ("since_sleep", L["cat"] == 0)):
    last = pd.Series(np.where(cond, L["t"], np.nan)).shift(1).ffill()
    X[name] = (L["t"] - last).fillna(168).clip(upper=168)
GROUPS = {"Time of day": ["h_sin", "h_cos"], "Weekday": ["dow", "weekend"], "Trend (week #)": ["week"],
          "Last 3 activities": [c for c in X if c.startswith("lag")], "24h load (prod/sleep)": ["prod_24h", "sleep_24h"],
          "Recency (since prod/sleep)": ["since_prod", "since_sleep"], "Weekly habit": ["prod_168h"]}

# ---------- 4. MODELS: walk-forward CV by day blocks ----------
lab = L["prod"].notna().values; y = L["prod"].values; day = L["day"].values
MODELS = {
 "Logistic Regression": lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=500)),
 "Random Forest": lambda: make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=0)),
 "Gradient Boosting": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0, random_state=0)}
def lift10(yt, s):
    n = max(1, int(len(s) * .1)); return float(yt[np.argsort(-s)[:n]].mean() / max(yt.mean(), 1e-9))
cuts = [60, 81, 102, 123, nd]; oof = {k: [] for k in [*MODELS, "Hour-of-day prior", "Persistence (prev hour)", "Prevalence"]}; truth = []; dayid = []
for a, b in zip(cuts[:-1], cuts[1:]):
    tr = lab & (day < a); te = lab & (day >= a) & (day < b); yt = y[te]; truth.append(yt); dayid.append(day[te])
    hp = L[tr].groupby("hour")["prod"].mean(); oof["Hour-of-day prior"].append(L.loc[te, "hour"].map(hp).values)
    oof["Persistence (prev hour)"].append(X.loc[te, [f"lag1_{c}" for c in PROD]].sum(1).values.astype(float))
    oof["Prevalence"].append(np.full(te.sum(), y[tr].mean()))
    for n, mk in MODELS.items(): oof[n].append(mk().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1])
truth = np.concatenate(truth); dayid = np.concatenate(dayid); oof = {k: np.concatenate(v) for k, v in oof.items()}
# per-fold metric spread
bounds = np.cumsum([0] + [int(((np.concatenate([day[lab & (day >= a) & (day < b)]]) ).size)) for a, b in zip(cuts[:-1], cuts[1:])])
rows = []
for n, s in oof.items():
    f = [AP(truth[i:j], s[i:j]) for i, j in zip(bounds[:-1], bounds[1:]) if truth[i:j].sum() > 0]
    rows.append({"model": n, "pr_auc": round(AP(truth, s), 3), "pr_auc_fold_std": round(float(np.std(f)), 3),
                 "roc_auc": round(AUC(truth, s), 3) if len(set(s)) > 1 else 0.5, "lift_top10": round(lift10(truth, s), 2)})
R["models"] = sorted(rows, key=lambda r: -r["pr_auc"]); champ = max(MODELS, key=lambda n: AP(truth, oof[n]))
# day-block bootstrap CI: champion vs hour-of-day prior
udays = np.unique(dayid); idx = {u: np.where(dayid == u)[0] for u in udays}; ci, dl = [], []
for _ in range(300):
    ii = np.concatenate([idx[u] for u in RNG.choice(udays, len(udays))])
    if truth[ii].sum() == 0: continue
    a1, a2 = AP(truth[ii], oof[champ][ii]), AP(truth[ii], oof["Hour-of-day prior"][ii]); ci.append(a1); dl.append(a1 - a2)
R["champion"] = {"name": champ, "pr_auc_ci95": [round(float(np.percentile(ci, 2.5)), 3), round(float(np.percentile(ci, 97.5)), 3)],
                 "delta_vs_hour_prior_ci95": [round(float(np.percentile(dl, 2.5)), 3), round(float(np.percentile(dl, 97.5)), 3)],
                 "oof_n": int(len(truth)), "oof_pos": int(truth.sum())}
# grouped permutation importance on the last block
tr = lab & (day < cuts[-2]); te = lab & (day >= cuts[-2]); m = MODELS[champ]().fit(X[tr], y[tr]); Xt = X[te].copy()
base = AP(y[te], m.predict_proba(Xt)[:, 1]); imp = {}
for gname, cols in GROUPS.items():
    drops = []
    for _ in range(20):
        Xp = Xt.copy(); Xp[cols] = Xt[cols].sample(frac=1, random_state=int(RNG.integers(1e9))).values
        drops.append(base - AP(y[te], m.predict_proba(Xp)[:, 1]))
    imp[gname] = round(float(np.mean(drops)), 4)
R["importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1]))
json.dump(R, open(OUT + "results.json", "w"))
L.assign(**{c: X[c] for c in ["prod_24h", "sleep_24h", "since_prod"]}).to_csv(OUT + "clean_hourly_long.csv", index=False)
print(json.dumps({k: R[k] for k in ["meta", "corr", "models", "champion", "importance"]}, indent=1))
print([(c["name"], c["days"], c["prod_h"]) for c in R["clusters"]])
print("by_hour", R["by_hour"]); print("by_dow", R["by_dow"])
