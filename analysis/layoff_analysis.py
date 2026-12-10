"""Extended analysis of Layoffs.csv: more plots, leak-free models, time-based validation.

Run from the repository root:  python analysis/layoff_analysis.py
Figures go to Visualizations/extended/, numbers to analysis/results.json.
"""
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score, roc_curve, precision_recall_curve, average_precision_score)
from sklearn.model_selection import TimeSeriesSplit, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Visualizations" / "extended"
OUT.mkdir(parents=True, exist_ok=True)
RES = {}

BLUE, ORANGE, GREY, RED, GREEN = "#1f77b4", "#e07b39", "#8c8c8c", "#c0392b", "#2a9d8f"
sns.set_theme(style="whitegrid", context="notebook", rc={
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 13, "figure.dpi": 110})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ data
df = pd.read_csv(ROOT / "Layoffs.csv")
df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
df = df.rename(columns={"total_laid_off": "laid_off", "percentage_laid_off": "pct"})
RES["rows_raw"] = len(df)
RES["duplicates_dropped"] = int(df.duplicated().sum())
df = df.drop_duplicates()
RES["missing_laid_off"] = int(df["laid_off"].isna().sum())
# missing counts are unknown, not zero: drop them for anything that uses the count
d = df.dropna(subset=["laid_off", "funds_raised"]).copy()
d = d.sort_values("date").reset_index(drop=True)
d["year"] = d["date"].dt.year
d["month"] = d["date"].dt.to_period("M").dt.to_timestamp()
d["log_laid"] = np.log1p(d["laid_off"])
d["log_funds"] = np.log1p(d["funds_raised"])
d["implied_size"] = np.where(d["pct"] > 0, d["laid_off"] / d["pct"], np.nan)
RES["rows_used"] = len(d)
RES["total_laid_off"] = int(d["laid_off"].sum())

# ------------------------------------------------------------------ 1 timeline
m = d.groupby("month").agg(people=("laid_off", "sum"), events=("company", "count"))
m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="MS"), fill_value=0)
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.bar(m.index, m["people"], width=22, color=BLUE, alpha=.85, label="People laid off")
ax.set_ylabel("People laid off per month")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax2 = ax.twinx()
ax2.plot(m.index, m["events"], color=ORANGE, lw=2, marker="o", ms=3, label="Layoff events")
ax2.set_ylabel("Events per month"); ax2.grid(False); ax2.spines["right"].set_visible(True)
for when, label in [("2020-04-01", "Covid-19 first wave"), ("2022-11-01", "Nov 2022 wave")]:
    ax.annotate(label, (pd.Timestamp(when), m.loc[when, "people"]), xytext=(0, 12),
                textcoords="offset points", ha="center", fontsize=9)
ax.set_title("Layoffs by month, March 2020 to December 2022")
h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax.set_ylim(0, m["people"].max() * 1.18)
ax.legend(h1 + h2, l1 + l2, loc="upper center", frameon=False, ncol=2)
save(fig, "01_monthly_timeline.png")
RES["peak_month"] = {"month": str(m["people"].idxmax().date()), "people": int(m["people"].max())}

# ------------------------------------------------------------------ 2 industries and countries
def hbar(ax, s, color, title, fmt="{:,.0f}"):
    s = s.sort_values()
    ax.barh(s.index, s.values, color=color)
    for y, v in enumerate(s.values):
        ax.text(v, y, " " + fmt.format(v), va="center", fontsize=9)
    ax.set_title(title); ax.set_xlim(0, s.max() * 1.15)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
hbar(axes[0], d.groupby("industry")["laid_off"].sum().nlargest(12), BLUE, "People laid off by industry (top 12)")
hbar(axes[1], d.groupby("country")["laid_off"].sum().nlargest(12), ORANGE, "People laid off by country (top 12)")
save(fig, "02_industry_country_totals.png")
RES["top_industries"] = d.groupby("industry")["laid_off"].sum().nlargest(5).astype(int).to_dict()
RES["top_countries"] = d.groupby("country")["laid_off"].sum().nlargest(5).astype(int).to_dict()

# ------------------------------------------------------------------ 3 industry x quarter heatmap
d["quarter"] = d["date"].dt.to_period("Q").astype(str)
top_ind = d.groupby("industry")["laid_off"].sum().nlargest(12).index
hm = d[d["industry"].isin(top_ind)].pivot_table(index="industry", columns="quarter",
                                                values="laid_off", aggfunc="sum", fill_value=0)
hm = hm.loc[top_ind]
fig, ax = plt.subplots(figsize=(12, 5.5))
sns.heatmap(np.log10(hm + 1), cmap="YlOrRd", ax=ax, linewidths=.5, linecolor="white",
            cbar_kws={"label": "log10(people laid off + 1)"})
for (i, j), v in np.ndenumerate(hm.values):
    if v > 0:
        ax.text(j + .5, i + .5, f"{v/1000:.1f}k" if v >= 1000 else f"{v:.0f}", ha="center",
                va="center", fontsize=7, color="black")
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_title("When each industry was hit: people laid off per quarter")
save(fig, "03_industry_quarter_heatmap.png")

# ------------------------------------------------------------------ 4 distribution of event sizes
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
axes[0].hist(d["laid_off"], bins=np.logspace(np.log10(3), np.log10(11000), 40), color=BLUE, alpha=.85)
axes[0].set_xscale("log"); axes[0].axvline(d["laid_off"].median(), color=RED, ls="--")
axes[0].text(d["laid_off"].median() * 1.1, axes[0].get_ylim()[1] * .9,
             f"median {d['laid_off'].median():.0f}", color=RED)
axes[0].set_xlabel("People laid off in one event (log scale)"); axes[0].set_ylabel("Events")
axes[0].set_title("Event sizes are heavily skewed")
axes[1].hist(d["pct"] * 100, bins=20, color=ORANGE, alpha=.85)
axes[1].set_xlabel("Share of workforce laid off (%)"); axes[1].set_title("Share of workforce cut")
save(fig, "04_event_size_distribution.png")

# ------------------------------------------------------------------ 5 concentration (Lorenz)
s = np.sort(d["laid_off"].values)
cum = np.cumsum(s) / s.sum(); x = np.arange(1, len(s) + 1) / len(s)
gini = 1 - 2 * np.sum((cum[1:] + cum[:-1]) / 2 * np.diff(x)) + cum[0] * x[0] / 2 + 1 / len(s)
fig, ax = plt.subplots(figsize=(5.6, 5.2))
ax.plot(np.r_[0, x], np.r_[0, cum], color=BLUE, lw=2.4)
ax.plot([0, 1], [0, 1], color=GREY, ls="--")
ax.fill_between(np.r_[0, x], np.r_[0, cum], np.r_[0, x], color=BLUE, alpha=.12)
top10 = s[-int(len(s) * .1):].sum() / s.sum()
ax.set_xlabel("Cumulative share of events (smallest first)"); ax.set_ylabel("Cumulative share of people laid off")
ax.set_title(f"A few events dominate (Gini {gini:.2f})")
ax.text(.05, .75, f"Largest 10% of events\n= {top10:.0%} of all layoffs", fontsize=10)
for a in (ax.xaxis, ax.yaxis): a.set_major_formatter(mtick.PercentFormatter(1))
save(fig, "05_concentration_lorenz.png")
RES["gini"] = round(float(gini), 3); RES["top10pct_events_share"] = round(float(top10), 3)

# ------------------------------------------------------------------ 6 company ranking
comp = d.groupby("company")["laid_off"].sum().nlargest(15).sort_values()
fig, ax = plt.subplots(figsize=(8, 5.6))
ax.hlines(comp.index, 0, comp.values, color=GREY, lw=1.5)
ax.plot(comp.values, comp.index, "o", color=RED, ms=8)
for y, v in enumerate(comp.values): ax.text(v + 150, y, f"{v:,.0f}", va="center", fontsize=9)
ax.set_xlim(0, comp.max() * 1.12); ax.set_title("Top 15 companies by people laid off")
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f}"))
save(fig, "06_top_companies_lollipop.png")

# ------------------------------------------------------------------ 7 funding stage
order = ["Seed", "Series A", "Series B", "Series C", "Series D", "Series E", "Series F",
         "Series G", "Series H", "Series I", "Series J", "IPO", "Acquired", "Private Equity", "Unknown"]
order = [o for o in order if o in set(d["stage"])]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.4, 1]})
sns.boxplot(data=d, x="stage", y="laid_off", order=order, ax=axes[0], color="#a9c7e3", fliersize=2,
            flierprops={"markerfacecolor": GREY, "alpha": .5})
axes[0].set_yscale("log"); axes[0].tick_params(axis="x", rotation=60)
axes[0].set_xlabel(""); axes[0].set_ylabel("People laid off per event (log)")
axes[0].set_title("Event size by funding stage")
med = d.groupby("stage")["pct"].median().reindex(order) * 100
axes[1].bar(order, med.values, color=ORANGE); axes[1].tick_params(axis="x", rotation=60)
axes[1].set_ylabel("Median % of workforce cut"); axes[1].set_title("Depth of cuts by stage")
save(fig, "07_funding_stage.png")
kw = stats.kruskal(*[g["log_laid"].values for _, g in d.groupby("stage") if len(g) >= 10])
RES["kruskal_stage_vs_size"] = {"H": round(float(kw.statistic), 2), "p": float(kw.pvalue)}

# ------------------------------------------------------------------ 8 funding vs layoffs
f = d[d["funds_raised"] > 0]
r_log, p_log = stats.pearsonr(f["log_funds"], f["log_laid"])
rho, p_rho = stats.spearmanr(d["funds_raised"], d["laid_off"])
r_raw = stats.pearsonr(d["funds_raised"], d["laid_off"])[0]
fig, ax = plt.subplots(figsize=(7.5, 5.6))
ax.scatter(f["funds_raised"], f["laid_off"], s=18, alpha=.45, color=BLUE, edgecolor="none")
sl, ic = np.polyfit(f["log_funds"], f["log_laid"], 1)
xs = np.logspace(np.log10(f["funds_raised"].min()), np.log10(f["funds_raised"].max()), 100)
ax.plot(xs, np.expm1(ic + sl * np.log1p(xs)), color=RED, lw=2)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Funds raised ($ million, log)"); ax.set_ylabel("People laid off (log)")
ax.set_title("Funding vs layoff size")
ax.text(.03, .95, f"Pearson (raw) {r_raw:.2f}\nPearson (log-log) {r_log:.2f}\nSpearman {rho:.2f}",
        transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec=GREY))
for n in f.nlargest(5, "laid_off")["company"]:
    r = f[f["company"] == n].iloc[0]; ax.annotate(n, (r["funds_raised"], r["laid_off"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
save(fig, "08_funding_vs_layoffs.png")
RES["correlations"] = {"pearson_raw": round(float(r_raw), 3), "pearson_log": round(float(r_log), 3),
                       "spearman": round(float(rho), 3)}

# ------------------------------------------------------------------ 9 full-workforce shutdowns
shut = d[d["pct"] >= 1.0]
yr = d.assign(shutdown=d["pct"] >= 1.0).groupby("year").agg(events=("company", "count"), shutdowns=("shutdown", "sum"))
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.bar(yr.index.astype(str), yr["events"], color="#a9c7e3", label="All events")
ax.bar(yr.index.astype(str), yr["shutdowns"], color=RED, label="Whole workforce laid off")
for i, (e, s_) in enumerate(zip(yr["events"], yr["shutdowns"])): ax.text(i, e + 4, f"{s_/e:.0%} shutdowns", ha="center", fontsize=9)
ax.set_title("Layoff events and company shutdowns by year"); ax.legend(frameon=False)
save(fig, "09_shutdowns_by_year.png")
RES["shutdown_events"] = int(len(shut))

# ------------------------------------------------------------------ 10 clustering with validation
cl = d[["log_laid", "log_funds", "pct"]].copy()
Xc = StandardScaler().fit_transform(cl)
ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(Xc)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xc, km.labels_))
best_k = list(ks)[int(np.argmax(sil))]
km = KMeans(best_k, n_init=10, random_state=0).fit(Xc)
d["cluster"] = km.labels_
pc = PCA(2).fit(Xc); P = pc.transform(Xc)
prof = d.groupby("cluster").agg(events=("company", "count"), median_laid=("laid_off", "median"),
                                median_funds=("funds_raised", "median"), median_pct=("pct", "median"))
names = {}
for c, r in prof.iterrows():
    if r.median_pct >= .9:
        tag = "shutdowns, lightly funded" if r.median_funds < 400 else "shutdowns"
    else:
        tag = ("larger cuts" if r.median_laid >= 150 else "small cuts")
        tag += ", " + ("well funded" if r.median_funds >= 400 else "lightly funded")
    names[c] = tag
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
axes[0].plot(list(ks), inertia, "o-", color=BLUE); axes[0].set_title("Elbow (inertia)"); axes[0].set_xlabel("k")
axes[1].plot(list(ks), sil, "o-", color=ORANGE); axes[1].axvline(best_k, color=GREY, ls="--")
axes[1].set_title("Silhouette score"); axes[1].set_xlabel("k")
pal = sns.color_palette("Set2", best_k)
for c in range(best_k):
    mk = d["cluster"] == c
    axes[2].scatter(P[mk, 0], P[mk, 1], s=18, alpha=.7, color=pal[c], label=f"{c}: {names[c]} (n={mk.sum()})")
axes[2].set_xlabel(f"PC1 ({pc.explained_variance_ratio_[0]:.0%})"); axes[2].set_ylabel(f"PC2 ({pc.explained_variance_ratio_[1]:.0%})")
axes[2].set_title(f"k-means, k = {best_k}"); axes[2].legend(fontsize=8, frameon=True, loc="lower right")
save(fig, "10_clustering_validation.png")
RES["clustering"] = {"best_k_by_silhouette": best_k, "silhouette": round(float(max(sil)), 3),
                     "profiles": {names[c]: {k: float(round(v, 2)) for k, v in r.items()} for c, r in prof.iterrows()}}

# ------------------------------------------------------------------ 11 models with time-based validation
d["month_idx"] = (d["date"].dt.year - 2020) * 12 + d["date"].dt.month
top_c = d["country"].value_counts().index[:8]
d["country_g"] = d["country"].where(d["country"].isin(top_c), "Other")
top_i = d["industry"].value_counts().index[:15]
d["industry_g"] = d["industry"].where(d["industry"].isin(top_i), "Other")
cat = ["industry_g", "stage", "country_g"]


def make(model, num):
    pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("n", StandardScaler(), num)])
    return Pipeline([("p", pre), ("m", model)])


models = {
    "Median baseline": lambda: DummyRegressor(strategy="median"),
    "Ridge": lambda: Ridge(alpha=5.0),
    "Random forest": lambda: RandomForestRegressor(400, min_samples_leaf=5, n_jobs=-1, random_state=0),
    "Gradient boosting": lambda: GradientBoostingRegressor(n_estimators=250, learning_rate=.03, max_depth=3,
                                                           subsample=.8, random_state=0),
}
split = int(len(d) * .7)
train, test = d.iloc[:split], d.iloc[split:]
RES["split"] = {"train_until": str(train["date"].max().date()), "test_from": str(test["date"].min().date()),
                "n_train": len(train), "n_test": len(test)}
rows, preds = [], {}
for fs_name, num in [("with pct", ["log_funds", "pct", "month_idx"]), ("without pct", ["log_funds", "month_idx"])]:
    for name, mk in models.items():
        pipe = make(mk(), num).fit(train[cat + num], train["log_laid"])
        p = pipe.predict(test[cat + num])
        cv = []
        for tr, te in TimeSeriesSplit(5).split(d):
            q = make(mk(), num).fit(d.iloc[tr][cat + num], d.iloc[tr]["log_laid"]).predict(d.iloc[te][cat + num])
            cv.append(np.sqrt(mean_squared_error(d.iloc[te]["log_laid"], q)))
        rows.append({"features": fs_name, "model": name,
                     "test_rmse_log": np.sqrt(mean_squared_error(test["log_laid"], p)),
                     "test_mae_people": mean_absolute_error(test["laid_off"], np.expm1(p)),
                     "test_median_abs_err_people": float(np.median(np.abs(test["laid_off"] - np.expm1(p)))),
                     "test_r2_log": r2_score(test["log_laid"], p),
                     "cv_rmse_log_mean": float(np.mean(cv)), "cv_rmse_log_sd": float(np.std(cv))})
        preds[(fs_name, name)] = p
R = pd.DataFrame(rows).round(3)
R.to_csv(ROOT / "analysis" / "model_comparison.csv", index=False)
RES["models"] = R.to_dict("records")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
for ax, fs in zip(axes, ["with pct", "without pct"]):
    sub = R[R["features"] == fs].set_index("model")
    ax.barh(sub.index, sub["test_rmse_log"], color=[GREY, BLUE, BLUE, ORANGE],
            xerr=None)
    ax.errorbar(sub["cv_rmse_log_mean"], sub.index, xerr=sub["cv_rmse_log_sd"], fmt="o", color="black", ms=4, capsize=3,
                label="Rolling-origin CV (mean ± sd)")
    for y, v in enumerate(sub["test_rmse_log"]): ax.text(v / 2, y, f"{v:.2f}", va="center", ha="center", color="white", fontsize=10, weight="bold")
    ax.set_title(f"Features: {fs}"); ax.set_xlabel("RMSE on log(people laid off), lower is better")
axes[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.suptitle("Models validated on later events than they were trained on", y=1.02, fontweight="bold")
save(fig, "11_model_comparison.png")

# best model residual / predicted-vs-actual
best = R[R["features"] == "with pct"].sort_values("test_rmse_log").iloc[0]["model"]
p = preds[("with pct", best)]
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
axes[0].scatter(np.expm1(p), test["laid_off"], s=20, alpha=.55, color=BLUE, edgecolor="none")
lim = [3, 12000]; axes[0].plot(lim, lim, color=RED, ls="--")
axes[0].set_xscale("log"); axes[0].set_yscale("log"); axes[0].set_xlim(lim); axes[0].set_ylim(lim)
axes[0].set_xlabel("Predicted people laid off"); axes[0].set_ylabel("Actual"); axes[0].set_title(f"{best}: predicted vs actual (test set)")
res = test["log_laid"].values - p
axes[1].hist(res, bins=30, color=ORANGE, alpha=.85); axes[1].axvline(0, color="black")
axes[1].set_xlabel("Residual (log scale)"); axes[1].set_title(f"Residuals (sd {res.std():.2f}, i.e. typically off by a factor of {np.exp(res.std()):.1f})")
save(fig, "12_best_model_diagnostics.png")
RES["best_model"] = best

# permutation importance for the best model, grouped by original feature
num = ["log_funds", "pct", "month_idx"]
pipe = make(models[best](), num).fit(train[cat + num], train["log_laid"])
pi = permutation_importance(pipe, test[cat + num], test["log_laid"], n_repeats=30, random_state=0,
                            scoring="neg_root_mean_squared_error")
imp = pd.Series(pi.importances_mean, index=cat + num).sort_values()
err = pd.Series(pi.importances_std, index=cat + num)[imp.index]
labels = {"log_funds": "Funds raised", "pct": "% of workforce cut", "month_idx": "Time (month)",
          "industry_g": "Industry", "stage": "Funding stage", "country_g": "Country"}
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.barh([labels[i] for i in imp.index], imp.values, xerr=err.values, color=GREEN, capsize=3)
ax.axvline(0, color="black", lw=.8)
ax.set_xlabel("Increase in test RMSE when the feature is shuffled"); ax.set_title(f"What drives layoff size ({best})")
save(fig, "13_permutation_importance.png")
RES["permutation_importance"] = {labels[k]: round(float(v), 4) for k, v in imp.items()}

# ------------------------------------------------------------------ 14 classification: very large events
thr = 500
d["big"] = (d["laid_off"] >= thr).astype(int)
train, test = d.iloc[:split], d.iloc[split:]
num = ["log_funds", "pct", "month_idx"]
clf = make(RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=0), num)
lr = make(LogisticRegression(max_iter=2000, class_weight="balanced", C=.5), num)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
cres = {}
for nm, mdl, col in [("Random forest", clf, BLUE), ("Logistic regression", lr, ORANGE)]:
    mdl.fit(train[cat + num], train["big"])
    pr = mdl.predict_proba(test[cat + num])[:, 1]
    fpr, tpr, _ = roc_curve(test["big"], pr); a = roc_auc_score(test["big"], pr)
    pp, rr, _ = precision_recall_curve(test["big"], pr); ap = average_precision_score(test["big"], pr)
    axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{nm} (AUC {a:.2f})")
    axes[1].plot(rr, pp, color=col, lw=2, label=f"{nm} (AP {ap:.2f})")
    cres[nm] = {"roc_auc": round(float(a), 3), "avg_precision": round(float(ap), 3)}
axes[0].plot([0, 1], [0, 1], color=GREY, ls="--"); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
axes[0].set_title(f"ROC: events of {thr}+ people"); axes[0].legend(frameon=False)
base = test["big"].mean(); axes[1].axhline(base, color=GREY, ls="--", label=f"Base rate {base:.0%}")
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision-recall"); axes[1].legend(frameon=False)
save(fig, "14_large_event_classifier.png")
RES["large_event_classifier"] = {"threshold": thr, "test_positive_rate": round(float(base), 3), **cres}

(ROOT / "analysis" / "results.json").write_text(json.dumps(RES, indent=2, default=str))
print(json.dumps({k: RES[k] for k in ["rows_used", "peak_month", "gini", "top10pct_events_share", "correlations",
                                       "kruskal_stage_vs_size", "best_model", "large_event_classifier"]}, indent=1))
print(R.to_string())
print(RES["clustering"])
print(RES["permutation_importance"], RES["split"])
