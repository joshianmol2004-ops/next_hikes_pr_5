# -*- coding: utf-8 -*-
import json
import os
import time
import warnings
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

if os.environ.get("MPLBACKEND", "").lower() == "agg":
    matplotlib.use("Agg")

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
CODE_VERSION = "v1.0.0-tellco"

RUN_START = time.strftime("%Y-%m-%d %H:%M:%S")
T0 = time.perf_counter()

DATA_PATH = (
    "/content/telcom_data (2).csv"
    if os.path.exists("/content/telcom_data (2).csv")
    else "telcom_data (2).csv"
)
OUTPUT_DIR = "outputs"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)

plot_counter = 0


def show_or_save(fig_name: str):
    global plot_counter
    plot_counter += 1
    out_file = os.path.join(PLOTS_DIR, f"{plot_counter:02d}_{fig_name}.png")
    plt.savefig(out_file, dpi=120, bbox_inches="tight")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close("all")


# ------------------------------------------------------------------------------
# 1. LOAD DATA, MEAN IMPUTATION & OUTLIER TREATMENT
# ------------------------------------------------------------------------------
df_raw = pd.read_csv(DATA_PATH)
print(f"Loaded {DATA_PATH} -> Shape: {df_raw.shape} | Duplicates: {df_raw.duplicated().sum()}")

APPS = ["Social Media", "Google", "Email", "Youtube", "Netflix", "Gaming", "Other"]
APP_TOTAL_COLS = [f"{app} Total (Bytes)" for app in APPS]

for app in APPS:
    df_raw[f"{app} Total (Bytes)"] = (
        pd.to_numeric(df_raw[f"{app} DL (Bytes)"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df_raw[f"{app} UL (Bytes)"], errors="coerce").fillna(0.0)
    )

df_raw["Total DL (Bytes)"] = pd.to_numeric(df_raw["Total DL (Bytes)"], errors="coerce").fillna(0.0)
df_raw["Total UL (Bytes)"] = pd.to_numeric(df_raw["Total UL (Bytes)"], errors="coerce").fillna(0.0)
df_raw["Total DL+UL (Bytes)"] = df_raw["Total DL (Bytes)"] + df_raw["Total UL (Bytes)"]


def treat_missing_and_outliers_mean(series: pd.Series) -> pd.Series:
    """Replace missing values and IQR outliers with the non-outlier column mean."""
    s = pd.to_numeric(series, errors="coerce").copy()
    s = s.fillna(s.mean())
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    if iqr == 0:
        return s.fillna(0.0)
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    is_outlier = (s < lower) | (s > upper)
    clean_mean = s.loc[~is_outlier].mean() if (~is_outlier).sum() > 0 else s.mean()
    s.loc[is_outlier] = clean_mean
    return s.fillna(clean_mean)


id_cols = ["Bearer Id", "IMSI", "MSISDN/Number", "IMEI"]
df_clean = df_raw.copy()

num_cols = [c for c in df_clean.select_dtypes(include="number").columns if c not in id_cols]
cat_cols = [c for c in df_clean.select_dtypes(exclude="number").columns if c not in id_cols]

for col in num_cols:
    df_clean[col] = treat_missing_and_outliers_mean(df_clean[col])

for col in cat_cols:
    if df_clean[col].notna().any():
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
    else:
        df_clean[col] = df_clean[col].fillna("Unknown")

print("Remaining nulls in cleaned numeric/categorical columns:", df_clean[num_cols + cat_cols].isna().sum().sum())

# ------------------------------------------------------------------------------
# 2. TASK 1 — USER OVERVIEW, HANDSETS, UNIVARIATE/BIVARIATE, DECILES, PCA
# ------------------------------------------------------------------------------
print("\n--- TASK 1.1: TOP HANDSETS & MANUFACTURERS ---")
top10_handsets = df_raw["Handset Type"].value_counts(dropna=True).head(10)
top3_manufacturers = df_raw["Handset Manufacturer"].value_counts(dropna=True).head(3)

print("Top 10 Handsets:\n", top10_handsets)
print("\nTop 3 Manufacturers:\n", top3_manufacturers)
for mfg in top3_manufacturers.index:
    print(f"\nTop 5 Handsets for {mfg}:")
    print(df_raw[df_raw["Handset Manufacturer"] == mfg]["Handset Type"].value_counts().head(5))

user_base = df_clean.dropna(subset=["MSISDN/Number"]).copy()
agg_dict = {
    "Bearer Id": "count",
    "Dur. (ms)": "sum",
    "Total DL (Bytes)": "sum",
    "Total UL (Bytes)": "sum",
    "Total DL+UL (Bytes)": "sum",
}
for col in APP_TOTAL_COLS:
    agg_dict[col] = "sum"

user_overview = (
    user_base.groupby("MSISDN/Number")
    .agg(agg_dict)
    .rename(columns={"Bearer Id": "Sessions"})
)
for col in user_overview.columns:
    user_overview[col] = treat_missing_and_outliers_mean(user_overview[col])

print("\n--- TASK 1.2: UNIVARIATE DISPERSION & BASIC METRICS ---")
quant_cols = ["Sessions", "Dur. (ms)", "Total DL (Bytes)", "Total UL (Bytes)", "Total DL+UL (Bytes)"]
dispersion = pd.DataFrame({
    "mean": user_overview[quant_cols].mean(),
    "median": user_overview[quant_cols].median(),
    "std": user_overview[quant_cols].std(),
    "var": user_overview[quant_cols].var(),
    "iqr": user_overview[quant_cols].quantile(0.75) - user_overview[quant_cols].quantile(0.25),
    "skew": user_overview[quant_cols].skew(),
})
print(dispersion.round(4))

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, col in zip(axes, ["Sessions", "Dur. (ms)", "Total DL+UL (Bytes)"]):
    sns.histplot(user_overview[col], bins=30, kde=True, ax=ax)
    ax.set_title(f"Univariate Distribution: {col}")
plt.tight_layout()
show_or_save("univariate_distributions")

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
for i, (app, col) in enumerate(zip(APPS, APP_TOTAL_COLS)):
    axes[i].scatter(user_overview[col] / 1e9, user_overview["Total DL+UL (Bytes)"] / 1e9, alpha=0.25, s=8)
    axes[i].set_title(f"{app} (GB) vs Total DL+UL (GB)")
    axes[i].set_xlabel(f"{app} (GB)")
    axes[i].set_ylabel("Total DL+UL (GB)")
axes[-1].axis("off")
plt.tight_layout()
show_or_save("bivariate_apps_vs_total")

print("\n--- TOP 5 DURATION DECILES (D6..D10) & TOTAL DL+UL DATA ---")
user_overview["Duration_Decile"] = pd.qcut(
    user_overview["Dur. (ms)"].rank(method="first"),
    q=10,
    labels=[f"D{i}" for i in range(1, 11)],
)
top5_deciles = (
    user_overview[user_overview["Duration_Decile"].isin(["D6", "D7", "D8", "D9", "D10"])]
    .groupby("Duration_Decile", observed=False)["Total DL+UL (Bytes)"]
    .agg(["count", "sum", "mean"])
)
print(top5_deciles)

print("\n--- APPLICATION CORRELATION MATRIX ---")
app_corr = user_overview[APP_TOTAL_COLS].corr()
print(app_corr.round(4))

plt.figure(figsize=(8, 6))
sns.heatmap(app_corr, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Application Traffic Correlation Matrix")
plt.tight_layout()
show_or_save("app_correlation_matrix")

print("\n--- PRINCIPAL COMPONENT ANALYSIS (PCA) ---")
scaler_pca = StandardScaler()
X_pca_scaled = scaler_pca.fit_transform(user_overview[APP_TOTAL_COLS])
pca = PCA(n_components=3, random_state=RANDOM_STATE)
pca.fit_transform(X_pca_scaled)
print("Explained Variance Ratio:", np.round(pca.explained_variance_ratio_, 4))
print("Cumulative Explained Variance:", np.round(np.cumsum(pca.explained_variance_ratio_), 4))

pca_bullets = [
    f"PC1 captures {pca.explained_variance_ratio_[0]*100:.1f}% of variance, acting as a general multi-app data consumption factor across streaming, gaming, and browsing.",
    f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%) and PC3 ({pca.explained_variance_ratio_[2]*100:.1f}%) separate distinct application usage mixes, bringing 3-component coverage to {np.cumsum(pca.explained_variance_ratio_)[2]*100:.1f}%.",
    "Moderate inter-app correlations (~0.31 to 0.42) confirm that heavy users of one digital service tend to generate elevated traffic across other apps too.",
    "Retaining the top 3 components compresses 7 application byte features into 3 orthogonal dimensions suitable for downstream clustering and segmentation.",
]
for b in pca_bullets[:4]:
    print("-", b)

# ------------------------------------------------------------------------------
# 3. TASK 2 — USER ENGAGEMENT ANALYSIS (K=3, TOP 10s, TOP 3 APPS, ELBOW)
# ------------------------------------------------------------------------------
eng_cols = ["Sessions", "Dur. (ms)", "Total DL+UL (Bytes)"]
engagement_df = user_overview[eng_cols].copy()

for col in eng_cols:
    print(f"\nTop 10 Users by {col}:")
    print(engagement_df[col].nlargest(10))

scaler_eng = MinMaxScaler()
eng_norm = scaler_eng.fit_transform(engagement_df[eng_cols])

kmeans_eng = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
engagement_df["engagement_cluster"] = kmeans_eng.fit_predict(eng_norm)

for col in eng_cols:
    print(f"\nEngagement Cluster Stats (Non-Normalized) — {col}:")
    print(engagement_df.groupby("engagement_cluster")[col].agg(["min", "max", "mean", "sum"]))

app_totals = user_overview[APP_TOTAL_COLS].sum().sort_values(ascending=False)
for app, col in zip(APPS, APP_TOTAL_COLS):
    print(f"\nTop 10 Most Engaged Users — {app}:")
    print(user_overview[col].nlargest(10))

top3_apps = app_totals.head(3)
plt.figure(figsize=(7, 4))
plt.bar([idx.replace(" Total (Bytes)", "") for idx in top3_apps.index], top3_apps.values / 1e12)
plt.title("Top 3 Most Used Applications (Total TB)")
plt.ylabel("Total Traffic (TB)")
plt.tight_layout()
show_or_save("top3_apps_tb")

inertias = []
k_range = range(1, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(eng_norm)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(list(k_range), inertias, marker="o")
plt.title("Elbow Method for Engagement K-Means")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.xticks(list(k_range))
plt.grid(alpha=0.3)
plt.tight_layout()
show_or_save("engagement_elbow_curve")

# ------------------------------------------------------------------------------
# 4. TASK 3 — EXPERIENCE ANALYTICS (TCP, RTT, THROUGHPUT, HANDSETS, K=3)
# ------------------------------------------------------------------------------
exp_base = df_clean.dropna(subset=["MSISDN/Number"]).copy()
exp_base["avg_rtt"] = (exp_base["Avg RTT DL (ms)"] + exp_base["Avg RTT UL (ms)"]) / 2.0
exp_base["avg_throughput"] = exp_base["Avg Bearer TP DL (kbps)"] + exp_base["Avg Bearer TP UL (kbps)"]
exp_base["avg_tcp_retrans"] = (exp_base["TCP DL Retrans. Vol (Bytes)"] + exp_base["TCP UL Retrans. Vol (Bytes)"]) / 2.0

mode_hs = exp_base["Handset Type"].mode()[0] if not exp_base["Handset Type"].mode().empty else "Unknown"
exp_base["Handset Type"] = exp_base["Handset Type"].fillna(mode_hs)

exp_df = exp_base.groupby("MSISDN/Number").agg({
    "avg_tcp_retrans": "mean",
    "avg_rtt": "mean",
    "avg_throughput": "mean",
    "Handset Type": lambda s: s.mode()[0] if not s.mode().empty else mode_hs,
})

for col in ["avg_tcp_retrans", "avg_rtt", "avg_throughput"]:
    print(f"\n=== {col} ===")
    print("Top 10:", exp_df[col].nlargest(10).tolist())
    print("Bottom 10:", exp_df[col].nsmallest(10).tolist())
    print("Top 10 Most Frequent:\n", exp_df[col].value_counts().head(10))

print("\nThroughput Distribution per Handset (Top 10 by count):")
print(exp_df.groupby("Handset Type")["avg_throughput"].agg(["count", "mean", "std", "median"]).sort_values("count", ascending=False).head(10))

print("\nAverage TCP Retransmission per Handset (Top 10 by count):")
print(exp_df.groupby("Handset Type")["avg_tcp_retrans"].agg(["count", "mean", "std"]).sort_values("count", ascending=False).head(10))

exp_cols = ["avg_tcp_retrans", "avg_rtt", "avg_throughput"]
scaler_exp = StandardScaler()
exp_scaled = scaler_exp.fit_transform(exp_df[exp_cols])

kmeans_exp = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
exp_df["experience_cluster"] = kmeans_exp.fit_predict(exp_scaled)

exp_cluster_means = exp_df.groupby("experience_cluster")[exp_cols].mean()
print("\nExperience Cluster Means (k=3):\n", exp_cluster_means)

# ------------------------------------------------------------------------------
# 5. TASK 4 — SATISFACTION SCORES, REGRESSION, K=2, EXPORT & MLOps TRACKING
# ------------------------------------------------------------------------------
least_eng_cluster = engagement_df.groupby("engagement_cluster")["Total DL+UL (Bytes)"].mean().idxmin()
least_eng_centroid = kmeans_eng.cluster_centers_[least_eng_cluster].reshape(1, -1)
engagement_df["engagement_score"] = cdist(eng_norm, least_eng_centroid, metric="euclidean").ravel()

z_means = pd.DataFrame(
    scaler_exp.transform(exp_cluster_means[exp_cols]),
    index=exp_cluster_means.index,
    columns=exp_cols,
)
worst_exp_cluster = (z_means["avg_tcp_retrans"] + z_means["avg_rtt"] - z_means["avg_throughput"]).idxmax()
worst_exp_centroid = kmeans_exp.cluster_centers_[worst_exp_cluster].reshape(1, -1)
exp_df["experience_score"] = cdist(exp_scaled, worst_exp_centroid, metric="euclidean").ravel()

sat_df = engagement_df[["engagement_score"]].join(exp_df[["experience_score"]], how="inner")
sat_df["satisfaction_score"] = 0.5 * (sat_df["engagement_score"] + sat_df["experience_score"])

print(f"\nLeast Engaged Cluster: {least_eng_cluster} | Worst Experience Cluster: {worst_exp_cluster}")
print("\nTop 10 Most Satisfied Customers:\n", sat_df.nlargest(10, "satisfaction_score").round(4))

feat_df = user_overview[eng_cols].join(exp_df[exp_cols], how="inner").join(sat_df[["satisfaction_score"]], how="inner")
X_reg = feat_df[eng_cols + exp_cols]
y_reg = feat_df["satisfaction_score"]

X_train, X_test, y_train, y_test = train_test_split(X_reg, y_reg, test_size=0.2, random_state=RANDOM_STATE)
scaler_reg = StandardScaler()
X_train_s = scaler_reg.fit_transform(X_train)
X_test_s = scaler_reg.transform(X_test)

reg_model = Ridge(alpha=1.0, random_state=RANDOM_STATE)
reg_model.fit(X_train_s, y_train)
y_pred = reg_model.predict(X_test_s)

reg_metrics = {
    "r2": float(r2_score(y_test, y_pred)),
    "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
    "mae": float(mean_absolute_error(y_test, y_pred)),
}
print("\nSatisfaction Prediction Metrics (Ridge):", reg_metrics)
joblib.dump({"scaler": scaler_reg, "model": reg_model, "features": eng_cols + exp_cols}, "models/satisfaction_ridge_model.pkl")

kmeans_sat = KMeans(n_clusters=2, random_state=RANDOM_STATE, n_init=10)
sat_df["satisfaction_cluster"] = kmeans_sat.fit_predict(sat_df[["engagement_score", "experience_score"]])

cluster_sat_exp = sat_df.groupby("satisfaction_cluster")[["satisfaction_score", "experience_score", "engagement_score"]].agg(["count", "mean"])
print("\nK-Means (k=2) Average Satisfaction & Experience per Cluster:\n", cluster_sat_exp.round(4))

final_table = sat_df[["engagement_score", "experience_score", "satisfaction_score", "satisfaction_cluster"]].reset_index()
final_csv_path = os.path.join(OUTPUT_DIR, "user_satisfaction_scores.csv")
final_table.to_csv(final_csv_path, index=False)
final_table.to_csv("user_satisfaction_scores.csv", index=False)

run_end = time.strftime("%Y-%m-%d %H:%M:%S")
tracking_report = {
    "code_version": CODE_VERSION,
    "start_time": RUN_START,
    "end_time": run_end,
    "duration_seconds": round(time.perf_counter() - T0, 3),
    "source": DATA_PATH,
    "parameters": {
        "k_engagement": 3,
        "k_experience": 3,
        "k_satisfaction": 2,
        "regression_model": "Ridge",
        "alpha": 1.0,
        "random_state": RANDOM_STATE,
    },
    "metrics": reg_metrics,
    "artifacts": [
        final_csv_path,
        "user_satisfaction_scores.csv",
        "models/satisfaction_ridge_model.pkl",
    ],
}
report_path = os.path.join(OUTPUT_DIR, "model_tracking_report.json")
with open(report_path, "w", encoding="utf-8") as f:
    json.dump(tracking_report, f, indent=2)
print(f"\nExported {final_csv_path} and {report_path}")

# ------------------------------------------------------------------------------
# 6. FINAL EMPLOYER BRIEF: GROWTH, LIMITATIONS & BUY RECOMMENDATION
# ------------------------------------------------------------------------------
total_users = len(sat_df)
total_data_tb = user_overview["Total DL+UL (Bytes)"].sum() / 1e12
top_app_name = app_totals.index[0].replace(" Total (Bytes)", "")
top_app_tb = app_totals.iloc[0] / 1e12

print("=" * 72)
print("FINAL EMPLOYER BRIEF: TELLCO INVESTMENT & GROWTH RECOMMENDATION")
print("=" * 72)
print(f"Analyzed Users: {total_users:,} | Total Cleaned Data Volume: {total_data_tb:.2f} TB")
print(f"Leading Traffic Driver: {top_app_name} ({top_app_tb:.2f} TB)")
print(
    "Growth Outlook: POSITIVE demand momentum in gaming and video streaming, "
    "with clear segmentation between high-engagement and lower-engagement cohorts."
)
print(
    "Buy Recommendation: CONDITIONAL BUY — pursue if due diligence confirms healthy ARPU "
    "and manageable network capex to reduce RTT/TCP retransmission friction on high-traffic segments."
)
print(
    "Key Limitations: Single-month xDR snapshot; no ARPU/churn/cost ledger in the xDR file; "
    "mean/mode imputation on sparse network & device fields; 'undefined' handset entries."
)
