import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

st.set_page_config(
    page_title="TellCo User & Investment Analytics",
    layout="wide",
)

st.title("TellCo Telecommunications — User & Investment Analytics Dashboard")
st.caption("Executive view across User Overview, Engagement, Experience, Satisfaction & MLOps Tracking")

DATA_PATH = st.sidebar.text_input(
    "Raw xDR Dataset Path",
    value="/content/telcom_data (2).csv" if os.path.exists("/content/telcom_data (2).csv") else "telcom_data (2).csv",
)
SCORES_PATH = st.sidebar.text_input(
    "Satisfaction Scores CSV Path",
    value="outputs/user_satisfaction_scores.csv" if os.path.exists("outputs/user_satisfaction_scores.csv") else "user_satisfaction_scores.csv",
)
REPORT_PATH = st.sidebar.text_input(
    "Model Tracking Report JSON Path",
    value="outputs/model_tracking_report.json" if os.path.exists("outputs/model_tracking_report.json") else "model_tracking_report.json",
)

APPS = ["Social Media", "Google", "Email", "Youtube", "Netflix", "Gaming", "Other"]
APP_TOTAL_COLS = [f"{app} Total (Bytes)" for app in APPS]


@st.cache_data
def load_and_prepare(csv_file: str):
    df = pd.read_csv(csv_file)
    for app in APPS:
        df[f"{app} Total (Bytes)"] = (
            pd.to_numeric(df[f"{app} DL (Bytes)"], errors="coerce").fillna(0.0)
            + pd.to_numeric(df[f"{app} UL (Bytes)"], errors="coerce").fillna(0.0)
        )
    df["Total DL+UL (Bytes)"] = (
        pd.to_numeric(df["Total DL (Bytes)"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["Total UL (Bytes)"], errors="coerce").fillna(0.0)
    )
    df["avg_rtt"] = (
        pd.to_numeric(df["Avg RTT DL (ms)"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["Avg RTT UL (ms)"], errors="coerce").fillna(0.0)
    ) / 2.0
    df["avg_throughput"] = (
        pd.to_numeric(df["Avg Bearer TP DL (kbps)"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["Avg Bearer TP UL (kbps)"], errors="coerce").fillna(0.0)
    )
    df["avg_tcp_retrans"] = (
        pd.to_numeric(df["TCP DL Retrans. Vol (Bytes)"], errors="coerce").fillna(0.0)
        + pd.to_numeric(df["TCP UL Retrans. Vol (Bytes)"], errors="coerce").fillna(0.0)
    ) / 2.0
    return df


if not os.path.exists(DATA_PATH):
    st.error(f"Dataset not found at: {DATA_PATH}")
    st.stop()

df = load_and_prepare(DATA_PATH)
scores_df = pd.read_csv(SCORES_PATH) if os.path.exists(SCORES_PATH) else None
tracking_data = json.load(open(REPORT_PATH, encoding="utf-8")) if os.path.exists(REPORT_PATH) else None

k1, k2, k3, k4 = st.columns(4)
k1.metric("xDR Records", f"{len(df):,}")
k2.metric("Unique MSISDNs", f"{df['MSISDN/Number'].nunique():,}")
k3.metric("Total Data Volume (TB)", f"{df['Total DL+UL (Bytes)'].sum() / 1e12:.2f}")
k4.metric("Top Manufacturer", str(df["Handset Manufacturer"].mode()[0]) if df["Handset Manufacturer"].notna().any() else "N/A")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. User Overview",
    "2. Engagement",
    "3. Experience",
    "4. Satisfaction & MLOps",
    "5. Investment Brief",
])

with tab1:
    st.subheader("Top 10 Handsets & Top 3 Manufacturers")
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Top 10 Handsets**")
        st.dataframe(df["Handset Type"].value_counts().head(10).rename("Sessions"))
    with c2:
        st.write("**Top 3 Manufacturers**")
        top3_mfg = df["Handset Manufacturer"].value_counts().head(3)
        st.dataframe(top3_mfg.rename("Sessions"))

    selected_mfg = st.selectbox("Inspect Top 5 Handsets for Manufacturer", options=list(top3_mfg.index))
    st.dataframe(df[df["Handset Manufacturer"] == selected_mfg]["Handset Type"].value_counts().head(5).rename("Sessions"))

    st.subheader("Application Traffic Correlation Matrix")
    corr = df[APP_TOTAL_COLS].corr()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    st.pyplot(fig)

with tab2:
    st.subheader("Application Traffic Volume (TB)")
    app_tb = (df[APP_TOTAL_COLS].sum() / 1e12).sort_values(ascending=False)
    app_tb.index = [i.replace(" Total (Bytes)", "") for i in app_tb.index]
    st.bar_chart(app_tb)

    st.subheader("Top 10 Users by Total Data Volume (Bytes)")
    top_users = df.dropna(subset=["MSISDN/Number"]).groupby("MSISDN/Number")["Total DL+UL (Bytes)"].sum().nlargest(10)
    st.dataframe(top_users.rename("Total DL+UL (Bytes)"))

with tab3:
    st.subheader("Network Experience Overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean Avg RTT (ms)", f"{df['avg_rtt'].mean():.2f}")
    m2.metric("Mean Throughput (kbps)", f"{df['avg_throughput'].mean():.2f}")
    m3.metric("Mean TCP Retrans. (Bytes)", f"{df['avg_tcp_retrans'].mean():,.0f}")

    st.write("**Average Throughput & TCP Retransmission by Top 10 Handsets**")
    top10_hs = df["Handset Type"].value_counts().head(10).index
    hs_exp = df[df["Handset Type"].isin(top10_hs)].groupby("Handset Type")[["avg_throughput", "avg_tcp_retrans"]].mean()
    st.dataframe(hs_exp.round(2))

with tab4:
    st.subheader("User Satisfaction Scores & Model Tracking")
    if scores_df is not None:
        st.write("**Sample Satisfaction Scores Table**")
        st.dataframe(scores_df.head(15))
        if "satisfaction_score" in scores_df.columns:
            fig, ax = plt.subplots(figsize=(7, 3.8))
            ax.hist(scores_df["satisfaction_score"], bins=30, edgecolor="black", alpha=0.8)
            ax.set_title("Satisfaction Score Distribution")
            ax.set_xlabel("Satisfaction Score")
            ax.set_ylabel("Users")
            st.pyplot(fig)
    else:
        st.info("Run the pipeline first to generate `user_satisfaction_scores.csv`.")

    if tracking_data is not None:
        st.write("**Model Deployment Tracking Report**")
        st.json(tracking_data)
    else:
        st.info("Run the pipeline first to generate `outputs/model_tracking_report.json`.")

with tab5:
    st.subheader("Employer Investment & Growth Recommendation")
    st.markdown("""
- **Growth Potential:** **Positive** — strong mobile data demand across streaming and gaming, with clear high-engagement user segments for targeted data offerings.
- **Purchase Recommendation:** **Conditional Buy** — pursue only if due diligence confirms healthy ARPU and manageable network capex to reduce RTT and TCP retransmission friction on heavy-traffic cohorts.
- **Key Limitations:** Single-month xDR window; no ARPU, churn, or cost ledger in the xDR dataset; mean/mode imputation on sparse fields; and `"undefined"` handset records.
""")
