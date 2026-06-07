"""
streamlit_dashboard.py
Interactive data quality monitoring dashboard powered by LLM.
Allows analysts to ask natural language questions about pipeline health.

Run: streamlit run scripts/streamlit_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
import sys
sys.path.append(os.path.dirname(__file__))
from llm_data_monitor import generate_pipeline_metrics, detect_anomalies, analyze_with_llm

st.set_page_config(
    page_title="Pipeline Health Monitor",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 AI-Powered Pipeline Health Monitor")
st.caption("Natural language data quality monitoring powered by GPT-4")

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    inject_anomaly = st.checkbox("Inject demo anomalies", value=True)
    days = st.slider("Analysis window (days)", 7, 60, 30)
    pipeline_name = st.selectbox(
        "Select Pipeline",
        ["ecommerce_events_pipeline", "clickstream_pipeline", "ml_feature_pipeline"]
    )
    openai_key = st.text_input("OpenAI API Key (optional)", type="password",
                               help="Leave blank to use rule-based analysis")
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

# ── Load Data ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_data(days, inject_anomaly):
    return generate_pipeline_metrics(days=days, inject_anomaly=inject_anomaly)

metrics_df = load_data(days, inject_anomaly)
anomalies = detect_anomalies(metrics_df)

# ── KPI Cards ──────────────────────────────────────────────────────────────────
st.subheader("📊 Pipeline Health Summary (Last 7 Days)")
col1, col2, col3, col4 = st.columns(4)

recent = metrics_df.tail(7)
critical = sum(1 for a in anomalies if a["severity"] == "critical")
warnings = sum(1 for a in anomalies if a["severity"] == "warning")

col1.metric("Avg Daily Rows", f"{recent['row_count'].mean():,.0f}",
            delta=f"{((recent['row_count'].iloc[-1] - recent['row_count'].iloc[0]) / recent['row_count'].iloc[0] * 100):+.1f}%")
col2.metric("Avg Null Rate", f"{recent['null_rate'].mean():.3f}",
            delta=f"{(recent['null_rate'].iloc[-1] - recent['null_rate'].mean()):+.4f}", delta_color="inverse")
col3.metric("Avg Latency (s)", f"{recent['avg_latency_seconds'].mean():.1f}s",
            delta=f"{(recent['avg_latency_seconds'].iloc[-1] - recent['avg_latency_seconds'].mean()):+.1f}s", delta_color="inverse")
col4.metric("🚨 Anomalies", f"{len(anomalies)} total",
            delta=f"{critical} critical", delta_color="inverse")

st.divider()

# ── Charts ─────────────────────────────────────────────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("📈 Daily Row Count")
    chart_data = metrics_df.set_index("date")[["row_count"]]
    st.line_chart(chart_data)

with col_b:
    st.subheader("⏱️ Pipeline Latency (seconds)")
    st.line_chart(metrics_df.set_index("date")[["avg_latency_seconds"]])

col_c, col_d = st.columns(2)
with col_c:
    st.subheader("🔴 Null Rate")
    st.area_chart(metrics_df.set_index("date")[["null_rate"]])

with col_d:
    st.subheader("🏗️ Schema Drift (columns changed)")
    st.bar_chart(metrics_df.set_index("date")[["schema_drift_columns"]])

st.divider()

# ── Anomalies Table ────────────────────────────────────────────────────────────
st.subheader(f"⚠️ Detected Anomalies ({len(anomalies)})")
if anomalies:
    adf = pd.DataFrame(anomalies)
    adf["severity_icon"] = adf["severity"].map({"critical": "🔴 CRITICAL", "warning": "🟡 WARNING"})
    st.dataframe(
        adf[["date", "severity_icon", "metric", "observed_value", "expected_range", "z_score"]],
        use_container_width=True
    )
else:
    st.success("✅ No anomalies detected in the selected window.")

st.divider()

# ── LLM Q&A ───────────────────────────────────────────────────────────────────
st.subheader("💬 Ask the AI About Your Pipeline")
st.caption("Ask natural language questions. The AI has context of all metrics and anomalies.")

user_question = st.text_input(
    "Your question:",
    placeholder="e.g. Why did row count drop on Dec 25? What should I do about the null rate spike?"
)

if st.button("🤔 Analyze", type="primary") and user_question:
    with st.spinner("Analyzing pipeline health with AI..."):
        recent_summary = {
            "pipeline_name": pipeline_name,
            "anomalies": anomalies,
            "metrics_summary": {
                "avg_row_count_7d": int(recent["row_count"].mean()),
                "avg_null_rate_7d": float(recent["null_rate"].mean()),
                "avg_latency_7d": float(recent["avg_latency_seconds"].mean()),
            },
            "user_question": user_question,
        }
        analysis = analyze_with_llm(anomalies, recent_summary)

        st.markdown("### 🔍 Root Cause Analysis")
        for rc in analysis.get("root_cause_analysis", []):
            st.info(f"📌 {rc}")

        st.markdown("### 💼 Business Impact")
        st.warning(analysis.get("business_impact", ""))

        st.markdown("### 🛠️ Immediate Actions")
        for i, action in enumerate(analysis.get("immediate_actions", []), 1):
            st.success(f"**Step {i}:** {action}")

        st.markdown("### 🛡️ Prevention Recommendations")
        for rec in analysis.get("prevention_recommendations", []):
            st.markdown(f"- {rec}")

st.divider()
st.caption(f"Last refreshed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Pipeline: {pipeline_name}")
