# 🤖 LLM-Powered Data Quality & Pipeline Monitor

> AI-powered anomaly detection + root cause analysis for data pipelines using GPT-4 and Streamlit

---

## Architecture

```
[Pipeline Metrics]  (row counts, null rates, latency, schema drift)
        │
   [Statistical Anomaly Detection]
   (Z-score analysis on 30-day rolling window)
        │
        ├─── Anomalies Detected? ──► [LLM Analysis (GPT-4)]
        │                                    │
        │                          ┌─────────┴──────────┐
        │                    [Root Cause]          [Remediation]
        │                    [Business Impact]     [Prevention]
        │
   [Streamlit Dashboard]
   • KPI cards (row count, null rate, latency)
   • Time-series charts with anomaly markers
   • Natural language Q&A: "Why did rows drop on Dec 25?"
   • AI-generated incident reports
```

---

## Tech Stack

| Component | Tool |
|---|---|
| Anomaly Detection | Z-score statistical analysis (NumPy) |
| LLM Analysis | OpenAI GPT-4 / Rule-based fallback |
| Dashboard | Streamlit |
| Orchestration | Apache Airflow (optional) |
| Metrics Storage | Pandas / BigQuery / Parquet |

---

## Project Structure

```
project5_llm_quality/
├── scripts/
│   ├── llm_data_monitor.py       # Core: anomaly detection + LLM analysis + reporting
│   └── streamlit_dashboard.py    # Interactive web dashboard with NL Q&A
└── README.md
```

---

## Quick Start

```bash
pip install pandas numpy openai streamlit great_expectations

# Option A: Run CLI report (no OpenAI key needed — uses rule-based fallback)
python scripts/llm_data_monitor.py

# Option B: Run interactive dashboard
streamlit run scripts/streamlit_dashboard.py

# Option C: With OpenAI GPT-4 analysis
export OPENAI_API_KEY=your_key_here
python scripts/llm_data_monitor.py
```

---

## Sample Output (CLI Report)

```
╔══════════════════════════════════════════════════════════════════╗
║           PIPELINE HEALTH REPORT — 2024-01-15                   ║
╚══════════════════════════════════════════════════════════════════╝

Pipeline: ecommerce_events_pipeline

── ANOMALIES DETECTED (3) ─────────────────────────────────────────
  🔴 [CRITICAL] 2024-01-10 — row_count
     Observed: 120000  |  Expected: 900000 – 1100000  |  Z-score: 4.82

  🟡 [WARNING] 2024-01-13 — null_rate
     Observed: 0.18  |  Expected: 0.001 – 0.009  |  Z-score: 3.21

── ROOT CAUSE ANALYSIS ──────────────────────────────────────────────
  • Row count drop: Upstream pipeline timeout — Airflow task failed silently
  • Null spike: Source system sent empty values for user_id field

── IMMEDIATE ACTIONS ────────────────────────────────────────────────
  1. Check Airflow DAG logs for failed tasks on 2024-01-10
  2. Re-run pipeline for affected date partition
  3. Compare schema versions — add null-handling fallback
```

---

## Anomaly Detection Logic

| Metric | Anomaly Threshold | Severity |
|---|---|---|
| Row count | Z-score > 4.0 | Critical |
| Null rate | Z-score > 2.5 | Warning/Critical |
| Latency | Z-score > 3.0 | Warning |
| Schema drift | Any > 0 | Warning |

---

## What This Demonstrates
- Statistical anomaly detection on real pipeline metrics
- LLM integration for intelligent root cause analysis
- Graceful fallback (rule-based) when LLM is unavailable
- Interactive Streamlit dashboard for non-technical stakeholders
- Natural language interface over operational data — a genuinely novel DE + AI pattern
