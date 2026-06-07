"""
llm_data_monitor.py
AI-powered pipeline monitoring:
- Detects anomalies in pipeline metrics using statistical + LLM analysis
- Generates human-readable root cause reports via LLM
- Suggests fixes for schema drift and data quality issues
"""

import os
import json
import logging
import statistics
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")


# ── Pipeline Metrics Simulator ─────────────────────────────────────────────────

def generate_pipeline_metrics(days=30, inject_anomaly=True) -> pd.DataFrame:
    """
    Simulate daily pipeline health metrics.
    Optionally injects anomalies for demo purposes.
    """
    np.random.seed(42)
    dates = [datetime.now() - timedelta(days=i) for i in range(days, 0, -1)]
    base_rows = np.random.normal(1_000_000, 50_000, days).astype(int)
    base_nulls = np.random.uniform(0.001, 0.005, days)
    base_latency = np.random.normal(45, 5, days)
    base_schema_drift = np.zeros(days, dtype=int)

    if inject_anomaly:
        # Day 25: massive row drop (pipeline failure)
        base_rows[24] = 120_000
        # Day 28: null spike (upstream data issue)
        base_nulls[27] = 0.18
        # Day 29: latency spike
        base_latency[28] = 180.0
        # Day 30: schema drift
        base_schema_drift[29] = 3

    return pd.DataFrame({
        "date": dates,
        "row_count": base_rows,
        "null_rate": base_nulls.round(4),
        "avg_latency_seconds": base_latency.round(1),
        "schema_drift_columns": base_schema_drift,
        "pipeline_name": "ecommerce_events_pipeline",
    })


# ── Statistical Anomaly Detection ─────────────────────────────────────────────

def detect_anomalies(metrics_df: pd.DataFrame) -> list[dict]:
    """
    Z-score based anomaly detection on key metrics.
    Returns list of detected anomalies with severity.
    """
    anomalies = []
    numeric_cols = ["row_count", "null_rate", "avg_latency_seconds", "schema_drift_columns"]

    for col in numeric_cols:
        values = metrics_df[col].values
        mean = np.mean(values)
        std = np.std(values) if np.std(values) > 0 else 1e-10
        z_scores = np.abs((values - mean) / std)

        for i, (z, val) in enumerate(zip(z_scores, values)):
            if z > 2.5:
                row = metrics_df.iloc[i]
                severity = "critical" if z > 4.0 else "warning"
                anomalies.append({
                    "date": str(row["date"].date()),
                    "metric": col,
                    "observed_value": round(float(val), 4),
                    "expected_range": f"{mean - 2*std:.2f} – {mean + 2*std:.2f}",
                    "z_score": round(float(z), 2),
                    "severity": severity,
                    "pipeline": row["pipeline_name"],
                })

    logger.info("Detected %d anomalies", len(anomalies))
    return anomalies


# ── LLM Analysis ───────────────────────────────────────────────────────────────

def analyze_with_llm(anomalies: list[dict], recent_metrics: dict) -> dict:
    """
    Send anomalies to GPT-4 for root cause analysis and remediation suggestions.
    Falls back to rule-based analysis if OpenAI key not set.
    """
    if not OPENAI_API_KEY:
        logger.warning("OPENAI_API_KEY not set. Using rule-based fallback analysis.")
        return _rule_based_analysis(anomalies, recent_metrics)

    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_API_KEY)

        prompt = f"""
You are a senior data engineering expert analyzing pipeline health issues.

Pipeline: {recent_metrics.get('pipeline_name', 'unknown')}
Analysis Date: {datetime.now().strftime('%Y-%m-%d')}

Detected Anomalies:
{json.dumps(anomalies, indent=2)}

Recent 7-day Metrics Summary:
{json.dumps(recent_metrics, indent=2)}

Please provide:
1. ROOT CAUSE ANALYSIS: What likely caused each anomaly?
2. BUSINESS IMPACT: How does this affect downstream consumers (dashboards, ML models)?
3. IMMEDIATE ACTIONS: Step-by-step remediation for each issue
4. PREVENTION: What monitoring rules or pipeline changes would prevent recurrence?

Be specific and technical. Format your response as JSON with keys:
root_cause_analysis, business_impact, immediate_actions, prevention_recommendations
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=1500,
        )
        raw = response.choices[0].message.content.strip()
        # Strip markdown code blocks if present
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:-1])
        return json.loads(raw)

    except Exception as e:
        logger.error("LLM call failed: %s. Using fallback.", e)
        return _rule_based_analysis(anomalies, recent_metrics)


def _rule_based_analysis(anomalies: list[dict], recent_metrics: dict) -> dict:
    """Fallback: rule-based root cause + remediation when LLM unavailable."""
    root_causes = []
    actions = []

    for a in anomalies:
        if a["metric"] == "row_count" and a["observed_value"] < a.get("expected_range", "").split("–")[0]:
            root_causes.append(f"Row count drop on {a['date']}: likely upstream source failure or pipeline timeout.")
            actions.append("1. Check Airflow DAG logs for failed tasks. 2. Verify source system availability. 3. Re-run pipeline for affected date.")
        elif a["metric"] == "null_rate":
            root_causes.append(f"Null spike on {a['date']}: upstream schema change or data source sending empty values.")
            actions.append("1. Compare schema versions for affected date. 2. Check source system changelog. 3. Add null-handling fallback in transformation layer.")
        elif a["metric"] == "avg_latency_seconds":
            root_causes.append(f"Latency spike on {a['date']}: cluster resource contention or Spark shuffle overhead.")
            actions.append("1. Review Spark executor logs. 2. Check cluster CPU/memory utilization. 3. Increase shuffle partitions or add executors.")
        elif a["metric"] == "schema_drift_columns":
            root_causes.append(f"Schema drift on {a['date']}: {a['observed_value']} columns changed in source schema.")
            actions.append("1. Run schema comparison tool. 2. Update dbt models for new columns. 3. Alert downstream ML feature store owners.")

    return {
        "root_cause_analysis": root_causes or ["No critical root causes identified."],
        "business_impact": "Downstream dashboards, ML models, and A/B test pipelines may have stale or incorrect data.",
        "immediate_actions": actions or ["Monitor next pipeline run."],
        "prevention_recommendations": [
            "Add row count threshold alerts in Airflow (fail if < 80% of 7-day avg).",
            "Implement schema registry with compatibility checks before pipeline runs.",
            "Add null rate SLA alerts (fail if > 1% for critical columns).",
            "Set up PagerDuty integration for critical anomalies.",
        ]
    }


# ── Report Generation ──────────────────────────────────────────────────────────

def generate_report(metrics_df, anomalies, analysis) -> str:
    """Generate a plain-text pipeline health report."""
    recent = metrics_df.tail(7)
    report = f"""
╔══════════════════════════════════════════════════════════════════╗
║           PIPELINE HEALTH REPORT — {datetime.now().strftime('%Y-%m-%d')}              ║
╚══════════════════════════════════════════════════════════════════╝

Pipeline: {metrics_df['pipeline_name'].iloc[0]}
Analysis Window: Last 30 days

── RECENT 7-DAY METRICS ──────────────────────────────────────────
Avg Row Count:      {recent['row_count'].mean():>12,.0f}
Avg Null Rate:      {recent['null_rate'].mean():>12.4f}
Avg Latency (s):    {recent['avg_latency_seconds'].mean():>12.1f}
Schema Drift Total: {recent['schema_drift_columns'].sum():>12}

── ANOMALIES DETECTED ({len(anomalies)}) ─────────────────────────
"""
    for a in anomalies:
        icon = "🔴" if a["severity"] == "critical" else "🟡"
        report += f"""
  {icon} [{a['severity'].upper()}] {a['date']} — {a['metric']}
     Observed: {a['observed_value']}  |  Expected: {a['expected_range']}  |  Z-score: {a['z_score']}
"""

    report += f"""
── ROOT CAUSE ANALYSIS ───────────────────────────────────────────
{chr(10).join(f'  • {r}' for r in analysis.get('root_cause_analysis', []))}

── BUSINESS IMPACT ───────────────────────────────────────────────
  {analysis.get('business_impact', 'N/A')}

── IMMEDIATE ACTIONS ─────────────────────────────────────────────
{chr(10).join(f'  {i+1}. {a}' for i, a in enumerate(analysis.get('immediate_actions', [])))}

── PREVENTION RECOMMENDATIONS ────────────────────────────────────
{chr(10).join(f'  • {r}' for r in analysis.get('prevention_recommendations', []))}

Generated by: LLM Data Quality Monitor | {datetime.now().isoformat()}
"""
    return report


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    logger.info("Starting LLM pipeline monitor...")

    # Generate/load metrics
    metrics_df = generate_pipeline_metrics(days=30, inject_anomaly=True)
    logger.info("Loaded %d days of pipeline metrics", len(metrics_df))

    # Detect anomalies
    anomalies = detect_anomalies(metrics_df)

    if not anomalies:
        logger.info("No anomalies detected. Pipeline is healthy.")
        return

    # Recent metrics summary for LLM context
    recent_summary = {
        "pipeline_name": metrics_df["pipeline_name"].iloc[0],
        "avg_row_count_7d": int(metrics_df.tail(7)["row_count"].mean()),
        "avg_null_rate_7d": float(metrics_df.tail(7)["null_rate"].mean()),
        "avg_latency_7d": float(metrics_df.tail(7)["avg_latency_seconds"].mean()),
        "anomaly_count": len(anomalies),
        "critical_count": sum(1 for a in anomalies if a["severity"] == "critical"),
    }

    # LLM analysis
    analysis = analyze_with_llm(anomalies, recent_summary)

    # Generate report
    report = generate_report(metrics_df, anomalies, analysis)
    print(report)

    # Save report
    report_path = f"/tmp/pipeline_health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(report_path, "w") as f:
        f.write(report)
    logger.info("Report saved to %s", report_path)


if __name__ == "__main__":
    main()
