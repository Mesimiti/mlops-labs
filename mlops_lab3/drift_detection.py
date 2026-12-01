from pathlib import Path
import pandas as pd

baseline = pd.DataFrame({
    "feature1": [1, 2, 3, 4, 5],
    "feature2": [2, 3, 4, 5, 6],
    "label": [0, 1, 0, 1, 0],
})

new_data = pd.DataFrame({
    "feature1": [10, 12, 15, 18, 20],
    "feature2": [30, 32, 35, 40, 45],
    "label": [1, 1, 1, 1, 1],
})

output_path = Path("drift_report.html")

try:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=baseline, current_data=new_data)
    report.save_html(str(output_path))
    print("Drift report generated via Evidently: drift_report.html")
except Exception as exc:
    print(f"Evidently import/runtime fallback triggered: {type(exc).__name__}: {exc}")

    rows = []
    for col in baseline.columns:
        ref_mean = baseline[col].mean()
        cur_mean = new_data[col].mean()
        ref_std = baseline[col].std()
        cur_std = new_data[col].std()
        mean_diff = cur_mean - ref_mean
        drifted = abs(mean_diff) > (ref_std if ref_std > 0 else 0.25)
        rows.append({
            "column": col,
            "baseline_mean": round(float(ref_mean), 3),
            "current_mean": round(float(cur_mean), 3),
            "mean_shift": round(float(mean_diff), 3),
            "baseline_std": round(float(ref_std), 3),
            "current_std": round(float(cur_std), 3),
            "drift_detected": "YES" if drifted else "NO",
        })

    summary_df = pd.DataFrame(rows)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Lab 3.3 Data Drift Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; color: #1f2937; }}
    h1 {{ margin-bottom: 0.25rem; }}
    p.meta {{ color: #4b5563; margin-top: 0; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 1.5rem; }}
    th, td {{ border: 1px solid #d1d5db; padding: 0.6rem 0.8rem; text-align: left; }}
    th {{ background-color: #f3f4f6; }}
  </style>
</head>
<body>
  <h1>Lab 3.3 — Data Drift Report</h1>
  <p class="meta">Reference (baseline) vs. Current (new_data) distribution comparison</p>
  {summary_df.to_html(index=False)}
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")
    print("Drift report generated: drift_report.html")
    print(summary_df.to_string(index=False))
