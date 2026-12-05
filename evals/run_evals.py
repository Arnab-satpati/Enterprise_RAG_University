"""
Headless evaluation runner.

Loads the golden dataset, calls the deployed FastAPI /query endpoint for each sample,
runs guardrails tests, optionally runs RAGAS metrics, and writes a JSON report plus a
markdown summary.

Usage:
    python -m evals.run_evals
    python -m evals.run_evals --metrics --fail-under

Environment:
    BACKEND_URL   Base URL of the API (default http://localhost:8000)
    RAG_API_KEY   Bearer token for the API (optional locally)
    RUN_METRICS   Set to 1 to run RAGAS metrics without the --metrics flag
"""

import argparse
import asyncio
import json
import os
import sys

import logfire

# Allow running from repo root without package installation.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"), service_name="evals")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS_PATH = os.path.join(BASE_DIR, "EVAL_THRESHOLDS.json")
REPORT_PATH = os.path.join(BASE_DIR, "report.json")
SUMMARY_PATH = os.path.join(os.path.dirname(BASE_DIR), "EVAL_SUMMARY.md")


def _print_progress(i: int, total: int, label: str, item: str):
    pct = int((i / total) * 100) if total else 0
    print(f"[{pct:3d}%] {label}: {item[:80]}")


def _load_thresholds() -> dict:
    if not os.path.exists(THRESHOLDS_PATH):
        return {}
    with open(THRESHOLDS_PATH) as f:
        return json.load(f)


def _run_metrics(report: dict) -> dict:
    """Run RAGAS metrics and return per-metric averages."""
    from evals.metrics import run_all_metrics

    results = asyncio.run(run_all_metrics(report))
    averages = {}
    for name, df in results.items():
        if name in df.columns:
            averages[name] = round(float(df[name].mean()), 3)
    return averages


def _score_table(scores: dict, thresholds: dict) -> str:
    lines = ["| Metric | Score | Floor | Status |", "|---|---:|---:|---|"]
    for name, floor in thresholds.items():
        if name not in scores:
            continue
        status = "pass" if scores[name] >= floor else "FAIL"
        lines.append(f"| {name} | {scores[name]:.3f} | {floor:.2f} | {status} |")
    return "\n".join(lines)


def _write_summary(scores: dict, thresholds: dict, failures: list[tuple[str, float, float]]) -> None:
    from datetime import datetime, timezone

    backend = os.getenv("BACKEND_URL", "http://localhost:8000")
    lines = [
        "# Evaluation Summary",
        "",
        f"- Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        f"- Backend: {backend}",
        f"- Result: {'FAIL' if failures else 'PASS'}",
        "",
        _score_table(scores, thresholds),
        "",
    ]
    if failures:
        lines.append("## Threshold failures")
        lines.append("")
        for name, score, floor in failures:
            lines.append(f"- **{name}**: {score:.3f} < {floor:.2f}")
        lines.append("")
    with open(SUMMARY_PATH, "w") as f:
        f.write("\n".join(lines))


def main(fail_under: bool = False, with_metrics: bool = False) -> int:
    """Run the full live eval suite and return a process exit code."""
    from evals.guardrails_eval import compute_guardrails_metrics, run_guardrails_eval
    from evals.pipeline import load_golden_dataset, run_pipeline

    golden = load_golden_dataset()

    print("🚀 Running live RAG pipeline...")
    enriched = run_pipeline(
        golden,
        progress_callback=lambda i, total, question, stage, response="": _print_progress(i, total, stage, question),
    )

    print("🛡️ Running guardrails tests...")
    guardrails_results = run_guardrails_eval(
        enriched["guardrails_samples"],
        progress_callback=lambda i, total, input_text: _print_progress(i, total, "guardrails", input_text),
    )
    guardrails_metrics = compute_guardrails_metrics(guardrails_results)

    report = {
        "rag_samples": enriched["rag_samples"],
        "guardrails_results": guardrails_results,
        "guardrails_metrics": guardrails_metrics,
    }

    scores = {
        "guardrail_accuracy": guardrails_metrics["accuracy"],
        "guardrail_recall": guardrails_metrics["recall"],
        "guardrail_precision": guardrails_metrics["precision"],
    }

    if with_metrics:
        print("🧪 Running RAGAS metrics...")
        metrics = _run_metrics(report)
        report["metrics"] = metrics
        scores.update(metrics)

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2)

    thresholds = _load_thresholds()
    failures = [
        (name, scores[name], floor) for name, floor in thresholds.items() if name in scores and scores[name] < floor
    ]
    _write_summary(scores, thresholds, failures)

    print(f"\n✅ Report saved to {REPORT_PATH}")
    print(f"📝 Summary saved to {SUMMARY_PATH}")
    print(
        f"🛡️ Guardrails — correct: {guardrails_metrics['correct']}/{guardrails_metrics['total']}, "
        f"precision: {guardrails_metrics['precision']}, recall: {guardrails_metrics['recall']}, "
        f"accuracy: {guardrails_metrics['accuracy']}"
    )
    if with_metrics:
        for name, score in report["metrics"].items():
            print(f"🧪 {name}: {score}")

    if failures:
        print("\n❌ Threshold failures:")
        for name, score, floor in failures:
            print(f"  - {name}: {score:.3f} < {floor:.2f}")
        if fail_under:
            return 1
    else:
        print("\n✅ All measured metrics meet their floors.")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run live RAG evals against the deployed API.")
    parser.add_argument("--fail-under", action="store_true", help="Exit non-zero on threshold breach.")
    parser.add_argument("--metrics", action="store_true", help="Run RAGAS metrics (needs ragas + judge key).")
    args = parser.parse_args()

    run_metrics = args.metrics or os.getenv("RUN_METRICS", "").lower() in {"1", "true", "yes"}
    sys.exit(main(fail_under=args.fail_under, with_metrics=run_metrics))
