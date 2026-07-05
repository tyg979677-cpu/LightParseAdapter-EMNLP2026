"""Measure the latency of the boundary probe and of report regeneration.

Replaces the previously hard-coded efficiency numbers: the demo report and
paper Table 3 must cite this script's measured output.

Output: demo_outputs/efficiency_measured.csv with columns
    operation, mean_ms, p95_ms, n, machine_note

Run from the package root:
    python scripts/benchmark_boundary_probe.py
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from ud_boundary_tokenization.experiment import DATASETS, parse_conllu  # noqa: E402
from ud_boundary_tokenization.routing_engine import TokenRoutingEngine  # noqa: E402


def load_sentences(data_dir: Path, limit: int) -> list[str]:
    sentences: list[str] = []
    for cfg in DATASETS:
        for filename in cfg["files"].values():
            path = data_dir / cfg["repo"].replace("/", "__") / filename
            if not path.exists():
                continue
            for item in parse_conllu(path.read_text(encoding="utf-8")):
                sentences.append(item["sentence"])
                if len(sentences) >= limit:
                    return sentences
    if not sentences:
        raise SystemExit(f"no sentences found under {data_dir}")
    return sentences


def time_probe(engine: TokenRoutingEngine, sentences: list[str], source: str) -> tuple[float, float]:
    # warm-up (jieba dictionary load etc.)
    for sentence in sentences[:20]:
        engine.candidate_tokens(sentence, source)
    timings_ms: list[float] = []
    for sentence in sentences:
        start = time.perf_counter()
        raw = engine.candidate_tokens(sentence, "character")
        cand = engine.candidate_tokens(sentence, source)
        _ = len(raw) - len(cand)
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    timings_ms.sort()
    mean_ms = statistics.fmean(timings_ms)
    p95_ms = timings_ms[int(0.95 * len(timings_ms)) - 1]
    return mean_ms, p95_ms


def time_report_regeneration(runs: int) -> float:
    durations: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        subprocess.run(
            [sys.executable, "scripts/generate_demo_report.py", "--root", ".", "--output-dir", "demo_outputs"],
            cwd=PACKAGE_ROOT,
            check=True,
            capture_output=True,
        )
        durations.append(time.perf_counter() - start)
    return statistics.fmean(durations)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PACKAGE_ROOT / "data" / "ud")
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "demo_outputs" / "efficiency_measured.csv")
    parser.add_argument("--sentences", type=int, default=1000)
    parser.add_argument("--report-runs", type=int, default=3)
    parser.add_argument("--skip-report", action="store_true", help="skip timing report regeneration")
    args = parser.parse_args()

    sentences = load_sentences(args.data_dir, args.sentences)
    engine = TokenRoutingEngine(package_root=PACKAGE_ROOT)
    machine_note = f"{platform.platform()} / Python {platform.python_version()}"

    rows = []
    sources = ["lexicon"]
    if engine.available_sources().get("jieba"):
        sources.append("jieba")
    if engine.available_sources().get("logreg"):
        sources.append("logreg")
    for source in sources:
        mean_ms, p95_ms = time_probe(engine, sentences, source)
        rows.append(
            {
                "operation": f"boundary_probe[{source}]",
                "mean_ms": f"{mean_ms:.4f}",
                "p95_ms": f"{p95_ms:.4f}",
                "n": len(sentences),
                "machine_note": machine_note,
            }
        )
        print(f"boundary_probe[{source}]: mean {mean_ms:.4f} ms, p95 {p95_ms:.4f} ms over {len(sentences)} sentences")

    if not args.skip_report:
        report_seconds = time_report_regeneration(args.report_runs)
        rows.append(
            {
                "operation": "report_regeneration",
                "mean_ms": f"{report_seconds * 1000.0:.1f}",
                "p95_ms": "",
                "n": args.report_runs,
                "machine_note": machine_note,
            }
        )
        print(f"report_regeneration: mean {report_seconds:.3f} s over {args.report_runs} runs")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["operation", "mean_ms", "p95_ms", "n", "machine_note"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
