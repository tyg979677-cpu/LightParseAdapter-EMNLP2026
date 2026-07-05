from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stanza-timing", type=Path, default=Path("results/taslp/stanza_timing.csv"))
    parser.add_argument("--hanlp-timing", type=Path, default=Path("results/taslp/hanlp_boundary_adaptive_sentence_level_timing.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/efficiency_summary.csv"))
    args = parser.parse_args()

    rows = []
    if args.hanlp_timing.exists():
        hanlp = pd.read_csv(args.hanlp_timing)
        total_sent = float(hanlp["batch_size"].sum())
        rows.append(
            {
                "parser": "HanLP",
                "raw_seconds_per_sentence": float(hanlp["raw_seconds"].sum() / total_sent),
                "adapted_seconds_per_sentence": float(hanlp["joint_pretok_seconds"].sum() / total_sent),
                "gold_seconds_per_sentence": float(hanlp["gold_pretok_seconds"].sum() / total_sent),
                "adapted_vs_raw_ratio": float(hanlp["joint_pretok_seconds"].sum() / hanlp["raw_seconds"].sum()),
                "sentences": int(total_sent),
            }
        )
    if args.stanza_timing.exists():
        stanza = pd.read_csv(args.stanza_timing)
        total_sent = float(stanza["sentences"].sum())
        rows.append(
            {
                "parser": "Stanza",
                "raw_seconds_per_sentence": float(stanza["raw_seconds"].sum() / total_sent),
                "adapted_seconds_per_sentence": float(stanza["joint_seconds"].sum() / total_sent),
                "gold_seconds_per_sentence": float(stanza["gold_seconds"].sum() / total_sent) if "gold_seconds" in stanza else None,
                "adapted_vs_raw_ratio": float(stanza["joint_seconds"].sum() / stanza["raw_seconds"].sum()),
                "sentences": int(total_sent),
            }
        )
    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
