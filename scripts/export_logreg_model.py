"""Train and serialize the LogReg boundary adapter used by the demo probe.

The classifier is trained on the gold tokenization of the five packaged
Chinese UD test treebanks. This is safe for the demo's BYOC (bring your own
corpus) use case: user text is out-of-sample by construction, and the demo
never evaluates parsing quality on these treebanks with this model — parser
evidence comes from the cached experiment artifacts.

Output: demo_outputs/logreg_boundary_model.joblib
Bundle keys: model (sklearn Pipeline), lexicon (list[str]), threshold (float),
             training_sentences (int), boundary_f1_insample (float).

Run from the package root:
    python scripts/export_logreg_model.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from ud_boundary_tokenization.experiment import (  # noqa: E402
    DATASETS,
    build_lexicon_from_items,
    parse_conllu,
    predict_tokens,
    segmentation_metric,
    train_boundary_classifier,
)


def load_packaged_items(data_dir: Path) -> list[dict]:
    items: list[dict] = []
    for cfg in DATASETS:
        for split, filename in cfg["files"].items():
            path = data_dir / cfg["repo"].replace("/", "__") / filename
            if not path.exists():
                print(f"skip missing split: {path}")
                continue
            items.extend(parse_conllu(path.read_text(encoding="utf-8")))
    if not items:
        raise SystemExit(f"no conllu data found under {data_dir}")
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PACKAGE_ROOT / "data" / "ud")
    parser.add_argument("--output", type=Path, default=PACKAGE_ROOT / "demo_outputs" / "logreg_boundary_model.joblib")
    parser.add_argument("--threshold", type=float, default=0.5, help="boundary probability threshold")
    parser.add_argument("--max-eval", type=int, default=300, help="sentences for the in-sample sanity check")
    args = parser.parse_args()

    items = load_packaged_items(args.data_dir)
    print(f"training sentences: {len(items)}")

    lexicon = build_lexicon_from_items(items)
    model = train_boundary_classifier(items, lexicon)

    f1_values = []
    for item in items[: args.max_eval]:
        pred = predict_tokens(item["sentence"], model, lexicon, args.threshold)
        f1_values.append(segmentation_metric(pred, item["gold_tokens"])["boundary_f1"])
    boundary_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    print(f"in-sample boundary F1 (first {len(f1_values)} sentences): {boundary_f1:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "lexicon": sorted(lexicon),
            "threshold": args.threshold,
            "training_sentences": len(items),
            "boundary_f1_insample": boundary_f1,
        },
        args.output,
        compress=3,
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
