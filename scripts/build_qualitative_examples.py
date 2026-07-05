from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ud_boundary_tokenization.experiment import predict_tokens, train_setting
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks


def stanza_raw_tokens(nlp, sentence: str) -> list[str]:
    doc = nlp(sentence)
    return [word.text for sent in doc.sentences for word in sent.words]


def train_joint_boundary_model(loaded):
    train_items = loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"]
    dev_items = loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"]
    model, lexicon, threshold, _ = train_setting("joint", as_boundary_items(train_items), as_boundary_items(dev_items))
    return model, lexicon, threshold


def pick_rows(df: pd.DataFrame, per_dataset: int) -> pd.DataFrame:
    picks = []
    df = df.copy()
    df["joint_delta"] = df["joint_hybrid_span_las"] - df["raw_span_las"]
    for dataset, group in df.groupby("dataset"):
        positive = group.sort_values("joint_delta", ascending=False).head(per_dataset)
        negative = group.sort_values("joint_delta", ascending=True).head(1)
        selected = pd.concat([positive, negative]).drop_duplicates(["dataset", "index"])
        picks.append(selected)
    return pd.concat(picks, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentence-level", type=Path, default=Path("results/taslp/stanza_taslp_sentence_level_with_gold.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--output-csv", type=Path, default=Path("results/taslp/qualitative_examples.csv"))
    parser.add_argument("--output-md", type=Path, default=Path("docs/taslp_qualitative_examples.md"))
    parser.add_argument("--per-dataset", type=int, default=2)
    args = parser.parse_args()

    import stanza

    loaded = load_syntax_treebanks(args.data_dir)
    model, lexicon, threshold = train_joint_boundary_model(loaded)
    raw_nlp = stanza.Pipeline("zh-hans", package="gsdsimp", processors="tokenize,pos,lemma,depparse", tokenize_no_ssplit=True, verbose=False)

    df = pd.read_csv(args.sentence_level)
    selected = pick_rows(df, args.per_dataset)
    rows = []
    for _, row in selected.iterrows():
        dataset = row["dataset"]
        item: ParsedSentence = loaded[dataset]["test"][int(row["index"])]
        raw_tokens = stanza_raw_tokens(raw_nlp, item.sentence)
        adapted_tokens = predict_tokens(item.sentence, model, lexicon, threshold)
        rows.append(
            {
                "dataset": dataset,
                "index": int(row["index"]),
                "sent_id": item.sent_id,
                "sentence": item.sentence,
                "gold_tokens": " / ".join(item.tokens),
                "raw_tokens": " / ".join(raw_tokens),
                "adapted_tokens": " / ".join(adapted_tokens),
                "raw_las": float(row["raw_span_las"]),
                "adapted_las": float(row["joint_hybrid_span_las"]),
                "delta": float(row["joint_hybrid_span_las"] - row["raw_span_las"]),
                "policy_mode": row.get("selected_mode", ""),
            }
        )

    out = pd.DataFrame(rows).sort_values(["dataset", "delta"], ascending=[True, False])
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False, encoding="utf-8-sig")

    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# TASLP Qualitative Examples", ""]
    for record in out.to_dict("records"):
        lines.extend(
            [
                f"## {record['dataset']} / {record['sent_id']}",
                "",
                f"- Sentence: {record['sentence']}",
                f"- Gold tokens: `{record['gold_tokens']}`",
                f"- Raw tokens: `{record['raw_tokens']}`",
                f"- Adapted tokens: `{record['adapted_tokens']}`",
                f"- LAS: raw={record['raw_las']:.4f}, adapted={record['adapted_las']:.4f}, delta={record['delta']:+.4f}",
                "",
            ]
        )
    args.output_md.write_text("\n".join(lines), encoding="utf-8")
    print(out[["dataset", "sent_id", "raw_las", "adapted_las", "delta"]].to_string(index=False))
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_md}")


if __name__ == "__main__":
    main()
