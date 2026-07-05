from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd
import requests

from evaluate_jieba_stanza import jieba_tokens, load_requested_split, stanza_parse
from run_official_ud_eval_stanza import (
    EVAL_URL,
    conllu_sentence,
    gold_conllu_sentence,
    parse_eval_output,
)


def ensure_eval_script(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(EVAL_URL, timeout=180)
    response.raise_for_status()
    path.write_text(response.text, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--work-dir", type=Path, default=Path("results/taslp/official_ud_eval_files"))
    parser.add_argument("--eval-script", type=Path, default=Path("tools/conll18_ud_eval.py"))
    parser.add_argument("--base-official", type=Path, default=Path("results/taslp/official_ud_eval_stanza_with_policy.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/official_ud_eval_stanza_with_jieba.csv"))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--jieba-hmm", action="store_true")
    args = parser.parse_args()

    import stanza

    eval_script = ensure_eval_script(args.eval_script)
    loaded = load_requested_split(args.data_dir, "test")
    pretok_nlp = stanza.Pipeline(
        "zh-hans",
        package="gsdsimp",
        processors="tokenize,pos,lemma,depparse",
        tokenize_pretokenized=True,
        verbose=False,
    )

    rows = []
    for dataset, items in loaded.items():
        print(f"writing official UD eval jieba files {dataset}: n={len(items)}", flush=True)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        gold_path = args.work_dir / f"{dataset}.gold.conllu"
        pred_path = args.work_dir / f"{dataset}.stanza_jieba.conllu"
        gold_buffer = [gold_conllu_sentence(item) for item in items]
        pred_buffer = []
        for start in range(0, len(items), args.batch_size):
            batch_items = items[start : start + args.batch_size]
            batch_tokens = [jieba_tokens(item.sentence, hmm=args.jieba_hmm) for item in batch_items]
            parsed = stanza_parse(pretok_nlp, batch_tokens)
            if len(parsed) != len(batch_items):
                parsed = [stanza_parse(pretok_nlp, [tokens])[0] for tokens in batch_tokens]
            for item, prediction in zip(batch_items, parsed):
                pred_buffer.append(conllu_sentence(item.sent_id, item.sentence, *prediction))
        gold_path.write_text("\n\n".join(gold_buffer) + "\n\n", encoding="utf-8")
        pred_path.write_text("\n\n".join(pred_buffer) + "\n\n", encoding="utf-8")
        proc = subprocess.run(
            [
                "C:\\Users\\HP\\.cache\\codex-runtimes\\codex-primary-runtime\\dependencies\\python\\python.exe",
                str(eval_script),
                "-v",
                str(gold_path),
                str(pred_path),
            ],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        rows.append(
            {
                "dataset": dataset,
                "system": "jieba",
                "returncode": proc.returncode,
                "stderr": proc.stderr.strip(),
                **parse_eval_output(proc.stdout),
            }
        )
        if proc.returncode != 0:
            print(f"official eval failed {dataset} jieba: {proc.stderr}", flush=True)

    base = pd.read_csv(args.base_official) if args.base_official.exists() else pd.DataFrame()
    out = pd.concat([base, pd.DataFrame(rows)], ignore_index=True)
    if not out.empty:
        route_rows = []
        for dataset in out["dataset"].dropna().unique():
            source_system = "jieba" if dataset == "UD_Chinese-CFL" else "count_drift_policy"
            match = out[(out["dataset"] == dataset) & (out["system"] == source_system)]
            if match.empty:
                continue
            row = match.iloc[0].copy()
            row["system"] = "three_way_count_band_policy"
            route_rows.append(row)
        if route_rows:
            out = pd.concat([out[out["system"] != "three_way_count_band_policy"], pd.DataFrame(route_rows)], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    if "las_f1" in out:
        print(out.pivot(index="dataset", columns="system", values="las_f1").round(2).to_string())
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
