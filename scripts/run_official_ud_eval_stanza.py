from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd

from ud_boundary_tokenization.experiment import predict_tokens, train_setting
from ud_boundary_tokenization.parsing_data import ParsedSentence, as_boundary_items, load_syntax_treebanks


EVAL_URL = "https://universaldependencies.org/conll18/conll18_ud_eval.py"


def ensure_eval_script(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-L", "--fail", "-s", EVAL_URL, "-o", str(path)], check=True)
    return path


def stanza_raw(nlp, sentence: str) -> tuple[list[str], list[int], list[str]]:
    doc = nlp(sentence)
    tokens: list[str] = []
    heads: list[int] = []
    rels: list[str] = []
    offset = 0
    for sent in doc.sentences:
        for word in sent.words:
            tokens.append(word.text)
            heads.append(0 if word.head == 0 else word.head + offset)
            rels.append(word.deprel)
        offset += len(sent.words)
    return tokens, heads, rels


def stanza_pretok(nlp, tokens_in: list[str]) -> tuple[list[str], list[int], list[str]]:
    doc = nlp([tokens_in])
    tokens: list[str] = []
    heads: list[int] = []
    rels: list[str] = []
    offset = 0
    for sent in doc.sentences:
        for word in sent.words:
            tokens.append(word.text)
            heads.append(0 if word.head == 0 else word.head + offset)
            rels.append(word.deprel)
        offset += len(sent.words)
    return tokens, heads, rels


def conllu_sentence(sent_id: str, text: str, tokens: list[str], heads: list[int], rels: list[str]) -> str:
    lines = [f"# sent_id = {sent_id}", f"# text = {text}"]
    for idx, (token, head, rel) in enumerate(zip(tokens, heads, rels), start=1):
        lines.append(f"{idx}\t{token}\t_\t_\t_\t_\t{head}\t{rel}\t_\t_")
    return "\n".join(lines)


def gold_conllu_sentence(item: ParsedSentence) -> str:
    lines = [f"# sent_id = {item.sent_id}", f"# text = {item.sentence}"]
    for idx, (token, upos, head, rel) in enumerate(zip(item.tokens, item.upos, item.heads, item.deprels), start=1):
        lines.append(f"{idx}\t{token}\t_\t{upos}\t_\t_\t{head}\t{rel}\t_\t_")
    return "\n".join(lines)


def write_files_for_dataset(raw_nlp, pretok_nlp, items: list[ParsedSentence], boundary_model, lexicon, threshold, out_dir: Path, dataset: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "gold_ref": out_dir / f"{dataset}.gold.conllu",
        "raw": out_dir / f"{dataset}.stanza_raw.conllu",
        "adapted_joint": out_dir / f"{dataset}.stanza_adapted_joint.conllu",
        "gold_tokenized_upper_bound": out_dir / f"{dataset}.stanza_gold_tokens.conllu",
    }
    buffers = {key: [] for key in paths}
    for item in items:
        buffers["gold_ref"].append(gold_conllu_sentence(item))
        raw = stanza_raw(raw_nlp, item.sentence)
        buffers["raw"].append(conllu_sentence(item.sent_id, item.sentence, *raw))
        adapted_tokens = predict_tokens(item.sentence, boundary_model, lexicon, threshold)
        adapted = stanza_pretok(pretok_nlp, adapted_tokens)
        buffers["adapted_joint"].append(conllu_sentence(item.sent_id, item.sentence, *adapted))
        gold_tok = stanza_pretok(pretok_nlp, item.tokens)
        buffers["gold_tokenized_upper_bound"].append(conllu_sentence(item.sent_id, item.sentence, *gold_tok))
    for key, path in paths.items():
        path.write_text("\n\n".join(buffers[key]) + "\n\n", encoding="utf-8")
    return paths


def parse_eval_output(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 5 or parts[0] in {"Metric", ""}:
            continue
        metric = parts[0].lower()
        try:
            out[f"{metric}_f1"] = float(parts[3])
            out[f"{metric}_aligned_accuracy"] = float(parts[4])
        except ValueError:
            continue
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ud"))
    parser.add_argument("--work-dir", type=Path, default=Path("results/taslp/official_ud_eval_files"))
    parser.add_argument("--eval-script", type=Path, default=Path("tools/conll18_ud_eval.py"))
    parser.add_argument("--output", type=Path, default=Path("results/taslp/official_ud_eval_stanza.csv"))
    parser.add_argument("--test-limit", type=int, default=0)
    args = parser.parse_args()

    import stanza

    eval_script = ensure_eval_script(args.eval_script)
    loaded = load_syntax_treebanks(args.data_dir)
    train_items = loaded["UD_Chinese-GSD"]["train"] + loaded["UD_Chinese-GSDSimp"]["train"]
    dev_items = loaded["UD_Chinese-GSD"]["dev"] + loaded["UD_Chinese-GSDSimp"]["dev"]
    boundary_model, lexicon, threshold, _ = train_setting("joint", as_boundary_items(train_items), as_boundary_items(dev_items))

    raw_nlp = stanza.Pipeline("zh-hans", package="gsdsimp", processors="tokenize,pos,lemma,depparse", tokenize_no_ssplit=True, verbose=False)
    pretok_nlp = stanza.Pipeline("zh-hans", package="gsdsimp", processors="tokenize,pos,lemma,depparse", tokenize_pretokenized=True, verbose=False)

    rows = []
    for dataset, splits in loaded.items():
        items = splits["test"]
        if args.test_limit:
            items = items[: args.test_limit]
        print(f"writing official UD eval files {dataset}: n={len(items)}", flush=True)
        paths = write_files_for_dataset(raw_nlp, pretok_nlp, items, boundary_model, lexicon, threshold, args.work_dir, dataset)
        for system in ["raw", "adapted_joint", "gold_tokenized_upper_bound"]:
            proc = subprocess.run(
                ["python3", str(eval_script), "-v", str(paths["gold_ref"]), str(paths[system])],
                check=False,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            metrics = parse_eval_output(proc.stdout)
            rows.append(
                {
                    "dataset": dataset,
                    "system": system,
                    "returncode": proc.returncode,
                    "stderr": proc.stderr.strip(),
                    **metrics,
                }
            )
            if proc.returncode != 0:
                print(f"official eval failed {dataset} {system}: {proc.stderr}", flush=True)

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    if "las_f1" in out:
        print(out.pivot(index="dataset", columns="system", values="las_f1").round(2).to_string())
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
