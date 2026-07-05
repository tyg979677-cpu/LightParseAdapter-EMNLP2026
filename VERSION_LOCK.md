# Version Lock and External Resources

This file records the software and resource assumptions needed to interpret the reproduction package. Exact local parser-model caches are not bundled in the compact review archive.

## Minimal Verification Environment

The quick verification path uses only lightweight Python dependencies:

```text
pandas >= 2.1
numpy >= 1.26, < 2
scikit-learn >= 1.4
matplotlib >= 3.8
Pillow >= 10.0
openpyxl >= 3.1
```

Install with:

```bash
pip install -r requirements_minimal.txt
```

## Data

The experiments use Universal Dependencies v2.18 Chinese treebanks:

- `UD_Chinese-CFL`
- `UD_Chinese-GSD`
- `UD_Chinese-GSDSimp`
- `UD_Chinese-HK`
- `UD_Chinese-PUD`

If the bundled `data/ud/` directory is removed for licensing or archive-size reasons, retrieve the same UD release from the official Universal Dependencies repository and preserve the same treebank names.

## Parser Packages

Full reruns require parser-specific packages and their model downloads:

- Stanza for the main raw/adapted/gold-pretokenized experiments.
- HanLP for parser-interface diagnostic experiments.
- Trankit for parser-interface diagnostic experiments.
- PyTorch is required for the BiLSTM boundary-adapter rerun.

The cached result files in `results/taslp/` are the authoritative artifacts for quick review verification. Full reruns may differ slightly if parser packages, model checkpoints, tokenizers, or UD releases change.

## Official Evaluation

Official CoNLL-style LAS F1 is computed from CoNLL-U files under:

```text
results/taslp/official_ud_eval_files/
```

and summarized in:

```text
results/taslp/official_ud_eval_stanza_with_policy.csv
```

Use the official UD evaluation script matching the CoNLL shared-task scorer when regenerating these values.

## Reporting Convention

- `raw` means the parser consumes raw text through its native tokenizer.
- `adapted` or `joint` means the parser consumes externally supplied boundary-adapted tokens.
- `routed` means the reported route selects between raw and adapted paths according to the documented policy.
- `gold pretok` means the parser consumes gold treebank tokens and is used only as an upper-bound diagnostic.

