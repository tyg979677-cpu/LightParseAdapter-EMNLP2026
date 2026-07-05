# Parser-Tokenizer-Treebank Compatibility Demo Report

This report is generated from cached experiment outputs. It is intended for a system-demonstration submission where reviewers need a quick, reproducible view of the adaptive tokenization interface rather than a full parser-model rerun.

## What the Interface Demonstrates

- It compares a parser's native raw-text path with fixed pretokenized parser-interface candidates.
- It applies simple unsupervised routes based on treebank-level token-count drift.
- It reports span-based parsing scores, official UD scores, route decisions, and parser-interface diagnostics.
- It treats Jieba, HanLP, Trankit, and BiLSTM as compatibility stress tests, not as universal parser or tokenizer rankings.

## Main Stanza Result

| Treebank | Raw | S+LogReg | S+Jieba | 2-way | 3-way | Gold |
| --- | --- | --- | --- | --- | --- | --- |
| UD_Chinese-CFL | 0.3544 | 0.3456 | 0.3799 | 0.3544 | 0.3799 | 0.5341 |
| UD_Chinese-GSD | 0.5264 | 0.6360 | 0.3143 | 0.6360 | 0.6360 | 0.8201 |
| UD_Chinese-GSDSimp | 0.7464 | 0.6460 | 0.5371 | 0.7464 | 0.7464 | 0.8276 |
| UD_Chinese-HK | 0.3080 | 0.4089 | 0.2826 | 0.4089 | 0.4089 | 0.5684 |
| UD_Chinese-PUD | 0.3651 | 0.4433 | 0.1949 | 0.4433 | 0.4433 | 0.5891 |
| MACRO_TREEBANK | 0.4601 | 0.4960 | 0.3418 | 0.5178 | 0.5229 | 0.6678 |

Macro Span-LAS increases from 0.4601 under raw parsing to 0.5178 under the two-way route and 0.5229 under the three-way count-band route. Blind Stanza+Jieba is 0.3418, showing why the system treats external segmenters as candidates rather than default replacements. The gold-pretokenized diagnostic upper bound is 0.6678.

## Official UD LAS F1

| Treebank | Raw | S+LogReg | S+Jieba | 2-way | 3-way | Gold |
| --- | --- | --- | --- | --- | --- | --- |
| UD_Chinese-CFL | 35.18 | 33.65 | 38.91 | 35.18 | 38.91 | 52.41 |
| UD_Chinese-GSD | 48.96 | 58.29 | 26.05 | 58.29 | 58.29 | 79.94 |
| UD_Chinese-GSDSimp | 72.50 | 59.36 | 53.22 | 72.50 | 72.50 | 81.07 |
| UD_Chinese-HK | 28.50 | 38.16 | 22.40 | 38.16 | 38.16 | 54.80 |
| UD_Chinese-PUD | 36.10 | 43.10 | 17.70 | 43.10 | 43.10 | 60.56 |
| MACRO_TREEBANK | 44.25 | 46.51 | 31.66 | 49.45 | 50.19 | 65.76 |

## System Efficiency

| Operation | Cost | Online role |
| --- | ---: | --- |
| Boundary probe | 0.056 ms/sentence mean; 0.105 p95 | yes |
| Report regeneration | 4.06 s mean | offline |
| Parser scoring | cached artifacts | no private-text parsing |

Provenance: measured by scripts/benchmark_boundary_probe.py.

## Leave-One-Treebank-Out Routing Decisions

| Treebank | Threshold | Mean raw-minus-adapted tokens | Selected path | Raw | Adapted | LOTO routed |
| --- | --- | --- | --- | --- | --- | --- |
| UD_Chinese-CFL | -2.5000 | -1.1353 | adapted | 0.3544 | 0.3456 | 0.3456 |
| UD_Chinese-GSD | -1.0000 | -0.6780 | adapted | 0.5264 | 0.6360 | 0.6360 |
| UD_Chinese-GSDSimp | -1.0000 | -2.6760 | raw | 0.7464 | 0.6460 | 0.7464 |
| UD_Chinese-HK | -1.0000 | 0.1046 | adapted | 0.3080 | 0.4089 | 0.4089 |
| UD_Chinese-PUD | -1.0000 | -0.2480 | adapted | 0.3651 | 0.4433 | 0.4433 |

## Parser-Interface Diagnostics

| Condition | Native parser | Fixed candidate | Routed policy | Gold upper | Interpretation |
| --- | --- | --- | --- | --- | --- |
| Stanza+LogReg | 0.4601 | 0.4960 | 0.5178 | 0.6678 | Positive case: routing keeps useful adaptation and avoids unsafe blind adaptation. |
| Stanza+Jieba | 0.4601 | 0.3418 | 0.5229 | 0.6678 | Stress test: Jieba is useful only when admitted by a parser-aware route. |
| Stanza+BiLSTM | 0.4601 | 0.4860 | 0.4860 | 0.6678 | Better boundary modeling does not guarantee higher parsing utility. |
| HanLP diagnostic | 0.3801 | 0.2367 | 0.3230 | 0.3294 | Negative case: external boundaries can conflict with the parser interface. |
| Trankit diagnostic | 0.5158 | 0.4395 | 0.5131 | 0.5996 | Near-neutral routed case: routing avoids most blind-adaptation loss. |

## Routing Signal Correlations

| Scope | Signal | Pearson with LAS gain | Spearman with LAS gain |
| --- | --- | --- | --- |
| sentence_pool | raw_minus_adapted_tokens | 0.2926 | 0.3494 |
| sentence_pool | raw_adapted_boundary_f1 | -0.2431 | -0.2525 |
| treebank_macro | raw_minus_adapted_tokens | 0.9337 | 0.7000 |
| treebank_macro | raw_adapted_boundary_f1 | -0.8727 | -0.9000 |

## Jieba Boundary-Probe Examples

Jieba is included as a user-facing boundary hypothesis in the Custom Probe. These rows are tokenization diagnostics over fixed general, medical, patent, and classical-style examples. The reduction and overlap columns describe boundary changes relative to character-level tokenization; they are not parsing-quality scores. Parser-level Jieba evidence is reported separately as Stanza+Jieba in the main result table.

| Case | Boundary source | Token count | Token-count reduction vs character | Boundary overlap vs character | Boundary mismatch vs character |
| --- | --- | --- | --- | --- | --- |
| general_nlp | Character baseline | 10 | 0 | 1.0000 | 0.0000 |
| general_nlp | Lexicon adapter | 4 | 6 | 0.3333 | 0.6667 |
| general_nlp | Jieba segmenter | 5 | 5 | 0.4444 | 0.5556 |
| medical_term | Character baseline | 13 | 0 | 1.0000 | 0.0000 |
| medical_term | Lexicon adapter | 8 | 5 | 0.5833 | 0.4167 |
| medical_term | Jieba segmenter | 9 | 4 | 0.6667 | 0.3333 |
| patent_term | Character baseline | 16 | 0 | 1.0000 | 0.0000 |
| patent_term | Lexicon adapter | 11 | 5 | 0.6667 | 0.3333 |
| patent_term | Jieba segmenter | 7 | 9 | 0.4000 | 0.6000 |
| classical_style | Character baseline | 11 | 0 | 1.0000 | 0.0000 |
| classical_style | Lexicon adapter | 11 | 0 | 1.0000 | 0.0000 |
| classical_style | Jieba segmenter | 11 | 0 | 1.0000 | 0.0000 |

## Safe Interpretation

The toolkit should not be presented as a general SOTA dependency parser. Its contribution is a compact diagnostic interface for showing when tokenizer-treebank mismatch affects raw-text Chinese UD parsing and when external boundary control is likely to help or hurt.

## Generated Figures

- `figures\main_stanza_span_las.png`
- `figures\parser_interface_diagnostics.png`
- `figures\jieba_probe_examples.png`
