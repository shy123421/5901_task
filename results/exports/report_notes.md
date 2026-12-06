# Measured experiment notes

Final frozen-protocol results; no pretrained denoiser weights were used.

| Method | Dataset | Sigma | Training seeds | PSNR | SSIM | Edge MAE |
|---|---|---:|---:|---:|---:|---:|
| A | cbsd68 | 15 | 3 | 33.3449 | 0.9203 | 0.0117 |
| A | cbsd68 | 25 | 3 | 30.6761 | 0.8675 | 0.0177 |
| A | cbsd68 | 50 | 3 | 27.1601 | 0.7489 | 0.0306 |
| A | kodak24 | 15 | 3 | 33.9406 | 0.9101 | 0.0116 |
| A | kodak24 | 25 | 3 | 31.4191 | 0.8594 | 0.0173 |
| A | kodak24 | 50 | 3 | 27.9358 | 0.7440 | 0.0297 |
| B | cbsd68 | 15 | 1 | 33.5948 | 0.9245 | 0.0114 |
| B | cbsd68 | 25 | 1 | 30.9157 | 0.8748 | 0.0172 |
| B | cbsd68 | 50 | 1 | 27.5400 | 0.7700 | 0.0299 |
| B | kodak24 | 15 | 1 | 34.2706 | 0.9160 | 0.0112 |
| B | kodak24 | 25 | 1 | 31.7387 | 0.8688 | 0.0167 |
| B | kodak24 | 50 | 1 | 28.4179 | 0.7705 | 0.0287 |
| C | cbsd68 | 15 | 1 | 33.3875 | 0.9218 | 0.0117 |
| C | cbsd68 | 25 | 1 | 30.7085 | 0.8706 | 0.0177 |
| C | cbsd68 | 50 | 1 | 27.2432 | 0.7585 | 0.0309 |
| C | kodak24 | 15 | 1 | 33.9583 | 0.9111 | 0.0117 |
| C | kodak24 | 25 | 1 | 31.4402 | 0.8625 | 0.0173 |
| C | kodak24 | 50 | 1 | 28.0336 | 0.7565 | 0.0301 |
| D | cbsd68 | 15 | 3 | 33.5701 | 0.9240 | 0.0114 |
| D | cbsd68 | 25 | 3 | 30.8753 | 0.8734 | 0.0172 |
| D | cbsd68 | 50 | 3 | 27.4694 | 0.7668 | 0.0301 |
| D | kodak24 | 15 | 3 | 34.2384 | 0.9153 | 0.0112 |
| D | kodak24 | 25 | 3 | 31.6892 | 0.8675 | 0.0167 |
| D | kodak24 | 50 | 3 | 28.3378 | 0.7678 | 0.0289 |
| NLM | cbsd68 | 15 | 1 | 30.5211 | 0.8695 | 0.0172 |
| NLM | cbsd68 | 25 | 1 | 28.3835 | 0.7938 | 0.0265 |
| NLM | cbsd68 | 50 | 1 | 25.5085 | 0.6484 | 0.0448 |
| NLM | kodak24 | 15 | 1 | 31.5986 | 0.8661 | 0.0163 |
| NLM | kodak24 | 25 | 1 | 29.4293 | 0.7949 | 0.0250 |
| NLM | kodak24 | 50 | 1 | 26.3854 | 0.6592 | 0.0437 |
| NOISY | cbsd68 | 15 | 1 | 24.8362 | 0.5729 | 0.0199 |
| NOISY | cbsd68 | 25 | 1 | 20.5342 | 0.3945 | 0.0329 |
| NOISY | cbsd68 | 50 | 1 | 14.9961 | 0.1994 | 0.0625 |
| NOISY | kodak24 | 15 | 1 | 24.7557 | 0.5181 | 0.0199 |
| NOISY | kodak24 | 25 | 1 | 20.4342 | 0.3398 | 0.0328 |
| NOISY | kodak24 | 50 | 1 | 14.8635 | 0.1635 | 0.0624 |

## Interpretation requirements

A/B/C/D share the split, update budget and backbone initialization. A/C are blind; B/D use oracle noise sigma, so they receive extra information.
Gradient weight selected on validation only: 0.05. Do not assume D wins; interpret decreases as well as increases.
Seed standard deviations are in summary.csv; groups with one seed have no seed-variance estimate. Paired image bootstrap intervals are a separate source of uncertainty.
PNG comparisons are quantized for display only; all reported metrics use floating-point predictions. Selected failures and fixed crops are recorded in qualitative_selection.json.
Write qualitative observations after inspecting the figures. Discuss estimated-sigma robustness, synthetic/real-noise mismatch, texture and flat-region artifacts, and measured computational cost.
Use the official CVPR template: exactly 7 pages of main text including figures, tables, abstract and member contributions; references excluded. Do not fabricate findings or author contributions.

## Reproducibility

Protocol: e6a79eff17177e36b0d22f8af762b54aea65a74c805b95871f3e527ad71f3b99
Data: dd2cb48ba5aa9ad73846a6f14090f183b516551b2bccfc992c765d395f6fb40d
