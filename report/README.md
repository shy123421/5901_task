# Final course report

The course requires **7 pages of main content** in the official CVPR two-column author kit; references are excluded. Include the title, every member's name and student ID, and actual contributions. Deadline in the supplied requirement document: **December 20, 2026**. The attached guidelines explicitly require one report per group; follow your course platform for additional uploads.

An editable initial draft is now generated automatically after `all`, or separately with `python -m denoise_lab report`. It works before training; scores stay unavailable and the draft is clearly marked. The pinned official style is bundled under `templates/vendor/`; its source is https://github.com/cvpr-org/author-kit . Font sizes and margins are not changed.

## Generate and edit

1. Edit `configs/report.json` with the title and 3-4 actual member names, IDs and contributions. Keep this separate from the frozen training config.
2. Double-click `BUILD_REPORT.bat`, or run `python -m denoise_lab report`.
3. Open `results/report/main.tex` or upload the complete `results/report/` folder to Overleaf.
4. Edit `results/report/analysis_notes.json` for reviewed English observations, then rebuild. You can also directly edit `main.tex`, `sections/*.tex` and `references.tex`; these files are created once and preserved on rebuild.
5. `generated/*.tex` and `figures/` are refreshed from verified evidence; put manual prose outside those directories.

Optional local PDF: `python -m denoise_lab report --compile`. An installed Tectonic or pdfLaTeX is required only for PDF compilation; `--compiler C:\path\tectonic.exe` supplies an explicit compiler path. No compiler is downloaded automatically. `BUILD_REPORT.bat -CompileReport` provides the same option. Generation and compilation keep training data and checkpoints intact.

Source templates start with seven main-content pages and put references on the following page. Compilation records the actual main-content count in `report_manifest.json`; changes in prose, figures or result counts can alter it. An initial draft with placeholders is not a submission-ready paper. Missing authors, analysis and synthetic test data remain visible review items.

## What is populated

The draft fills configured architecture/training settings, dataset counts when recorded, measured PSNR/SSIM, the factorial ablation, training/runtime information, optional latency and sigma-robustness results, matched crops and 10 cited references. A decrease is reported as a decrease. Missing scores are `--`, not zeros or literature numbers. Cached export/metric hashes and protocol identities are checked before using results. Copied laptop paths are resolved to the current result directory.

Main tables retain every scheduled training seed. Factorial ablations use only seeds shared by A/B/C/D: the first seed in economy mode, all shared seeds in full mode. The ablation captions identify these seeds so unbalanced group means are not mistaken for matched comparisons. Export also verifies each test checkpoint, evaluation identity and prediction image inventory/hash before regenerating figures.

Rebuilding an initial draft does not rerun training or evaluation. Reporting has no dependency on torch for the source-only path and does not alter the training code fingerprint. A failed compilation keeps the TeX sources and clears the current PDF verification receipt, even if an older PDF remains present.

Use `results/exports/report_notes.md`, `summary.csv`, `per_image.csv`, `paired_differences.json`, `loss.png`, `ablation.png`, and the two matched comparison figures as evidence. Inspect the figures yourself and explain both improvements and failures. The automatic notes contain measurements and interpretation prompts, not invented conclusions.

Suggested 7-page allocation:

1. Abstract and introduction: 1 page.
2. Related work and problem formulation: 0.75 page.
3. Method and identified group adaptations: 1.25 pages.
4. Data, protocol, hardware and training setup: 1 page.
5. Main results, controlled ablation, qualitative failures and limitations: 2.5 pages.
6. Conclusion and actual member contributions: 0.5 page.

Required distinctions:

- A/C are blind; B/D receive oracle sigma in the main table. Report estimated-sigma sensitivity separately.
- Public DnCNN/FFDNet/FiLM ideas are sources, not inventions of this group.
- Different final parameter counts and measured runtimes must be disclosed.
- Economy mode has 3 seeds for A/D and 1 for B/C; do not give single-run groups fictitious standard deviations.
- Keep RGB/SSIM/clipping/border conventions explicit. Do not compare numbers with incompatible grayscale/Y-channel literature protocols.
- The main claim concerns synthetic iid Gaussian noise, not all real-camera noise.
- `SMOKE_PASSED.json` and synthetic runs are software checks, **never** course experiment results.
