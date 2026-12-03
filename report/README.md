# Final course report

The course requires **7 pages of main content** in the official CVPR two-column author kit; references are excluded. Include the title, every member's name and student ID, and actual contributions. Deadline in the supplied requirement document: **December 20, 2026**. The attached guidelines explicitly require one report per group; follow your course platform for additional uploads.

Get the official template from https://github.com/cvpr-org/author-kit . Retain its font sizes and margins. This repository deliberately does not generate a completed paper before real experiments exist.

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
