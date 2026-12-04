# Local verification, December 3, 2026

Checks completed against the implementation copied to `C:\5901\5901_task`:

- 17 regression tests passed, including exact CPU checkpoint continuation, disjoint source images, fixed floating-point noise, FiLM initialization, CUDA RNG isolation, matching Sobel definitions and tiled/full inference.
- Complete synthetic CPU pipeline passed: preparation, validation-only selection, protocol freeze, A/B/C/D training, final metrics, noise-condition sensitivity, CSV/PNG/report-note exports. Synthetic checks use a 5-layer/8-channel network and 6 formal iterations, not the research budget.
- Default-size 17-layer/64-channel conditional network trained with CUDA AMP for 12 iterations on an **NVIDIA GeForce MX450** (batch 2, 32x32 patches). Interrupted after iteration 6, resumed to 12, and every final model state tensor equaled uninterrupted training. No AMP updates were skipped in this check.
- Local test runtime: Windows, Python 3.10.11, PyTorch 2.4.1+cu118. Target setup installs PyTorch 2.5.1 wheels; GitHub Actions covers Windows/Linux with Python 3.10/3.12 and torch 2.5.1 CPU. The Actions configuration is included, but its remote outcome is not asserted by this local record.
- PowerShell launchers passed syntax parsing. A real pinned CBSD68 RGB file was downloaded and verified against its Git blob hash. DIV2K train/validation archive URLs responded successfully to HEAD requests.

No full DIV2K training or RTX 4060 performance measurement was performed for these software checks. Run the actual experiment on the intended laptop before claiming restoration quality or writing final scientific conclusions. Data, synthetic outputs, checkpoints and virtual environments are not part of the Git commit.

## Report workflow verification, December 4, 2026

- All 29 regression tests passed (17 existing experiment checks plus 12 report checks). The report-only CLI was also run with torch imports blocked, proving that a source-only initial draft does not need the training environment.
- The full synthetic CPU smoke pipeline now includes generation of the initial LaTeX draft after the measured exports.
- Both a source-only draft and a clearly marked synthetic-results draft compiled with the pinned official CVPR style to 7 main-content pages plus 1 reference page. Every rendered page was visually checked; no overfull/underfull boxes or undefined references were reported.
- Tests reject altered metric/export evidence, retain negative results, preserve manually edited sections/analysis notes, handle copied result paths, protect the official style and retain sources when compilation fails.
- Reporting does not change the content fingerprint of training modules. Group names, IDs, contributions and qualitative conclusions remain review items until actual authors provide them.

## Logic review corrections, December 4, 2026

- Reproduced five failing regressions before the fixes: unbalanced economy-mode ablation, changed prediction image, missing render inventory, wrong checkpoint and mismatched dataset identity.
- Factorial ablation tables now use only training seeds common to A/B/C/D. Main result tables still summarize every scheduled seed. Regression cases demonstrate that an apparent positive group-mean difference can coexist with a negative difference for the paired seed, and that full mode retains all shared seeds.
- Export now checks model checkpoint hashes, complete training identities, frozen test settings, data identities and all expected prediction PNG hashes before writing tables or figures.
- All 35 regression tests passed, including exact CPU checkpoint resume and the source-only report without torch. A fresh full synthetic CPU smoke passed from preparation through report generation.
- The updated synthetic report compiled with seven body pages and no overfull boxes. Training modules and evaluation modules are byte-identical to the previous revision, so these reporting/export fixes do not require retraining or reevaluation of intact results. Formal RTX 4060 training quality and speed are still to be measured on the target laptop.
