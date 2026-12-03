# Local verification, December 3, 2026

Checks completed against the implementation copied to `C:\5901\5901_task`:

- 17 regression tests passed, including exact CPU checkpoint continuation, disjoint source images, fixed floating-point noise, FiLM initialization, CUDA RNG isolation, matching Sobel definitions and tiled/full inference.
- Complete synthetic CPU pipeline passed: preparation, validation-only selection, protocol freeze, A/B/C/D training, final metrics, noise-condition sensitivity, CSV/PNG/report-note exports. Synthetic checks use a 5-layer/8-channel network and 6 formal iterations, not the research budget.
- Default-size 17-layer/64-channel conditional network trained with CUDA AMP for 12 iterations on an **NVIDIA GeForce MX450** (batch 2, 32x32 patches). Interrupted after iteration 6, resumed to 12, and every final model state tensor equaled uninterrupted training. No AMP updates were skipped in this check.
- Local test runtime: Windows, Python 3.10.11, PyTorch 2.4.1+cu118. Target setup installs PyTorch 2.5.1 wheels; GitHub Actions covers Windows/Linux with Python 3.10/3.12 and torch 2.5.1 CPU. The Actions configuration is included, but its remote outcome is not asserted by this local record.
- PowerShell launchers passed syntax parsing. A real pinned CBSD68 RGB file was downloaded and verified against its Git blob hash. DIV2K train/validation archive URLs responded successfully to HEAD requests.

No full DIV2K training or RTX 4060 performance measurement was performed for these software checks. Run the actual experiment on the intended laptop before claiming restoration quality or writing final scientific conclusions. Data, synthetic outputs, checkpoints and virtual environments are not part of the Git commit.
