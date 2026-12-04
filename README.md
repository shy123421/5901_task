# 5901 Task 09 — RGB Image Denoising

面向 **原生 Windows + RTX 4060 Laptop 8 GB** 的图像去噪课程项目：DnCNN 风格基线、噪声条件 FiLM、干净目标 Sobel 损失，以及可复现的 2×2 消融。代码不依赖 Visual Studio、nvcc 或自定义 CUDA/C++ 扩展。

这是可运行的实验代码，并包含**LaTeX 报告初稿生成**。它会填入真实结果；尚未完成的实验、作者和分析会明确标注。仓库不包含训练数据、训练权重或伪造的研究分数。第一次正式运行需要下载数据并训练。

## 最快运行

1. 安装 64 位 Python **3.10 或 3.11（推荐）**；3.12 也支持。安装 NVIDIA 驱动。
2. 双击 **`SETUP.bat`**：创建本项目自己的 `.venv`，使用二进制包安装 PyTorch 2.5.1 CUDA 11.8 和依赖，执行 GPU 前向/反向检查。已有可用的本项目环境会跳过安装。
3. 双击 **`SMOKE_TEST.bat`**：几秒到数分钟的小规模完整流程检查。它不需要下载数据，结果会标记为 synthetic，不能写进正式报告。
4. 双击 **`RUN_ALL.bat`**：下载数据、核验划分、短试验选 λ、冻结协议、训练四组、最终测试、稳健性检查、导出图表和生成 LaTeX 初稿。首次数据下载为数 GB，请预留约 **15–25 GB** 磁盘空间；缓存、不同工作区和保留的 ZIP 会额外占空间。

PyTorch 自带 CUDA 运行时，本机 `nvcc` 不参与编译。驱动必须支持所用 PyTorch 运行时；`doctor` 会实际检测。安装通用依赖默认使用清华 PyPI，PyTorch 默认使用官方 CUDA wheel 源：

```powershell
# 指定 Python 或下载源；源参数只用于安装。
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Python "C:\Python311\python.exe"
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -PipIndex https://pypi.org/simple
# 仅想在无 GPU 机器上检查代码：
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Cpu
```

完整 CPU 正式训练会慢很多。运行 smoke 不代表 30,000 步模型已训练，也不代表效果达标。耗时应先用 1,000 步诊断实测，不把 MX450 或 CPU 的时间写成 4060 成绩。

## 分阶段运行

在仓库根目录 PowerShell 中执行。全局参数必须放在子命令之前。

```powershell
.\.venv\Scripts\python.exe -m denoise_lab doctor
.\.venv\Scripts\python.exe -m denoise_lab download
.\.venv\Scripts\python.exe -m denoise_lab prepare
.\.venv\Scripts\python.exe -m denoise_lab select
.\.venv\Scripts\python.exe -m denoise_lab freeze
.\.venv\Scripts\python.exe -m denoise_lab train
.\.venv\Scripts\python.exe -m denoise_lab evaluate --robustness
.\.venv\Scripts\python.exe -m denoise_lab export
.\.venv\Scripts\python.exe -m denoise_lab benchmark
.\.venv\Scripts\python.exe -m denoise_lab report
```

已有正式数据时，避免进入下载步骤：

```powershell
.\.venv\Scripts\python.exe -m denoise_lab all --robustness
# 配置或设备选择示例：
.\.venv\Scripts\python.exe -m denoise_lab --config configs/my_project.json --device cuda train
# 再次做 smoke 必须给一个新空目录：
.\.venv\Scripts\python.exe -m denoise_lab --device cpu smoke --output smoke_output_2
```

`select` 使用验证集完成三个 C 组短训练（默认各 5,000 步），选择同一个非零 λ，随后 C、D 共用该值；NLM 的 h 倍率也只在验证集选取。`freeze` 保存不可变的完整协议；`train/evaluate/export` 均拒绝与冻结协议不一致的代码、配置或数据。四组正式模型从头训练，**主结果均取最后一步，无早停**。

默认经济模式共 **8 次正式训练**：A、D 各 3 个种子；B、C 各 1 个种子。另有 3 次选 λ 的短训练。将 `seed_policy` 改为 `full` 可做四组各 3 个种子，共 12 次；这必须在冻结协议之前决定。

报告主表使用各组全部训练种子的均值；**2×2 消融表只使用四组共有的训练种子**，经济模式默认是 seed 42，完整模式使用全部共有种子。这样不会把不同种子带来的差异误写成条件模块或梯度损失的作用。

配置中的步数是相同批次迭代预算。AMP 发生溢出时可能跳过优化器更新，因此 `loss.csv` 和 `runtime.json` 另记实际 `optimizer_updates`、`amp_skipped_steps` 与缩放值；比较时披露这些值，不把跳过的更新算成实际更新。若需严格相同的有效更新次数，在全部实验冻结前统一设置 `amp=false`。

## 四组实验与方法边界

| 组别 | 噪声条件 | 梯度损失 | 目的 |
|---|---|---|---|
| A | 无 | 无 | 自训练盲去噪基线 |
| B | 有 | 无 | A→B 测试条件信息 |
| C | 无 | 有 | A→C 测试梯度损失 |
| D | 有 | 有 | B→D、C→D 测试组合 |

- 17 层、64 通道的 RGB DnCNN 风格骨干，预测噪声残差后从输入减去。此为本项目配置，不宣称逐项复现原论文所有彩色配置。
- FiLM 位于第 6、12 层 BatchNorm 后，用 `sigma/255` 生成通道缩放和平移；最后一层零初始化。A/B/C/D 的公共骨干初值相同，条件模块不消耗公共采样或噪声 RNG。
- 损失为干净目标上的 MSE + λ × Sobel 梯度 L1；Sobel 系数除以 8，反射边界，RGB 与两个方向平均。
- B/D 主表使用**真实合成噪声 sigma**，比盲 A/C 多了信息。把这种差别写清楚，不能把主表当作所有模型均盲去噪。NLM 也使用已知 sigma。
- `--robustness` 检查 D 的 Haar MAD 估计 sigma（限制在训练 [0,50] 范围），以及真实 sigma 的 ±20% 偏差，单列结果。
- 不保证 D 全面提高。结果可能是边缘改善而 PSNR/平坦区退步，须如实分析。

## 数据与评估约定

`download` 使用 `resources/datasets.json` 中固定的数据源。CBSD68/Kodak24 固定 FFDNet 仓库提交与逐图 Git blob SHA-1，下载后核对；DIV2K 官方下载文件没有在本清单发布上游校验值，本地记录 SHA-256，并检查 ZIP CRC、图像数量和解码。支持 `.part` 文件断点下载，已验证的完整文件不会重下。

也可手动放入以下目录，再执行 `prepare`。只需要 HR 原图，不下载 DIV2K 低分辨率数据。

```text
.datasets/
  DIV2K_train_HR/     # 800 张 RGB 原图，仅训练
  DIV2K_valid_HR/     # 100 张 RGB 原图，仅验证/选设置
  CBSD68/            # 68 张彩色测试图，区别于灰度 BSD68
  Kodak24/           # 24 张彩色测试图
```

划分以原图为单位，检查文件哈希和解码像素重复后才生成训练块。训练块缓存只来自 train；验证固定中心 256×256（监控前 20 张、选 λ 前 100 张），测试按原始尺寸。训练默认 64×64、batch 16，噪声强度均匀采自 [0,50]。四组的更新步数、数据顺序、增强与噪声序列相同。

干净图归一化到 [0,1]，输入是 `clean + Normal(0,(sigma/255)^2)` 的 **float32，不裁剪、不量化**。测试 sigma=15/25/50、每张图各 3 份固定噪声，以内容寻址 `.npy` 保存并核对哈希。所有方法使用相同文件。

主指标为预测裁到 [0,1] 后的整幅 RGB PSNR/SSIM；另记录 raw PSNR。没有裁边或转 Y 通道。SSIM 固定 11×11 高斯窗、sigma=1.5、`use_sample_covariance=False`。边缘 MAE 与平坦区残差标准差/偏差的区域只由干净目标决定，阈值在 `project.json` 冻结。没有相应区域时记空值，并记录有效样本数，不伪造 0。完美 PSNR 为无穷时 JSON 用空值标识；普通模型输出不会借此得到虚假的有限上限。

平均顺序为“每图噪声重复→同一数据集所有图像→训练种子”；不要把不同数量的像素或噪声副本当成独立训练种子。单种子组的 seed std 为空；额外配对 bootstrap 区间只衡量图像差值的不确定性。公共论文若协议不同，不直接与其分数排名。

测试使用带 receptive-field halo 的分块推理，避免大图显存不足；核心区域拼接有回归测试核对整图结果。NLM 在 CPU 上处理相同浮点输入，不能把它的 CPU 时间与网络 GPU 时间混合后宣称纯算法提速。

## 结果在哪里

```text
runs/
  selection.json             # 验证集选择及其依据
  protocol.json              # 冻结的配置、代码和数据指纹
  pilots/C_lambda_*/         # 选参数短训练，不能冒充正式模型
  formal/A_seed42/           # 其它组/种子类似
    latest.pt                # 完整续训状态
    final.pt                 # 最后一步模型
    loss.csv                 # 像素误差、梯度项、验证指标、耗时
    environment.json
    runtime.json
    complete.json
results/
  test/{NOISY,NLM,A_seed42,...}/metrics.json
  robustness/
  benchmark.json             # 独立运行 benchmark 后生成
  exports/
    summary.csv              # 各组均值与训练种子 std
    per_image.csv
    summary.json
    loss.png                 # 画共同 MSE，而非不同定义的总损失
    ablation.png
    cbsd68_comparison.png
    kodak24_comparison.png
    paired_differences.json
    qualitative_selection.json
    report_notes.md          # 真实数字及分析提示
    provenance.json
  report/
    main.tex                 # CVPR LaTeX 初稿入口
    sections/                # 可人工编辑的正文，重建时保留
    generated/               # 实测表格与宏，重建时更新
    figures/
    references.tex
    analysis_notes.json      # 人工观察，重建时保留
    report_manifest.json     # 来源哈希、待审核项、实际页数
    report.pdf               # 仅在主动编译成功后生成
```

定性图使用 seed 列表第一项、sigma25 的同一噪声副本，展示原图/噪声图/A/D，以及同一中心裁剪。样例规则为第一个 ID、中间 ID、D 相对 A 退步最大的 ID，失败例不会被隐藏。选择记录会保留；写报告时可再增加预先说明的纹理类别，不只挑好看的图。

单独重跑 `export` 也会核对正式测试的模型检查点、数据与评估设置，并检查预测图片清单和文件哈希。图片被替换、缺失或来自别的模型时会停止，避免将混合证据写入报告。

`benchmark` 使用同一 512×512 RGB 图、batch1、FP32，预热20次、计时100次、CUDA同步后给中位数/P95和显存。其时间包含模型前向与同步，不含读盘和主机传输；再次运行保留相同协议的已有测量，不覆盖。`all` 在导出后也会执行此检查。

## 中途保存与恢复

按一次 **Ctrl+C**，脚本会完成当前步骤并保存，然后退出。再运行原命令会从 `latest.pt` 恢复优化器、AMP scaler、RNG 和准确采样位置；已完成且指纹一致的模型跳过。直接关窗口/断电只能恢复到最近的周期性检查点（默认 1,000 步），不能保证刚才那一步已保存。

如果存在 `RUNNING.lock`，先确认没有训练进程在使用该目录，再手动删除该锁。不要并发运行同一 `runs` 工作区。模型/原图/固定噪声/配置一旦变化，应新建实验：复制 `configs/project.json` 到 `configs/v2.json`，更改 `work_root` 与 `output_root` 后运行。改变数据时还要更换 `data_root`。不能强行继续旧检查点来伪装同一实验。

```powershell
# 对自己的照片做演示，不是正式有真值评估。
.\.venv\Scripts\python.exe -m denoise_lab denoise --run runs/formal/D_seed42 --input photo.png --output restored.png --sigma 25
# 省略 --sigma 则用 Haar MAD 估计；真实相机噪声不一定符合合成高斯假设。
```

## 测试与报告

**报告流程已经接入 `RUN_ALL.bat`。** 也可在还没训练时双击 `BUILD_REPORT.bat`，先生成完整的英文 LaTeX 框架。输出为 `results/report/main.tex`；没有结果的分数显示 `--`，不会凭空补数。先在 `configs/report.json` 填写全组 3–4 人的真实姓名、学号和贡献。该配置与冻结训练配置分开，修改作者不影响续训。

```powershell
# 只重建初稿，不重新训练，也不需要安装 LaTeX：
.\.venv\Scripts\python.exe -m denoise_lab report
# 已安装 Tectonic / TeX Live / MiKTeX 时编译为 PDF：
.\.venv\Scripts\python.exe -m denoise_lab report --compile
# 不在 PATH 时指定可执行文件：
.\.venv\Scripts\python.exe -m denoise_lab report --compile --compiler "C:\tools\tectonic.exe"
# 一键实验结束后同时编译：
.\RUN_ALL.bat -CompileReport
```

`main.tex`、`sections/*.tex`、`references.tex` 以及 `analysis_notes.json` 会保留人工修改；自动表格和图写入 `generated/`、`figures/`。默认不会安装或下载 LaTeX 编译器，可将整个报告目录上传 Overleaf。初始版按 7 页正文组织，参考文献另排；后续改字、改图后要查看编译记录中的实际页数。缺少的实测结果、定性解释和组员贡献必须审核补齐，不能把有占位标记的初稿直接提交。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m denoise_lab --device cpu smoke --output smoke_output_ci
```

测试覆盖初始化公平性、噪声一致性、原图泄漏、Sobel/指标一致性、整图/分块推理、检查点恢复、冻结协议和下载路径安全。GitHub Actions 配置 Windows/Linux、Python 3.10/3.12 的 CPU 回归与 smoke；远程 CI 结果以 GitHub 实际运行状态为准。

最终写作要求及引用见 [`report/README.md`](report/README.md)、[`resources/SOURCES.md`](resources/SOURCES.md)。公开代码和预训练资源须注明，小组应填写真实贡献。数据、权重、缓存、安装环境、真实实验结果默认在 `.gitignore` 中，不上传这些大文件；需要分享结果时另行选择导出物。
