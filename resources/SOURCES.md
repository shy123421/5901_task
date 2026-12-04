# Sources and attribution

- Course scope: user-supplied `Group_Project_Requirements.docx`, suggested topic 09 (Image Denoising). This private course document is not redistributed in Git.
- DnCNN: K. Zhang et al., *Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising*, IEEE TIP, 2017. https://arxiv.org/abs/1608.03981 ; reference implementation https://github.com/cszn/DnCNN . This project's 17-layer RGB backbone is explicitly a project configuration, not an assertion that all paper color settings are reproduced.
- FFDNet: K. Zhang et al., *FFDNet: Toward a Fast and Flexible Solution for CNN based Image Denoising*, IEEE TIP, 2018. https://arxiv.org/abs/1710.04026 . Noise-level conditioning is prior work. Color benchmark files are downloaded from a fixed commit of https://github.com/cszn/FFDNet ; Git blob hashes are recorded in `datasets.json`.
- FiLM: E. Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI, 2018. https://arxiv.org/abs/1709.07871 . Channel-wise affine conditioning is prior work.
- DIV2K: E. Agustsson and R. Timofte, *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*, CVPR Workshops, 2017. Official data: https://data.vision.ee.ethz.ch/cvl/DIV2K/ . Only train HR (800) and valid HR (100) are used.
- Non-local means: A. Buades, B. Coll and J.-M. Morel, *A Non-Local Algorithm for Image Denoising*, CVPR, 2005. The auxiliary baseline uses `skimage.restoration.denoise_nl_means`.
- SSIM: Z. Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE TIP, 2004. Implementation: `skimage.metrics.structural_similarity`.

Group work implemented here: deterministic source-image splits and clean patch caching; condition modulation after BatchNorm; a clean-target Sobel loss; validation-only hyperparameter selection; a fixed-budget 2x2 ablation; persistent floating-point test noise; checkpoint resumption; measured exports and provenance checks. Report these as adaptations and implementation, not a new state-of-the-art claim.

The report generator bundles the unmodified official CVPR author-kit `cvpr.sty` at commit `7f4a6a18cf2f4b283560fb92aced3137af65bc9f`. Upstream notices, README and source URL are preserved in `report/templates/vendor/`. Source generation uses an editable draft plus verified generated measurements; it does not invent a finished paper or author contributions.

Dataset files, pretrained weights and third-party source repositories are not included in Git. Preserve upstream notices and check upstream dataset terms before using or redistributing images. Code and writing were assisted by OpenAI Codex; disclose this according to your course policy.
