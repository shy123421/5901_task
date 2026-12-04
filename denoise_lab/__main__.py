import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def smoke(project, output, device):
    """Exercise download-independent data -> selection -> train -> test -> exports."""
    from .common import read_json, atomic_json, paths
    from .data import synthetic_dataset, prepare
    from .experiment import select_settings, freeze_protocol, train_all, evaluate_all
    from .export import export_results
    from .report import build_report
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()): raise ValueError("Choose an empty --output for the synthetic smoke fixture")
    config = read_json(project/"configs/project.json")
    config.update(data_root=str(output/"data"), work_root=str(output/"runs"), output_root=str(output/"results"),
        steps=6, pilot_steps=3, patch_size=16, cache_patch_size=20, patches_per_image=2,
        depth=5, channels=8, film_layers=[2, 3], batch_size=2, validation_crop=24,
        monitor_images=1, selection_images=1, validate_every=3, checkpoint_every=3, log_every=1,
        seeds=[42], lambda_candidates=[.01], test_sigmas=[25.], noise_repeats=1,
        nlm_selection_images=1, nlm_h_multipliers=[.8], amp=False)
    atomic_json(output/"smoke_config.json", config)
    p = paths(config, project); synthetic_dataset(p["data_root"])
    manifest = prepare(p["data_root"], config, synthetic=True)
    select_settings(config, manifest, p, device); freeze_protocol(config, manifest, p)
    train_all(config, manifest, p, device); evaluate_all(config, manifest, p, device, robustness=True)
    export_results(config, manifest, p)
    build_report(project, config, p)
    atomic_json(output/"SMOKE_PASSED.json", dict(synthetic=True, not_course_results=True))
    print("Synthetic pipeline smoke passed. These are not research results.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="RGB image denoising: auditable DnCNN 2x2 experiment")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/project.json"))
    parser.add_argument("--device", default="auto")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("doctor")
    down = commands.add_parser("download"); down.add_argument("--dataset", choices=("all", "train", "val", "cbsd68", "kodak24"), default="all")
    commands.add_parser("prepare")
    sm = commands.add_parser("smoke"); sm.add_argument("--output", type=Path, default=Path("smoke_output"))
    commands.add_parser("select"); commands.add_parser("freeze"); commands.add_parser("train")
    ev = commands.add_parser("evaluate"); ev.add_argument("--robustness", action="store_true")
    commands.add_parser("export"); commands.add_parser("benchmark")
    report = commands.add_parser("report", help="Generate an editable initial CVPR LaTeX draft; no training required")
    report.add_argument("--report-config", type=Path, default=Path("configs/report.json"))
    report.add_argument("--output", type=Path)
    report.add_argument("--compile", dest="compile_pdf", action="store_true")
    report.add_argument("--compiler", type=Path)
    all_ = commands.add_parser("all"); all_.add_argument("--download", action="store_true"); all_.add_argument("--robustness", action="store_true")
    all_.add_argument("--report-config", type=Path, default=Path("configs/report.json"))
    all_.add_argument("--compile-report", action="store_true")
    all_.add_argument("--compiler", type=Path)
    den = commands.add_parser("denoise")
    den.add_argument("--run", type=Path, required=True); den.add_argument("--input", type=Path, required=True)
    den.add_argument("--output", type=Path, required=True); den.add_argument("--sigma", type=float)
    args = parser.parse_args()
    from .common import load_config, paths, resolve_device, environment, atomic_json
    project = args.project.resolve()
    config_path = (project/args.config).resolve()
    cfg = load_config(config_path); p = paths(cfg, project)
    if args.action == "report":
        from .report import build_report
        build_report(project, cfg, p, team_path=project/args.report_config,
            output=(project/args.output) if args.output else None, compile_pdf=args.compile_pdf, compiler=args.compiler)
        return 0
    device = resolve_device(args.device)
    if args.action == "doctor":
        import torch
        from .model import make_model
        from .experiment import model_config
        model = make_model(model_config(cfg, "D", .01), 42).to(device)
        image = torch.zeros((1, 3, 32, 32), device=device)
        model(image, 25.).mean().backward()
        print(json.dumps(environment(device), indent=2)); print("Forward/backward OK; no custom C++/CUDA compilation.")
        return
    if args.action == "smoke": return smoke(project, args.output, device)
    if args.action == "denoise":
        import numpy as np
        from PIL import Image
        from .train import load_trained
        from .evaluate import predict
        from .metrics import estimate_sigma
        with Image.open(args.input) as image: noisy = np.asarray(image.convert("RGB"), dtype=np.float32)/255.
        model, record = load_trained(args.run, device)
        sigma = args.sigma if args.sigma is not None else min(50., max(0., estimate_sigma(noisy)))
        if not __import__("math").isfinite(sigma) or sigma < 0: raise ValueError("Invalid sigma")
        if args.output.exists(): raise ValueError("Output exists; choose another filename")
        restored = predict(model, noisy, sigma, device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.round(restored.clip(0, 1)*255).astype(np.uint8)).save(args.output)
        atomic_json(args.output.with_suffix(".json"), dict(sigma=sigma, sigma_source="explicit" if args.sigma is not None else "Haar MAD clipped to [0,50]",
            model_sha256=record["final_sha256"], note="Real-image demonstration only; no clean target or claimed benchmark score"))
        return
    if args.action == "download" or (args.action == "all" and args.download):
        from .download import download_datasets
        download_datasets(project, p["data_root"], getattr(args, "dataset", "all"))
        if args.action == "download": return
    from .data import prepare, load_manifest
    if args.action in ("prepare", "all"):
        manifest = prepare(p["data_root"], cfg)
        if args.action == "prepare": return
    else: manifest = load_manifest(p["data_root"])
    from .experiment import select_settings, freeze_protocol, train_all, evaluate_all, benchmark_all
    from .export import export_results
    if args.action in ("select", "all"):
        if select_settings(cfg, manifest, p, device) is None: return 130
    if args.action in ("freeze", "all"): freeze_protocol(cfg, manifest, p)
    if args.action in ("train", "all"):
        if not train_all(cfg, manifest, p, device): return 130
    if args.action in ("evaluate", "all"): evaluate_all(cfg, manifest, p, device, args.robustness)
    if args.action in ("export", "all"): export_results(cfg, manifest, p)
    if args.action in ("benchmark", "all"): benchmark_all(cfg, manifest, p, device)
    if args.action == "all":
        from .report import build_report
        build_report(project, cfg, p, team_path=project/args.report_config, compile_pdf=args.compile_report, compiler=args.compiler)


if __name__ == "__main__":
    try: sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print("Stopped: "+str(error)+"\nExisting results retained. See README for resume / new-workspace instructions.", file=sys.stderr)
        sys.exit(1)
