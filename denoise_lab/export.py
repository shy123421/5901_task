"""Export measured tables/figures and factual report notes, never invented results."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .common import read_json, atomic_json, digest, evaluation_code_hash
from .data import rgb, FixedNoise
from .experiment import load_protocol, model_config
from .train import complete_matches, run_identity


def csv_file(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, list(rows[0])); writer.writeheader(); writer.writerows(rows)


def panels(images, labels, path, columns=4, cell=(250, 220)):
    sheet = Image.new("RGB", (columns*cell[0], ((len(images)+columns-1)//columns)*(cell[1]+30)), "white")
    draw = ImageDraw.Draw(sheet)
    try: font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
    except OSError: font = ImageFont.load_default()
    for i, (im, label) in enumerate(zip(images, labels)):
        x, y = (i % columns)*cell[0], (i//columns)*(cell[1]+30)
        draw.text((x+4, y+4), label, font=font, fill="black")
        thumb = ImageOps.contain(im.convert("RGB"), cell)
        sheet.paste(thumb, (x+(cell[0]-thumb.width)//2, y+30+(cell[1]-thumb.height)//2))
    sheet.save(path)


def verify_test_result(record, name, cfg, manifest, p, protocol):
    """Reject mixed metrics or altered visual evidence before writing any exports."""
    method = name.lower() if name in ('NOISY', 'NLM') else 'model'
    expected = dict(protocol_sha256=protocol['protocol_sha256'], data_sha256=manifest['data_sha256'],
        synthetic=manifest['synthetic'], method=method, mode='oracle', datasets=['cbsd68', 'kodak24'],
        sigmas=cfg['test_sigmas'], repeats=cfg['noise_repeats'], crop=None, count=None, save_images=True,
        nlm_h=protocol['nlm_h'] if method == 'nlm' else None, edge_threshold=cfg['edge_threshold'],
        flat_threshold=cfg['flat_threshold'], metric_policy=protocol['metric_policy'],
        evaluation_code_sha256=evaluation_code_hash())
    identity = record['identity']
    if any(identity.get(key) != value for key, value in expected.items()):
        raise ValueError('Test result identity mismatch: '+name)
    checkpoint_sha = None
    if method == 'model':
        item = next(item for item in protocol['runs'] if item['name'] == name)
        directory = p['work_root']/'formal'/name
        training_identity = run_identity(model_config(cfg, item['label'], protocol['gradient_weight']), manifest, item['seed'])
        if not complete_matches(directory, training_identity):
            raise ValueError('Finish scheduled training before exporting: '+name)
        checkpoint_sha = read_json(directory/'complete.json')['final_sha256']
    if identity.get('checkpoint_sha256') != checkpoint_sha:
        raise ValueError('Test checkpoint mismatch: '+name)
    expected_files = {f"images/{dataset}/{row['id']}.png" for dataset in ('cbsd68', 'kodak24')
        for row in manifest['splits'][dataset]} if 25. in cfg['test_sigmas'] else set()
    if set(record.get('files', {})) != expected_files:
        raise ValueError('Evaluation render inventory is incomplete: '+name)
    folder = p['output_root']/'test'/name
    for relative, sha in record['files'].items():
        path = folder/relative
        if not path.is_file() or digest(path) != sha:
            raise ValueError('Evaluation render changed: '+str(path))


def export_results(cfg, manifest, p):
    protocol = load_protocol(cfg, manifest, p)
    folder = p["output_root"]/"exports"; folder.mkdir(parents=True, exist_ok=True)
    raw, input_hashes, per_image = {}, {}, []
    for name in ["NOISY", "NLM", *[r["name"] for r in protocol["runs"]]]:
        path = p["output_root"]/"test"/name/"metrics.json"
        record = read_json(path)
        verify_test_result(record, name, cfg, manifest, p, protocol)
        raw[name] = record; input_hashes[str(path)] = digest(path)
        per_image.extend(dict(run=name, **row) for row in record["per_image"])
    groups = {}
    for name, result in raw.items():
        label = name.split("_seed")[0]
        for row in result["means"]:
            groups.setdefault((label, row["dataset"], row["sigma"]), []).append(row)
    rows = []
    for (label, dataset, sigma), values in sorted(groups.items()):
        row = dict(method=label, dataset=dataset, sigma=sigma, training_runs=len(values), images=values[0]["images"])
        for key in ("psnr", "ssim", "edge_mae", "flat_std", "flat_bias"):
            numbers = [value[key] for value in values if value[key] is not None]
            row[key] = float(np.mean(numbers)) if numbers else None
            row[key+"_seed_std"] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else None
        rows.append(row)
    csv_file(folder/"summary.csv", rows); csv_file(folder/"per_image.csv", per_image)
    atomic_json(folder/"summary.json", dict(synthetic=manifest["synthetic"], rows=rows, protocol_sha256=protocol["protocol_sha256"]))
    # Import plotting after selecting a writable cache, no GUI backend.
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(p["output_root"]/".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for item in protocol["runs"]:
        if item["seed"] != cfg["seeds"][0]: continue
        with (p["work_root"]/"formal"/item["name"]/"loss.csv").open(encoding="utf-8") as stream:
            log = list(csv.DictReader(stream))
        axes[0].plot([int(r["step"]) for r in log], [float(r["pixel_mse"]) for r in log], label=item["label"], alpha=.8)
        validation = [r for r in log if r["validation_psnr"]]
        axes[1].plot([int(r["step"]) for r in validation], [float(r["validation_psnr"]) for r in validation], label=item["label"])
    axes[0].set_ylabel("Common pixel MSE (not total weighted loss)"); axes[0].set_yscale("log")
    axes[1].set_ylabel("Monitor validation PSNR (dB)")
    for axis in axes: axis.set_xlabel("Update step"); axis.grid(alpha=.2); axis.legend()
    fig.tight_layout(); fig.savefig(folder/"loss.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for axis, dataset in zip(axes, ("cbsd68", "kodak24")):
        for label in ("NOISY", "NLM", "A", "B", "C", "D"):
            subset = sorted((r for r in rows if r["method"] == label and r["dataset"] == dataset), key=lambda r: r["sigma"])
            axis.plot([r["sigma"] for r in subset], [r["psnr"] for r in subset], "o-", label=label)
        axis.set(title=dataset, xlabel="AWGN sigma (0-255 units)", ylabel="Mean RGB PSNR (dB)"); axis.grid(alpha=.2); axis.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(folder/"ablation.png", dpi=170); plt.close(fig)
    first = cfg["seeds"][0]; selections = {}; paired = []
    for dataset in ("cbsd68", "kodak24"):
        a = {r["image_id"]: r for r in raw[f"A_seed{first}"]["per_image"] if r["dataset"] == dataset and r["sigma"] == 25.}
        d = {r["image_id"]: r for r in raw[f"D_seed{first}"]["per_image"] if r["dataset"] == dataset and r["sigma"] == 25.}
        if not a: continue
        differences = np.array([d[key]["psnr"]-a[key]["psnr"] for key in sorted(a)])
        boot = np.random.default_rng(2026).choice(differences, (2000, len(differences)), replace=True).mean(1)
        paired.append(dict(dataset=dataset, sigma=25., training_seed=first, images=len(a), mean_delta=float(differences.mean()),
                           paired_image_bootstrap_95ci=np.percentile(boot, [2.5, 97.5]).tolist(),
                           note="Uncertainty across images for one paired training seed, not training-seed uncertainty"))
        worst = min(a, key=lambda key: (d[key]["psnr"]-a[key]["psnr"], key))
        chosen = list(dict.fromkeys([sorted(a)[0], sorted(a)[len(a)//2], worst]))
        selections[dataset] = dict(rule="first ID, middle ID, largest D-A PSNR deterioration; one fixed central crop per image", ids=chosen, worst=worst)
        images, labels = [], []
        for key in chosen:
            row = next(r for r in manifest["splits"][dataset] if r["id"] == key)
            clean = rgb(p["data_root"]/row["path"])
            noisy, _ = FixedNoise(p["data_root"]).noisy(clean.astype(np.float32)/255., "test-full/"+dataset, key, 25., 0)
            image_set = [Image.fromarray(clean), Image.fromarray(np.round(noisy.clip(0, 1)*255).astype(np.uint8))]
            for label in ("A", "D"):
                with Image.open(p["output_root"]/"test"/f"{label}_seed{first}"/"images"/dataset/(key+".png")) as image:
                    image_set.append(image.copy())
            images.extend(image_set); labels.extend([key+" clean", "noisy sigma=25", "A baseline", "D modified"])
            w, h = image_set[0].size; size = min(128, w, h)
            box = ((w-size)//2, (h-size)//2, (w+size)//2, (h+size)//2)
            images.extend(im.crop(box) for im in image_set); labels.extend(["same center crop"]*4)
        panels(images, labels, folder/(dataset+"_comparison.png"))
    atomic_json(folder/"qualitative_selection.json", selections)
    atomic_json(folder/"paired_differences.json", paired)
    def fmt(value): return "N/A" if value is None else f"{value:.4f}"
    notes = ["# Measured experiment notes", "", "SYNTHETIC SMOKE FIXTURE - NOT COURSE RESULTS" if manifest["synthetic"] else "Final frozen-protocol results; no pretrained denoiser weights were used.",
        "", "| Method | Dataset | Sigma | Training seeds | PSNR | SSIM | Edge MAE |", "|---|---|---:|---:|---:|---:|---:|"]
    notes.extend(f"| {r['method']} | {r['dataset']} | {r['sigma']:g} | {r['training_runs']} | {fmt(r['psnr'])} | {fmt(r['ssim'])} | {fmt(r['edge_mae'])} |" for r in rows)
    notes.extend(["", "## Interpretation requirements", "",
        "A/B/C/D share the split, update budget and backbone initialization. A/C are blind; B/D use oracle noise sigma, so they receive extra information.",
        f"Gradient weight selected on validation only: {protocol['gradient_weight']}. Do not assume D wins; interpret decreases as well as increases.",
        "Seed standard deviations are in summary.csv; groups with one seed have no seed-variance estimate. Paired image bootstrap intervals are a separate source of uncertainty.",
        "PNG comparisons are quantized for display only; all reported metrics use floating-point predictions. Selected failures and fixed crops are recorded in qualitative_selection.json.",
        "Write qualitative observations after inspecting the figures. Discuss estimated-sigma robustness, synthetic/real-noise mismatch, texture and flat-region artifacts, and measured computational cost.",
        "Use the official CVPR template: exactly 7 pages of main text including figures, tables, abstract and member contributions; references excluded. Do not fabricate findings or author contributions.",
        "", "## Reproducibility", "", "Protocol: "+protocol["protocol_sha256"], "Data: "+manifest["data_sha256"]])
    (folder/"report_notes.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    atomic_json(folder/"provenance.json", dict(inputs=input_hashes, protocol_sha256=protocol["protocol_sha256"],
        files={path.name: digest(path) for path in folder.iterdir() if path.is_file() and path.name != "provenance.json"}))
    print("Measured exports: "+str(folder), flush=True)
