"""Frozen-protocol evaluation, full-resolution inference and robustness checks."""
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from .common import atomic_json, fingerprint, digest, read_json, evaluation_code_hash, environment
from .data import rgb, center_crop, FixedNoise
from .metrics import image_metrics, aggregate, estimate_sigma, METRIC_POLICY
from .train import load_trained


@torch.inference_mode()
def predict(model, noisy, sigma, device, tile=512):
    """Exact core stitching with receptive-field halo, no overlap averaging."""
    height, width = noisy.shape[:2]
    result = np.empty_like(noisy, dtype=np.float32)
    halo = len(model.convs)+2  # conservative receptive-field radius for 3x3 convolutions
    tile = tile or max(height, width)
    for y in range(0, height, tile):
        for x in range(0, width, tile):
            y1, x1 = max(0, y-halo), max(0, x-halo)
            y2, x2 = min(height, y+tile+halo), min(width, x+tile+halo)
            tensor = torch.from_numpy(noisy[y1:y2, x1:x2].transpose(2, 0, 1).copy())[None].to(device)
            image = model(tensor, sigma).float().cpu().numpy()[0].transpose(1, 2, 0)
            h, w = min(tile, height-y), min(tile, width-x)
            result[y:y+h, x:x+w] = image[y-y1:y-y1+h, x-x1:x-x1+w]
    return result


def condition_sigma(mode, noisy, true_sigma, maximum):
    if mode == "oracle": return true_sigma
    if mode == "estimated": return float(np.clip(estimate_sigma(noisy), 0., maximum))
    if mode == "minus20": return true_sigma*.8
    if mode == "plus20": return true_sigma*1.2
    raise ValueError("Unknown noise condition: "+mode)


def evaluate(root, manifest, cfg, output, device, run=None, datasets=("cbsd68", "kodak24"),
             sigmas=None, repeats=None, crop=None, count=None, mode="oracle", protocol_sha=None,
             method="model", nlm_h=None, save_images=True):
    root, output = Path(root), Path(output)
    sigmas = cfg["test_sigmas"] if sigmas is None else list(sigmas)
    repeats = cfg["noise_repeats"] if repeats is None else repeats
    checkpoint_sha, model = None, None
    if method == "model":
        model, record = load_trained(run, device)
        checkpoint_sha = record["final_sha256"]
        if record["identity"]["data_sha256"] != manifest["data_sha256"]: raise ValueError("Model / evaluation dataset mismatch")
    elif method not in ("noisy", "nlm"):
        raise ValueError("Unknown evaluation method")
    identity = dict(checkpoint_sha256=checkpoint_sha, data_sha256=manifest["data_sha256"],
        protocol_sha256=protocol_sha, method=method, datasets=list(datasets), sigmas=sigmas, repeats=repeats,
        crop=crop, count=count, mode=mode, nlm_h=nlm_h, edge_threshold=cfg["edge_threshold"],
        flat_threshold=cfg["flat_threshold"], evaluation_code_sha256=evaluation_code_hash(),
        metric_policy=METRIC_POLICY, synthetic=manifest["synthetic"], save_images=save_images)
    target = output/"metrics.json"
    if target.exists():
        old = read_json(target)
        if old["identity"] != identity: raise ValueError("Evaluation settings/model/evidence changed; use a new output_root")
        if any(digest(output/name) != sha for name, sha in old.get("files", {}).items()):
            raise ValueError("Evaluation render changed; restore original evidence or use a new output_root")
        print("Keeping recorded evaluation: "+str(output), flush=True)
        return old
    output.mkdir(parents=True, exist_ok=True)
    noise = FixedNoise(root)
    rows, files = [], {}
    started = time.perf_counter()
    for dataset in datasets:
        entries = manifest["splits"][dataset]
        if count: entries = entries[:count]
        for index, entry in enumerate(entries):
            clean = rgb(root/entry["path"])
            if crop: clean = center_crop(clean, crop)
            clean = clean.astype(np.float32)/255.
            for sigma in sigmas:
                for repeat in range(repeats):
                    namespace = ("selection-center" if crop else "test-full")+"/"+dataset
                    noisy, noise_record = noise.noisy(clean, namespace, entry["id"], sigma, repeat)
                    supplied_sigma = condition_sigma(mode, noisy, sigma, cfg["noise_max"])
                    if method == "model": prediction = predict(model, noisy, supplied_sigma, device)
                    elif method == "noisy": prediction = noisy
                    else:
                        from skimage.restoration import denoise_nl_means
                        prediction = denoise_nl_means(noisy, h=nlm_h[str(float(sigma))]*sigma/255.,
                            sigma=sigma/255., patch_size=5, patch_distance=6, fast_mode=True, channel_axis=-1, preserve_range=True)
                    scores = image_metrics(prediction, clean, cfg["edge_threshold"], cfg["flat_threshold"])
                    rows.append(dict(dataset=dataset, image_id=entry["id"], sigma=float(sigma), repeat=repeat,
                                     supplied_sigma=float(supplied_sigma), noise=noise_record, **scores))
                    # Matched visual figures use repetition zero at sigma=25 only.
                    if save_images and repeat == 0 and float(sigma) == 25.:
                        path = output/"images"/dataset/(entry["id"]+".png")
                        path.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(np.round(prediction.clip(0, 1)*255).astype(np.uint8)).save(path)
                        files[path.relative_to(output).as_posix()] = digest(path)
            if (index+1) % 10 == 0: print(f"{output.name}: {dataset} {index+1}/{len(entries)}", flush=True)
    per_image, means = aggregate(rows)
    result = dict(identity=identity, rows=rows, per_image=per_image, means=means, files=files,
                  environment=environment(device), seconds=time.perf_counter()-started,
                  note="Noisy input is unclipped; PNGs are visualization only. Test targets are never used for model selection.")
    atomic_json(target, result)
    return result


def benchmark(run, device, size=512, warmup=20, repeats=100):
    model, record = load_trained(run, device)
    generator = torch.Generator(device="cpu").manual_seed(123)
    image = torch.rand((1, 3, size, size), generator=generator).to(device)
    timings = []
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for i in range(warmup+repeats):
            if device.type == "cuda": torch.cuda.synchronize(device)
            started = time.perf_counter(); model(image, 25.)
            if device.type == "cuda": torch.cuda.synchronize(device)
            if i >= warmup: timings.append((time.perf_counter()-started)*1000.)
    return dict(checkpoint_sha256=record["final_sha256"], environment=environment(device), image_shape=[1, 3, size, size],
        precision="float32", includes="model forward and synchronization; excludes disk and host/device transfer",
        warmup=warmup, repeats=repeats, median_ms=float(np.median(timings)), p95_ms=float(np.percentile(timings, 95)),
        parameters=sum(p.numel() for p in model.parameters()),
        peak_vram_mib=torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else 0.)
