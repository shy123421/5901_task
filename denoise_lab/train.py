"""Fixed-budget training with exact sampled inputs and durable resumable state."""
import csv
import math
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
from .common import atomic_json, read_json, fingerprint, digest, environment, training_code_hash, single_writer
from .data import build_patch_cache, training_batch, rgb, center_crop, FixedNoise
from .model import make_model
from .losses import reconstruction_loss
from .metrics import psnr


TRAIN_KEYS = ("steps", "batch_size", "patch_size", "cache_patch_size", "patches_per_image", "depth", "channels", "film_layers",
              "learning_rate", "minimum_learning_rate", "noise_max", "validation_crop", "monitor_images", "test_sigmas",
              "validate_every", "checkpoint_every", "log_every", "amp", "deterministic", "conditional", "gradient_weight")
FIELDS = ["step", "total_loss", "pixel_mse", "gradient_l1", "validation_psnr", "seconds", "peak_vram_mib", "learning_rate",
          "optimizer_updates", "amp_skipped_steps", "amp_scale"]


def run_identity(cfg, manifest, seed):
    return dict(config={key: cfg[key] for key in TRAIN_KEYS}, data_sha256=manifest["data_sha256"],
                seed=seed, training_code_sha256=training_code_hash(), synthetic=manifest["synthetic"])


def complete_matches(directory, identity):
    directory = Path(directory)
    if not (directory/"complete.json").is_file(): return False
    record = read_json(directory/"complete.json")
    if record["identity"] != identity: raise ValueError("Completed run has different code/config/data; use a new work_root")
    if digest(directory/"final.pt") != record["final_sha256"]: raise ValueError("Completed checkpoint hash mismatch")
    return True


def atomic_torch(path, record):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    torch.save(record, temporary)
    os.replace(temporary, path)


def restore_log(path, step):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS: raise ValueError("Resume loss.csv header changed")
        rows = []
        for row in reader:
            try: n = int(row["step"])
            except (TypeError, ValueError): continue
            if n <= step:
                if any(row.get(key) is None for key in FIELDS): raise ValueError("Durable training log was truncated")
                rows.append(row)
    if step and (not rows or int(rows[-1]["step"]) != step):
        raise ValueError("Resume log lacks the checkpoint step; restore its original loss.csv")
    temporary = Path(path).with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS); writer.writeheader(); writer.writerows(rows)
    os.replace(temporary, path)


@torch.inference_mode()
def monitor(model, root, manifest, cfg, device):
    previous = model.training; model.eval()
    values = []
    noise = FixedNoise(root)
    for row in manifest["splits"]["val"][:cfg["monitor_images"]]:
        clean = center_crop(rgb(Path(root)/row["path"]), cfg["validation_crop"]).astype(np.float32)/255.
        for sigma in cfg["test_sigmas"]:
            noisy, _ = noise.noisy(clean, "monitor-val-center", row["id"], sigma)
            tensor = torch.from_numpy(noisy.transpose(2, 0, 1).copy())[None].to(device)
            prediction = model(tensor, sigma).float().cpu().numpy()[0].transpose(1, 2, 0)
            value = psnr(prediction.clip(0, 1), clean)
            if value is not None: values.append(value)
    model.train(previous)
    return float(np.mean(values)) if values else None


def train_run(cfg, root, manifest, directory, seed, device, stop_after=None):
    directory, root = Path(directory), Path(root)
    identity = run_identity(cfg, manifest, seed)
    if complete_matches(directory, identity):
        print("Keeping completed run: "+str(directory), flush=True)
        return True
    with single_writer(directory/"RUNNING.lock"):
        return _train(cfg, root, manifest, directory, seed, device, identity, stop_after)


def _train(cfg, root, manifest, directory, seed, device, identity, stop_after):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = bool(cfg["deterministic"])
    torch.use_deterministic_algorithms(bool(cfg["deterministic"]))
    if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
    model = make_model(cfg, seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    amp = bool(cfg["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    bank_path = build_patch_cache(root, cfg, manifest)
    bank = np.load(bank_path, mmap_mode="r", allow_pickle=False)
    latest, log_path = directory/"latest.pt", directory/"loss.csv"
    start, duration, previous_peak = 0, 0., 0.
    optimizer_updates, amp_skipped_steps = 0, 0
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        if checkpoint["identity"] != identity: raise ValueError("Resume config/data/code mismatch; choose a new work_root")
        if checkpoint["environment"]["device"] != str(device): raise ValueError("Resume on the original device type for reproducibility")
        model.load_state_dict(checkpoint["model"]); optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        start, duration = checkpoint["step"], checkpoint["seconds"]
        previous_peak = checkpoint.get("peak_vram_mib", 0.)
        optimizer_updates = checkpoint["optimizer_updates"]
        amp_skipped_steps = checkpoint["amp_skipped_steps"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda": torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"]); np.random.set_state(checkpoint["numpy_rng"])
        restore_log(log_path, start)
    elif log_path.exists():
        raise ValueError("Training log exists without checkpoint; preserve it and use a new run directory")
    env = environment(device)
    atomic_json(directory/"environment.json", dict(**env, identity=identity, checkpoint_every=cfg["checkpoint_every"]))
    stopped = [False]
    handlers = {}
    def request_stop(number, frame):
        stopped[0] = True
        print("Stop requested: completing the current step and saving a checkpoint.", flush=True)
    if __import__("threading").current_thread() is __import__("threading").main_thread():
        for number in (signal.SIGINT,):
            handlers[number] = signal.signal(number, request_stop)
    start_time = time.perf_counter()
    step = start
    try:
        with log_path.open("a" if latest.exists() else "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, FIELDS)
            if not latest.exists(): writer.writeheader()
            for step in range(start+1, cfg["steps"]+1):
                model.train()
                clean, noisy, sigma = training_batch(bank, seed, step, cfg["batch_size"], cfg["patch_size"], cfg["noise_max"])
                clean = torch.from_numpy(clean).to(device)
                noisy = torch.from_numpy(noisy).to(device); sigma = torch.from_numpy(sigma).to(device)
                lr = cfg["minimum_learning_rate"] + .5*(cfg["learning_rate"]-cfg["minimum_learning_rate"])*(1+math.cos(math.pi*(step-1)/max(1, cfg["steps"]-1)))
                for group in optimizer.param_groups: group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp): prediction = model(noisy, sigma)
                total, pixel, gradient = reconstruction_loss(prediction, clean, cfg["gradient_weight"])
                if not bool(torch.isfinite(total)): raise ValueError("Nonfinite loss; last durable checkpoint retained")
                scale_before = scaler.get_scale()
                scaler.scale(total).backward(); scaler.step(optimizer); scaler.update()
                if amp and scaler.get_scale() < scale_before: amp_skipped_steps += 1
                else: optimizer_updates += 1
                val_psnr = None
                if step % cfg["validate_every"] == 0 or step == cfg["steps"]:
                    val_psnr = monitor(model, root, manifest, cfg, device)
                elapsed = duration+time.perf_counter()-start_time
                peak = max(previous_peak, torch.cuda.max_memory_allocated(device)/2**20 if device.type == "cuda" else 0.)
                should_stop = stopped[0] or (stop_after is not None and step >= stop_after)
                save = step % cfg["checkpoint_every"] == 0 or step == cfg["steps"] or should_stop
                if step == 1 or step % cfg["log_every"] == 0 or save or val_psnr is not None:
                    writer.writerow(dict(step=step, total_loss=float(total.detach()), pixel_mse=float(pixel.detach()),
                        gradient_l1=float(gradient.detach()), validation_psnr=val_psnr, seconds=elapsed, peak_vram_mib=peak, learning_rate=lr,
                        optimizer_updates=optimizer_updates, amp_skipped_steps=amp_skipped_steps, amp_scale=scaler.get_scale()))
                    stream.flush()
                if step == 1 or step % max(cfg["log_every"], 100) == 0 or save:
                    print(f"{directory.name}: {step}/{cfg['steps']} loss={float(total.detach()):.6f} seconds={elapsed:.1f}", flush=True)
                if save:
                    atomic_torch(latest, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                        step=step, seconds=elapsed, peak_vram_mib=peak, environment=env,
                        optimizer_updates=optimizer_updates, amp_skipped_steps=amp_skipped_steps,
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                        python_rng=random.getstate(), numpy_rng=np.random.get_state()))
                if should_stop and step < cfg["steps"]: return False
        if step == cfg["steps"]:
            checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
            final = dict(identity=identity, model=checkpoint["model"], step=step)
            atomic_torch(directory/"final.pt", final)
            atomic_json(directory/"runtime.json", dict(seconds=checkpoint["seconds"], peak_vram_mib=checkpoint["peak_vram_mib"],
                steps=step, parameters=sum(p.numel() for p in model.parameters()), device=str(device),
                optimizer_updates=checkpoint["optimizer_updates"], amp_skipped_steps=checkpoint["amp_skipped_steps"]))
            atomic_json(directory/"complete.json", dict(identity=identity, final_sha256=digest(directory/"final.pt")))
            return True
        return False
    finally:
        for number, handler in handlers.items(): signal.signal(number, handler)


def load_trained(directory, device):
    directory = Path(directory)
    record = read_json(directory/"complete.json")
    if digest(directory/"final.pt") != record["final_sha256"]: raise ValueError("Model hash mismatch")
    checkpoint = torch.load(directory/"final.pt", map_location="cpu", weights_only=False)
    if checkpoint["identity"] != record["identity"]: raise ValueError("Model identity mismatch")
    model = make_model(checkpoint["identity"]["config"], checkpoint["identity"]["seed"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), record
