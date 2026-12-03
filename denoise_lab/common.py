"""Portable paths, atomic artifacts and content-based provenance."""
import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import tempfile


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text + "\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stable_seed(*parts):
    return int(fingerprint(parts)[:16], 16) % (2**63 - 1)


def training_code_hash():
    directory = Path(__file__).parent
    return fingerprint({name: digest(directory/name) for name in ("common.py", "data.py", "model.py", "losses.py", "train.py")})


def evaluation_code_hash():
    directory = Path(__file__).parent
    return fingerprint({name: digest(directory/name) for name in ("data.py", "metrics.py", "evaluate.py", "model.py")})


def load_config(path):
    cfg = read_json(path)
    positive = ("steps", "pilot_steps", "batch_size", "patch_size", "cache_patch_size", "patches_per_image", "channels",
                "noise_repeats", "validation_crop", "monitor_images", "selection_images", "validate_every",
                "checkpoint_every", "log_every", "nlm_selection_images", "benchmark_size", "benchmark_repeats")
    if any(type(cfg.get(key)) is not int or cfg[key] <= 0 for key in positive):
        raise ValueError("Step, shape, repeat and interval settings must be positive integers")
    if cfg["depth"] < 3 or len(set(cfg["film_layers"])) != len(cfg["film_layers"]) or not cfg["film_layers"]:
        raise ValueError("Invalid model depth / FiLM layers")
    if not all(2 <= layer < cfg["depth"] for layer in cfg["film_layers"]):
        raise ValueError("FiLM layers must be intermediate layers (one-based)")
    if cfg["cache_patch_size"] < cfg["patch_size"] or cfg["validation_crop"] < 11:
        raise ValueError("Cache patches must cover training patches; validation crop must be at least 11")
    for key in ("learning_rate", "minimum_learning_rate", "noise_max", "edge_threshold", "flat_threshold"):
        if not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    if cfg["minimum_learning_rate"] > cfg["learning_rate"]:
        raise ValueError("Minimum learning rate exceeds initial rate")
    for key in ("test_sigmas", "lambda_candidates", "nlm_h_multipliers"):
        if not cfg[key] or any(not math.isfinite(v) or v <= 0 for v in cfg[key]) or len(set(cfg[key])) != len(cfg[key]):
            raise ValueError(f"Invalid candidates: {key}")
    if cfg["seed_policy"] not in ("economy", "full") or not cfg["seeds"] or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("Use economy/full policy and unique seeds")
    if any(type(v) is not int or v < 0 for v in cfg["seeds"]):
        raise ValueError("Seeds must be nonnegative integers")
    return cfg


def paths(cfg, project):
    project = Path(project).resolve()
    return {key: (project/cfg[key]).resolve() for key in ("data_root", "work_root", "output_root")}


def environment(device):
    import numpy
    import torch
    import skimage
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                numpy=numpy.__version__, skimage=skimage.__version__, platform=platform.platform(),
                device=str(device), gpu=torch.cuda.get_device_name(device) if str(device).startswith("cuda") else None)


def resolve_device(request="auto"):
    import torch
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; run doctor, or pass --device cpu for a small check")
    return torch.device(request)


@contextlib.contextmanager
def single_writer(path):
    """Prevent two writers corrupting one run; crashed locks require explicit review."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        stream = path.open("x", encoding="utf-8")
    except FileExistsError as error:
        raise ValueError(f"Writer lock exists: {path}. Check that no run is active before removing this lock.") from error
    try:
        stream.write(str(os.getpid()))
        stream.close()
        yield
    finally:
        path.unlink(missing_ok=True)
