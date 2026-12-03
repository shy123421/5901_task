"""Image-level splits, cached clean patches and identical floating-point AWGN."""
from pathlib import Path
import os
import tempfile
import numpy as np
from PIL import Image
from .common import read_json, atomic_json, digest, fingerprint, stable_seed


SPLITS = {"train": ("DIV2K_train_HR", 800), "val": ("DIV2K_valid_HR", 100),
          "cbsd68": ("CBSD68", 68), "kodak24": ("Kodak24", 24)}


def rgb(path):
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected RGB, got {image.mode}: {path}")
        return np.asarray(image).copy()


def center_crop(image, size):
    h, w = image.shape[:2]
    if min(h, w) < size:
        raise ValueError(f"Image {w}x{h} is smaller than crop {size}; no resizing is allowed")
    y, x = (h-size)//2, (w-size)//2
    return image[y:y+size, x:x+size].copy()


def prepare(data_root, cfg, synthetic=False):
    root = Path(data_root)
    marker = root/"SYNTHETIC_ONLY.json"
    if marker.exists() != synthetic:
        raise ValueError("Synthetic/real dataset mode mismatch; use a separate data_root")
    records, seen_file, seen_pixels = {}, {}, {}
    for split, (folder, expected) in SPLITS.items():
        files = sorted(p for p in (root/folder).glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
        if not files or (not synthetic and len(files) != expected):
            raise ValueError(f"{split}: found {len(files)} images; require {expected} in {root/folder}. Run download or supply official images.")
        rows = []
        for path in files:
            pixels = rgb(path)
            if min(pixels.shape[:2]) < max(cfg["cache_patch_size"] if split == "train" else 11,
                                           cfg["validation_crop"] if split == "val" else 11):
                raise ValueError(f"Image too small for configured preprocessing: {path}")
            sha = digest(path)
            pixel_sha = fingerprint(dict(shape=pixels.shape, sha256=__import__("hashlib").sha256(pixels.tobytes()).hexdigest()))
            for key, registry in ((sha, seen_file), (pixel_sha, seen_pixels)):
                if key in registry:
                    raise ValueError(f"Duplicate image / split leakage: {path}, {registry[key]}")
                registry[key] = str(path)
            rows.append(dict(id=path.stem, path=path.relative_to(root).as_posix(), sha256=sha,
                             pixels_sha256=pixel_sha, width=pixels.shape[1], height=pixels.shape[0]))
        if len({row['id'] for row in rows}) != len(rows):
            raise ValueError(f"Ambiguous image stems in {split}")
        records[split] = rows
    manifest = dict(schema=1, synthetic=synthetic, splits=records)
    manifest["data_sha256"] = fingerprint(manifest)
    target = root/"manifest.json"
    if target.exists() and read_json(target) != manifest:
        raise ValueError("Dataset changed. Use a new data_root and work_root; do not replace an existing experiment manifest.")
    atomic_json(target, manifest)
    build_patch_cache(root, cfg, manifest)
    print(f"Prepared dataset {manifest['data_sha256'][:12]}: "+str({k: len(v) for k, v in records.items()}), flush=True)
    return manifest


def load_manifest(root, verify=True):
    root = Path(root)
    record = read_json(root/"manifest.json")
    content = {k: v for k, v in record.items() if k != "data_sha256"}
    if record["data_sha256"] != fingerprint(content):
        raise ValueError("Dataset manifest content hash mismatch")
    if verify:
        for rows in record["splits"].values():
            for row in rows:
                if digest(root/row["path"]) != row["sha256"]:
                    raise ValueError("Image changed after preparation: "+row["path"])
    return record


def cache_spec(cfg, manifest):
    return dict(data_sha256=manifest["data_sha256"], size=cfg["cache_patch_size"],
                patches_per_image=cfg["patches_per_image"], seed=271828)


def build_patch_cache(root, cfg, manifest):
    root = Path(root)
    spec = cache_spec(cfg, manifest)
    folder = root/"cache"/fingerprint(spec)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    target, meta = folder/"train_patches.npy", folder/"complete.json"
    if target.exists() and meta.exists():
        record = read_json(meta)
        if record["spec"] == spec and record["sha256"] == digest(target):
            return target
        raise ValueError("Clean patch cache is inconsistent; use a new data root or explicitly rebuild its cache")
    size, count = spec["size"], len(manifest["splits"]["train"])*spec["patches_per_image"]
    temporary = folder/"train_patches.tmp.npy"
    bank = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(count, size, size, 3))
    i = 0
    for row in manifest["splits"]["train"]:
        image = rgb(root/row["path"])
        generator = np.random.default_rng(stable_seed(spec["seed"], row["id"]))
        for _ in range(spec["patches_per_image"]):
            y = int(generator.integers(image.shape[0]-size+1)); x = int(generator.integers(image.shape[1]-size+1))
            bank[i] = image[y:y+size, x:x+size]
            i += 1
    bank.flush()
    del bank
    os.replace(temporary, target)
    atomic_json(meta, dict(spec=spec, sha256=digest(target), patches=count))
    return target


def training_batch(bank, seed, step, batch_size, patch_size, sigma_max):
    # Independent RNG streams make A/B/C/D use exactly the same samples/noise.
    sampler = np.random.default_rng(stable_seed("sampler", seed, step))
    noise_rng = np.random.default_rng(stable_seed("train-noise", seed, step))
    clean = np.empty((batch_size, 3, patch_size, patch_size), dtype=np.float32)
    for i in range(batch_size):
        patch = bank[int(sampler.integers(len(bank)))]
        y = int(sampler.integers(patch.shape[0]-patch_size+1)); x = int(sampler.integers(patch.shape[1]-patch_size+1))
        patch = patch[y:y+patch_size, x:x+patch_size]
        patch = np.rot90(patch, int(sampler.integers(4)))
        if sampler.integers(2): patch = patch[:, ::-1]
        clean[i] = patch.transpose(2, 0, 1)/255.
    sigma = noise_rng.uniform(0., sigma_max, batch_size).astype(np.float32)
    noise = noise_rng.standard_normal(clean.shape, dtype=np.float32)*(sigma[:, None, None, None]/255.)
    return clean, clean+noise, sigma


class FixedNoise:
    def __init__(self, root):
        self.root = Path(root)/"noise"

    def noisy(self, clean, namespace, image_id, sigma, repeat=0):
        # Cache is content-addressed; train-monitor, tuning and final test are separate.
        clean = np.asarray(clean, dtype=np.float32)
        content_sha = __import__("hashlib").sha256(clean.tobytes()).hexdigest()
        spec = dict(schema=1, namespace=namespace, image_id=image_id, sigma=float(sigma),
                    repeat=int(repeat), shape=list(clean.shape), clean_sha256=content_sha)
        key = fingerprint(spec)
        target, metadata = self.root/(key+".npy"), self.root/(key+".json")
        if target.exists() and metadata.exists():
            record = read_json(metadata)
            if record["spec"] != spec or digest(target) != record["sha256"]:
                raise ValueError("Fixed noise cache changed: "+str(target))
            noise = np.load(target, allow_pickle=False)
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            noise = np.random.default_rng(stable_seed("fixed-noise", spec)).standard_normal(clean.shape, dtype=np.float32)*(sigma/255.)
            with tempfile.NamedTemporaryFile(dir=self.root, suffix=".npy", delete=False) as stream:
                temp = Path(stream.name)
                np.save(stream, noise, allow_pickle=False)
            os.replace(temp, target)
            atomic_json(metadata, dict(spec=spec, sha256=digest(target)))
        if noise.shape != clean.shape or noise.dtype != np.float32 or not np.isfinite(noise).all():
            raise ValueError("Invalid noise cache")
        return clean+noise, dict(key=key, sha256=digest(target))


def synthetic_dataset(root, size=48):
    """Small deterministic fixture, explicitly marked in every downstream artifact."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Synthetic dataset destination must be empty")
    atomic_json(root/"SYNTHETIC_ONLY.json", dict(not_for_course_results=True))
    for split, (folder, _) in SPLITS.items():
        directory = root/folder; directory.mkdir(parents=True, exist_ok=True)
        for i in range(4 if split == "train" else 2):
            generator = np.random.default_rng(stable_seed("fixture", split, i))
            yy, xx = np.mgrid[:size, :size]
            image = np.stack([.15+.6*xx/size, .15+.6*yy/size,
                              .4+.12*np.sin(xx/(3+i))+.05*generator.random(xx.shape)], -1)
            image += (i*.013 + (list(SPLITS).index(split)*.02))
            Image.fromarray((image.clip(0, 1)*255).astype(np.uint8)).save(directory/f"{split}_{i:03d}.png")
