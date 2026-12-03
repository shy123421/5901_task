"""Validation-only selection -> immutable protocol -> controlled formal runs."""
from copy import deepcopy
from pathlib import Path
import math
from .common import atomic_json, read_json, fingerprint, training_code_hash, digest
from .metrics import METRIC_POLICY
from .train import train_run, run_identity, complete_matches
from .evaluate import evaluate, benchmark


def model_config(cfg, label, weight=None, pilot=False):
    if label not in ("A", "B", "C", "D"): raise ValueError("Use experiment A, B, C or D")
    config = deepcopy(cfg)
    config["conditional"] = label in ("B", "D")
    config["gradient_weight"] = float(weight) if label in ("C", "D") and weight is not None else 0.
    if pilot: config["steps"] = cfg["pilot_steps"]
    return config


def schedule(cfg):
    rows = []
    for label in ("A", "B", "C", "D"):
        seeds = cfg["seeds"] if cfg["seed_policy"] == "full" or label in ("A", "D") else cfg["seeds"][:1]
        rows.extend(dict(label=label, seed=seed, name=f"{label}_seed{seed}") for seed in seeds)
    return rows


def selection_identity(cfg, manifest):
    return dict(config=cfg, data_sha256=manifest["data_sha256"], training_code_sha256=training_code_hash())


def select_settings(cfg, manifest, p, device):
    target = p["work_root"]/"selection.json"
    identity = selection_identity(cfg, manifest)
    if target.exists():
        record = read_json(target)
        if record["identity"] != identity: raise ValueError("Validation selection inputs changed; choose new work_root")
        return record
    candidates = []
    seed = cfg["pilot_seed"]
    # Select one nonzero lambda using C only, then share it with C/D. No test rows.
    for weight in cfg["lambda_candidates"]:
        config = model_config(cfg, "C", weight, pilot=True)
        name = "C_lambda_"+format(weight, "g")
        run = p["work_root"]/"pilots"/name
        if not train_run(config, p["data_root"], manifest, run, seed, device): return None
        metrics = evaluate(p["data_root"], manifest, cfg, p["output_root"]/"selection"/name, device,
            run=run, datasets=("val",), repeats=1, crop=cfg["validation_crop"], count=cfg["selection_images"], save_images=False)
        score = sum(row["psnr"] for row in metrics["means"])/len(metrics["means"])
        candidates.append(dict(weight=weight, mean_psnr=score, metrics_sha256=digest(p["output_root"]/"selection"/name/"metrics.json")))
    best = max(candidates, key=lambda row: (row["mean_psnr"], -row["weight"]))
    nlm_h, nlm_candidates = {}, []
    for factor in cfg["nlm_h_multipliers"]:
        params = {str(float(sigma)): factor for sigma in cfg["test_sigmas"]}
        metrics = evaluate(p["data_root"], manifest, cfg, p["output_root"]/"selection"/("NLM_"+format(factor, "g")), device,
            datasets=("val",), repeats=1, crop=cfg["validation_crop"], count=cfg["nlm_selection_images"],
            method="nlm", nlm_h=params, save_images=False)
        nlm_candidates.extend(dict(factor=factor, **row) for row in metrics["means"])
    for sigma in cfg["test_sigmas"]:
        best_nlm = max((row for row in nlm_candidates if row["sigma"] == sigma), key=lambda row: (row["psnr"], -row["factor"]))
        nlm_h[str(float(sigma))] = best_nlm["factor"]
    record = dict(identity=identity, gradient_weight=best["weight"], candidates=candidates, nlm_h=nlm_h,
        nlm_candidates=nlm_candidates, selection_rule="Highest C pilot mean RGB PSNR across val images/noise levels; tie chooses smaller lambda",
        note="C/D share selected lambda. Pilots and NLM tuning use validation only, never cbsd68/kodak24.")
    atomic_json(target, record)
    return record


def freeze_protocol(cfg, manifest, p):
    selection = read_json(p["work_root"]/"selection.json")
    if selection["identity"] != selection_identity(cfg, manifest): raise ValueError("Stale selection; use a new workspace")
    record = dict(schema=1, config=cfg, data_sha256=manifest["data_sha256"], synthetic=manifest["synthetic"],
        training_code_sha256=training_code_hash(), selection_sha256=digest(p["work_root"]/"selection.json"),
        gradient_weight=selection["gradient_weight"], nlm_h=selection["nlm_h"], runs=schedule(cfg), metric_policy=METRIC_POLICY,
        scope="RGB synthetic iid AWGN; all final steps; known-sigma conditions are oracle inputs, not blind denoising",
        test_policy="Freeze before evaluating test sets; repeated identical evaluations are reused, not rerun for tuning")
    record["protocol_sha256"] = fingerprint(record)
    target = p["work_root"]/"protocol.json"
    if target.exists() and read_json(target) != record: raise ValueError("Frozen protocol differs; choose new work/output roots")
    atomic_json(target, record)
    return record


def load_protocol(cfg, manifest, p):
    protocol = read_json(p["work_root"]/"protocol.json")
    expected = {k: v for k, v in protocol.items() if k != "protocol_sha256"}
    if protocol["protocol_sha256"] != fingerprint(expected): raise ValueError("Protocol hash mismatch")
    if protocol["config"] != cfg or protocol["data_sha256"] != manifest["data_sha256"] or protocol["training_code_sha256"] != training_code_hash():
        raise ValueError("Config, data or training code changed after freeze; use new work/output roots")
    if protocol["selection_sha256"] != digest(p["work_root"]/"selection.json"): raise ValueError("Selection changed after freeze")
    return protocol


def train_all(cfg, manifest, p, device):
    protocol = load_protocol(cfg, manifest, p)
    for item in protocol["runs"]:
        config = model_config(cfg, item["label"], protocol["gradient_weight"])
        if not train_run(config, p["data_root"], manifest, p["work_root"]/"formal"/item["name"], item["seed"], device): return False
    return True


def evaluate_all(cfg, manifest, p, device, robustness=False):
    protocol = load_protocol(cfg, manifest, p)
    for item in protocol["runs"]:
        run = p["work_root"]/"formal"/item["name"]
        config = model_config(cfg, item["label"], protocol["gradient_weight"])
        if not complete_matches(run, run_identity(config, manifest, item["seed"])):
            raise ValueError("Finish all scheduled formal runs before final testing")
    for method in ("noisy", "nlm"):
        evaluate(p["data_root"], manifest, cfg, p["output_root"]/"test"/method.upper(), device,
            method=method, nlm_h=protocol["nlm_h"] if method == "nlm" else None, protocol_sha=protocol["protocol_sha256"])
    for item in protocol["runs"]:
        run = p["work_root"]/"formal"/item["name"]
        evaluate(p["data_root"], manifest, cfg, p["output_root"]/"test"/item["name"], device,
                 run=run, protocol_sha=protocol["protocol_sha256"])
    if robustness:
        # Fixed preregistered checks, not another hyperparameter search.
        item = next(item for item in protocol["runs"] if item["label"] == "D")
        for mode in ("estimated", "minus20", "plus20"):
            evaluate(p["data_root"], manifest, cfg, p["output_root"]/"robustness"/(item["name"]+"_"+mode), device,
                run=p["work_root"]/"formal"/item["name"], protocol_sha=protocol["protocol_sha256"], mode=mode, save_images=False)


def benchmark_all(cfg, manifest, p, device):
    protocol = load_protocol(cfg, manifest, p)
    target = p["output_root"]/"benchmark.json"
    if target.exists():
        record = read_json(target)
        if record["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Benchmark belongs to another protocol")
        print("Keeping recorded benchmark; use a new output_root for another measurement.", flush=True)
        return
    records = []
    for item in protocol["runs"]:
        if item["seed"] != cfg["seeds"][0]: continue
        record = benchmark(p["work_root"]/"formal"/item["name"], device, cfg["benchmark_size"], cfg["benchmark_warmup"], cfg["benchmark_repeats"])
        records.append(dict(name=item["name"], **record))
    atomic_json(target, dict(protocol_sha256=protocol["protocol_sha256"], records=records, synthetic=manifest["synthetic"]))
