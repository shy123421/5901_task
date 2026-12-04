"""Generate an editable CVPR draft from verified evidence, without importing torch.

Editable main/sections/references are created once and preserved. Only generated/
and figures/ are refreshed. A source-only draft is valid before training exists.
"""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile

from .common import atomic_json, read_json, digest, fingerprint


NOTE_FIELDS = ("quantitative", "ablation", "qualitative", "robustness", "limitations", "conclusion")
METHODS = ("NOISY", "NLM", "A", "B", "C", "D")
NAMES = {"NOISY": "Noisy", "NLM": "NLM", "A": "A (blind)", "B": "B (oracle)", "C": "C (blind)", "D": "D (oracle)"}


def escape_tex(value):
    value = str(value).translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " "}))
    mapping = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(mapping.get(c, c) for c in value)


def number(value, places=3):
    if value is None: return "--"
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Nonfinite or nonnumeric report measurement")
    return f"{value:.{places}f}"


def review(message):
    return r"\review{"+escape_tex(message)+"}\n"


def safe_child(root, relative):
    relative = str(relative).replace("\\", "/")
    path = (Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()) or path == Path(root).resolve():
        raise ValueError("Unsafe report artifact path")
    return path


def table(caption, label, columns, header, rows):
    return "\n".join([r"\begin{table}[!htbp]\centering\small", r"\caption{"+caption+r"}\label{"+label+"}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}"+columns+r"@{}}\toprule",
        " & ".join(header)+r" \\\midrule", *[" & ".join(row)+r" \\" for row in rows],
        r"\bottomrule\end{tabular*}", r"\end{table}", ""])


def figure(filename, caption, label, height="0.32"):
    return "\n".join([r"\begin{figure}[!htbp]\centering",
        r"\includegraphics[width=\linewidth,height="+height+r"\textheight,keepaspectratio]{figures/"+filename+"}",
        r"\caption{"+caption+r"}\label{"+label+"}", r"\end{figure}", ""])


def _validate_text(value):
    if not isinstance(value, str): raise ValueError("Report names and notes must be text")
    if re.search(r"[\u3400-\u9fff]", value):
        raise ValueError("Use English/romanized names and English observations in the CVPR report")
    return value.strip()


def collect_evidence(cfg, p, inputs):
    """Bind summary and illustrations to the exact frozen per-run metric files."""
    def measured(path):
        path = Path(path); inputs[str(path)] = digest(path); return read_json(path)
    protocol_path = p["work_root"]/"protocol.json"
    protocol = measured(protocol_path) if protocol_path.is_file() else None
    if protocol:
        body = {k: v for k, v in protocol.items() if k != "protocol_sha256"}
        if fingerprint(body) != protocol["protocol_sha256"] or protocol["config"] != cfg:
            raise ValueError("Report configuration differs from the frozen protocol")
    exports = p["output_root"]/"exports"
    summary = None
    raw = {}
    if (exports/"summary.json").is_file():
        if not protocol: raise ValueError("Exported results exist without a frozen protocol")
        provenance = measured(exports/"provenance.json")
        if provenance["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Export provenance belongs to a different protocol")
        if "summary.json" not in provenance["files"]: raise ValueError("Summary is not bound to export provenance")
        for relative, sha in provenance["files"].items():
            file = safe_child(exports, relative)
            if digest(file) != sha: raise ValueError("Export changed; rerun export before rebuilding report: "+relative)
            inputs[str(file)] = sha
        expected_names = {"NOISY", "NLM", *[item["name"] for item in protocol["runs"]]}
        recorded = {}
        for original, sha in provenance["inputs"].items():
            # Permit a copied results directory with stale laptop absolute paths.
            parts = str(original).replace("\\", "/").split("/test/")
            if len(parts) != 2: raise ValueError("Unexpected export input path")
            relative = parts[1]
            if relative not in {name+"/metrics.json" for name in expected_names}:
                raise ValueError("Unrecognized exported metric file")
            file = safe_child(p["output_root"]/"test", relative)
            if digest(file) != sha: raise ValueError("Metric evidence changed: "+relative)
            result = measured(file); name = relative.split("/")[0]
            if result["identity"]["protocol_sha256"] != protocol["protocol_sha256"] or result["identity"]["data_sha256"] != protocol["data_sha256"]:
                raise ValueError("Mixed model evaluation protocols")
            if bool(result["identity"]["synthetic"]) != bool(protocol["synthetic"]):
                raise ValueError("Synthetic/real evidence mismatch")
            recorded[name] = sha; raw[name] = result
        if set(recorded) != expected_names: raise ValueError("Export does not cover all scheduled runs")
        summary = measured(exports/"summary.json")
        if summary["protocol_sha256"] != protocol["protocol_sha256"] or bool(summary["synthetic"]) != bool(protocol["synthetic"]):
            raise ValueError("Summary/protocol mismatch")
        # Verify summary means against the recorded raw means, not only the JSON hash.
        for row in summary["rows"]:
            values = [value for name, result in raw.items() if name.split("_seed")[0] == row["method"]
                      for value in result["means"] if value["dataset"] == row["dataset"] and value["sigma"] == row["sigma"]]
            if len(values) != row["training_runs"]: raise ValueError("Wrong summary run count")
            for key in ("psnr", "ssim", "edge_mae", "flat_std", "flat_bias"):
                numbers = [value[key] for value in values if value[key] is not None]
                mean = statistics.mean(numbers) if numbers else None
                if (mean is None) != (row[key] is None) or (mean is not None and not math.isclose(mean, row[key], abs_tol=1e-10)):
                    raise ValueError("Summary is inconsistent with raw metric values")
    benchmark = None
    if (p["output_root"]/"benchmark.json").is_file():
        benchmark = measured(p["output_root"]/"benchmark.json")
        if not protocol or benchmark["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Benchmark protocol mismatch")
    robustness = []
    for file in sorted((p["output_root"]/"robustness").glob("*/metrics.json")):
        record = measured(file)
        if not protocol or record["identity"]["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("Robustness protocol mismatch")
        robustness.append(record)
    manifest_path = p["data_root"]/"manifest.json"
    manifest = measured(manifest_path) if manifest_path.is_file() else None
    if manifest and protocol and manifest["data_sha256"] != protocol["data_sha256"]: raise ValueError("Dataset/protocol mismatch")
    runs = []
    if protocol:
        for item in protocol["runs"]:
            directory = p["work_root"]/"formal"/item["name"]
            if not (directory/"runtime.json").is_file(): continue
            runtime = measured(directory/"runtime.json"); env = measured(directory/"environment.json")
            complete = measured(directory/"complete.json")
            if env["identity"] != complete["identity"] or env["identity"]["data_sha256"] != protocol["data_sha256"]:
                raise ValueError("Training evidence belongs to another experiment")
            if item["name"] in raw and raw[item["name"]]["identity"]["checkpoint_sha256"] != complete["final_sha256"]:
                raise ValueError("Runtime/model evaluation mismatch")
            runs.append(dict(name=item["name"], runtime=runtime, environment=env))
    return dict(protocol=protocol, summary=summary, raw=raw, benchmark=benchmark, robustness=robustness,
                manifest=manifest, runs=runs, exports=exports)


def compact_comparison(exports, figures, dataset, inputs):
    image_path = exports/(dataset+"_comparison.png")
    selection_path = exports/"qualitative_selection.json"
    if not image_path.is_file() or not selection_path.is_file(): return None
    selection = read_json(selection_path).get(dataset)
    if not selection or not selection["ids"]: return None
    from PIL import Image, ImageDraw, ImageFont
    selected = selection["worst"] if dataset == "cbsd68" else selection["ids"][0]
    index = selection["ids"].index(selected)
    source = Image.open(image_path).convert("RGB")
    if source.width != 1000 or source.height < (index+1)*500:
        raise ValueError("Unexpected comparison panel geometry; regenerate exports")
    sheet = Image.new("RGB", (500, 512), "white")
    try: font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 22)
    except OSError:
        try: font = ImageFont.truetype("DejaVuSans.ttf", 22)
        except OSError: font = ImageFont.load_default()
    draw = ImageDraw.Draw(sheet)
    for i, label in enumerate(("Clean", "Noisy", "A: baseline", "D: modified")):
        x, y = (i % 2)*250, (i//2)*256
        crop = source.crop((i*250, index*500+280, (i+1)*250, index*500+500))
        sheet.paste(crop, (x, y+36)); draw.text((x+8, y+5), label, font=font, fill="black")
    filename = dataset+"_crop.png"; sheet.save(figures/filename)
    inputs[str(image_path)] = digest(image_path); inputs[str(selection_path)] = digest(selection_path)
    return dict(filename=filename, image_id=selected, is_worst=dataset == "cbsd68")


def matched_ablation(evidence, dataset, sigma=25.):
    """Use the same training seeds for every factorial comparison, even in economy mode."""
    if not evidence['summary']:
        return [], [[method, '--', '--', '--'] for method in 'ABCD']
    runs = evidence['protocol']['runs']
    seed_sets = [{item['seed'] for item in runs if item['label'] == method} for method in 'ABCD']
    seeds = sorted(set.intersection(*seed_sets))
    if not seeds:
        raise ValueError('No common training seeds for the factorial ablation')
    scores = {}
    for method in 'ABCD':
        selected = [item for item in runs if item['label'] == method and item['seed'] in seeds]
        values = []
        for item in selected:
            matches = [row for row in evidence['raw'][item['name']]['means']
                if row['dataset'] == dataset and row['sigma'] == sigma]
            if len(matches) != 1:
                # A custom protocol can omit sigma=25. Do not substitute another noise level.
                if not matches and sigma not in evidence['protocol']['config']['test_sigmas']:
                    return seeds, [[label, '--', '--', '--'] for label in 'ABCD']
                raise ValueError('Missing or duplicate matched ablation measurement')
            values.append(matches[0])
        scores[method] = {key: statistics.mean([value[key] for value in values])
            if all(value[key] is not None for value in values) else None for key in ('psnr', 'edge_mae')}
    baseline = scores['A']['psnr']
    rows = []
    for method in 'ABCD':
        score = scores[method]
        delta = score['psnr']-baseline if score['psnr'] is not None and baseline is not None else None
        rows.append([method, str(len(seeds)), number(delta), number(score['edge_mae'], 4)])
    return seeds, rows


def generated_sections(cfg, team, evidence, output, notes, inputs):
    summary, protocol = evidence["summary"], evidence["protocol"]
    rows = summary["rows"] if summary else []
    lookup = {(r["dataset"], float(r["sigma"]), r["method"]): r for r in rows}
    warnings = []
    if not summary: warnings.append("No verified exported experiment results; all scores remain pending")
    if summary and summary["synthetic"]: warnings.append("SYNTHETIC SOFTWARE FIXTURE: not course research results")
    status = "Synthetic software-check draft" if summary and summary["synthetic"] else "Measured initial draft" if summary else "Source-only initial draft"
    weight = protocol["gradient_weight"] if protocol else None
    macros = {"ReportTitle": escape_tex(team["title"]), "ReportStatus": escape_tex(status),
              "BackboneDepth": str(cfg["depth"]), "FeatureChannels": str(cfg["channels"]),
              "SelectedLambda": ("$"+number(weight)+"$") if weight is not None else r"\review{validation selection pending}",
              "NoiseMaximum": number(cfg["noise_max"], 0)}
    sections = {"macros": "\n".join("\\newcommand{\\"+key+"}{"+value+"}" for key, value in macros.items())+"\n"}
    author_lines, contribution_lines = [], []
    for index, member in enumerate(team["members"], 1):
        name, sid = _validate_text(member["name"]), _validate_text(member["student_id"])
        contribution = _validate_text(member["contribution"])
        if not name or not sid: warnings.append(f"Member {index}: actual name/student ID missing")
        if not contribution: warnings.append(f"Member {index}: actual contribution missing")
        author_lines.append(escape_tex(name or f"Member {index} (name pending)")+r"\quad "+escape_tex(sid or "Student ID pending"))
        contribution_lines.append(r"\paragraph{"+escape_tex(name or f"Member {index}")+".} "+(escape_tex(contribution) if contribution else review("State the member's actual work; do not copy the proposed division of labor.")))
    sections["authors"] = r"\parbox{0.92\textwidth}{\centering "+r" \\ ".join(author_lines)+"}\n"
    sections["contributions"] = "\n".join(contribution_lines)
    for field in NOTE_FIELDS:
        value = _validate_text(notes.get(field, ""))
        if not value: warnings.append(field+": reviewed observation missing")
        sections[field+"_note"] = (escape_tex(value)+"\n") if value else review("Add the group's evidence-based "+field+" analysis after inspecting the measured outputs.")
    sections["status"] = review(status+"; replace review markers before submission.")
    if summary and summary["synthetic"]:
        sections["status"] += review("All displayed measurements below come from a small synthetic software fixture, not DIV2K/CBSD68/Kodak24 research experiments.")
    variants = [["A", "blind", "0"], ["B", "oracle", "0"], ["C", "blind", number(weight)], ["D", "oracle", number(weight)]]
    sections["variants"] = table("Controlled variants. Pending weights are not invented.", "tab:variants", "lll", ["Variant", "Noise condition", r"$\lambda$"], variants)
    dataset_rows = []
    for key, name, planned in (("train", "DIV2K train", 800), ("val", "DIV2K val", 100), ("cbsd68", "CBSD68", 68), ("kodak24", "Kodak24", 24)):
        recorded = str(len(evidence["manifest"]["splits"][key])) if evidence["manifest"] else "--"
        dataset_rows.append([name, str(planned), recorded])
    sections["datasets"] = table("Intended data sizes and verified recorded sizes. Fixture sizes are identified in the draft status.", "tab:datasets", "lrr", ["Split", "Intended", "Recorded"], dataset_rows)
    settings = [["Formal iterations", str(cfg["steps"])], ["Pilot iterations", str(cfg["pilot_steps"])],
        ["Batch / patch", str(cfg["batch_size"])+" / "+str(cfg["patch_size"])+r"$\times$"+str(cfg["patch_size"])],
        ["Initial / final LR", f"{cfg['learning_rate']:g} / {cfg['minimum_learning_rate']:g}"],
        ["Noise repetitions", str(cfg["noise_repeats"])], ["Seed policy", escape_tex(cfg["seed_policy"])],
        ["AMP / deterministic", str(cfg["amp"])+" / "+str(cfg["deterministic"])]]
    sections["settings"] = table("Configured settings; measured completion is reported separately.", "tab:settings", "ll", ["Setting", "Value"], settings)
    sections["environment"] = ""
    if evidence["runs"]:
        env = evidence["runs"][0]["environment"]
        device = env.get("gpu") or env.get("device", "unknown")
        sections["environment"] = r"\paragraph{Recorded environment.} "+escape_tex(f"{device}; Python {env['python']}; PyTorch {env['torch']}; CUDA runtime {env.get('cuda')}; {env['platform']}.")+"\n"
    else: sections["environment"] = review("No recorded run environment; the intended 4060 laptop is not a measured hardware result.")
    blocks, observed_deltas = [], []
    sigmas = sorted({float(r["sigma"]) for r in rows}) or [float(s) for s in cfg["test_sigmas"]]
    for dataset, label in (("cbsd68", "CBSD68"), ("kodak24", "Kodak24")):
        # Three noise levels per table is readable in one CVPR column.
        for start in range(0, len(sigmas), 3):
            levels = sigmas[start:start+3]
            header = ["Method"] + [r"P/S $\sigma="+number(s, 0)+"$" for s in levels]
            data = []
            for method in METHODS:
                row = [NAMES[method]]
                for sigma in levels:
                    item = lookup.get((dataset, sigma, method))
                    row.append(number(item["psnr"], 2)+" / "+number(item["ssim"], 3) if item else "-- / --")
                data.append(row)
            blocks.append(table(label+r" means: RGB PSNR (P, dB) / SSIM (S). Higher is better; -- means unavailable.",
                "tab:"+dataset+str(start), "l"+"r"*len(levels), header, data))
        a, d = lookup.get((dataset, 25., "A")), lookup.get((dataset, 25., "D"))
        if a and d and a["psnr"] is not None and d["psnr"] is not None:
            delta = d["psnr"]-a["psnr"]; observed_deltas.append((label, delta))
    sections["main_results"] = "\n".join(blocks)
    if observed_deltas:
        description = "; ".join(label+" D-minus-A RGB PSNR "+f"{delta:+.3f}"+" dB" for label, delta in observed_deltas)
        sections["abstract_results"] = escape_tex("At sigma 25, recorded differences are "+description+". These differences do not establish a universal improvement.")+"\n"
        sections["result_interpretation"] = escape_tex(description+". These are differences between recorded group means; paired single-seed differences and seed variability are reported separately.")+"\n"
    else:
        sections["abstract_results"] = review("Insert the main measured finding after final evaluation; no result is claimed yet.")
        sections["result_interpretation"] = review("Quantitative results are pending; unavailable entries are not zero scores.")
    sections["ablation"] = ""
    for dataset, label in (("cbsd68", "CBSD68"), ("kodak24", "Kodak24")):
        matched_seeds, data = matched_ablation(evidence, dataset)
        seed_note = " Matched training seeds: "+", ".join(map(str, matched_seeds))+"." if matched_seeds else ""
        sections["ablation"] += table(label+r" at $\sigma=25$: change from A and edge error using common seeds."+seed_note+" Lower edge MAE is better.",
            "tab:ablation"+dataset, "lrrr", ["Run", "Seeds", r"$\Delta$PSNR", "Edge MAE"], data)
    std_rows = [r for r in rows if r["sigma"] == 25. and r["method"] in ("A", "D")]
    sections["seed_uncertainty"] = " ".join(escape_tex(r["dataset"]+" "+r["method"]+": "+str(r["training_runs"])+" training run(s), PSNR seed SD "+number(r["psnr_seed_std"])+" dB.") for r in std_rows)+"\n" if std_rows else review("Seed variance is not measured yet.")
    runtime_rows = [[escape_tex(item["name"]), str(item["runtime"]["steps"]), number(item["runtime"]["seconds"]/60., 2), str(item["runtime"]["parameters"])] for item in evidence["runs"]]
    sections["runtime"] = table("Recorded formal training: iterations, minutes and parameter count.", "tab:runtime", "lrrr",
        ["Run", "Steps", "Min", "Params"], runtime_rows) if runtime_rows else review("No formal training runtime is recorded yet.")
    if evidence["runs"]:
        sections["runtime"] += escape_tex("Recorded AMP-skipped iterations: "+", ".join(item["name"]+"="+str(item["runtime"].get("amp_skipped_steps", "unrecorded")) for item in evidence["runs"]))+".\n"
    sections["benchmark"] = review("Run benchmark for measured FP32 latency and peak memory; no values are inferred.")
    if evidence["benchmark"]:
        b = evidence["benchmark"]["records"]
        sections["benchmark"] = table("Measured inference latency (ms) and peak CUDA allocation (MiB).", "tab:benchmark", "lrrr",
            ["Run", "Median", "P95", "MiB"], [[escape_tex(r["name"]), number(r["median_ms"], 2), number(r["p95_ms"], 2), number(r["peak_vram_mib"], 1)] for r in b])
        if b:
            first = b[0]
            sections["benchmark"] += escape_tex(f"Benchmark device: {first['environment'].get('gpu') or first['environment']['device']}; shape {first['image_shape']}; precision {first['precision']}; warm-up {first['warmup']}; timed repeats {first['repeats']}.")+"\n"
    figures = output/"figures"; figures.mkdir(exist_ok=True)
    for key, name, caption, label in (("score_figure", "ablation.png", "Matched-protocol mean RGB PSNR across noise levels.", "fig:scores"),
        ("training_figure", "loss.png", "Shared pixel MSE and fixed validation monitoring. The curves do not compare differently weighted total objectives.", "fig:training")):
        source = evidence["exports"]/name
        if summary and source.is_file():
            shutil.copy2(source, figures/name); inputs[str(source)] = digest(source)
            sections[key] = figure(name, caption, label, "0.22")
        else: sections[key] = review("Figure pending: "+caption)
    for dataset, label in (("cbsd68", "CBSD68"), ("kodak24", "Kodak24")):
        panel = compact_comparison(evidence["exports"], figures, dataset, inputs) if summary else None
        caption = label+" image "+escape_tex(panel["image_id"])+r", fixed central crop, $\sigma=25$, noise repetition zero. " if panel else ""
        if panel:
            caption += "Smallest D-minus-A PSNR change among exported examples; a positive change is a gain, not a failure." if panel["is_worst"] else "First exported representative ID; the crop is identical across methods."
        sections["qualitative_"+dataset] = figure(panel["filename"], caption, "fig:"+dataset, "0.31") if panel else review(label+" matched visual comparison is pending.")
    robust_rows = []
    for result in evidence["robustness"]:
        for row in result["means"]:
            if row["sigma"] == 25.:
                robust_rows.append([escape_tex(row["dataset"]), escape_tex(result["identity"]["mode"]), number(row["psnr"]), number(row["ssim"])])
    sections["robustness"] = table(r"Noise-condition sensitivity at $\sigma=25$ for one D seed, reported separately.", "tab:robustness", "llrr",
        ["Data", "Condition", "PSNR", "SSIM"], robust_rows) if robust_rows else review("Robustness has not been measured; run evaluate --robustness if desired.")
    sections["review_checklist"] = review("Before submission: complete names/IDs and actual contributions, interpret successes and failures, verify evidence, compile, and check exactly seven main-content pages. References are excluded.")
    return sections, warnings


def compile_draft(output, compiler=None):
    output = Path(output)
    if compiler:
        executable = Path(compiler).resolve()
        if not executable.is_file(): raise ValueError("Specified TeX compiler is missing")
    else:
        found = shutil.which("tectonic") or shutil.which("pdflatex")
        if not found: raise ValueError("No tectonic/pdflatex on PATH. Sources are retained; use Overleaf, TeX Live, MiKTeX or --compiler.")
        executable = Path(found)
    kind = "tectonic" if "tectonic" in executable.name.lower() else "pdflatex"
    with tempfile.TemporaryDirectory(prefix=".compile-", dir=output) as directory:
        build = Path(directory)
        if kind == "tectonic": commands = [[str(executable), "--untrusted", "--keep-logs", "--outdir", str(build), "main.tex"]]
        else:
            cmd = [str(executable), "-interaction=nonstopmode", "-halt-on-error", "-no-shell-escape", "-output-directory="+str(build), "main.tex"]
            commands = [cmd, cmd]
        with (output/"compile.log").open("w", encoding="utf-8") as stream:
            for command in commands:
                result = subprocess.run(command, cwd=output, stdout=stream, stderr=subprocess.STDOUT, timeout=300)
                if result.returncode: raise ValueError("LaTeX compilation failed; read "+str(output/"compile.log"))
        log = (build/"main.log").read_text(encoding="utf-8", errors="replace")
        (output/"latex.log").write_text(log, encoding="utf-8")
        matches = re.findall(r"DENOISE-BODY-PAGES:\s*(\d+)", log)
        if not matches: raise ValueError("Compiler did not provide a verified body-page count")
        pdf = build/"main.pdf"
        if not pdf.is_file() or pdf.read_bytes()[:5] != b"%PDF-": raise ValueError("Compiler did not produce PDF")
        shutil.copy2(pdf, output/"report.pdf")
        return dict(body_pages=int(matches[-1]), pdf_sha256=digest(output/"report.pdf"), compiler=str(executable),
            overfull_boxes=len(re.findall(r"Overfull \\[hv]box", log)))


def build_report(project, cfg, p, team_path=None, output=None, compile_pdf=False, compiler=None):
    project = Path(project).resolve()
    output = Path(output).resolve() if output else (p["output_root"]/"report").resolve()
    team_path = Path(team_path).resolve() if team_path else project/"configs/report.json"
    team = read_json(team_path)
    if not 3 <= len(team["members"]) <= 4: raise ValueError("Report expects 3-4 actual group members")
    for key in ("title", "course", "year"): _validate_text(team[key])
    if team["expected_body_pages"] != 7: raise ValueError("The course requires seven pages of main content")
    marker = output/"report_manifest.json"
    if output.exists() and (output/"main.tex").exists() and not marker.exists():
        raise ValueError("Existing output is not a managed draft; choose another --output")
    inputs = {str(team_path): digest(team_path)}
    evidence = collect_evidence(cfg, p, inputs)
    output.mkdir(parents=True, exist_ok=True)
    notes_path = output/"analysis_notes.json"
    notes = read_json(notes_path) if notes_path.exists() else {"_instructions": "Write reviewed English observations. Existing notes and editable TeX sections are preserved. Generated tables refresh from verified exports.", **dict.fromkeys(NOTE_FIELDS, "")}
    for key in NOTE_FIELDS: _validate_text(notes.get(key, ""))
    atomic_json(notes_path, notes)
    inputs[str(notes_path)] = digest(notes_path)
    template = project/"report/templates"
    # Preserve all manually editable prose. Update values through generated macros.
    for relative in ("main.tex", "references.tex", *[str(path.relative_to(template)) for path in sorted((template/"sections").glob("*.tex"))]):
        source, target = template/relative, output/relative
        inputs[str(source)] = digest(source)
        if not target.exists(): target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, target)
    style = template/"vendor/cvpr.sty"; inputs[str(style)] = digest(style)
    if (output/"cvpr.sty").exists() and digest(output/"cvpr.sty") != digest(style):
        raise ValueError("The generated CVPR style was modified; restore it or choose a new output directory")
    shutil.copy2(style, output/"cvpr.sty")
    sections, warnings = generated_sections(cfg, team, evidence, output, notes, inputs)
    generated = output/"generated"; generated.mkdir(exist_ok=True)
    for name, text in sections.items(): (generated/(name+".tex")).write_text(text.rstrip()+"\n", encoding="utf-8")
    guide = """# Review this initial LaTeX draft

- Edit configs/report.json for the title and 3-4 actual member names, IDs and contributions.
- Write English observations in analysis_notes.json; rebuild to place them in the draft.
- main.tex, sections/*.tex and references.tex are editable and are NEVER overwritten on rebuild.
- generated/*.tex and figures/ are regenerated. Keep your manual prose outside generated/.
- A source-only draft is allowed before training; -- means no measurement, never a zero.
- Synthetic smoke fixtures remain visibly labeled and cannot stand in for course results.
- Rebuild: python -m denoise_lab report
- Optional PDF: python -m denoise_lab report --compile
- Use --compiler C:\\path\\tectonic.exe if your TeX compiler is not on PATH.
- No TeX compiler is required for source generation. Overleaf can open the whole folder.
- Templates start with seven main-content pages plus references. After editing or changing
  result sizes, compile and inspect the page count; the required count is not guaranteed by text generation.
- Initial review markers and an unresolved contribution statement must be replaced before submission.
"""
    (output/"README_REVIEW.md").write_text(guide, encoding="utf-8")
    record = dict(schema=1, status="initial_draft", generated_utc=datetime.now(timezone.utc).isoformat(),
        measured_results=evidence["summary"] is not None, synthetic=bool(evidence["summary"] and evidence["summary"]["synthetic"]),
        protocol_sha256=evidence["protocol"]["protocol_sha256"] if evidence["protocol"] else None,
        expected_body_pages=7, body_pages=None, pdf_sha256=None, warnings=warnings,
        inputs=inputs, editable_files=["main.tex", "references.tex", "sections/*.tex", "analysis_notes.json"],
        source_files={str(path.relative_to(output)): digest(path) for path in output.rglob("*") if path.is_file() and path.suffix in (".tex", ".sty", ".png", ".json") and path.name != "report_manifest.json"})
    atomic_json(marker, record)
    if compile_pdf:
        try:
            compiled = compile_draft(output, compiler); record.update(compiled)
            if record["body_pages"] != 7: record["warnings"].append(f"Body is {record['body_pages']} pages; edit to exactly seven before submission")
            atomic_json(marker, record)
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            record["compile_error"] = str(error); atomic_json(marker, record); raise
    print("Initial LaTeX draft: "+str(output/"main.tex"), flush=True)
    print(f"Measured results: {record['measured_results']}; synthetic fixture: {record['synthetic']}; review items: {len(record['warnings'])}", flush=True)
    if compile_pdf: print("PDF: "+str(output/"report.pdf")+f"; body pages: {record['body_pages']}", flush=True)
    return record
