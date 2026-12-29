#!/usr/bin/env python3
"""Empirical calibration harness pairing `which-model-ai --json` with `llama-bench -o json`.

Computes decode (`tg`) and prefill (`pp`) Mean Absolute Percentage Error (MAPE) and recommends
updated `eta_bw` and `eta_comp` / `k_comp` coefficients grounded in real `llama-bench` runs.

CRITICAL PURE-CPU RULE (ggml-org/llama.cpp#32368):
When invoking `llama-bench` for CPU-only benchmarks (`-ngl 0`) on builds with GPU support
(CUDA/Vulkan/ROCm/SYCL), `llama-bench` MUST pass `-nopo 1 -dev none` so large prompt batches
(`pp512`/`pp1024`) are NOT silently offloaded to the GPU by `op_offload`.

Strictly Python 3 standard library only (zero third-party dependencies).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Default calibration factors mirrored from `src/engine/roofline.rs::CalibrationConfig::default()`.
DEFAULT_ETA_BW = {
    "DiscreteGpu": 0.85,
    "UnifiedUmaGpu": 0.75,
    "UnifiedUmaLegacy": 0.65,
    "UnifiedUmaModern": 0.78,
    "CpuOnly": 0.80,
}

DEFAULT_PREFILL_FACTOR = {
    "NvidiaTensor": 2.20,
    "AmdRdnaDiscrete": 0.85,
    "IntelXmx": 2.10,
    "ModernUmaIgpu": 0.65,
    "LegacyNonMatrix": 0.30,
    "GenericDiscrete": 0.85,
    "GenericIntegrated": 0.50,
    "CpuInt8": 0.40,
    "CpuFp32Fallback": 0.85,
}


def build_llama_bench_command(
    llama_bench_bin: str,
    model_path: str,
    ngl: int,
    threads: int | None = None,
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
    repetitions: int = 5,
) -> list[str]:
    """Builds a reproducible `llama-bench -o json` command.

    Automatically appends `-nopo 1 -dev none` whenever `ngl == 0` so pure-CPU prefill
    benchmarks are never contaminated by silent GPU `op_offload` (ggml-org/llama.cpp#32368).
    """
    cmd = [
        llama_bench_bin,
        "-m",
        model_path,
        "-ngl",
        str(ngl),
        "-p",
        str(prompt_tokens),
        "-n",
        str(gen_tokens),
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]
    if threads is not None and threads > 0:
        cmd.extend(["-t", str(threads)])
    if ngl == 0:
        cmd.extend(["-nopo", "1", "-dev", "none"])
    return cmd


def read_json_file(path: Path) -> Any:
    """Reads a JSON file saved as UTF-8, UTF-8 with BOM, or UTF-16 (Windows PowerShell 5.1 `>`)."""
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
        text = raw.decode("utf-32")
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    return json.loads(text)


def compute_mape(pairs: list[tuple[float, float]]) -> float | None:
    """Computes Mean Absolute Percentage Error (%) over `(predicted, observed)` pairs."""
    valid = [(pred, obs) for pred, obs in pairs if obs > 0.0 and math.isfinite(pred) and math.isfinite(obs)]
    if not valid:
        return None
    abs_pct_errors = [abs(pred - obs) / obs * 100.0 for pred, obs in valid]
    return sum(abs_pct_errors) / len(abs_pct_errors)


def recommend_adjusted_factor(current_factor: float, pairs: list[tuple[float, float]]) -> float | None:
    """Computes `current_factor * median(observed / predicted)` over valid positive pairs."""
    ratios = [
        obs / pred
        for pred, obs in pairs
        if pred > 0.0 and obs > 0.0 and math.isfinite(pred) and math.isfinite(obs)
    ]
    if not ratios:
        return None
    return current_factor * statistics.median(ratios)


def normalize_key(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def match_which_model(which_models: list[dict[str, Any]], hint: str) -> dict[str, Any] | None:
    """Matches a `llama-bench` model path/filename/type string to an entry in `which-model-ai --json`."""
    norm_hint = normalize_key(Path(hint).stem if ("/" in hint or "\\" in hint or hint.endswith(".gguf")) else hint)
    for m in which_models:
        if m.get("repo_id", "").lower() == hint.lower() or m.get("name", "").lower() == hint.lower():
            return m
    for m in which_models:
        name_key = normalize_key(m.get("name", ""))
        repo_leaf = normalize_key(m.get("repo_id", "").split("/")[-1])
        if name_key and (name_key in norm_hint or norm_hint in name_key):
            return m
        if repo_leaf and (repo_leaf in norm_hint or norm_hint in repo_leaf):
            return m
    return None


def parse_llama_bench_entries(bench_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Groups `llama-bench -o json` rows by `(model_key, n_gpu_layers)` into `tg` and `pp` records."""
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for row in bench_rows:
        model_label = str(
            row.get("model_filename")
            or row.get("model_type")
            or row.get("model")
            or "unknown"
        )
        ngl = int(row.get("n_gpu_layers", 0))
        key = (model_label, ngl)
        slot = grouped.setdefault(
            key,
            {
                "model_label": model_label,
                "n_gpu_layers": ngl,
                "decode_tps": None,
                "prefill_tps": None,
                "n_prompt": 0,
                "n_gen": 0,
            },
        )
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        avg_ts = float(row.get("avg_ts", 0.0))
        if n_gen > 0 and n_prompt == 0 and avg_ts > 0.0:
            slot["decode_tps"] = avg_ts
            slot["n_gen"] = n_gen
        elif n_prompt > 0 and n_gen == 0 and avg_ts > 0.0:
            slot["prefill_tps"] = avg_ts
            slot["n_prompt"] = n_prompt
    return list(grouped.values())


def infer_current_coefficients(which_report: dict[str, Any]) -> tuple[float, float, str]:
    """Infers active `(eta_bw, prefill_factor, prefill_factor_name)` for the primary path."""
    eta_bw, k_comp, pf_label, _, _ = infer_coefficient_keys(which_report)
    return eta_bw, k_comp, pf_label


def infer_coefficient_keys(which_report: dict[str, Any]) -> tuple[float, float, str, str, str]:
    """Returns `(eta_bw, prefill_factor, display_name, bw_json_key, pf_json_key)` matching Rust `CalibrationConfig`."""
    lpr = which_report.get("lpr", {})
    primary = lpr.get("primary_path", {})
    backend = primary.get("backend", "CpuOnly")

    if backend == "CpuOnly":
        cpu_bench = which_report.get("benchmarks", {}).get("cpu", {})
        int8_gops = cpu_bench.get("int8_gops")
        if int8_gops is not None and float(int8_gops) > 0.0:
            return (
                DEFAULT_ETA_BW["CpuOnly"],
                DEFAULT_PREFILL_FACTOR["CpuInt8"],
                "eta_comp_cpu_int8",
                "eta_bw_cpu_simd",
                "eta_comp_cpu_int8",
            )
        return (
            DEFAULT_ETA_BW["CpuOnly"],
            DEFAULT_PREFILL_FACTOR["CpuFp32Fallback"],
            "k_comp_cpu_vs_fp32",
            "eta_bw_cpu_simd",
            "k_comp_cpu_vs_fp32",
        )

    gpus = which_report.get("hardware", {}).get("gpus", [])
    matched_gpu = next((g for g in gpus if g.get("name") == primary.get("device_name")), gpus[0] if gpus else {})
    compute_class = matched_gpu.get("compute_class", "GenericDiscrete")

    pf_key_map = {
        "NvidiaTensor": "k_comp_nvidia_tensor",
        "AmdRdnaDiscrete": "k_comp_amd_rdna_discrete",
        "IntelXmx": "k_comp_intel_xmx",
        "ModernUmaIgpu": "k_comp_modern_uma_igpu",
        "LegacyNonMatrix": "k_comp_legacy_non_matrix",
        "GenericDiscrete": "k_comp_generic_discrete",
        "GenericIntegrated": "k_comp_generic_integrated",
    }
    if backend == "DiscreteGpu":
        eta_bw = DEFAULT_ETA_BW["DiscreteGpu"]
        bw_key = "eta_bw_gpu_discrete"
    elif compute_class in ("ModernUmaIgpu", "IntelXmx"):
        eta_bw = DEFAULT_ETA_BW["UnifiedUmaModern"]
        bw_key = "eta_bw_gpu_integrated_modern"
    elif compute_class == "LegacyNonMatrix":
        eta_bw = DEFAULT_ETA_BW["UnifiedUmaLegacy"]
        bw_key = "eta_bw_gpu_integrated_legacy"
    else:
        eta_bw = DEFAULT_ETA_BW["UnifiedUmaGpu"]
        bw_key = "eta_bw_gpu_integrated_default"

    k_comp = DEFAULT_PREFILL_FACTOR.get(compute_class, 0.85)
    pf_key = pf_key_map.get(compute_class, "k_comp_generic_discrete")
    return eta_bw, k_comp, f"k_comp_vs_fp32 ({compute_class})", bw_key, pf_key


def build_calibration_override(which_report: dict[str, Any], summary: dict[str, Any]) -> dict[str, float]:
    """Builds a minimal JSON dict compatible with `which-model-ai --calibration <PATH>`."""
    _, _, _, bw_key, pf_key = infer_coefficient_keys(which_report)
    overrides: dict[str, float] = {}
    rec_bw = summary.get("recommended_eta_bw")
    if isinstance(rec_bw, (int, float)) and math.isfinite(rec_bw) and rec_bw > 0.0:
        # Clamp strictly into Rust CalibrationConfig::validate()'s (0.0, 1.0] unit range.
        overrides[bw_key] = round(min(float(rec_bw), 1.0), 4)
    rec_pf = summary.get("recommended_prefill_factor")
    if isinstance(rec_pf, (int, float)) and math.isfinite(rec_pf) and rec_pf >= 0.0:
        if pf_key == "eta_comp_cpu_int8":
            overrides[pf_key] = round(min(max(float(rec_pf), 0.0001), 1.0), 4)
        else:
            overrides[pf_key] = round(float(rec_pf), 4)
    return overrides


def analyze_calibration(
    which_report: dict[str, Any],
    bench_rows: list[dict[str, Any]],
    model_repo_override: str | None = None,
) -> dict[str, Any]:
    """Pairs predictions with `llama-bench` observations and returns MAPE + suggested factors."""
    which_models = which_report.get("models", [])
    grouped = parse_llama_bench_entries(bench_rows)

    decode_pairs: list[tuple[float, float]] = []
    prefill_pairs: list[tuple[float, float]] = []
    comparisons: list[dict[str, Any]] = []

    warnings: list[str] = []
    for obs in grouped:
        lookup_key = model_repo_override or obs["model_label"]
        matched = match_which_model(which_models, lookup_key)
        if matched is None:
            continue

        ev = matched.get("evaluation", {})
        placement = ev.get("placement")
        ngl = obs["n_gpu_layers"]
        if ngl == 0 and placement in ("PureVram", "UnifiedUmaGpu"):
            warnings.append(
                f"{matched.get('name')}: llama-bench used -ngl 0 (CPU), but which-model-ai predicted "
                f"{placement}; rerun with `which-model-ai --device cpu --json` before applying overrides."
            )
        elif ngl > 0 and placement == "PureCpuRam":
            warnings.append(
                f"{matched.get('name')}: llama-bench used -ngl {ngl} (GPU), but which-model-ai predicted "
                f"PureCpuRam; verify device placement before applying overrides."
            )
        pred_dec = float(ev.get("decode_tps", 0.0))
        pred_pf = float((ev.get("prefill") or {}).get("prefill_tps", 0.0))
        obs_dec = obs["decode_tps"]
        obs_pf = obs["prefill_tps"]

        if obs_dec is not None and pred_dec > 0.0:
            decode_pairs.append((pred_dec, obs_dec))
        if obs_pf is not None and pred_pf > 0.0:
            prefill_pairs.append((pred_pf, obs_pf))

        comparisons.append(
            {
                "model": matched.get("name"),
                "repo_id": matched.get("repo_id"),
                "n_gpu_layers": obs["n_gpu_layers"],
                "pred_decode_tps": pred_dec,
                "obs_decode_tps": obs_dec,
                "decode_err_pct": (abs(pred_dec - obs_dec) / obs_dec * 100.0) if (obs_dec is not None and obs_dec > 0.0) else None,
                "pred_prefill_tps": pred_pf,
                "obs_prefill_tps": obs_pf,
                "prefill_err_pct": (abs(pred_pf - obs_pf) / obs_pf * 100.0) if (obs_pf is not None and obs_pf > 0.0) else None,
            }
        )

    cur_eta_bw, cur_pf_factor, pf_factor_name = infer_current_coefficients(which_report)
    decode_mape = compute_mape(decode_pairs)
    prefill_mape = compute_mape(prefill_pairs)
    rec_eta_bw = recommend_adjusted_factor(cur_eta_bw, decode_pairs)
    rec_pf_factor = recommend_adjusted_factor(cur_pf_factor, prefill_pairs)

    return {
        "matched_count": len(comparisons),
        "decode_mape_pct": decode_mape,
        "prefill_mape_pct": prefill_mape,
        "current_eta_bw": cur_eta_bw,
        "recommended_eta_bw": rec_eta_bw,
        "prefill_factor_name": pf_factor_name,
        "current_prefill_factor": cur_pf_factor,
        "recommended_prefill_factor": rec_pf_factor,
        "warnings": warnings,
        "comparisons": comparisons,
    }


def run_self_test() -> int:
    """Deterministic stdlib-only self-test verifying MAPE, factor scaling, and `-nopo 1 -dev none`."""
    # 1. Verify CPU-only llama-bench command strictly injects `-nopo 1 -dev none` (per #32368).
    cpu_cmd = build_llama_bench_command("llama-bench", "model.gguf", ngl=0, threads=4)
    assert "-ngl" in cpu_cmd and cpu_cmd[cpu_cmd.index("-ngl") + 1] == "0"
    assert "-nopo" in cpu_cmd and cpu_cmd[cpu_cmd.index("-nopo") + 1] == "1"
    assert "-dev" in cpu_cmd and cpu_cmd[cpu_cmd.index("-dev") + 1] == "none"

    gpu_cmd = build_llama_bench_command("llama-bench", "model.gguf", ngl=99)
    assert "-nopo" not in gpu_cmd and "-dev" not in gpu_cmd

    # 2. Verify exact MAPE & recommended factor scaling on synthetic deterministic fixtures.
    zero_mape = compute_mape([(10.0, 10.0), (20.0, 20.0)])
    assert zero_mape is not None and abs(zero_mape - 0.0) < 1e-9
    # pred = 9.0 vs obs = 10.0 (10% err), pred = 22.0 vs obs = 20.0 (10% err) -> MAPE = 10.0%
    ten_mape = compute_mape([(9.0, 10.0), (22.0, 20.0)])
    assert ten_mape is not None and abs(ten_mape - 10.0) < 1e-9

    synthetic_which = {
        "schema_version": "1.0",
        "hardware": {"gpus": []},
        "benchmarks": {"cpu": {"int8_gops": 500.0}},
        "lpr": {"primary_path": {"backend": "CpuOnly", "device_name": "Test CPU"}},
        "models": [
            {
                "name": "Llama-3.2-1B-Instruct",
                "repo_id": "meta-llama/Llama-3.2-1B-Instruct",
                "evaluation": {
                    "decode_tps": 20.0,
                    "prefill": {"prefill_tps": 80.0},
                },
            },
            {
                "name": "Qwen2.5-3B-Instruct",
                "repo_id": "Qwen/Qwen2.5-3B-Instruct",
                "evaluation": {
                    "decode_tps": 10.0,
                    "prefill": {"prefill_tps": 40.0},
                },
            },
        ],
    }
    # Observed speeds are +10% faster on decode (0.80 -> 0.88) and -20% slower on prefill (0.40 -> 0.32).
    synthetic_bench = [
        {"model_filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "n_gpu_layers": 0, "n_prompt": 0, "n_gen": 128, "avg_ts": 22.0},
        {"model_filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf", "n_gpu_layers": 0, "n_prompt": 512, "n_gen": 0, "avg_ts": 64.0},
        {"model_filename": "Qwen2.5-3B-Instruct-Q4_K_M.gguf", "n_gpu_layers": 0, "n_prompt": 0, "n_gen": 128, "avg_ts": 11.0},
        {"model_filename": "Qwen2.5-3B-Instruct-Q4_K_M.gguf", "n_gpu_layers": 0, "n_prompt": 512, "n_gen": 0, "avg_ts": 32.0},
    ]

    result = analyze_calibration(synthetic_which, synthetic_bench)
    assert result["matched_count"] == 2
    assert abs(result["decode_mape_pct"] - (1.0 / 11.0 * 100.0)) < 1e-6
    assert abs(result["prefill_mape_pct"] - 25.0) < 1e-6
    assert abs(result["recommended_eta_bw"] - 0.88) < 1e-6
    assert abs(result["recommended_prefill_factor"] - 0.32) < 1e-6
    assert result["prefill_factor_name"] == "eta_comp_cpu_int8"
    cal_override = build_calibration_override(synthetic_which, result)
    assert cal_override == {"eta_bw_cpu_simd": 0.88, "eta_comp_cpu_int8": 0.32}, cal_override

    # 3. Verify BOM-safe JSON loading for UTF-8, UTF-8-BOM, and PowerShell 5.1 UTF-16LE-BOM.
    sample_payload = {"schema_version": "1.0", "ok": True, "count": 70}
    sample_json = json.dumps(sample_payload)
    with tempfile.TemporaryDirectory(prefix="which-model-ai-caltest-") as tmpdir:
        base = Path(tmpdir)
        for name, raw_bytes in [
            ("utf8.json", sample_json.encode("utf-8")),
            ("utf8_bom.json", sample_json.encode("utf-8-sig")),
            ("utf16le_bom.json", sample_json.encode("utf-16")),
            ("utf16be_bom.json", b"\xfe\xff" + sample_json.encode("utf-16-be")),
        ]:
            p = base / name
            p.write_bytes(raw_bytes)
            assert read_json_file(p) == sample_payload, f"Failed decoding {name}"

    print(
        f"Self-test PASSED: matched={result['matched_count']}, "
        f"decode_mape={result['decode_mape_pct']:.2f}%, prefill_mape={result['prefill_mape_pct']:.2f}%, "
        f"rec_eta_bw={result['recommended_eta_bw']:.3f}, rec_eta_comp={result['recommended_prefill_factor']:.3f}, "
        f"cpu_nopo_guard=OK, bom_utf16_decode=OK"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibrate which-model-ai Roofline predictions against llama-bench -o json."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic built-in verification tests and exit.",
    )
    parser.add_argument(
        "--which-json",
        type=Path,
        help="Path to JSON output generated by `which-model-ai --json`.",
    )
    parser.add_argument(
        "--llama-bench-json",
        type=Path,
        help="Path to JSON output generated by `llama-bench -o json`.",
    )
    parser.add_argument(
        "--run-llama-bench",
        action="store_true",
        help="Run `llama-bench -o json` directly (requires --llama-bench-bin and --model-gguf).",
    )
    parser.add_argument(
        "--llama-bench-bin",
        default="llama-bench",
        help="Path to llama-bench executable when using --run-llama-bench.",
    )
    parser.add_argument(
        "--model-gguf",
        help="Path to local GGUF model file when using --run-llama-bench.",
    )
    parser.add_argument(
        "--ngl",
        type=int,
        default=0,
        help="GPU layer offload count for --run-llama-bench (`0` auto-adds `-nopo 1 -dev none`).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional physical P-core thread count passed as `-t` to llama-bench.",
    )
    parser.add_argument(
        "--model-repo",
        default=None,
        help="Optional explicit repo_id (e.g. meta-llama/Llama-3.1-8B-Instruct) to force model matching.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit calibration summary as JSON.",
    )
    parser.add_argument(
        "--write-calibration",
        type=Path,
        default=None,
        help="Write recommended partial CalibrationConfig JSON overrides for `which-model-ai --calibration`.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.which_json:
        print("Error: --which-json is required (or pass --self-test).", file=sys.stderr)
        return 2
    if not args.which_json.exists():
        print(f"Error: file not found: {args.which_json}", file=sys.stderr)
        return 1

    which_report = read_json_file(args.which_json)

    if args.run_llama_bench:
        if not args.model_gguf:
            print("Error: --model-gguf is required with --run-llama-bench.", file=sys.stderr)
            return 2
        cmd = build_llama_bench_command(
            args.llama_bench_bin,
            args.model_gguf,
            ngl=args.ngl,
            threads=args.threads,
        )
        print(f"Running: {' '.join(cmd)}", file=sys.stderr)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if proc.returncode != 0:
            print(f"Error: llama-bench exited with code {proc.returncode}:\n{proc.stderr}", file=sys.stderr)
            return 1
        bench_rows = json.loads(proc.stdout.lstrip("\ufeff"))
    else:
        if not args.llama_bench_json:
            print("Error: provide --llama-bench-json or --run-llama-bench.", file=sys.stderr)
            return 2
        if not args.llama_bench_json.exists():
            print(f"Error: file not found: {args.llama_bench_json}", file=sys.stderr)
            return 1
        bench_rows = read_json_file(args.llama_bench_json)

    summary = analyze_calibration(which_report, bench_rows, model_repo_override=args.model_repo)
    if args.write_calibration is not None:
        overrides = build_calibration_override(which_report, summary)
        if not overrides:
            print("Error: no matched rows available to write calibration overrides.", file=sys.stderr)
            return 1
        args.write_calibration.write_bytes((json.dumps(overrides, indent=2) + "\n").encode("utf-8"))
        print(f"Wrote calibration overrides to {args.write_calibration}: {overrides}", file=sys.stderr)

    for warn in summary.get("warnings", []):
        print(f"Warning: {warn}", file=sys.stderr)

    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    print(f"Matched Models : {summary['matched_count']}")
    if summary["decode_mape_pct"] is not None:
        print(
            f"Decode MAPE    : {summary['decode_mape_pct']:.2f}%  "
            f"(eta_bw: current {summary['current_eta_bw']:.3f} -> recommended {summary['recommended_eta_bw']:.3f})"
        )
    else:
        print("Decode MAPE    : N/A (no decode tg rows matched)")

    if summary["prefill_mape_pct"] is not None:
        print(
            f"Prefill MAPE   : {summary['prefill_mape_pct']:.2f}%  "
            f"({summary['prefill_factor_name']}: current {summary['current_prefill_factor']:.3f} "
            f"-> recommended {summary['recommended_prefill_factor']:.3f})"
        )
    else:
        print("Prefill MAPE   : N/A (no prefill pp rows matched)")

    for row in summary["comparisons"]:
        dec_str = (
            f"pred {row['pred_decode_tps']:.1f} vs obs {row['obs_decode_tps']:.1f} t/s ({row['decode_err_pct']:.1f}% err)"
            if row["obs_decode_tps"] is not None
            else "N/A"
        )
        pf_str = (
            f"pred {row['pred_prefill_tps']:.1f} vs obs {row['obs_prefill_tps']:.1f} t/s ({row['prefill_err_pct']:.1f}% err)"
            if row["obs_prefill_tps"] is not None
            else "N/A"
        )
        print(f"  - {row['model']} (ngl={row['n_gpu_layers']}): decode [{dec_str}] | prefill [{pf_str}]")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
