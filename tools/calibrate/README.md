# Empirical Calibration Harness (`tools/calibrate`)

`calibrate.py` pairs `which-model-ai --json` predictions against empirical `llama-bench -o json` measurements on the same machine, computing decode and prefill **Mean Absolute Percentage Error (MAPE)** and recommended `eta_bw` and `eta_comp` / `k_comp` adjustments.

Uses Python 3 standard library modules only (zero third-party dependencies). Examples below use Windows PowerShell syntax; on Linux, substitute `./target/release/which-model-ai`, `llama-bench`, and `python3`.

## Important Pure-CPU Measurement Rule (`llama.cpp#32368`)

On `llama.cpp` builds compiled with GPU backends (CUDA, Vulkan, ROCm, SYCL), passing `-ngl 0` alone keeps `tg128` decode on the CPU while `op_offload` (`batch >= 32`) silently offloads `pp512`/`pp1024` prompt prefill to the GPU. Always pass `-nopo 1 -dev none` for pure-CPU benchmarks:

```powershell
llama-bench -m model.gguf -ngl 0 -nopo 1 -dev none -t 4 -p 512 -n 128 -r 5 -o json > cpu_bench.json
```

When using `--run-llama-bench --ngl 0`, `calibrate.py` injects `-nopo 1 -dev none` automatically.

## Usage

### 1. Run Built-In Self-Test (Offline)

```powershell
python tools\calibrate\calibrate.py --self-test
```

### 2. Compare Saved `which-model-ai` and `llama-bench` JSON Outputs

```powershell
.\target\release\which-model-ai.exe --standard --quant Q4_K_M --context 4096 --json > which.json
llama-bench -m Llama-3.2-1B-Instruct-Q4_K_M.gguf -ngl 0 -nopo 1 -dev none -t 4 -p 512 -n 128 -o json > bench.json
python tools\calibrate\calibrate.py --which-json which.json --llama-bench-json bench.json
```

### 3. Invoke `llama-bench` Directly

```powershell
python tools\calibrate\calibrate.py --which-json which.json --run-llama-bench --llama-bench-bin llama-bench.exe --model-gguf Llama-3.2-1B-Instruct-Q4_K_M.gguf --ngl 0 --threads 4
```

Add `--json` to emit the MAPE and recommended calibration summary in machine-readable JSON.

### 4. Export & Reuse Calibrated Overrides (`--write-calibration` -> `--calibration`)

```powershell
python tools\calibrate\calibrate.py --which-json which.json --llama-bench-json bench.json --write-calibration host_cal.json
.\target\release\which-model-ai.exe --standard --calibration host_cal.json --explain
```

`--write-calibration` emits only the adjusted `CalibrationConfig` keys matching the active backend (`eta_bw_*`, `eta_comp_cpu_int8`, or `k_comp_*`). `which-model-ai --calibration <PATH>` accepts partial or full JSON files (UTF-8 BOM-safe) and rejects unknown fields or out-of-range values. You can also set `"decode_launch_overhead_ms"` manually in that file if you measure a non-zero per-token launch floor on your backend.
