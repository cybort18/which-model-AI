#!/usr/bin/env python3
"""Synchronize and validate data/models.json against Hugging Face primary sources.

Uses strictly Python 3 standard library modules (urllib.request, json, argparse, pathlib).
Supports:
  --check            Validate schema/invariants and check live Hugging Face metadata for drift.
  --check --offline  Validate local data/models.json schema, invariants, and size (< 50 KB) only.
  --write            Fetch live Hugging Face metadata and update data/models.json in place.
  --self-test        Run deterministic offline tests for retry, exit codes, and MoE derivation.

Exit codes:
  0  Success / no drift detected.
  1  Local schema validation failure or upstream Hugging Face metadata drift.
  2  CLI usage error.
  3  Transient network / HTTP 429 / 5xx / timeout error (safe to treat as warning in CI).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

MAX_REGISTRY_BYTES = 50 * 1024
USER_AGENT = "which-model-ai-sync/0.3"
EXIT_TRANSIENT_NETWORK = 3
RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


class TransientNetworkError(RuntimeError):
    """Raised when Hugging Face remains unreachable or returns 429/5xx after retries."""

# Models whose HF safetensors.total includes non-backbone weights (multimodal vision encoders
# stripped into mmproj, or Multi-Token Prediction layers not loaded by standard llama.cpp).
# Keep exact verified text-backbone parameter counts measured from safetensors shard headers.
TEXT_ONLY_PARAM_REPOS = {
    "google/gemma-3-4b-it",
    "google/gemma-3-12b-it",
    "google/gemma-3-27b-it",
    "mistralai/Ministral-3-3B-Instruct-2512",
    "mistralai/Ministral-3-14B-Reasoning-2512",
    "mistralai/Devstral-Small-2-24B-Instruct-2512",
    "ServiceNow-AI/Apriel-1.6-15b-Thinker",
    "zai-org/GLM-4.7-Flash",
    "zai-org/GLM-4.5-Air",
    "deepseek-ai/DeepSeek-R1",
}


def default_models_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "models.json"


def fetch_json(
    url: str,
    timeout: float = 20.0,
    retries: int = 3,
    backoff_base: float = 1.0,
    _urlopen: Any = urllib.request.urlopen,
    _sleep: Any = time.sleep,
) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)

    attempts = max(1, retries)
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            with _urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in RETRYABLE_HTTP_CODES:
                raise
            if attempt + 1 >= attempts:
                raise TransientNetworkError(f"HTTP {exc.code} fetching {url} after {attempts} attempt(s)") from exc
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = backoff_base * (2 ** attempt)
            if retry_after:
                try:
                    delay = min(max(float(retry_after), 0.1), 30.0)
                except ValueError:
                    pass
            _sleep(delay)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 >= attempts:
                raise TransientNetworkError(f"network error fetching {url} after {attempts} attempt(s): {exc}") from exc
            _sleep(backoff_base * (2 ** attempt))

    raise TransientNetworkError(f"failed fetching {url}: {last_err}")


def extract_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Unwraps multimodal configs (e.g., Gemma 3) that nest LLM fields under `text_config`."""
    text_cfg = cfg.get("text_config")
    return text_cfg if isinstance(text_cfg, dict) else cfg


def derive_kv_attention(entry: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    num_layers = int(cfg.get("num_hidden_layers") or cfg["num_layers"])
    if cfg.get("kv_lora_rank") and cfg.get("qk_rope_head_dim"):
        mla: dict[str, Any] = {
            "kind": "mla",
            "kv_lora_rank": int(cfg["kv_lora_rank"]),
            "qk_rope_head_dim": int(cfg["qk_rope_head_dim"]),
        }
        if cfg.get("qk_nope_head_dim") and cfg.get("v_head_dim"):
            mla["qk_nope_head_dim"] = int(cfg["qk_nope_head_dim"])
            mla["v_head_dim"] = int(cfg["v_head_dim"])
        return mla

    sliding_window = cfg.get("sliding_window")
    layer_types = cfg.get("layer_types")
    if isinstance(layer_types, list) and sliding_window:
        has_sliding = "sliding_attention" in layer_types
        has_full = "full_attention" in layer_types
        if has_sliding and has_full and len(layer_types) == num_layers:
            global_layers = sum(1 for lt in layer_types if lt == "full_attention")
            local_layers = sum(1 for lt in layer_types if lt == "sliding_attention")
            if global_layers + local_layers == num_layers:
                return {
                    "kind": "interleaved_swa",
                    "global_layers": global_layers,
                    "local_layers": local_layers,
                    "sliding_window": int(sliding_window),
                }

    model_type = str(cfg.get("model_type", "")).lower()
    if sliding_window and ("gemma3" in model_type or cfg.get("sliding_window_pattern") == 6):
        pattern = int(cfg.get("sliding_window_pattern", 6))
        global_layers = num_layers // pattern
        return {
            "kind": "interleaved_swa",
            "global_layers": global_layers,
            "local_layers": num_layers - global_layers,
            "sliding_window": int(sliding_window),
        }
    if sliding_window and "gemma2" in model_type:
        global_layers = num_layers // 2
        return {
            "kind": "interleaved_swa",
            "global_layers": global_layers,
            "local_layers": num_layers - global_layers,
            "sliding_window": int(sliding_window),
        }
    return entry["kv_attention"] if entry["kv_attention"]["kind"] != "standard_gqa" else {"kind": "standard_gqa"}


def derive_moe_routing(cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Derives exact SwiGLU routed-expert breakdown from HF config.json for MoE models."""
    experts_raw = (
        cfg.get("n_routed_experts")
        or cfg.get("num_local_experts")
        or cfg.get("num_experts")
        or cfg.get("moe_num_experts")
    )
    if not experts_raw:
        return None
    k_raw = cfg.get("num_experts_per_tok") or cfg.get("moe_k") or cfg.get("moe_topk")
    if k_raw is None:
        return None
    active_k = int(k_raw[0]) if isinstance(k_raw, list) else int(k_raw)
    num_experts = int(experts_raw)
    num_layers = int(cfg.get("num_hidden_layers") or cfg["num_layers"])
    hidden_size = int(cfg["hidden_size"])
    dense_first = int(
        cfg.get("first_k_dense_replace")
        or cfg.get("num_dense_layers")
        or cfg.get("moe_layer_start_index")
        or 0
    )
    moe_layers = num_layers - dense_first
    mi_raw = cfg.get("moe_intermediate_size")
    if mi_raw is None:
        moe_inter = int(cfg["intermediate_size"])
    elif isinstance(mi_raw, list):
        moe_inter = int(mi_raw[0])
    else:
        moe_inter = int(mi_raw)
    if moe_layers <= 0 or num_experts <= 0 or active_k <= 0 or active_k > num_experts:
        return None
    per_expert_params = 3 * hidden_size * moe_inter
    routed_b = round(moe_layers * num_experts * per_expert_params / 1e9, 3)
    active_routed_b = round(moe_layers * active_k * per_expert_params / 1e9, 3)
    return {
        "moe_layers": moe_layers,
        "routed_expert_params_b": routed_b,
        "active_routed_params_b": active_routed_b,
    }


def validate_registry_local(path: Path, data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    raw_size = path.stat().st_size
    if raw_size >= MAX_REGISTRY_BYTES:
        errors.append(f"{path} is {raw_size} bytes (must be < {MAX_REGISTRY_BYTES} bytes)")

    models = data.get("models")
    if not isinstance(models, list) or not models:
        errors.append("top-level 'models' must be a non-empty list")
        return errors

    seen_repos: set[str] = set()
    for idx, m in enumerate(models):
        repo = m.get("repo_id", f"index-{idx}")
        if repo in seen_repos:
            errors.append(f"duplicate repo_id: {repo}")
        seen_repos.add(repo)

        total_b = float(m.get("total_params_b", 0))
        active_b = float(m.get("active_params_b", 0))
        layers = int(m.get("num_layers", 0))
        h_q = int(m.get("num_attention_heads", 0))
        h_kv = int(m.get("num_kv_heads", 0))
        head_dim = int(m.get("head_dim", 0))
        max_ctx = int(m.get("max_context", 0))
        vocab = int(m.get("vocab_size", 0))

        if total_b <= 0 or active_b <= 0 or active_b > total_b:
            errors.append(f"{repo}: invalid params total={total_b} active={active_b}")
        if layers <= 0 or h_q <= 0 or h_kv <= 0 or head_dim <= 0:
            errors.append(f"{repo}: invalid attention dimensions")
        if max_ctx <= 0 or vocab <= 0:
            errors.append(f"{repo}: invalid max_context={max_ctx} or vocab_size={vocab}")

        kv = m.get("kv_attention", {})
        kind = kv.get("kind")
        if kind == "interleaved_swa":
            g = int(kv.get("global_layers", 0))
            l = int(kv.get("local_layers", 0))
            sw = int(kv.get("sliding_window", 0))
            if g + l != layers or sw <= 0:
                errors.append(f"{repo}: invalid ISWA g={g} l={l} layers={layers} sw={sw}")
        elif kind == "mla":
            if int(kv.get("kv_lora_rank", 0)) <= 0 or int(kv.get("qk_rope_head_dim", 0)) <= 0:
                errors.append(f"{repo}: invalid MLA dimensions")
            nope = kv.get("qk_nope_head_dim")
            v_dim = kv.get("v_head_dim")
            if (nope is None) != (v_dim is None):
                errors.append(f"{repo}: qk_nope_head_dim and v_head_dim must both be set or both omitted")
            elif nope is not None and (int(nope) <= 0 or int(v_dim) <= 0):
                errors.append(f"{repo}: invalid MLA qk_nope_head_dim={nope} or v_head_dim={v_dim}")
        elif kind != "standard_gqa":
            errors.append(f"{repo}: unknown kv_attention.kind={kind!r}")

        moe_routing = m.get("moe_routing")
        if moe_routing is not None:
            if m.get("architecture") != "MoE":
                errors.append(f"{repo}: moe_routing set on non-MoE model")
            else:
                ml = int(moe_routing.get("moe_layers", 0))
                rb = float(moe_routing.get("routed_expert_params_b", 0))
                ab = float(moe_routing.get("active_routed_params_b", 0))
                if ml <= 0 or ml > layers:
                    errors.append(f"{repo}: invalid moe_layers={ml} (layers={layers})")
                if rb <= 0 or ab <= 0 or ab > rb or rb > total_b or ab > active_b:
                    errors.append(f"{repo}: invalid moe_routing params routed={rb} active_routed={ab} total={total_b} active={active_b}")

    return errors


def fetch_entry_from_hf(
    entry: dict[str, Any],
    timeout: float,
    retries: int = 3,
) -> tuple[dict[str, Any], list[str]]:
    repo_id = entry["repo_id"]
    cfg_repo = entry.get("config_mirror") or repo_id
    diffs: list[str] = []

    api_url = f"https://huggingface.co/api/models/{repo_id}"
    cfg_url = f"https://huggingface.co/{cfg_repo}/raw/main/config.json"

    api_meta = fetch_json(api_url, timeout=timeout, retries=retries)
    raw_cfg = fetch_json(cfg_url, timeout=timeout, retries=retries)
    cfg = extract_text_config(raw_cfg)

    updated = dict(entry)

    # Parameter count from HF safetensors.total (skip overwriting TEXT_ONLY_PARAM_REPOS overrides).
    st_total = (api_meta.get("safetensors") or {}).get("total")
    if isinstance(st_total, (int, float)) and st_total > 0 and repo_id not in TEXT_ONLY_PARAM_REPOS:
        remote_b = round(float(st_total) / 1e9, 3)
        if abs(remote_b - float(entry["total_params_b"])) > 0.02:
            diffs.append(f"{repo_id}: total_params_b local={entry['total_params_b']} remote={remote_b}")
            updated["total_params_b"] = remote_b
            if entry["architecture"] == "Dense":
                updated["active_params_b"] = remote_b

    num_layers = int(cfg.get("num_hidden_layers") or cfg["num_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    head_dim = int(cfg.get("head_dim") or (int(cfg["hidden_size"]) // num_heads))
    max_ctx = int(cfg.get("max_position_embeddings", entry["max_context"]))
    vocab_size = int(cfg.get("vocab_size", raw_cfg.get("vocab_size", entry["vocab_size"])))
    if "tie_word_embeddings" in cfg and cfg["tie_word_embeddings"] is not None:
        tied = bool(cfg["tie_word_embeddings"])
    elif "tie_word_embeddings" in raw_cfg and raw_cfg["tie_word_embeddings"] is not None:
        tied = bool(raw_cfg["tie_word_embeddings"])
    else:
        tied = bool(entry["tied_embeddings"])
    kv_attention = derive_kv_attention(entry, cfg)

    checks = [
        ("num_layers", num_layers),
        ("num_attention_heads", num_heads),
        ("num_kv_heads", num_kv_heads),
        ("head_dim", head_dim),
        ("max_context", max_ctx),
        ("vocab_size", vocab_size),
        ("tied_embeddings", tied),
        ("kv_attention", kv_attention),
    ]
    for field, remote_val in checks:
        if entry.get(field) != remote_val:
            diffs.append(f"{repo_id}: {field} local={entry.get(field)!r} remote={remote_val!r}")
            updated[field] = remote_val

    if entry.get("architecture") == "MoE":
        moe_remote = derive_moe_routing(cfg)
        if moe_remote is not None and entry.get("moe_routing") != moe_remote:
            diffs.append(f"{repo_id}: moe_routing local={entry.get('moe_routing')!r} remote={moe_remote!r}")
            updated["moe_routing"] = moe_remote

    return updated, diffs


def run_self_test() -> int:
    """Deterministic offline tests covering retries, exit code semantics, and MoE routing math."""
    sleeps: list[float] = []
    calls = {"n": 0}

    def flaky_then_ok(_req: Any, timeout: float = 0) -> io.BytesIO:
        calls["n"] += 1
        if calls["n"] == 1:
            hdrs = {"Retry-After": "1"}
            raise urllib.error.HTTPError("https://example.invalid", 429, "Too Many Requests", hdrs, None)
        if calls["n"] == 2:
            raise urllib.error.URLError("temporary reset")
        return io.BytesIO(b'{"ok": true}')

    data = fetch_json(
        "https://example.invalid/test",
        retries=3,
        backoff_base=0.1,
        _urlopen=flaky_then_ok,
        _sleep=sleeps.append,
    )
    assert data == {"ok": True} and calls["n"] == 3 and sleeps == [1.0, 0.2]

    def always_503(_req: Any, timeout: float = 0) -> Any:
        raise urllib.error.HTTPError("https://example.invalid", 503, "Unavailable", {}, None)

    try:
        fetch_json("https://example.invalid/down", retries=2, backoff_base=0.01, _urlopen=always_503, _sleep=lambda _d: None)
        raise AssertionError("expected TransientNetworkError")
    except TransientNetworkError:
        pass

    def hard_404(_req: Any, timeout: float = 0) -> Any:
        calls["n404"] = calls.get("n404", 0) + 1
        raise urllib.error.HTTPError("https://example.invalid", 404, "Not Found", {}, None)

    try:
        fetch_json("https://example.invalid/404", retries=3, backoff_base=0.01, _urlopen=hard_404, _sleep=lambda _d: None)
        raise AssertionError("expected 404 HTTPError")
    except urllib.error.HTTPError as exc:
        assert exc.code == 404 and calls["n404"] == 1

    # Verify ERNIE-4.5 moe_layer_start_index=1 & Hunyuan-A13B list moe_intermediate_size/moe_topk
    ernie = derive_moe_routing({
        "num_hidden_layers": 28,
        "hidden_size": 2560,
        "moe_intermediate_size": 1536,
        "moe_num_experts": 64,
        "moe_k": 6,
        "moe_layer_start_index": 1,
    })
    assert ernie == {"moe_layers": 27, "routed_expert_params_b": 20.384, "active_routed_params_b": 1.911}, ernie

    hunyuan = derive_moe_routing({
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "moe_intermediate_size": [3072] * 32,
        "num_experts": 64,
        "moe_topk": [8] * 32,
    })
    assert hunyuan == {"moe_layers": 32, "routed_expert_params_b": 77.309, "active_routed_params_b": 9.664}, hunyuan

    mla = derive_kv_attention(
        {"kv_attention": {"kind": "mla", "kv_lora_rank": 512, "qk_rope_head_dim": 64}},
        {
            "num_hidden_layers": 61,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "qk_nope_head_dim": 128,
            "v_head_dim": 128,
        },
    )
    assert mla == {
        "kind": "mla",
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "qk_nope_head_dim": 128,
        "v_head_dim": 128,
    }, mla

    print("sync_models self-test PASSED: retry_backoff=OK, transient_503=OK, no_retry_404=OK, moe_routing=OK, mla_dims=OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate or synchronize data/models.json against Hugging Face primary sources."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Validate data/models.json schema and check Hugging Face for upstream drift.",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="Fetch upstream Hugging Face configs and update data/models.json in place.",
    )
    mode.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic offline tests for retry logic, exit codes, and MoE derivation.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live Hugging Face HTTP requests (with --check, validates local file only).",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=default_models_path(),
        help="Path to models.json (default: data/models.json).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP request timeout in seconds (default: 20).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Retry attempts on HTTP 429/5xx or transient network errors (default: 3).",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.write and args.offline:
        print("Error: --write cannot be combined with --offline.", file=sys.stderr)
        return 2

    if not args.file.exists():
        print(f"Error: registry file not found: {args.file}", file=sys.stderr)
        return 1

    data = json.loads(args.file.read_text(encoding="utf-8"))
    local_errors = validate_registry_local(args.file, data)
    if local_errors:
        print("Local registry validation failed:", file=sys.stderr)
        for err in local_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.offline:
        print(
            f"OK: {len(data['models'])} models validated offline "
            f"({args.file.stat().st_size} bytes < {MAX_REGISTRY_BYTES})."
        )
        return 0

    all_diffs: list[str] = []
    updated_models: list[dict[str, Any]] = []
    for entry in data["models"]:
        try:
            updated, diffs = fetch_entry_from_hf(entry, timeout=args.timeout, retries=args.retries)
        except TransientNetworkError as exc:
            print(f"Transient error fetching {entry['repo_id']}: {exc}", file=sys.stderr)
            return EXIT_TRANSIENT_NETWORK
        except (urllib.error.HTTPError, KeyError, json.JSONDecodeError) as exc:
            print(f"Error fetching {entry['repo_id']}: {exc}", file=sys.stderr)
            return 1
        updated_models.append(updated)
        all_diffs.extend(diffs)

    if args.check:
        if all_diffs:
            print("Registry drift detected against Hugging Face:", file=sys.stderr)
            for d in all_diffs:
                print(f"  - {d}", file=sys.stderr)
            return 1
        print(f"OK: all {len(updated_models)} models match Hugging Face upstream metadata.")
        return 0

    data["verified_date"] = date.today().isoformat()
    data["models"] = updated_models
    rendered = json.dumps(data, indent=2) + "\n"
    if len(rendered.encode("utf-8")) >= MAX_REGISTRY_BYTES:
        print("Error: updated models.json would exceed 50 KB size budget.", file=sys.stderr)
        return 1
    args.file.write_bytes(rendered.encode("utf-8"))
    print(f"Updated {args.file} ({len(updated_models)} models, {len(all_diffs)} field change(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
