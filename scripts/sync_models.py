#!/usr/bin/env python3
"""Synchronize and validate data/models.json against Hugging Face primary sources.

Uses strictly Python 3 standard library modules (urllib.request, json, argparse, pathlib).
Supports:
  --check            Validate schema/invariants and check live Hugging Face metadata for drift.
  --check --offline  Validate local data/models.json schema, invariants, and size (< 50 KB) only.
  --write            Fetch live Hugging Face metadata and update data/models.json in place.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

MAX_REGISTRY_BYTES = 50 * 1024
USER_AGENT = "which-model-ai-sync/0.1"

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


def fetch_json(url: str, timeout: float = 20.0) -> dict[str, Any]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Unwraps multimodal configs (e.g., Gemma 3) that nest LLM fields under `text_config`."""
    text_cfg = cfg.get("text_config")
    return text_cfg if isinstance(text_cfg, dict) else cfg


def derive_kv_attention(entry: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    num_layers = int(cfg.get("num_hidden_layers") or cfg["num_layers"])
    if cfg.get("kv_lora_rank") and cfg.get("qk_rope_head_dim"):
        return {
            "kind": "mla",
            "kv_lora_rank": int(cfg["kv_lora_rank"]),
            "qk_rope_head_dim": int(cfg["qk_rope_head_dim"]),
        }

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
        elif kind != "standard_gqa":
            errors.append(f"{repo}: unknown kv_attention.kind={kind!r}")

    return errors


def fetch_entry_from_hf(entry: dict[str, Any], timeout: float) -> tuple[dict[str, Any], list[str]]:
    repo_id = entry["repo_id"]
    cfg_repo = entry.get("config_mirror") or repo_id
    diffs: list[str] = []

    api_url = f"https://huggingface.co/api/models/{repo_id}"
    cfg_url = f"https://huggingface.co/{cfg_repo}/raw/main/config.json"

    api_meta = fetch_json(api_url, timeout=timeout)
    raw_cfg = fetch_json(cfg_url, timeout=timeout)
    cfg = extract_text_config(raw_cfg)

    updated = dict(entry)

    # Parameter count from HF safetensors.total (skip overwriting Gemma 3 text-only overrides).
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

    return updated, diffs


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
    args = parser.parse_args(argv)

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
            updated, diffs = fetch_entry_from_hf(entry, timeout=args.timeout)
        except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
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
    args.file.write_text(rendered, encoding="utf-8")
    print(f"Updated {args.file} ({len(updated_models)} models, {len(all_diffs)} field change(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
