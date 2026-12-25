#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import sys
import time
import urllib.request


def build_long_prompt(tag: str, repeat_blocks: int, port_num: str, cluster_name: str, region: str) -> str:
    paragraph = (
        f"Project {tag} quarterly architecture review note: "
        f"The telemetry gateway runs on port {port_num}, the primary storage cluster "
        f"is codenamed {cluster_name}, and the failover region is {region}. "
        "Each shard processes batches in deterministic order and reports "
        "checksums every sixty seconds to the coordinator node. "
    )
    sections = []
    for index in range(repeat_blocks):
        sections.append(f"[{tag} Section {index:03d}] {paragraph}")
    sections.append(
        "\nQuestion: Based on the architecture review notes above, state the "
        "telemetry gateway port, the primary storage cluster codename, and "
        "the failover region in one concise sentence.\nAnswer:"
    )
    return "\n".join(sections)


def send_completion(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    seed: int,
) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
    }
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start_time = time.perf_counter()
    with urllib.request.urlopen(request, timeout=600) as response:
        body = json.loads(response.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    text = body["choices"][0]["text"]
    usage = body.get("usage", {})
    return {
        "elapsed_ms": round(elapsed_ms, 2),
        "text": text,
        "usage": usage,
        "request_id": body.get("id", ""),
    }


def find_garbled_chars(text: str) -> list[str]:
    bad = []
    for ch in text:
        code = ord(ch)
        if ch == "\ufffd":
            bad.append("U+FFFD")
        elif code < 32 and ch not in ("\n", "\r", "\t"):
            bad.append(f"U+{code:04X}")
    return bad


def read_log_slice(serve_log: str, byte_offset: int) -> str:
    with open(serve_log, "rb") as log_file:
        log_file.seek(byte_offset)
        raw = log_file.read()
    return raw.decode("utf-8", errors="replace").replace("\r", "\n")


def parse_external_hits(serve_log: str, byte_offset: int) -> list[tuple[str, int]]:
    text = read_log_slice(serve_log, byte_offset)
    pattern = re.compile(
        r"get_num_new_matched_tokens, req-([^,]+), externally-cached tokens: (\d+)"
    )
    hits = []
    for match in pattern.finditer(text):
        hits.append((match.group(1), int(match.group(2))))
    return hits


def parse_probe_and_errors(serve_log: str) -> tuple[list[str], list[str]]:
    text = read_log_slice(serve_log, 0)
    probe_lines = []
    error_lines = []
    error_markers = (
        "Traceback (most recent call last)",
        "StagingPool exhausted",
        "RuntimeError:",
        "AssertionError:",
        "ValueError:",
    )
    for line in text.splitlines():
        if "[E2E_DRAIN_PROBE]" in line:
            probe_lines.append(line.strip())
        for marker in error_markers:
            if marker in line:
                error_lines.append(line.strip())
                break
    return probe_lines, error_lines


def run_concurrent_batch(
    base_url: str,
    model: str,
    items: list[dict],
    max_tokens: int,
    seed: int,
    concurrency: int,
) -> list[dict]:
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {}
        for item in items:
            future = pool.submit(
                send_completion,
                base_url,
                model,
                item["prompt"],
                max_tokens,
                seed,
            )
            future_map[future] = item
        for future in as_completed(future_map):
            item = future_map[future]
            response = future.result()
            garbled = find_garbled_chars(response["text"])
            missing_facts = []
            for fact in item["facts"]:
                if fact not in response["text"]:
                    missing_facts.append(fact)
            results.append(
                {
                    "tag": item["tag"],
                    "kind": item["kind"],
                    "elapsed_ms": response["elapsed_ms"],
                    "prompt_tokens": response["usage"].get("prompt_tokens", 0),
                    "completion_tokens": response["usage"].get("completion_tokens", 0),
                    "garbled": garbled,
                    "missing_facts": missing_facts,
                    "text_preview": response["text"][:160],
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--serve-log", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--repeat-blocks", type=int, default=80)
    parser.add_argument("--burst-repeat-blocks", type=int, default=140)
    parser.add_argument("--burst-prompts", type=int, default=8)
    parser.add_argument("--burst-extra-cold", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--burst-max-tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expect-min-groups", type=int, default=1)
    args = parser.parse_args()

    if args.repeat_blocks < 20:
        raise ValueError(f"repeat_blocks must be >= 20, got {args.repeat_blocks}")
    if args.burst_prompts < 1:
        raise ValueError(f"burst_prompts must be >= 1, got {args.burst_prompts}")

    base_url = f"http://127.0.0.1:{args.port}"

    single_prompt = build_long_prompt("Orion", args.repeat_blocks, "9443", "Nebula-7", "Zurich-West")
    cold_offset = os.path.getsize(args.serve_log)
    cold = send_completion(base_url, args.model, single_prompt, args.max_tokens, args.seed)
    time.sleep(3.0)
    warm_offset = os.path.getsize(args.serve_log)
    warm = send_completion(base_url, args.model, single_prompt, args.max_tokens, args.seed)

    cold_hits = parse_external_hits(args.serve_log, cold_offset)
    warm_hits = parse_external_hits(args.serve_log, warm_offset)
    max_warm_external_tokens = 0
    for _, tokens in warm_hits:
        if tokens > max_warm_external_tokens:
            max_warm_external_tokens = tokens

    cold_garbled = find_garbled_chars(cold["text"])
    warm_garbled = find_garbled_chars(warm["text"])
    expected_facts = ("9443", "Nebula-7", "Zurich-West")
    cold_missing_facts = []
    warm_missing_facts = []
    for fact in expected_facts:
        if fact not in cold["text"]:
            cold_missing_facts.append(fact)
        if fact not in warm["text"]:
            warm_missing_facts.append(fact)

    burst_cold_items = []
    for idx in range(args.burst_prompts):
        tag = f"BurstA{idx:02d}"
        port_num = str(9500 + idx)
        cluster_name = f"Vega-{idx + 1}"
        region = f"Osaka-{idx + 1}"
        burst_cold_items.append(
            {
                "tag": tag,
                "kind": "cold_fill",
                "prompt": build_long_prompt(tag, args.burst_repeat_blocks, port_num, cluster_name, region),
                "facts": (port_num, cluster_name, region),
            }
        )

    burst_cold_results = run_concurrent_batch(
        base_url,
        args.model,
        burst_cold_items,
        args.burst_max_tokens,
        args.seed,
        args.burst_prompts,
    )
    time.sleep(2.0)

    burst_mixed_items = []
    for item in burst_cold_items:
        burst_mixed_items.append(
            {
                "tag": item["tag"],
                "kind": "warm_replay",
                "prompt": item["prompt"],
                "facts": item["facts"],
            }
        )
    for idx in range(args.burst_extra_cold):
        tag = f"BurstCold{idx:02d}"
        port_num = str(9700 + idx)
        cluster_name = f"Lyra-{idx + 1}"
        region = f"Dublin-{idx + 1}"
        burst_mixed_items.append(
            {
                "tag": tag,
                "kind": "mixed_cold",
                "prompt": build_long_prompt(tag, args.burst_repeat_blocks, port_num, cluster_name, region),
                "facts": (port_num, cluster_name, region),
            }
        )

    mixed_offset = os.path.getsize(args.serve_log)
    burst_mixed_results = run_concurrent_batch(
        base_url,
        args.model,
        burst_mixed_items,
        args.burst_max_tokens,
        args.seed,
        len(burst_mixed_items),
    )
    time.sleep(2.0)
    mixed_hits = parse_external_hits(args.serve_log, mixed_offset)
    mixed_hit_count = 0
    for _, tokens in mixed_hits:
        if tokens > 0:
            mixed_hit_count += 1

    probe_lines, error_lines = parse_probe_and_errors(args.serve_log)
    has_bind_pool = False
    has_finish_blocks = False
    max_groups_seen = 0
    gpu_transitions = []
    worker_transitions = []
    for line in probe_lines:
        if "bind_gpu_block_pool" in line:
            has_bind_pool = True
        if "finish_request" in line:
            blocks_match = re.search(r"unique_blocks=(\d+)", line)
            groups_match = re.search(r"groups=(\d+)", line)
            if blocks_match and int(blocks_match.group(1)) > 0:
                has_finish_blocks = True
            if groups_match:
                groups_val = int(groups_match.group(1))
                if groups_val > max_groups_seen:
                    max_groups_seen = groups_val
        if "gpu_drain_transition" in line:
            gpu_transitions.append(line)
        if "worker_drain_transition" in line:
            worker_transitions.append(line)

    prompt_tokens = warm["usage"].get("prompt_tokens", 0)
    report = {
        "prompt_tokens": prompt_tokens,
        "cold": cold,
        "warm": warm,
        "cold_hits": cold_hits,
        "warm_hits": warm_hits,
        "max_warm_external_tokens": max_warm_external_tokens,
        "cold_garbled": cold_garbled,
        "warm_garbled": warm_garbled,
        "cold_missing_facts": cold_missing_facts,
        "warm_missing_facts": warm_missing_facts,
        "burst_cold_results": burst_cold_results,
        "burst_mixed_results": burst_mixed_results,
        "mixed_hit_count": mixed_hit_count,
        "mixed_hits_total_entries": len(mixed_hits),
        "probe_has_bind_pool": has_bind_pool,
        "probe_has_finish_blocks": has_finish_blocks,
        "probe_max_groups_seen": max_groups_seen,
        "probe_gpu_transitions": gpu_transitions,
        "probe_worker_transitions": worker_transitions,
        "probe_lines_count": len(probe_lines),
        "probe_lines": probe_lines,
        "error_lines": error_lines,
    }
    with open(args.output_json, "w", encoding="utf-8") as out_file:
        json.dump(report, out_file, indent=2, ensure_ascii=False)

    errors = []
    if prompt_tokens < 2048:
        errors.append(f"prompt_tokens too short: {prompt_tokens}")
    if max_warm_external_tokens <= 0:
        errors.append(f"warm request did not hit external KV cache: warm_hits={warm_hits}")
    if cold_garbled or warm_garbled:
        errors.append(f"garbled output detected: cold={cold_garbled} warm={warm_garbled}")
    if cold_missing_facts or warm_missing_facts:
        errors.append(
            f"missing expected facts: cold={cold_missing_facts} warm={warm_missing_facts}"
        )
    if mixed_hit_count < args.burst_prompts:
        errors.append(
            f"mixed replay hit count {mixed_hit_count} < expected {args.burst_prompts}"
        )
    for item in burst_cold_results + burst_mixed_results:
        if item["garbled"]:
            errors.append(f"{item['tag']} garbled={item['garbled']}")
        if item["missing_facts"]:
            errors.append(f"{item['tag']} missing_facts={item['missing_facts']}")
    if not has_bind_pool:
        errors.append("probe did not observe bind_gpu_block_pool")
    if not has_finish_blocks:
        errors.append("probe did not observe finish_request with unique_blocks > 0")
    if max_groups_seen < args.expect_min_groups:
        errors.append(
            f"probe max_groups_seen={max_groups_seen} < expect_min_groups={args.expect_min_groups}"
        )
    if error_lines:
        errors.append(f"serve.log errors found ({len(error_lines)}): {error_lines[:3]}")

    print(
        json.dumps(
            {
                "prompt_tokens": prompt_tokens,
                "max_warm_external_tokens": max_warm_external_tokens,
                "mixed_hit_count": mixed_hit_count,
                "probe_has_bind_pool": has_bind_pool,
                "probe_has_finish_blocks": has_finish_blocks,
                "probe_max_groups_seen": max_groups_seen,
                "gpu_transitions_count": len(gpu_transitions),
                "worker_transitions_count": len(worker_transitions),
                "error_lines_count": len(error_lines),
                "cold_text": cold["text"].strip(),
                "warm_text": warm["text"].strip(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        sys.exit(1)
    print("E2E_VERIFY_PASS")


if __name__ == "__main__":
    main()
