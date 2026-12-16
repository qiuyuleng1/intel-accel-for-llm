#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark of one forward step that saves blocks layer by layer: every layer queues GPU work
on the compute stream and then calls KVStore.put() for that layer, as vLLM's save_kv_layer() does.
Run inside the dev container from the repo root, with the environment of setvars.sh:

    python3 tests/hotpath_refine_dev/bench_put_cur_stream.py --output samples.json \
        [--baseline-samples baseline_samples.json]

The script measures the build it runs on. Run it on the build before and on the build after a
change; --baseline-samples prints both side by side.
"""

import argparse
import hashlib
import json
import statistics
import time
from dataclasses import dataclass

import torch
from iaxl import KVStore

NUM_LAYERS = 64
NUM_BLOCKS = 2048
# 16 KB per block: Qwen3-32B with TP=2.
BLOCK_SHAPE = (2, 16, 256)
WARMUP_ROUNDS = 1
TIMED_ROUNDS = 10
METRICS = ("main_thread_ms", "step_done_ms", "all_done_ms")


@dataclass
class Scenario:
    name: str
    saved_blocks: int
    gpu_ops_per_layer: int


@dataclass
class StepTimes:
    main_thread_ms: float
    step_done_ms: float
    all_done_ms: float


SCENARIOS = [
    Scenario("400 blocks/layer, 1 GPU op/layer", 400, 1),
    Scenario("2000 blocks/layer, 1 GPU op/layer", 2000, 1),
    Scenario("400 blocks/layer, 50 GPU ops/layer", 400, 50),
    Scenario("2000 blocks/layer, 50 GPU ops/layer", 2000, 50),
]


def make_hashes(prefix: str, count: int) -> list[str]:
    hashes = []
    for index in range(count):
        hashes.append(hashlib.sha256(f"{prefix}:{index}".encode()).hexdigest())
    return hashes


def queue_gpu_work(gpu_work_left, gpu_work_right, gpu_ops_per_layer):
    for _ in range(gpu_ops_per_layer):
        torch.matmul(gpu_work_left, gpu_work_right)


def run_gpu_only_step(layer_names, scenario, gpu_work_left, gpu_work_right) -> float:
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in layer_names:
        queue_gpu_work(gpu_work_left, gpu_work_right, scenario.gpu_ops_per_layer)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3


def run_saving_step(store, layer_names, scenario, put_batch, gpu_work_left, gpu_work_right) -> StepTimes:
    torch.cuda.synchronize()
    start = time.perf_counter()
    put_tasks = []
    for layer_name in layer_names:
        queue_gpu_work(gpu_work_left, gpu_work_right, scenario.gpu_ops_per_layer)
        put_tasks.append(store.put(put_batch, layer_names=[layer_name]))
    main_thread_ms = (time.perf_counter() - start) * 1e3
    torch.cuda.synchronize()
    step_done_ms = (time.perf_counter() - start) * 1e3
    for tasks in put_tasks:
        store.put_wait(tasks)
    all_done_ms = (time.perf_counter() - start) * 1e3
    return StepTimes(main_thread_ms, step_done_ms, all_done_ms)


def run_scenario(store, layer_names, scenario, gpu_work_left, gpu_work_right) -> dict[str, list[float]]:
    samples = {"gpu_only_ms": []}
    for metric in METRICS:
        samples[metric] = []
    block_ids = list(range(1, scenario.saved_blocks + 1))
    for round_index in range(WARMUP_ROUNDS + TIMED_ROUNDS):
        gpu_only_ms = run_gpu_only_step(layer_names, scenario, gpu_work_left, gpu_work_right)
        hashes = make_hashes(f"{scenario.name}:{round_index}", scenario.saved_blocks)
        put_batch = store.prepare_put_batch(block_ids, hashes)
        step_times = run_saving_step(
            store, layer_names, scenario, put_batch, gpu_work_left, gpu_work_right
        )
        if round_index < WARMUP_ROUNDS:
            continue
        samples["gpu_only_ms"].append(gpu_only_ms)
        samples["main_thread_ms"].append(step_times.main_thread_ms)
        samples["step_done_ms"].append(step_times.step_done_ms)
        samples["all_done_ms"].append(step_times.all_done_ms)
    return samples


def mean_median(values: list[float]) -> str:
    return f"{statistics.mean(values):.3f}/{statistics.median(values):.3f}"


def print_samples(all_samples: dict[str, dict[str, list[float]]]) -> None:
    print("\n=== this build: mean/median ms ===")
    for scenario_name, samples in all_samples.items():
        print(f"[{scenario_name}] n={len(samples['step_done_ms'])}")
        print(f"    gpu_only     (no save, GPU finished)            {mean_median(samples['gpu_only_ms'])}")
        print(f"    main_thread  (last put() returned)              {mean_median(samples['main_thread_ms'])}")
        print(f"    step_done    (puts returned and GPU finished)   {mean_median(samples['step_done_ms'])}")
        print(f"    all_done     (blocks compressed into the pool)  {mean_median(samples['all_done_ms'])}")


def print_comparison(baseline_samples, all_samples) -> None:
    print("\n=== baseline build vs this build: mean/median ms, change of the mean ===")
    for scenario_name, samples in all_samples.items():
        print(f"[{scenario_name}]")
        for metric in ("gpu_only_ms",) + METRICS:
            baseline_values = baseline_samples[scenario_name][metric]
            values = samples[metric]
            change = (statistics.mean(values) / statistics.mean(baseline_values) - 1.0) * 100.0
            print(
                f"    {metric:<15} baseline {mean_median(baseline_values)} (n={len(baseline_values)})"
                f"  this build {mean_median(values)} (n={len(values)})  {change:+.1f}%"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline-samples")
    args = parser.parse_args()

    generator = torch.Generator(device="cuda:0")
    generator.manual_seed(2026)
    layer_names = []
    kv_caches = {}
    for layer_index in range(NUM_LAYERS):
        layer_name = str(layer_index)
        layer_names.append(layer_name)
        blocks = torch.randn(
            (NUM_BLOCKS, *BLOCK_SHAPE), dtype=torch.bfloat16, device="cuda:0", generator=generator
        )
        blocks.mul_(0.05).add_(1.0)
        kv_caches[layer_name] = blocks
    gpu_work_left = torch.randn((4096, 5120), dtype=torch.bfloat16, device="cuda:0", generator=generator)
    gpu_work_right = torch.randn((5120, 1024), dtype=torch.bfloat16, device="cuda:0", generator=generator)
    queue_gpu_work(gpu_work_left, gpu_work_right, 5)
    torch.cuda.synchronize()

    store = KVStore(model_name="bench_put_cur_stream", kv_caches=kv_caches, rank=0, tp_size=1)
    all_samples = {}
    try:
        for scenario in SCENARIOS:
            all_samples[scenario.name] = run_scenario(
                store, layer_names, scenario, gpu_work_left, gpu_work_right
            )
            print(f"done: {scenario.name}", flush=True)
    finally:
        store.stop()

    with open(args.output, "w") as output_file:
        json.dump(all_samples, output_file, indent=1)
    print_samples(all_samples)
    if args.baseline_samples:
        with open(args.baseline_samples) as baseline_file:
            print_comparison(json.load(baseline_file), all_samples)


if __name__ == "__main__":
    main()
