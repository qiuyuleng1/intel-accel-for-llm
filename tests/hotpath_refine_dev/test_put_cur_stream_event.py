#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests of KVStore.put() called while the GPU is still computing the blocks to save. Run inside
the dev container from the repo root, with the environment of setvars.sh:

    python3 tests/hotpath_refine_dev/test_put_cur_stream_event.py [-v]

Round trips are checked bit-exactly, so lossy truncation is off.
"""

import hashlib
import os
import time
import unittest

os.environ["IAXL_KV_LOSSY_TRUNC"] = "0"

import torch  # noqa: E402
from iaxl import KVStore  # noqa: E402

NUM_LAYERS = 32
NUM_BLOCKS = 256
BLOCK_SHAPE = (2, 16, 128)
SAVED_BLOCKS = 64
SRC_START = 1
SRC_END = SRC_START + SAVED_BLOCKS
FIRST_DST_START = SRC_END
SECOND_DST_START = FIRST_DST_START + SAVED_BLOCKS
STALE_VALUE = -123.5
GPU_OPS_PER_LAYER = 3


def make_hashes(prefix: str, count: int) -> list[str]:
    hashes = []
    for index in range(count):
        hashes.append(hashlib.sha256(f"{prefix}:{index}".encode()).hexdigest())
    return hashes


class TestPutCurStreamEvent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.generator = torch.Generator(device="cuda:0")
        cls.generator.manual_seed(2026)
        cls.layer_names = []
        cls.kv_caches = {}
        for layer_index in range(NUM_LAYERS):
            layer_name = str(layer_index)
            cls.layer_names.append(layer_name)
            cls.kv_caches[layer_name] = torch.full(
                (NUM_BLOCKS, *BLOCK_SHAPE), STALE_VALUE, dtype=torch.bfloat16, device="cuda:0"
            )
        cls.gpu_work_left = torch.randn(
            (4096, 4096), dtype=torch.bfloat16, device="cuda:0", generator=cls.generator
        )
        cls.gpu_work_right = torch.randn(
            (4096, 4096), dtype=torch.bfloat16, device="cuda:0", generator=cls.generator
        )
        for _ in range(4):
            torch.matmul(cls.gpu_work_left, cls.gpu_work_right)
        torch.cuda.synchronize()
        cls.src_ids = list(range(SRC_START, SRC_END))
        cls.store = KVStore(
            model_name="put_cur_stream_event_ut", kv_caches=cls.kv_caches, rank=0, tp_size=1
        )
        warmup_batch = cls.store.prepare_put_batch(cls.src_ids, make_hashes("warmup", SAVED_BLOCKS))
        cls.store.put_wait(cls.store.put(warmup_batch))

    @classmethod
    def tearDownClass(cls):
        cls.store.stop()

    def make_expected_blocks(self):
        expected = {}
        for layer_index, layer_name in enumerate(self.layer_names):
            blocks = torch.randn(
                (SAVED_BLOCKS, *BLOCK_SHAPE),
                dtype=torch.bfloat16,
                device="cuda:0",
                generator=self.generator,
            )
            blocks.mul_(0.1).add_(float(layer_index + 1))
            expected[layer_name] = blocks
        return expected

    def reset_blocks(self, dst_start):
        for layer_name in self.layer_names:
            self.kv_caches[layer_name][SRC_START:SRC_END].fill_(STALE_VALUE)
            self.kv_caches[layer_name][dst_start : dst_start + SAVED_BLOCKS].zero_()
        torch.cuda.synchronize()

    def put_layers_behind_gpu_work(self, put_batch, expected):
        """Per layer: queue slow GPU work, then the write of the blocks, and put() right away."""
        put_tasks = []
        for layer_name in self.layer_names:
            for _ in range(GPU_OPS_PER_LAYER):
                torch.matmul(self.gpu_work_left, self.gpu_work_right)
            self.kv_caches[layer_name][SRC_START:SRC_END].copy_(expected[layer_name])
            put_tasks.append(self.store.put(put_batch, layer_names=[layer_name]))
        return put_tasks

    def compare_loaded_blocks(self, dst_start, expected):
        torch.cuda.synchronize()
        for layer_name in self.layer_names:
            loaded = self.kv_caches[layer_name][dst_start : dst_start + SAVED_BLOCKS]
            self.assertTrue(torch.equal(loaded, expected[layer_name]), f"layer {layer_name}")

    def test_put_returns_before_gpu_finishes_and_saves_the_final_blocks(self):
        hashes = make_hashes("returns_early", SAVED_BLOCKS)
        expected = self.make_expected_blocks()
        self.reset_blocks(FIRST_DST_START)
        put_batch = self.store.prepare_put_batch(self.src_ids, hashes)

        start = time.perf_counter()
        put_tasks = self.put_layers_behind_gpu_work(put_batch, expected)
        submitted_ms = (time.perf_counter() - start) * 1e3
        torch.cuda.synchronize()
        gpu_done_ms = (time.perf_counter() - start) * 1e3
        print(f"all put() returned after {submitted_ms:.2f} ms, GPU finished after {gpu_done_ms:.2f} ms")
        self.assertLess(submitted_ms, gpu_done_ms * 0.5)

        for tasks in put_tasks:
            self.store.put_wait(tasks)
        dst_ids = list(range(FIRST_DST_START, FIRST_DST_START + SAVED_BLOCKS))
        self.store.get_wait(self.store.get(dst_ids, hashes))
        self.compare_loaded_blocks(FIRST_DST_START, expected)

    def test_get_of_blocks_whose_put_still_waits_for_the_gpu(self):
        hashes = make_hashes("get_while_pending", SAVED_BLOCKS)
        expected = self.make_expected_blocks()
        self.reset_blocks(SECOND_DST_START)
        put_batch = self.store.prepare_put_batch(self.src_ids, hashes)

        put_tasks = self.put_layers_behind_gpu_work(put_batch, expected)
        dst_ids = list(range(SECOND_DST_START, SECOND_DST_START + SAVED_BLOCKS))
        get_tasks = self.store.get(dst_ids, hashes)
        self.store.get_wait(get_tasks)
        for tasks in put_tasks:
            self.store.put_wait(tasks)
        self.compare_loaded_blocks(SECOND_DST_START, expected)


if __name__ == "__main__":
    unittest.main()
