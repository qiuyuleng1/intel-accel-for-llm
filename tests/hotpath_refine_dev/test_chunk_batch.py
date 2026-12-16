#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Tests of the ChunkBatch put / get path. Run inside the dev container from the repo root, with
the environment of setvars.sh:

    python3 tests/hotpath_refine_dev/test_chunk_batch.py [-v]

Round trips are checked bit-exactly, so lossy truncation is off.
"""

import hashlib
import os
import unittest

os.environ["IAXL_KV_LOSSY_TRUNC"] = "0"

import torch  # noqa: E402
from iaxl import KVStore, torch_ext  # noqa: E402
from iaxl.torch_ext import Context, GpuTransferDirection  # noqa: E402
from kvshrink.kvshrink_connector import (  # noqa: E402
    KVShrinkConnector,
    KVShrinkConnectorMetadata,
    RequestMetadata,
)

NUM_LAYERS = 8
NUM_BLOCKS = 160
BLOCK_SHAPE = (2, 16, 128)
REQ_ID = "req1"


def make_hashes(prefix: str, count: int) -> list[str]:
    hashes = []
    for index in range(count):
        hashes.append(hashlib.sha256(f"{prefix}:{index}".encode()).hexdigest())
    return hashes


class TestChunkBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        generator = torch.Generator(device="cuda:0")
        generator.manual_seed(2026)
        cls.layer_names = []
        cls.kv_caches = {}
        for layer_index in range(NUM_LAYERS):
            layer_name = str(layer_index)
            cls.layer_names.append(layer_name)
            cls.kv_caches[layer_name] = torch.randn(
                (NUM_BLOCKS, *BLOCK_SHAPE),
                dtype=torch.bfloat16,
                device="cuda:0",
                generator=generator,
            )
        torch.cuda.synchronize()
        cls.store = KVStore(
            model_name="chunk_batch_ut", kv_caches=cls.kv_caches, rank=0, tp_size=1
        )

    @classmethod
    def tearDownClass(cls):
        cls.store.stop()

    def load_and_compare(self, src_ids, dst_ids, hashes, layer_names, label=None):
        expected = {}
        for layer_name in layer_names:
            expected[layer_name] = self.kv_caches[layer_name][src_ids]
            self.kv_caches[layer_name][dst_ids] = 0
        torch.cuda.synchronize()
        tasks = self.store.get(dst_ids, hashes, layer_names=layer_names, label=label)
        self.store.get_wait(tasks)
        torch.cuda.synchronize()
        for layer_name in layer_names:
            loaded = self.kv_caches[layer_name][dst_ids]
            self.assertTrue(torch.equal(expected[layer_name], loaded), f"layer {layer_name}")

    def save_one_forward(self, connector, vllm_layer_names, block_ids, block_hashes, dst_ids):
        saved_ids = []
        saved_hashes = []
        for block_id, block_hash in zip(block_ids, block_hashes):
            if block_id != 0:
                saved_ids.append(block_id)
                saved_hashes.append(block_hash)

        reqs_to_save = RequestMetadata()
        reqs_to_save.add_request(REQ_ID, (block_ids,), block_hashes)
        connector._connector_metadata = KVShrinkConnectorMetadata(
            reqs_to_load=RequestMetadata(),
            reqs_to_save=reqs_to_save,
            scheduled_req_ids={REQ_ID},
        )
        for vllm_layer_name in vllm_layer_names:
            layer_name = connector._layer_key[vllm_layer_name]
            connector.save_kv_layer(vllm_layer_name, self.kv_caches[layer_name], None)

        self.assertEqual(len(connector._put_batches), 1)
        put_batch = connector._put_batches[(REQ_ID, 0)]
        self.assertEqual(put_batch.block_indices, saved_ids)
        self.assertEqual(put_batch.block_hashs, saved_hashes)
        self.assertEqual(len(put_batch.chunk_batch), len(saved_ids))
        connector.wait_for_save()
        self.assertEqual(len(connector._put_batches), 0)

        for tasks in connector._current_put_tasks.pop(REQ_ID):
            self.store.put_wait(tasks)
        self.load_and_compare(saved_ids, dst_ids, saved_hashes, self.layer_names)

    def test_layerwise_put_with_shared_put_batch(self):
        src_ids = list(range(1, 25))
        dst_ids = list(range(64, 88))
        hashes = make_hashes("layerwise", len(src_ids))
        put_batch = self.store.prepare_put_batch(src_ids, hashes)
        put_tasks = []
        for layer_name in self.layer_names:
            put_tasks.append(self.store.put(put_batch, layer_names=[layer_name]))
        for tasks in put_tasks:
            self.store.put_wait(tasks)
        self.load_and_compare(src_ids, dst_ids, hashes, self.layer_names)

    def test_put_all_layers(self):
        src_ids = list(range(25, 49))
        dst_ids = list(range(88, 112))
        hashes = make_hashes("all_layers", len(src_ids))
        put_batch = self.store.prepare_put_batch(src_ids, hashes)
        tasks = self.store.put(put_batch)
        self.store.put_wait(tasks)
        self.load_and_compare(src_ids, dst_ids, hashes, self.layer_names)

    def test_put_layer_subset_with_label(self):
        src_ids = [50]
        dst_ids = [112]
        hashes = make_hashes("label", len(src_ids))
        layer_names = self.layer_names[:3]
        put_batch = self.store.prepare_put_batch(src_ids, hashes, label="mamba")
        tasks = self.store.put(put_batch, layer_names=layer_names)
        self.store.put_wait(tasks)
        self.load_and_compare(src_ids, dst_ids, hashes, layer_names, label="mamba")

    def test_connector_put_batches_follow_each_forward(self):
        connector = object.__new__(KVShrinkConnector)
        connector.kvstore = self.store
        connector.has_mamba = False
        connector._current_put_tasks = {}
        connector._put_batches = {}
        connector._layer_key = {}
        connector.layer_group = {}
        vllm_layer_names = []
        for layer_name in self.layer_names:
            vllm_layer_name = f"model.layers.{layer_name}.self_attn.attn"
            vllm_layer_names.append(vllm_layer_name)
            connector._layer_key[vllm_layer_name] = layer_name
            connector.layer_group[vllm_layer_name] = 0

        hashes = make_hashes("connector", 16)
        self.save_one_forward(
            connector, vllm_layer_names, [0, 1, 2, 0, 3, 4, 5, 6], hashes[:8], list(range(128, 134))
        )
        self.save_one_forward(
            connector, vllm_layer_names, [7, 8, 9, 10, 11, 12, 13, 14], hashes[8:], list(range(136, 144))
        )


class TestXferChunksBatchLists(unittest.TestCase):
    def test_copy_with_index_lists(self):
        gpu_blocks = torch.randn((16, *BLOCK_SHAPE), dtype=torch.bfloat16, device="cuda:0")
        torch.cuda.synchronize()
        cpu_blocks = torch.zeros((16, *BLOCK_SHAPE), dtype=torch.bfloat16).pin_memory()
        work_stream = torch.cuda.Stream()
        torch_ext.register_kv_pool_gpu("ut.gpu", gpu_blocks)
        torch_ext.register_kv_pool_cpu("ut.cpu", cpu_blocks)
        try:
            context = Context.create(
                "ut.gpu", "ut.cpu", GpuTransferDirection.D2H, "ut_xfer", work_stream=work_stream
            )
            context.xfer_chunks_batch([3, 5, 7], [0, 1, 2])
            context.xfer_finish()
            context.xfer_wait()
            context = None
        finally:
            torch_ext.unregister_kv_pool("ut.gpu")
            torch_ext.unregister_kv_pool("ut.cpu")
        self.assertTrue(torch.equal(cpu_blocks[[0, 1, 2]], gpu_blocks[[3, 5, 7]].cpu()))


if __name__ == "__main__":
    unittest.main()
