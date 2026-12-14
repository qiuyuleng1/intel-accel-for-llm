import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch

from iaxl import KVStore, torch_ext
from iaxl.kvflow.flow import KVFlow


def make_chunk_labels(prefix: str, count: int):
    labels = []
    for idx in range(count):
        labels.append(f"{prefix}_{idx:06d}")
    return labels


def make_layer_names(count: int):
    names = []
    for idx in range(count):
        names.append(f"layer_{idx}")
    return names


class TestOpt12Rebased(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="iaxl_opt12_ut_")
        os.environ["IAXL_CACHE_DIR"] = self.tmpdir
        os.environ["IAXL_DDR_POOL_SIZE_GB"] = "1"

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_gpu_mixed_page_sizes_put_get_and_evict(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        num_blocks = 128
        kv_caches = {}
        layer_names = []
        for idx in range(16):
            name = f"mix_layer_{idx}"
            layer_names.append(name)
            if idx % 2 == 0:
                kv_caches[name] = torch.empty((num_blocks, 2, 16, 128), dtype=torch.bfloat16, device="cuda:0")
            else:
                kv_caches[name] = torch.empty((num_blocks, 2, 16, 256), dtype=torch.bfloat16, device="cuda:0")

        store = KVStore(
            model_name="test_mixed",
            kv_caches=kv_caches,
            rank=0,
            tp_size=1,
        )
        try:
            gen = torch.Generator(device="cuda:0")
            gen.manual_seed(1234)
            expected = {}
            for name in layer_names:
                kv_caches[name].copy_(torch.randn(kv_caches[name].shape, dtype=torch.bfloat16, device="cuda:0", generator=gen))
                expected[name] = kv_caches[name].clone()

            labels = make_chunk_labels("mix", 64)
            put_indices = list(range(64))
            task = store.put(put_indices, labels)
            store.put_wait(task)

            for name in layer_names:
                kv_caches[name].zero_()
            torch.cuda.synchronize()

            get_indices = list(range(64, 128))
            task = store.get(get_indices, labels)
            store.get_wait(task)
            torch.cuda.synchronize()

            for name in layer_names:
                src = expected[name][:64]
                dst = kv_caches[name][64:128]
                self.assertTrue(torch.equal(src, dst), f"mismatch on {name}")

            flow = store.tensorzip
            evict_keys = []
            for lbl in labels[:16]:
                evict_keys.append(f"kv:{lbl}")
            flow.mem.evict_labels(evict_keys)

            reput_labels = labels[:16]
            for name in layer_names:
                kv_caches[name][:16].copy_(expected[name][:16])
            torch.cuda.synchronize()
            task = store.put(list(range(16)), reput_labels)
            store.put_wait(task)

            for name in layer_names:
                kv_caches[name][64:128].zero_()
            torch.cuda.synchronize()
            task = store.get(get_indices, labels)
            store.get_wait(task)
            torch.cuda.synchronize()

            for name in layer_names:
                self.assertTrue(torch.equal(expected[name][:64], kv_caches[name][64:128]), f"mismatch after re-put on {name}")
        finally:
            store.stop()

    def test_gpu_disk_reload_and_lookup_cache_refresh(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        num_blocks = 64
        layer_names = make_layer_names(8)
        kv_caches = {}
        expected = {}
        gen = torch.Generator(device="cuda:0")
        gen.manual_seed(5678)
        for name in layer_names:
            t = torch.randn((num_blocks, 2, 16, 128), dtype=torch.bfloat16, device="cuda:0", generator=gen)
            kv_caches[name] = t
            expected[name] = t.clone()

        store = KVStore(
            model_name="test_disk",
            kv_caches=kv_caches,
            rank=0,
            tp_size=1,
        )
        try:
            labels = make_chunk_labels("disk", 32)
            put_indices = list(range(32))
            task = store.put(put_indices, labels)
            store.put_wait(task)

            for name in layer_names:
                kv_caches[name][32:64].zero_()
            torch.cuda.synchronize()

            task = store.get(list(range(32, 64)), labels)
            store.get_wait(task)
            torch.cuda.synchronize()
            for name in layer_names:
                self.assertTrue(torch.equal(expected[name][:32], kv_caches[name][32:64]), f"mem hit mismatch on {name}")

            flow = store.tensorzip
            flow.record.sync()
            persisted = flow.mem.persist_groups(64)
            self.assertEqual(len(persisted), 32)
            evict_keys = []
            for lbl in labels:
                evict_keys.append(f"kv:{lbl}")
            flow.mem.evict_labels(evict_keys)
            self.assertEqual(flow.mem.group_count, 0)

            for name in layer_names:
                kv_caches[name][32:64].zero_()
            torch.cuda.synchronize()

            task = store.get(list(range(32, 64)), labels)
            store.get_wait(task)
            torch.cuda.synchronize()
            for name in layer_names:
                self.assertTrue(torch.equal(expected[name][:32], kv_caches[name][32:64]), f"disk reload mismatch on {name}")
            self.assertGreater(flow.mem.hits_in_storage, 0)
        finally:
            store.stop()

    def test_unzip_from_mem_batch_with_list_and_single_layer_compat(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        num_blocks = 32
        layer_names = make_layer_names(4)
        kv_caches = {}
        expected = {}
        gen = torch.Generator(device="cuda:0")
        gen.manual_seed(9012)
        for name in layer_names:
            t = torch.randn((num_blocks, 2, 16, 128), dtype=torch.bfloat16, device="cuda:0", generator=gen)
            kv_caches[name] = t
            expected[name] = t.clone()

        flow = KVFlow(
            persist_dir="compat_rank0",
            cache_size_gb=0.5,
            rank=0,
            kv_caches=kv_caches,
        )
        try:
            labels = make_chunk_labels("cmp", 16)
            put_tasks = flow.put("lbl", layer_names, list(range(16)), labels)
            flow.put_wait(put_tasks)

            for name in layer_names:
                kv_caches[name][16:32].zero_()
            torch.cuda.synchronize()

            page_bytes = torch_ext.get_kv_pool(layer_names[0]).page_bytes
            allocs = []
            ctxs = []
            raw_lists = []
            for name in layer_names:
                ctx = flow._create_ctx(name, torch_ext.GpuTransferDirection.H2D, "compat", flow.get_stream)
                alloc = flow.chunk_pool.allocate(16, page_bytes)
                self.assertIsNotNone(alloc)
                ctxs.append(ctx)
                allocs.append(alloc)
                raw_lists.append(list(alloc.indices))

            chunk_batch = torch_ext.prepare_chunk_batch(
                flow.mem, "lbl", labels, list(range(16, 32))
            )
            torch_ext.unzip_from_mem_batch(
                ctxs,
                flow.mem,
                chunk_batch,
                layer_names,
                raw_lists,
                [0, 0, 0, 0],
                0,
                [-1, -1, -1, -1],
            )
            for idx in range(len(layer_names)):
                ctxs[idx].unzip_wait()
                ctxs[idx].xfer_wait()
                flow.chunk_pool.release(allocs[idx])
            torch.cuda.synchronize()

            for name in layer_names:
                self.assertTrue(torch.equal(expected[name][:16], kv_caches[name][16:32]), f"raw list batch mismatch on {name}")

            kv_caches[layer_names[0]][16:32].zero_()
            torch.cuda.synchronize()
            ctx0 = flow._create_ctx(layer_names[0], torch_ext.GpuTransferDirection.H2D, "single", flow.get_stream)
            alloc0 = flow.chunk_pool.allocate(16, page_bytes)
            ctx0.unzip_from_mem(flow.mem, "lbl", layer_names[0], labels, list(range(16, 32)), list(alloc0.indices))
            ctx0.unzip_wait()
            ctx0.xfer_wait()
            flow.chunk_pool.release(alloc0)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(expected[layer_names[0]][:16], kv_caches[layer_names[0]][16:32]))
        finally:
            flow.stop()

    def test_staging_pool_exhaustion_flushes_without_deadlock(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        code = """
import os, shutil, tempfile, torch
from iaxl import KVStore

tmpdir = tempfile.mkdtemp(prefix="iaxl_exhaust_")
os.environ["IAXL_CACHE_DIR"] = tmpdir
os.environ["IAXL_DDR_POOL_SIZE_GB"] = "0.5"
try:
    num_blocks = 64
    kv_caches = {}
    expected = {}
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(42)
    for idx in range(16):
        name = f"ex_layer_{idx}"
        t = torch.randn((num_blocks, 2, 16, 128), dtype=torch.bfloat16, device="cuda:0", generator=gen)
        kv_caches[name] = t
        expected[name] = t.clone()

    store = KVStore(
        model_name="test_exhaust",
        kv_caches=kv_caches,
        rank=0,
        tp_size=1,
    )
    try:
        labels = []
        for i in range(32):
            labels.append(f"ex_{i:06d}")
        t_put = store.put(list(range(32)), labels)
        store.put_wait(t_put)
        for name in kv_caches:
            kv_caches[name][32:64].zero_()
        torch.cuda.synchronize()
        t_get = store.get(list(range(32, 64)), labels)
        store.get_wait(t_get)
        torch.cuda.synchronize()
        for name in kv_caches:
            assert torch.equal(expected[name][:32], kv_caches[name][32:64]), f"mismatch {name}"
    finally:
        store.stop()
finally:
    shutil.rmtree(tmpdir, ignore_errors=True)
print("EXHAUST_OK")
"""
        env = dict(os.environ)
        env["IAXL_STAGING_POOL_SIZE_GB"] = "0.002"
        env["IAXL_STAGING_SLOT_SIZE_KB"] = "16"
        res = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(res.returncode, 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}")
        self.assertIn("EXHAUST_OK", res.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
