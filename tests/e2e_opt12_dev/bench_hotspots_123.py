import hashlib
import os
import shutil
import statistics
import tempfile
import time

import numpy as np
import torch

from iaxl import KVStore, torch_ext
from iaxl.kvflow.flow import KVFlow
from kvshrink.kvshrink_connector import ReqMeta


def make_hex_hashes(prefix: str, count: int):
    hashes = []
    for idx in range(count):
        digest = hashlib.sha256(f"{prefix}:{idx}".encode("utf-8")).hexdigest()
        hashes.append(digest)
    return hashes


def make_bytes_hashes(prefix: str, count: int):
    raw_hashes = []
    for idx in range(count):
        raw_hashes.append(hashlib.sha256(f"{prefix}:{idx}".encode("utf-8")).digest())
    return raw_hashes


def fmt_stats(samples_ms):
    mean_v = statistics.mean(samples_ms)
    med_v = statistics.median(samples_ms)
    return f"mean={mean_v:.3f}ms median={med_v:.3f}ms (n={len(samples_ms)})"


def bench_hotspot_1_put(tmpdir: str):
    print("\n================ HOTSPOT 1: WRITE PATH (PUT) ================")
    num_layers = 64
    num_chunks = 2000
    num_blocks = 2048
    kv_caches = {}
    layer_names = []
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(123)
    for idx in range(num_layers):
        name = str(idx)
        layer_names.append(name)
        kv_caches[name] = torch.randn((num_blocks, 2, 16, 128), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    torch.cuda.synchronize()

    req_hashes = []
    for r in range(6):
        req_hashes.append(make_hex_hashes(f"put_req_{r}", num_chunks))
    block_indices = list(range(num_chunks))

    req_meta = ReqMeta(block_ids=(list(range(1, num_chunks + 1)),), block_hashes=req_hashes[0])
    for_group_times = []
    for _ in range(10):
        t0 = time.perf_counter()
        for _layer in range(num_layers):
            req_meta.for_group(0)
        for_group_times.append((time.perf_counter() - t0) * 1e3)
    print(f"[1a] ReqMeta.for_group() x64 layers (2000 blocks): {fmt_stats(for_group_times)}")

    os.environ["IAXL_CACHE_DIR"] = os.path.join(tmpdir, "put_bench")
    os.environ["IAXL_DDR_POOL_SIZE_GB"] = "12"
    os.environ["IAXL_STAGING_POOL_SIZE_GB"] = "4"

    store = KVStore(model_name="bench_put", kv_caches=kv_caches, rank=0, tp_size=1)
    try:
        warmup_tasks = store.put(block_indices, req_hashes[0])
        store.put_wait(warmup_tasks)
        torch.cuda.synchronize()

        layerwise_submit_ms = []
        layerwise_total_ms = []
        for r in range(1, 4):
            t0 = time.perf_counter()
            all_tasks = []
            for name in layer_names:
                tasks = store.put(block_indices, req_hashes[r], layer_names=[name])
                all_tasks.append(tasks)
            t_sub = time.perf_counter()
            for tasks in all_tasks:
                store.put_wait(tasks)
            t_end = time.perf_counter()
            layerwise_submit_ms.append((t_sub - t0) * 1e3)
            layerwise_total_ms.append((t_end - t0) * 1e3)
        print(f"[1b] save_kv_layer pattern (64x 1-layer store.put): submit={fmt_stats(layerwise_submit_ms)} | total={fmt_stats(layerwise_total_ms)}")

        bulk_submit_ms = []
        bulk_total_ms = []
        for r in range(4, 6):
            t0 = time.perf_counter()
            tasks = store.put(block_indices, req_hashes[r])
            t_sub = time.perf_counter()
            store.put_wait(tasks)
            t_end = time.perf_counter()
            bulk_submit_ms.append((t_sub - t0) * 1e3)
            bulk_total_ms.append((t_end - t0) * 1e3)
        print(f"[1c] bulk store.put (1x 64-layer): submit={fmt_stats(bulk_submit_ms)} | total={fmt_stats(bulk_total_ms)}")

        flow = store.tensorzip
        alloc_indices_ms = []
        page_bytes = torch_ext.get_kv_pool("0").page_bytes
        for _ in range(5):
            allocs = []
            t0 = time.perf_counter()
            for _layer in range(num_layers):
                a = flow.chunk_pool.allocate(num_chunks, page_bytes)
                _ = a.indices
                allocs.append(a)
            t1 = time.perf_counter()
            for a in allocs:
                flow.chunk_pool.release(a)
            t2 = time.perf_counter()
            alloc_indices_ms.append(((t1 - t0) * 1e3, (t2 - t1) * 1e3))
        alloc_only = []
        rel_only = []
        for a_ms, r_ms in alloc_indices_ms:
            alloc_only.append(a_ms)
            rel_only.append(r_ms)
        print(f"[1d] StagingPool allocate + .indices (64x2000): {fmt_stats(alloc_only)}")
        print(f"[1e] StagingPool release (64x2000):             {fmt_stats(rel_only)}")
    finally:
        store.stop()


def bench_hotspot_2_has(tmpdir: str):
    print("\n================ HOTSPOT 2: SCHEDULER HAS / RECORD ================")
    num_chunks = 2000
    db_dir = os.path.join(tmpdir, "has_bench")
    os.makedirs(db_dir, exist_ok=True)
    db_path = os.path.join(db_dir, "chunks.db")

    rec_writer = torch_ext.Record(db_path, True)
    total_seeded = 100000
    batch_sz = 2000
    seeded_batches = []
    for b in range(total_seeded // batch_sz):
        hs = make_hex_hashes(f"seeded_{b}", batch_sz)
        rec_writer.submit("kv", hs)
        if b < 5:
            seeded_batches.append(hs)
    rec_writer.sync()
    rec_writer.shutdown()

    raw_hashes = make_bytes_hashes("hex_test", num_chunks)
    hex_ms = []
    for _ in range(20):
        t0 = time.perf_counter()
        out = []
        for bh in raw_hashes:
            out.append(bh.hex())
        hex_ms.append((time.perf_counter() - t0) * 1e3)
    print(f"[2a] block_hash.hex() x2000: {fmt_stats(hex_ms)}")

    rec = torch_ext.Record(db_path, False)
    try:
        hit100_hashes = seeded_batches[0]
        hit80_hashes = seeded_batches[1][:1600] + make_hex_hashes("miss80", 400)
        hit0_hashes = make_hex_hashes("miss0", num_chunks)

        for tag, hashes in [("hit100", hit100_hashes), ("hit80", hit80_hashes), ("hit0", hit0_hashes)]:
            has_only_ms = []
            for _ in range(10):
                t0 = time.perf_counter()
                res = rec.has("kv", hashes)
                has_only_ms.append((time.perf_counter() - t0) * 1e3)
            print(f"[2b] Record.has() only ({tag}, 100k DB): {fmt_stats(has_only_ms)}")

        for tag, hashes in [("hit100", hit100_hashes), ("hit80", hit80_hashes), ("hit0", hit0_hashes)]:
            seq_ms = []
            for _ in range(10):
                t0 = time.perf_counter()
                res = rec.has("kv", hashes)
                rec.touch("kv", hashes)
                mask = np.array(res, dtype=np.bool_)
                idx = np.argmin(mask)
                if not mask[idx]:
                    mask[idx + 1 :] = False
                    res = mask.tolist()
                seq_ms.append((time.perf_counter() - t0) * 1e3)
            rec.sync()
            print(f"[2c] Back-to-back has()+touch()+numpy ({tag}, 10 reqs): {fmt_stats(seq_ms)}")

        res_list = [True] * 1600 + [False] * 400
        np_ms = []
        py_ms = []
        for _ in range(50):
            t0 = time.perf_counter()
            mask = np.array(res_list, dtype=np.bool_)
            idx = np.argmin(mask)
            if not mask[idx]:
                mask[idx + 1 :] = False
                _ = mask.tolist()
            np_ms.append((time.perf_counter() - t0) * 1e3)

            t0 = time.perf_counter()
            r2 = list(res_list)
            try:
                first_miss = r2.index(False)
                r2[first_miss + 1 :] = [False] * (len(r2) - first_miss - 1)
            except ValueError:
                pass
            py_ms.append((time.perf_counter() - t0) * 1e3)
        print(f"[2d] truncate 2000 bools: numpy={fmt_stats(np_ms)} vs pure_python={fmt_stats(py_ms)}")
    finally:
        rec.shutdown()


def bench_hotspot_3_allocate(tmpdir: str):
    print("\n================ HOTSPOT 3: _ALLOCATE() POLLING UNDER STAGING PRESSURE ================")
    num_layers = 64
    num_chunks = 2000
    num_blocks = 2048
    kv_caches = {}
    layer_names = []
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(777)
    for idx in range(num_layers):
        name = str(idx)
        layer_names.append(name)
        kv_caches[name] = torch.randn((num_blocks, 2, 16, 128), dtype=torch.bfloat16, device="cuda:0", generator=gen)
    torch.cuda.synchronize()

    os.environ["IAXL_CACHE_DIR"] = os.path.join(tmpdir, "alloc_bench")
    os.environ["IAXL_DDR_POOL_SIZE_GB"] = "4"
    os.environ["IAXL_STAGING_POOL_SIZE_GB"] = "0.25"

    store = KVStore(model_name="bench_alloc", kv_caches=kv_caches, rank=0, tp_size=1)
    try:
        hashes = make_hex_hashes("alloc_req", num_chunks)
        block_indices = list(range(num_chunks))

        t0 = time.perf_counter()
        pt = store.put(block_indices, hashes)
        store.put_wait(pt)
        torch.cuda.synchronize()
        put_wall = (time.perf_counter() - t0) * 1e3
        print(f"[3a] Tight staging (0.25 GB) 64-layer put+wait: wall={put_wall:.2f}ms")

        get_submit_ms = []
        get_wall_ms = []
        get_cpu_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            c0 = time.process_time()
            tasks = store.get(block_indices, hashes)
            t_sub = time.perf_counter()
            c_sub = time.process_time()
            store.get_wait(tasks)
            torch.cuda.synchronize()
            t_end = time.perf_counter()
            get_submit_ms.append((t_sub - t0) * 1e3)
            get_wall_ms.append((t_end - t0) * 1e3)
            get_cpu_ms.append((c_sub - c0) * 1e3)
        print(f"[3b] Tight staging (0.25 GB) 64-layer get: submit_wall={fmt_stats(get_submit_ms)} | submit_cpu={fmt_stats(get_cpu_ms)} | total_wall={fmt_stats(get_wall_ms)}")
    finally:
        store.stop()


def main():
    tmpdir = tempfile.mkdtemp(prefix="iaxl_h123_")
    try:
        bench_hotspot_1_put(tmpdir)
        bench_hotspot_2_has(tmpdir)
        bench_hotspot_3_allocate(tmpdir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
