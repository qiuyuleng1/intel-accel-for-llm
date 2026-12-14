import hashlib
import multiprocessing as mp
import os
import shutil
import statistics
import tempfile
import time

from iaxl import torch_ext


def fmt(vals):
    return f"mean={statistics.mean(vals):.3f}ms median={statistics.median(vals):.3f}ms (n={len(vals)})"


def make_hex_hashes(prefix, count):
    out = []
    for idx in range(count):
        out.append(hashlib.sha256(f"{prefix}:{idx}".encode()).hexdigest())
    return out


def worker_writer(db_path, q_in, q_out):
    rec = torch_ext.Record(db_path, False)
    try:
        while True:
            item = q_in.get()
            if item is None:
                break
            label, hs = item
            rec.submit(label, hs)
            rec.sync()
            q_out.put("ok")
    finally:
        rec.shutdown()


def main():
    tmpdir = tempfile.mkdtemp(prefix="iaxl_step2_")
    try:
        db_path = os.path.join(tmpdir, "chunks.db")

        rec_sched = torch_ext.Record(db_path, False)
        ctx = mp.get_context("spawn")
        q_in, q_out = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(target=worker_writer, args=(db_path, q_in, q_out))
        proc.start()
        try:
            h_old = make_hex_hashes("old", 10)
            h_new = make_hex_hashes("new", 10)
            h_miss = make_hex_hashes("miss", 10)

            assert rec_sched.has("kv", h_old) == [False] * 10
            q_in.put(("kv", h_old))
            assert q_out.get(timeout=10) == "ok"
            assert rec_sched.has("kv", h_old) == [True] * 10

            time.sleep(0.05)
            q_in.put(("kv", h_new))
            assert q_out.get(timeout=10) == "ok"

            time.sleep(0.05)
            res_mix = rec_sched.has_and_touch("kv", h_old + h_miss)
            assert res_mix == [True] * 10 + [False] * 10
            res_check = rec_sched.has("kv", h_old + h_new + h_miss)
            assert res_check == [True] * 20 + [False] * 10

            evicted_keys, _ = rec_sched.evict(0.0, time.time() + 100.0, 10, 10)
            evicted_set = set(evicted_keys)
            for h in h_new:
                assert f"kv:{h}" in evicted_set
            for h in h_old:
                assert f"kv:{h}" not in evicted_set
            assert rec_sched.has("kv", h_new) == [False] * 10
            assert rec_sched.has("kv", h_old) == [True] * 10
            print("[Step2-verify] Cross-process WAL + has_and_touch + evict ordering PASSED!")
        finally:
            q_in.put(None)
            proc.join(timeout=10)
            rec_sched.shutdown()

        db_bench = os.path.join(tmpdir, "bench100k.db")
        rec_w = torch_ext.Record(db_bench, True)
        seeded_batches = []
        for b in range(50):
            hs = make_hex_hashes(f"seeded_{b}", 2000)
            rec_w.submit("kv", hs)
            if b < 5:
                seeded_batches.append(hs)
        rec_w.sync()
        rec_w.shutdown()

        rec = torch_ext.Record(db_bench, False)
        try:
            hit100 = seeded_batches[0]
            hit80 = seeded_batches[1][:1600] + make_hex_hashes("miss80", 400)
            hit0 = make_hex_hashes("miss0", 2000)

            for tag, hs in [("hit100", hit100), ("hit80", hit80), ("hit0", hit0)]:
                has_ms = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    r = rec.has("kv", hs)
                    has_ms.append((time.perf_counter() - t0) * 1e3)
                print(f"[Step2-2b] Record.has() only ({tag}, 100k DB): {fmt(has_ms)} (hits={sum(r)})")

            for tag, hs in [("hit100", hit100), ("hit80", hit80), ("hit0", hit0)]:
                seq_ms = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    r = rec.has_and_touch("kv", hs)
                    try:
                        first_miss = r.index(False)
                        r[first_miss + 1 :] = [False] * (len(r) - first_miss - 1)
                    except ValueError:
                        pass
                    seq_ms.append((time.perf_counter() - t0) * 1e3)
                rec.sync()
                print(f"[Step2-2c] Back-to-back has_and_touch()+py_trunc ({tag}, 10 reqs): {fmt(seq_ms)} (hits={sum(r)})")
        finally:
            rec.shutdown()
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
