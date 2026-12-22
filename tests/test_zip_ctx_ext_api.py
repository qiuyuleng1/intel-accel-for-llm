#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import threading
import unittest

os.environ.setdefault("IAXL_CPU_ZIP_ENABLE", "1")
os.environ.setdefault("IAXL_QAT_ZIP_ENABLE", "0")
os.environ["IAXL_KV_LOSSY_TRUNC"] = "0"

import torch  # noqa: E402
import iaxl  # noqa: E402
from iaxl import torch_ext  # noqa: E402


IAXL_EXT_API_CAPSULE_NAME = b"iaxl._ext_api"
IAXL_EXT_API_VERSION = 1

IAXL_ZIP_BACKEND_QAT = 0
IAXL_ZIP_BACKEND_CPU = 1

IAXL_ZIP_DTYPE_RAW = 0
IAXL_ZIP_DTYPE_BF16 = 1

IAXL_ZIP_SHUFFLE_NONE = 0
IAXL_ZIP_SHUFFLE_ALL = 1
IAXL_ZIP_SHUFFLE_EXPONENT_ONLY = 2

IAXL_ZIP_AFFINITY_NONE = 0
IAXL_ZIP_AFFINITY_QAT_NUMA = 1


class IaxlQatDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("device_index", ctypes.c_int32),
        ("pcie_bus", ctypes.c_int32),
        ("accel_id", ctypes.c_int32),
        ("numa_node", ctypes.c_int32),
        ("total_instances", ctypes.c_int32),
        ("available_instances", ctypes.c_int32),
    ]


class IaxlZipCtxConfig(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int),
        ("device_indices", ctypes.POINTER(ctypes.c_int32)),
        ("num_devices", ctypes.c_int32),
        ("instances_per_device", ctypes.c_int32),
        ("queue_depth", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("src_cap", ctypes.c_uint32),
        ("dst_cap", ctypes.c_uint32),
        ("segment_size", ctypes.c_uint32),
        ("comp_level", ctypes.c_int32),
        ("shuffle_mode", ctypes.c_int),
        ("lossy_trunc_bits", ctypes.c_int32),
        ("affinity_mode", ctypes.c_int),
    ]


class IaxlZipCtxInfo(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_int),
        ("num_slots", ctypes.c_int32),
        ("queue_depth", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("numa_node", ctypes.c_int32),
        ("src_cap", ctypes.c_uint32),
        ("dst_cap", ctypes.c_uint32),
        ("segment_size", ctypes.c_uint32),
    ]


class IaxlExtApi(ctypes.Structure):
    _fields_ = [
        ("api_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("qat_device_count", ctypes.CFUNCTYPE(ctypes.c_int)),
        (
            "qat_device_info",
            ctypes.CFUNCTYPE(
                ctypes.c_int, ctypes.c_int32, ctypes.POINTER(IaxlQatDeviceInfo)
            ),
        ),
        (
            "zip_ctx_create",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.POINTER(IaxlZipCtxConfig),
                ctypes.POINTER(ctypes.c_void_p),
            ),
        ),
        ("zip_ctx_destroy", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
        (
            "zip_ctx_info",
            ctypes.CFUNCTYPE(
                ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(IaxlZipCtxInfo)
            ),
        ),
        (
            "zip_ctx_compress_batch",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
            ),
        ),
        (
            "zip_ctx_decompress_batch",
            ctypes.CFUNCTYPE(
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ),
        ),
        ("zip_free", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


def load_ext_api() -> IaxlExtApi:
    pythonapi = ctypes.pythonapi
    pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ptr = pythonapi.PyCapsule_GetPointer(torch_ext._ext_api, IAXL_EXT_API_CAPSULE_NAME)
    if not ptr:
        raise RuntimeError("Failed to unpack iaxl._ext_api capsule")
    return IaxlExtApi.from_address(ptr)


def make_bf16_payload(num_bytes: int, seed: int) -> bytes:
    generator = torch.Generator()
    generator.manual_seed(seed)
    tensor = torch.randn(num_bytes // 2, dtype=torch.bfloat16, generator=generator)
    return tensor.view(torch.uint8).numpy().tobytes()


def compress_buffers(
    api: IaxlExtApi, ctx: ctypes.c_void_p, payloads: list[bytes], dtype: int
) -> list[bytes]:
    count = len(payloads)
    in_buffers = []
    in_ptrs = (ctypes.c_void_p * count)()
    in_sizes = (ctypes.c_size_t * count)()
    out_ptrs = (ctypes.c_void_p * count)()
    out_sizes = (ctypes.c_size_t * count)()

    for idx in range(count):
        buf = ctypes.create_string_buffer(payloads[idx], len(payloads[idx]))
        in_buffers.append(buf)
        in_ptrs[idx] = ctypes.addressof(buf)
        in_sizes[idx] = len(payloads[idx])

    rc = api.zip_ctx_compress_batch(
        ctx, in_ptrs, in_sizes, count, dtype, out_ptrs, out_sizes
    )
    if rc != 0:
        raise RuntimeError(f"zip_ctx_compress_batch failed with rc={rc}")

    compressed_list = []
    try:
        for idx in range(count):
            if bytes(in_buffers[idx].raw) != payloads[idx]:
                raise AssertionError("Source buffer was modified during compression")
            compressed_list.append(ctypes.string_at(out_ptrs[idx], out_sizes[idx]))
    finally:
        for idx in range(count):
            if out_ptrs[idx]:
                api.zip_free(out_ptrs[idx])

    return compressed_list


def decompress_buffers(
    api: IaxlExtApi,
    ctx: ctypes.c_void_p,
    compressed_list: list[bytes],
    expected_sizes: list[int],
) -> tuple[int, list[bytes], list[int]]:
    count = len(compressed_list)
    in_buffers = []
    out_buffers = []
    in_ptrs = (ctypes.c_void_p * count)()
    in_sizes = (ctypes.c_size_t * count)()
    out_ptrs = (ctypes.c_void_p * count)()
    out_caps = (ctypes.c_size_t * count)()
    out_sizes = (ctypes.c_size_t * count)()

    for idx in range(count):
        in_buf = ctypes.create_string_buffer(
            compressed_list[idx], len(compressed_list[idx])
        )
        out_buf = ctypes.create_string_buffer(expected_sizes[idx])
        in_buffers.append(in_buf)
        out_buffers.append(out_buf)
        in_ptrs[idx] = ctypes.addressof(in_buf)
        in_sizes[idx] = len(compressed_list[idx])
        out_ptrs[idx] = ctypes.addressof(out_buf)
        out_caps[idx] = expected_sizes[idx]

    rc = api.zip_ctx_decompress_batch(
        ctx, in_ptrs, in_sizes, out_ptrs, out_caps, count, out_sizes
    )
    outputs = []
    sizes = []
    for idx in range(count):
        outputs.append(bytes(out_buffers[idx].raw))
        sizes.append(int(out_sizes[idx]))
    return rc, outputs, sizes


class TestZipCtxExtApi(unittest.TestCase):
    def setUp(self):
        self.api = load_ext_api()

    def test_include_dir_and_capsule_abi(self):
        include_dir = iaxl.get_include()
        header_path = os.path.join(include_dir, "iaxl_ext_api.h")
        self.assertTrue(os.path.isfile(header_path))
        self.assertEqual(self.api.api_version, IAXL_EXT_API_VERSION)
        self.assertEqual(self.api.struct_size, ctypes.sizeof(IaxlExtApi))

    def test_cpu_multi_context_roundtrip_and_readonly_source(self):
        shuffle_modes = [
            IAXL_ZIP_SHUFFLE_NONE,
            IAXL_ZIP_SHUFFLE_ALL,
            IAXL_ZIP_SHUFFLE_EXPONENT_ONLY,
        ]
        errors = []

        def run_worker(worker_id: int):
            try:
                cfg = IaxlZipCtxConfig()
                cfg.backend = IAXL_ZIP_BACKEND_CPU
                cfg.instances_per_device = 2
                cfg.num_threads = 2
                cfg.src_cap = 256 * 1024
                cfg.dst_cap = 256 * 1024
                cfg.segment_size = 64 * 1024
                cfg.comp_level = 1
                cfg.shuffle_mode = shuffle_modes[worker_id % len(shuffle_modes)]
                cfg.lossy_trunc_bits = 0
                cfg.affinity_mode = IAXL_ZIP_AFFINITY_NONE

                ctx = ctypes.c_void_p()
                rc = self.api.zip_ctx_create(ctypes.byref(cfg), ctypes.byref(ctx))
                self.assertEqual(rc, 0)
                try:
                    info = IaxlZipCtxInfo()
                    self.assertEqual(
                        self.api.zip_ctx_info(ctx, ctypes.byref(info)), 0
                    )
                    self.assertEqual(info.backend, IAXL_ZIP_BACKEND_CPU)
                    self.assertEqual(info.num_threads, 2)

                    sizes = [32 * 1024, 128 * 1024, 256 * 1024, 512 * 1024]
                    payloads = []
                    for idx in range(len(sizes)):
                        payloads.append(
                            make_bf16_payload(sizes[idx], worker_id * 100 + idx + 1)
                        )

                    compressed = compress_buffers(
                        self.api, ctx, payloads, IAXL_ZIP_DTYPE_BF16
                    )
                    drc, restored, out_sizes = decompress_buffers(
                        self.api, ctx, compressed, sizes
                    )
                    self.assertEqual(drc, 0)
                    self.assertEqual(out_sizes, sizes)
                    for idx in range(len(sizes)):
                        self.assertEqual(restored[idx], payloads[idx])
                finally:
                    self.api.zip_ctx_destroy(ctx)
            except BaseException as exc:
                errors.append(exc)

        threads = []
        for worker_id in range(4):
            thread = threading.Thread(target=run_worker, args=(worker_id,))
            threads.append(thread)
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])

    def test_corrupted_input_returns_error_without_abort(self):
        cfg = IaxlZipCtxConfig()
        cfg.backend = IAXL_ZIP_BACKEND_CPU
        cfg.instances_per_device = 2
        cfg.num_threads = 1
        cfg.src_cap = 256 * 1024
        cfg.dst_cap = 256 * 1024
        cfg.segment_size = 64 * 1024
        cfg.comp_level = 1
        cfg.shuffle_mode = IAXL_ZIP_SHUFFLE_EXPONENT_ONLY

        ctx = ctypes.c_void_p()
        self.assertEqual(self.api.zip_ctx_create(ctypes.byref(cfg), ctypes.byref(ctx)), 0)
        try:
            payload = make_bf16_payload(128 * 1024, 42)
            compressed = compress_buffers(self.api, ctx, [payload], IAXL_ZIP_DTYPE_BF16)
            valid_block = compressed[0]

            rc_short, _, _ = decompress_buffers(
                self.api, ctx, [valid_block[:10]], [len(payload)]
            )
            self.assertEqual(rc_short, -1)

            bad_magic = b"\x00\x00\x00\x00" + valid_block[4:]
            rc_magic, _, _ = decompress_buffers(
                self.api, ctx, [bad_magic], [len(payload)]
            )
            self.assertEqual(rc_magic, -1)

            rc_trunc, _, _ = decompress_buffers(
                self.api, ctx, [valid_block[:-16]], [len(payload)]
            )
            self.assertEqual(rc_trunc, -1)

            rc_small_dst, _, _ = decompress_buffers(
                self.api, ctx, [valid_block], [len(payload) // 2]
            )
            self.assertEqual(rc_small_dst, -1)

            bad_cfg = IaxlZipCtxConfig()
            bad_cfg.backend = 99
            bad_ctx = ctypes.c_void_p()
            self.assertEqual(
                self.api.zip_ctx_create(ctypes.byref(bad_cfg), ctypes.byref(bad_ctx)),
                -1,
            )
        finally:
            self.api.zip_ctx_destroy(ctx)

    def test_qat_multi_context_and_cpu_cross_compat(self):
        if os.environ.get("IAXL_TEST_QAT", "0") != "1":
            self.skipTest("Set IAXL_TEST_QAT=1 to run hardware QAT tests")

        dev_count = self.api.qat_device_count()
        self.assertGreater(dev_count, 0)

        cpu_cfg = IaxlZipCtxConfig()
        cpu_cfg.backend = IAXL_ZIP_BACKEND_CPU
        cpu_cfg.instances_per_device = 2
        cpu_cfg.num_threads = 2
        cpu_cfg.src_cap = 256 * 1024
        cpu_cfg.dst_cap = 256 * 1024
        cpu_cfg.segment_size = 64 * 1024
        cpu_cfg.comp_level = 1
        cpu_cfg.shuffle_mode = IAXL_ZIP_SHUFFLE_EXPONENT_ONLY

        cpu_ctx = ctypes.c_void_p()
        self.assertEqual(
            self.api.zip_ctx_create(ctypes.byref(cpu_cfg), ctypes.byref(cpu_ctx)), 0
        )

        qat_ctxs = []
        errors = []
        try:
            for dev_idx in range(dev_count):
                info = IaxlQatDeviceInfo()
                self.assertEqual(
                    self.api.qat_device_info(dev_idx, ctypes.byref(info)), 0
                )
                if info.available_instances <= 0:
                    continue
                dev_arr = (ctypes.c_int32 * 1)(dev_idx)
                cfg = IaxlZipCtxConfig()
                cfg.backend = IAXL_ZIP_BACKEND_QAT
                cfg.device_indices = dev_arr
                cfg.num_devices = 1
                cfg.instances_per_device = min(4, info.available_instances)
                cfg.queue_depth = 4
                cfg.num_threads = 2
                cfg.src_cap = 256 * 1024
                cfg.dst_cap = 256 * 1024
                cfg.segment_size = 64 * 1024
                cfg.comp_level = 1
                cfg.shuffle_mode = IAXL_ZIP_SHUFFLE_EXPONENT_ONLY
                cfg.affinity_mode = IAXL_ZIP_AFFINITY_QAT_NUMA

                qctx = ctypes.c_void_p()
                self.assertEqual(
                    self.api.zip_ctx_create(ctypes.byref(cfg), ctypes.byref(qctx)), 0
                )
                qat_ctxs.append(qctx)

            self.assertGreater(len(qat_ctxs), 0)

            def run_qat_device(dev_slot: int):
                try:
                    sizes = [128 * 1024, 512 * 1024]
                    payloads = []
                    for idx in range(len(sizes)):
                        payloads.append(
                            make_bf16_payload(sizes[idx], 1000 + dev_slot * 10 + idx)
                        )
                    compressed = compress_buffers(
                        self.api, qat_ctxs[dev_slot], payloads, IAXL_ZIP_DTYPE_BF16
                    )
                    drc, restored, out_sizes = decompress_buffers(
                        self.api, qat_ctxs[dev_slot], compressed, sizes
                    )
                    self.assertEqual(drc, 0)
                    self.assertEqual(out_sizes, sizes)
                    for idx in range(len(sizes)):
                        self.assertEqual(restored[idx], payloads[idx])
                except BaseException as exc:
                    errors.append(exc)

            threads = []
            for dev_slot in range(len(qat_ctxs)):
                thread = threading.Thread(target=run_qat_device, args=(dev_slot,))
                threads.append(thread)
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [])

            cross_payload = make_bf16_payload(512 * 1024, 9999)
            qat_comp = compress_buffers(
                self.api, qat_ctxs[0], [cross_payload], IAXL_ZIP_DTYPE_BF16
            )
            rc_cpu_dec, out_cpu_dec, _ = decompress_buffers(
                self.api, cpu_ctx, qat_comp, [len(cross_payload)]
            )
            self.assertEqual(rc_cpu_dec, 0)
            self.assertEqual(out_cpu_dec[0], cross_payload)

            cpu_comp = compress_buffers(
                self.api, cpu_ctx, [cross_payload], IAXL_ZIP_DTYPE_BF16
            )
            rc_qat_dec, out_qat_dec, _ = decompress_buffers(
                self.api, qat_ctxs[0], cpu_comp, [len(cross_payload)]
            )
            self.assertEqual(rc_qat_dec, 0)
            self.assertEqual(out_qat_dec[0], cross_payload)
        finally:
            for qctx in qat_ctxs:
                self.api.zip_ctx_destroy(qctx)
            self.api.zip_ctx_destroy(cpu_ctx)

    def test_legacy_compress_tensors_coexistence(self):
        tensors = []
        expected = []
        for idx in range(4):
            tensor = torch.randn(2, 16, 128, dtype=torch.bfloat16)
            tensors.append(tensor)
            expected.append(tensor.clone())
        blocks = torch_ext.compress_tensors(tensors)
        outputs = []
        for idx in range(len(tensors)):
            outputs.append(torch.empty_like(tensors[idx]))
        torch_ext.decompress_tensors(blocks, outputs)
        for idx in range(len(expected)):
            self.assertTrue(torch.equal(expected[idx], outputs[idx]))


if __name__ == "__main__":
    unittest.main()
