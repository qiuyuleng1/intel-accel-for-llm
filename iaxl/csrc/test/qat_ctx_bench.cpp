// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "env.h"
#include "kv_zip_ctx.h"

namespace {

struct BenchResult {
    int num_devices = 0;
    int instances_per_device = 0;
    int threads_per_device = 0;
    size_t blocks_per_device = 0;
    size_t block_kb = 0;
    int iters = 0;
    double ratio = 0.0;
    double compress_ms = 0.0;
    double compress_gibs = 0.0;
    double decompress_ms = 0.0;
    double decompress_gibs = 0.0;
};

void fill_bf16_kv_like(std::vector<uint8_t> &buf, uint64_t seed) {
    uint64_t state = seed * 6364136223846793005ull + 1442695040888963407ull;
    const uint8_t exponents[8] = {0x3E, 0x3F, 0x3F, 0x40, 0xBF, 0xBF, 0xBE, 0xC0};
    size_t num_elems = buf.size() / 2;
    for (size_t i = 0; i < num_elems; i++) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        uint8_t low_byte = static_cast<uint8_t>((state >> 24) & 0xFFu);
        uint8_t high_byte = exponents[(state >> 56) & 7u];
        buf[2 * i] = low_byte;
        buf[2 * i + 1] = high_byte;
    }
}

bool run_bench_case(int num_devices, int instances_per_device, int threads_per_device,
                    size_t blocks_per_device, size_t block_kb, int warmup_iters, int timed_iters,
                    BenchResult *out_res) {
    size_t block_bytes = block_kb * 1024u;
    std::vector<iaxl_zip_ctx_t *> ctxs(static_cast<size_t>(num_devices), nullptr);

    for (int dev = 0; dev < num_devices; dev++) {
        int32_t dev_idx = dev;
        iaxl_zip_ctx_config_t cfg;
        std::memset(&cfg, 0, sizeof(cfg));
        cfg.backend = IAXL_ZIP_BACKEND_QAT;
        cfg.device_indices = &dev_idx;
        cfg.num_devices = 1;
        cfg.instances_per_device = instances_per_device;
        cfg.queue_depth = 4;
        cfg.num_threads = threads_per_device;
        cfg.src_cap = 256u * 1024u;
        cfg.dst_cap = 256u * 1024u;
        cfg.segment_size = 64u * 1024u;
        cfg.comp_level = 1;
        cfg.shuffle_mode = IAXL_ZIP_SHUFFLE_EXPONENT_ONLY;
        cfg.lossy_trunc_bits = 0;
        cfg.affinity_mode = IAXL_ZIP_AFFINITY_QAT_NUMA;

        if (iaxl_zip_ctx_create(&cfg, &ctxs[static_cast<size_t>(dev)]) != 0) {
            std::fprintf(stderr, "[bench] failed to create ctx for device %d\n", dev);
            for (iaxl_zip_ctx_t *ptr : ctxs)
                iaxl_zip_ctx_destroy(ptr);
            return false;
        }
    }

    std::vector<std::vector<std::vector<uint8_t>>> src_data(static_cast<size_t>(num_devices));
    std::vector<std::vector<std::vector<uint8_t>>> dst_data(static_cast<size_t>(num_devices));
    std::vector<std::vector<void *>> comp_ptrs(static_cast<size_t>(num_devices));
    std::vector<std::vector<size_t>> comp_sizes(static_cast<size_t>(num_devices));

    size_t total_orig_bytes = 0;
    size_t total_comp_bytes = 0;

    for (int dev = 0; dev < num_devices; dev++) {
        size_t d = static_cast<size_t>(dev);
        src_data[d].resize(blocks_per_device);
        dst_data[d].resize(blocks_per_device);
        comp_ptrs[d].assign(blocks_per_device, nullptr);
        comp_sizes[d].assign(blocks_per_device, 0);

        std::vector<const void *> in_ptrs(blocks_per_device);
        std::vector<size_t> in_sizes(blocks_per_device, block_bytes);
        std::vector<void *> out_ptrs(blocks_per_device);
        std::vector<size_t> out_caps(blocks_per_device, block_bytes);

        for (size_t b = 0; b < blocks_per_device; b++) {
            src_data[d][b].resize(block_bytes);
            dst_data[d][b].resize(block_bytes);
            fill_bf16_kv_like(src_data[d][b], static_cast<uint64_t>(dev * 10000 + b + 1));
            in_ptrs[b] = src_data[d][b].data();
            out_ptrs[b] = dst_data[d][b].data();
        }

        if (iaxl_zip_ctx_compress_batch(ctxs[d], in_ptrs.data(), in_sizes.data(), blocks_per_device,
                                        IAXL_ZIP_DTYPE_BF16, comp_ptrs[d].data(),
                                        comp_sizes[d].data()) != 0) {
            std::fprintf(stderr, "[bench] initial compress failed on device %d\n", dev);
            goto cleanup_fail;
        }

        std::vector<const void *> c_in(blocks_per_device);
        for (size_t b = 0; b < blocks_per_device; b++) {
            c_in[b] = comp_ptrs[d][b];
            total_orig_bytes += block_bytes;
            total_comp_bytes += comp_sizes[d][b];
        }

        if (iaxl_zip_ctx_decompress_batch(ctxs[d], c_in.data(), comp_sizes[d].data(),
                                          out_ptrs.data(), out_caps.data(), blocks_per_device,
                                          nullptr) != 0) {
            std::fprintf(stderr, "[bench] initial decompress failed on device %d\n", dev);
            goto cleanup_fail;
        }

        for (size_t b = 0; b < blocks_per_device; b++) {
            if (std::memcmp(src_data[d][b].data(), dst_data[d][b].data(), block_bytes) != 0) {
                std::fprintf(stderr, "[bench] verify mismatch device=%d block=%zu\n", dev, b);
                goto cleanup_fail;
            }
        }
    }

    {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;

        for (int dev = 0; dev < num_devices; dev++) {
            threads.emplace_back([&, dev]() {
                size_t d = static_cast<size_t>(dev);
                std::vector<const void *> in_ptrs(blocks_per_device);
                std::vector<size_t> in_sizes(blocks_per_device, block_bytes);
                std::vector<void *> tmp_ptrs(blocks_per_device, nullptr);
                std::vector<size_t> tmp_sizes(blocks_per_device, 0);
                for (size_t b = 0; b < blocks_per_device; b++)
                    in_ptrs[b] = src_data[d][b].data();

                for (int w = 0; w < warmup_iters; w++) {
                    if (iaxl_zip_ctx_compress_batch(ctxs[d], in_ptrs.data(), in_sizes.data(),
                                                    blocks_per_device, IAXL_ZIP_DTYPE_BF16,
                                                    tmp_ptrs.data(), tmp_sizes.data()) != 0) {
                        failed.store(true);
                        break;
                    }
                    for (size_t b = 0; b < blocks_per_device; b++) {
                        iaxl_zip_free(tmp_ptrs[b]);
                        tmp_ptrs[b] = nullptr;
                    }
                }

                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                for (int it = 0; it < timed_iters && !failed.load(std::memory_order_relaxed);
                     it++) {
                    if (iaxl_zip_ctx_compress_batch(ctxs[d], in_ptrs.data(), in_sizes.data(),
                                                    blocks_per_device, IAXL_ZIP_DTYPE_BF16,
                                                    tmp_ptrs.data(), tmp_sizes.data()) != 0) {
                        failed.store(true);
                        break;
                    }
                    for (size_t b = 0; b < blocks_per_device; b++) {
                        iaxl_zip_free(tmp_ptrs[b]);
                        tmp_ptrs[b] = nullptr;
                    }
                }
            });
        }

        while (ready.load(std::memory_order_acquire) < num_devices) {
            std::this_thread::yield();
        }
        auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (std::thread &th : threads)
            th.join();
        auto t1 = std::chrono::steady_clock::now();
        if (failed.load())
            goto cleanup_fail;

        double comp_sec = std::chrono::duration<double>(t1 - t0).count();
        double total_gib =
            static_cast<double>(total_orig_bytes) * static_cast<double>(timed_iters) /
            static_cast<double>(1024ull * 1024ull * 1024ull);
        out_res->compress_ms = (comp_sec * 1000.0) / static_cast<double>(timed_iters);
        out_res->compress_gibs = total_gib / comp_sec;
    }

    {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::atomic<bool> failed{false};
        std::vector<std::thread> threads;

        for (int dev = 0; dev < num_devices; dev++) {
            threads.emplace_back([&, dev]() {
                size_t d = static_cast<size_t>(dev);
                std::vector<const void *> c_in(blocks_per_device);
                std::vector<void *> out_ptrs(blocks_per_device);
                std::vector<size_t> out_caps(blocks_per_device, block_bytes);
                for (size_t b = 0; b < blocks_per_device; b++) {
                    c_in[b] = comp_ptrs[d][b];
                    out_ptrs[b] = dst_data[d][b].data();
                }

                for (int w = 0; w < warmup_iters; w++) {
                    if (iaxl_zip_ctx_decompress_batch(ctxs[d], c_in.data(), comp_sizes[d].data(),
                                                      out_ptrs.data(), out_caps.data(),
                                                      blocks_per_device, nullptr) != 0) {
                        failed.store(true);
                        break;
                    }
                }

                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }

                for (int it = 0; it < timed_iters && !failed.load(std::memory_order_relaxed);
                     it++) {
                    if (iaxl_zip_ctx_decompress_batch(ctxs[d], c_in.data(), comp_sizes[d].data(),
                                                      out_ptrs.data(), out_caps.data(),
                                                      blocks_per_device, nullptr) != 0) {
                        failed.store(true);
                        break;
                    }
                }
            });
        }

        while (ready.load(std::memory_order_acquire) < num_devices) {
            std::this_thread::yield();
        }
        auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        for (std::thread &th : threads)
            th.join();
        auto t1 = std::chrono::steady_clock::now();
        if (failed.load())
            goto cleanup_fail;

        double decomp_sec = std::chrono::duration<double>(t1 - t0).count();
        double total_gib =
            static_cast<double>(total_orig_bytes) * static_cast<double>(timed_iters) /
            static_cast<double>(1024ull * 1024ull * 1024ull);
        out_res->decompress_ms = (decomp_sec * 1000.0) / static_cast<double>(timed_iters);
        out_res->decompress_gibs = total_gib / decomp_sec;
    }

    out_res->num_devices = num_devices;
    out_res->instances_per_device = instances_per_device;
    out_res->threads_per_device = threads_per_device;
    out_res->blocks_per_device = blocks_per_device;
    out_res->block_kb = block_kb;
    out_res->iters = timed_iters;
    out_res->ratio =
        static_cast<double>(total_comp_bytes) / static_cast<double>(total_orig_bytes);

    for (size_t d = 0; d < comp_ptrs.size(); d++) {
        for (void *p : comp_ptrs[d])
            iaxl_zip_free(p);
    }
    for (iaxl_zip_ctx_t *ptr : ctxs)
        iaxl_zip_ctx_destroy(ptr);
    return true;

cleanup_fail:
    for (size_t d = 0; d < comp_ptrs.size(); d++) {
        for (void *p : comp_ptrs[d])
            iaxl_zip_free(p);
    }
    for (iaxl_zip_ctx_t *ptr : ctxs)
        iaxl_zip_ctx_destroy(ptr);
    return false;
}

void print_usage(const char *prog) {
    std::printf("Usage: %s [--instances N] [--blocks N] [--warmup N] [--iters N]\n", prog);
}

} // namespace

int main(int argc, char **argv) {
    int instances_per_device = 4;
    size_t blocks_per_device = 125;
    int warmup_iters = 10;
    int timed_iters = 50;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--instances" && i + 1 < argc) {
            instances_per_device = std::atoi(argv[++i]);
        } else if (arg == "--blocks" && i + 1 < argc) {
            blocks_per_device = static_cast<size_t>(std::atoll(argv[++i]));
        } else if (arg == "--warmup" && i + 1 < argc) {
            warmup_iters = std::atoi(argv[++i]);
        } else if (arg == "--iters" && i + 1 < argc) {
            timed_iters = std::atoi(argv[++i]);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    envs_init();
    int total_devices = iaxl_qat_device_count();
    if (total_devices <= 0) {
        std::fprintf(stderr, "[bench] no QAT devices discovered\n");
        return 1;
    }
    iaxl_qat_device_info_t dev0_info;
    if (iaxl_qat_device_info(0, &dev0_info) == 0 && dev0_info.total_instances > 0 &&
        instances_per_device > dev0_info.total_instances) {
        instances_per_device = dev0_info.total_instances;
    }

    std::printf(
        "devices | inst/dev | thr/dev | blocks/dev | block_kb | iters | ratio | "
        "comp_ms | comp_GiB/s | decomp_ms | decomp_GiB/s\n");

    const size_t block_kbs[2] = {512, 128};
    const int thread_counts[3] = {1, 2, 4};

    for (size_t bk : block_kbs) {
        for (int tc : thread_counts) {
            BenchResult res;
            if (!run_bench_case(1, instances_per_device, tc, blocks_per_device, bk, warmup_iters,
                                timed_iters, &res))
                return 1;
            std::printf("%7d | %8d | %7d | %10zu | %8zu | %5d | %5.3f | %7.2f | %10.2f | %9.2f "
                        "| %12.2f\n",
                        res.num_devices, res.instances_per_device, res.threads_per_device,
                        res.blocks_per_device, res.block_kb, res.iters, res.ratio, res.compress_ms,
                        res.compress_gibs, res.decompress_ms, res.decompress_gibs);
        }
        if (total_devices > 1) {
            for (int tc : thread_counts) {
                BenchResult res;
                if (!run_bench_case(total_devices, instances_per_device, tc, blocks_per_device, bk,
                                    warmup_iters, timed_iters, &res))
                    return 1;
                std::printf("%7d | %8d | %7d | %10zu | %8zu | %5d | %5.3f | %7.2f | %10.2f | "
                            "%9.2f | %12.2f\n",
                            res.num_devices, res.instances_per_device, res.threads_per_device,
                            res.blocks_per_device, res.block_kb, res.iters, res.ratio,
                            res.compress_ms, res.compress_gibs, res.decompress_ms,
                            res.decompress_gibs);
            }
        }
    }
    return 0;
}
