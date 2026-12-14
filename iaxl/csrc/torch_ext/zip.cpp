// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "context.h"
#include "kv_pool.h"
#include "kv_zip.h"

using namespace profiler;
using namespace kv_zip;

namespace {

static inline uint64_t metrics_sum_sizes(const std::vector<size_t> &sizes) {
    uint64_t total = 0;
    for (size_t s : sizes)
        total += s;
    return total;
}

struct UnzipFromMemWork : std::enable_shared_from_this<UnzipFromMemWork> {
    Context *ctx;
    kv_pool::Mem *mem;
    std::string tensor_key;
    std::shared_ptr<kv_pool::Mem::LookupCache> lookup_cache;
    std::shared_ptr<const std::vector<int64_t>> chunk_indices;
    std::shared_ptr<const std::vector<int64_t>> cpu_block_indices;
    std::shared_ptr<std::promise<void>> promise;

    void execute(bool is_retry) {
        const std::string &label = kv_pool::Mem::lookup_cache_label(*lookup_cache);
        const std::vector<std::string> &chunk_ids =
            kv_pool::Mem::lookup_cache_chunk_ids(*lookup_cache);
        PROFILE_SCOPE_FMT("unzip_from_mem_work(%s,retry=%d,l=<%zu,l0=%s:%s:%s>,i=<%zu,i0=%ld>)",
                          ctx->name().c_str(), is_retry, chunk_ids.size(), label.c_str(),
                          chunk_ids[0].c_str(), tensor_key.c_str(), chunk_indices->size(),
                          (*chunk_indices)[0]);

        const size_t n = chunk_ids.size();

        mem->acquire_deletion_guard();

        std::vector<const char *> data_ptrs(n);
        {
            PROFILE_SCOPE("cache_get");
            auto results = mem->get_cached(*lookup_cache, tensor_key, true);

            for (size_t i = 0; i < n; i++) {
                const auto &[ptr, size] = results[i];
                (void)size;
                if (!ptr) {
                    mem->release_deletion_guard();

                    if (!is_retry) {
                        std::cout << "[KVClip] cache miss on unzip (will retry): "
                                  << kv_pool::make_chunk_label(label, tensor_key, chunk_ids[i])
                                  << "\n";
                        auto self = shared_from_this();
                        omp_queue().submit(
                            [self]() {
                                try {
                                    self->execute(true);
                                } catch (...) {
                                    IAXL_CHECK(
                                        false,
                                        "unzip_from_mem retry: unexpected asynchronous exception");
                                }
                            },
                            TaskQueue::PRIORITY_LOW);
                        return;
                    }

                    IAXL_CHECK(false, "unzip_from_mem: cache key missing after retry");
                }
                data_ptrs[i] = ptr;
            }
        }

        {
            PROFILE_SCOPE("decompress");
            METRICS_TIMER_START(metrics_decompress);
            const kv_pool::KVPool &cpu_pool = ctx->cpu_pool();
            kv_zip_decompress_batch(data_ptrs, cpu_pool, *cpu_block_indices);
            METRICS_ADD_DECOMPRESS(metrics_decompress, n * cpu_pool.page_bytes);
        }

        mem->release_deletion_guard();

        ctx->xfer_chunks_batch_shared(chunk_indices, cpu_block_indices);
        ctx->xfer_finish();

        promise->set_value();
    }
};

struct ZipToMemWork {
    Context *ctx;
    kv_pool::Mem *mem;
    std::string tensor_key;
    std::shared_ptr<kv_pool::Mem::LookupCache> lookup_cache;
    std::shared_ptr<const std::vector<int64_t>> cpu_block_indices;
    bool compress = true;

    void execute() {
        const std::string &label = kv_pool::Mem::lookup_cache_label(*lookup_cache);
        const std::vector<std::string> &chunk_ids =
            kv_pool::Mem::lookup_cache_chunk_ids(*lookup_cache);
        const size_t n = chunk_ids.size();
        PROFILE_SCOPE_FMT("zip_to_mem_work(%s,l=<%zu,l0=%s:%s:%s>)", ctx->name().c_str(), n,
                          label.c_str(), chunk_ids[0].c_str(), tensor_key.c_str());

        ctx->xfer_wait();

        try {
            std::vector<char *> compressed_bufs(n);
            std::vector<size_t> compressed_sizes(n);
            std::vector<size_t> unzip_sizes(n);

            {
                PROFILE_SCOPE("compress");
                METRICS_TIMER_START(metrics_compress);
                kv_zip_compress_batch(ctx->cpu_pool(), *cpu_block_indices, compressed_bufs,
                                      compressed_sizes, unzip_sizes, compress);
                METRICS_ADD_COMPRESS(metrics_compress, metrics_sum_sizes(unzip_sizes));
            }

            mem->put_cached(*lookup_cache, tensor_key, std::move(compressed_bufs),
                            compressed_sizes, unzip_sizes);
        } catch (...) {
            IAXL_CHECK(false, "zip_to_mem: unexpected asynchronous exception");
        }
    }
};

} // namespace

Context::ChunkBatch Context::prepare_chunk_batch(const kv_pool::Mem &mem, const std::string &label,
                                                 std::vector<std::string> chunk_labels,
                                                 std::vector<int64_t> chunk_indices) {
    IAXL_CHECK(!chunk_labels.empty() && chunk_labels.size() == chunk_indices.size(),
               "prepare_chunk_batch: chunk_labels and chunk_indices differ or are empty");

    int64_t min_chunk_idx = chunk_indices[0];
    int64_t max_chunk_idx = chunk_indices[0];
    for (int64_t idx : chunk_indices) {
        if (idx < min_chunk_idx)
            min_chunk_idx = idx;
        if (idx > max_chunk_idx)
            max_chunk_idx = idx;
    }
    IAXL_CHECK(min_chunk_idx >= 0, "block index out of range");

    ChunkBatch batch;
    batch.lookup_cache = mem.create_lookup_cache(label, std::move(chunk_labels));
    batch.chunk_indices = std::make_shared<const std::vector<int64_t>>(std::move(chunk_indices));
    batch.min_chunk_idx = min_chunk_idx;
    batch.max_chunk_idx = max_chunk_idx;
    return batch;
}

void Context::zip_to_mem(kv_pool::Mem &mem, const std::string &label, const std::string &tensor_key,
                         const std::vector<std::string> &chunk_labels,
                         const std::vector<int64_t> &cpu_block_indices, bool compress) {
    PROFILE_SCOPE_FMT("zip_to_mem(%s,l=<%zu,l0=%s>)", name().c_str(), chunk_labels.size(),
                      chunk_labels[0].c_str());

    const size_t n = cpu_block_indices.size();
    IAXL_CHECK(chunk_labels.size() == n, "zip_to_mem: chunk_labels and cpu_block_indices differ");
    cpu_pool_.check_indices(cpu_block_indices);

    reset_async_state();

    auto work = std::make_shared<ZipToMemWork>();
    work->ctx = this;
    work->mem = &mem;
    work->tensor_key = tensor_key;
    work->lookup_cache = mem.create_lookup_cache(label, chunk_labels);
    work->cpu_block_indices = std::make_shared<const std::vector<int64_t>>(cpu_block_indices);
    work->compress = compress;

    zip_future_ = omp_queue().submit([work = std::move(work)]() { work->execute(); },
                                     TaskQueue::PRIORITY_LOW);
}

void Context::put_to_mem_batch(const std::vector<Context *> &contexts, kv_pool::Mem &mem,
                               const ChunkBatch &batch, const std::vector<std::string> &tensor_keys,
                               std::vector<std::vector<int64_t>> cpu_block_indices_per_layer,
                               const std::vector<bool> &compress_flags) {
    const size_t num_layers = contexts.size();
    const bool in_place = cpu_block_indices_per_layer.empty();
    const std::string &label = kv_pool::Mem::lookup_cache_label(*batch.lookup_cache);
    const size_t num_chunks = batch.chunk_indices->size();
    PROFILE_SCOPE_FMT("put_to_mem_batch %s layers=%zu", label.c_str(), num_layers);

    IAXL_CHECK(num_layers > 0, "put_to_mem_batch: contexts must not be empty");
    IAXL_CHECK(tensor_keys.size() == num_layers && compress_flags.size() == num_layers,
               "put_to_mem_batch: per-layer argument sizes differ");
    IAXL_CHECK(in_place || cpu_block_indices_per_layer.size() == num_layers,
               "put_to_mem_batch: cpu_block_indices_per_layer size differs");

    for (size_t layer_index = 0; layer_index < num_layers; ++layer_index) {
        Context *ctx = contexts[layer_index];
        IAXL_CHECK(ctx != nullptr, "put_to_mem_batch: context must not be null");
        if (in_place) {
            IAXL_CHECK(batch.max_chunk_idx < ctx->cpu_pool_.num_blocks, "block index out of range");
        } else {
            IAXL_CHECK(batch.max_chunk_idx < ctx->pool_->num_blocks, "block index out of range");
            IAXL_CHECK(cpu_block_indices_per_layer[layer_index].size() == num_chunks,
                       "put_to_mem_batch: cpu_block_indices and chunk_indices differ");
            ctx->cpu_pool_.check_indices(cpu_block_indices_per_layer[layer_index]);
        }
    }

    for (size_t layer_index = 0; layer_index < num_layers; ++layer_index) {
        Context *ctx = contexts[layer_index];
        ctx->reset_async_state();

        std::shared_ptr<const std::vector<int64_t>> shared_cpu_indices;
        if (in_place) {
            shared_cpu_indices = batch.chunk_indices;
        } else {
            shared_cpu_indices = std::make_shared<const std::vector<int64_t>>(
                std::move(cpu_block_indices_per_layer[layer_index]));
            ctx->xfer_chunks_batch_shared(batch.chunk_indices, shared_cpu_indices);
        }
        ctx->xfer_finish();

        auto work = std::make_shared<ZipToMemWork>();
        work->ctx = ctx;
        work->mem = &mem;
        work->tensor_key = tensor_keys[layer_index];
        work->lookup_cache = batch.lookup_cache;
        work->cpu_block_indices = std::move(shared_cpu_indices);
        work->compress = compress_flags[layer_index];

        ctx->zip_future_ = omp_queue().submit([work = std::move(work)]() { work->execute(); },
                                              TaskQueue::PRIORITY_LOW);
    }
}

void Context::unzip_from_mem_batch(
    const std::vector<Context *> &contexts, kv_pool::Mem &mem, const ChunkBatch &batch,
    const std::vector<std::string> &tensor_keys,
    std::vector<std::vector<int64_t>> cpu_block_indices_per_layer,
    const std::vector<int> &priorities, uint64_t bundle_id,
    const std::vector<int64_t> &sort_keys) {
    const size_t num_layers = contexts.size();
    const bool in_place = cpu_block_indices_per_layer.empty();
    const std::string &label = kv_pool::Mem::lookup_cache_label(*batch.lookup_cache);
    const size_t num_chunks = batch.chunk_indices->size();
    PROFILE_SCOPE_FMT("unzip_from_mem_batch %s layers=%zu", label.c_str(), num_layers);

    IAXL_CHECK(num_layers > 0, "unzip_from_mem_batch: contexts must not be empty");
    IAXL_CHECK(tensor_keys.size() == num_layers && priorities.size() == num_layers &&
                   sort_keys.size() == num_layers,
               "unzip_from_mem_batch: per-layer argument sizes differ");
    IAXL_CHECK(in_place || cpu_block_indices_per_layer.size() == num_layers,
               "unzip_from_mem_batch: cpu_block_indices_per_layer size differs");

    for (size_t layer_index = 0; layer_index < num_layers; ++layer_index) {
        Context *ctx = contexts[layer_index];
        IAXL_CHECK(ctx != nullptr, "unzip_from_mem_batch: context must not be null");
        IAXL_CHECK(batch.max_chunk_idx < ctx->pool_->num_blocks, "block index out of range");
        if (in_place) {
            IAXL_CHECK(batch.max_chunk_idx < ctx->cpu_pool_.num_blocks, "block index out of range");
        } else {
            IAXL_CHECK(cpu_block_indices_per_layer[layer_index].size() == num_chunks,
                       "unzip_from_mem_batch: cpu_block_indices and chunk_indices differ");
            ctx->cpu_pool_.check_indices(cpu_block_indices_per_layer[layer_index]);
        }
    }

    std::vector<std::shared_ptr<UnzipFromMemWork>> works(num_layers);
    for (size_t layer_index = 0; layer_index < num_layers; ++layer_index) {
        Context *ctx = contexts[layer_index];
        ctx->reset_async_state();

        auto promise = std::make_shared<std::promise<void>>();
        ctx->unzip_future_ = promise->get_future();

        auto work = std::make_shared<UnzipFromMemWork>();
        work->ctx = ctx;
        work->mem = &mem;
        work->tensor_key = tensor_keys[layer_index];
        work->lookup_cache = batch.lookup_cache;
        work->chunk_indices = batch.chunk_indices;
        if (in_place) {
            work->cpu_block_indices = batch.chunk_indices;
        } else {
            work->cpu_block_indices = std::make_shared<const std::vector<int64_t>>(
                std::move(cpu_block_indices_per_layer[layer_index]));
        }
        work->promise = std::move(promise);
        works[layer_index] = std::move(work);
    }

    for (size_t layer_index = 0; layer_index < num_layers; ++layer_index) {
        auto work = std::move(works[layer_index]);
        omp_queue().submit(
            [work = std::move(work)]() {
                try {
                    work->execute(false);
                } catch (...) {
                    IAXL_CHECK(false, "unzip_from_mem: unexpected asynchronous exception");
                }
            },
            priorities[layer_index], bundle_id, sort_keys[layer_index]);
    }
}

void Context::unzip_from_mem_batch(
    const std::vector<Context *> &contexts, kv_pool::Mem &mem, const std::string &label,
    const std::vector<std::string> &tensor_keys, std::vector<std::string> chunk_labels,
    std::vector<int64_t> chunk_indices,
    std::vector<std::vector<int64_t>> cpu_block_indices_per_layer,
    const std::vector<int> &priorities, uint64_t bundle_id,
    const std::vector<int64_t> &sort_keys) {
    ChunkBatch batch =
        prepare_chunk_batch(mem, label, std::move(chunk_labels), std::move(chunk_indices));
    unzip_from_mem_batch(contexts, mem, batch, tensor_keys,
                         std::move(cpu_block_indices_per_layer), priorities, bundle_id, sort_keys);
}

void Context::unzip_from_mem(kv_pool::Mem &mem, const std::string &label,
                             const std::string &tensor_key,
                             const std::vector<std::string> &chunk_labels,
                             const std::vector<int64_t> &chunk_indices,
                             const std::vector<int64_t> &cpu_block_indices, int priority,
                             uint64_t bundle_id, int64_t sort_key) {
    std::vector<Context *> contexts{this};
    std::vector<std::string> tensor_keys{tensor_key};
    std::vector<std::vector<int64_t>> cpu_blocks{cpu_block_indices};
    std::vector<int> priorities{priority};
    std::vector<int64_t> sort_keys{sort_key};
    unzip_from_mem_batch(contexts, mem, label, tensor_keys, chunk_labels, chunk_indices,
                         std::move(cpu_blocks), priorities, bundle_id, sort_keys);
}

void Context::zip_wait() {
    IAXL_CHECK(zip_future_.valid(), "zip_wait: zip_to_mem must be called first");
    PROFILE_SCOPE_FMT("zip_wait(%s)", name().c_str());
    zip_future_.get();
    zip_future_ = std::future<void>();
}

bool Context::zip_is_complete() {
    if (zip_future_.valid() &&
        zip_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return false;
    return true;
}

void Context::unzip_wait() {
    IAXL_CHECK(unzip_future_.valid(), "unzip_wait: unzip_from_mem must be called first");
    PROFILE_SCOPE_FMT("unzip_wait(%s)", name().c_str());
    unzip_future_.get();
    unzip_future_ = std::future<void>();
}

bool Context::unzip_is_complete() {
    if (unzip_future_.valid() &&
        unzip_future_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        if (envs.IAXL_DEBUG_LOG)
            fprintf(stderr, "[unzip_is_complete] %s: future not ready\n", name().c_str());
        return false;
    }
    return true;
}
