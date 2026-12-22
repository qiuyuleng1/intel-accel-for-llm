// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "kv_zip_ctx.h"

#include <pthread.h>
#include <sched.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "data_shuffle.h"
#include "env.h"
#include "iaxl_common.h"
#include "qat_zip.h"

namespace {

struct BlockHeader {
    uint32_t magic;
    uint16_t version;
    uint16_t flags;
    uint32_t orig_size;
    uint32_t segment_size;
    uint32_t segments;
};

struct SegmentEntry {
    uint32_t offset;
    uint32_t length;
    uint32_t flags;
};

static_assert(sizeof(BlockHeader) == 20 && sizeof(SegmentEntry) == 12,
              "block header layout must match kv_zip.cpp");

constexpr uint32_t kBlockMagic = 0x5A584149u;
constexpr uint16_t kBlockVersion = 1u;
constexpr uint16_t kBlockShuffled = 1u << 0;
constexpr uint16_t kBlockExponentOnly = 1u << 1;
constexpr uint32_t kSegmentStored = 1u << 0;
constexpr uint32_t kSegmentIaa = 1u << 1;
constexpr size_t kNoTask = static_cast<size_t>(-1);
constexpr uint32_t kDefaultSegmentBytes = 64u * 1024u;
constexpr int32_t kMaxCpuWorkers = 64;
constexpr int32_t kMaxCtxThreads = 64;
constexpr size_t kMaxRetainedScratchBytes = 256u * 1024u * 1024u;

struct SegmentRef {
    uint32_t block;
    uint32_t index;
};

uint32_t segment_count(uint32_t orig_size, uint32_t segment_size) {
    return std::max<uint32_t>(1u, orig_size / segment_size);
}

uint32_t segment_length(const BlockHeader &header, uint32_t seg_index) {
    if (seg_index + 1 < header.segments)
        return header.segment_size;
    return header.orig_size - seg_index * header.segment_size;
}

uint32_t zip_length(const BlockHeader &header, uint32_t seg_index) {
    uint32_t full_len = segment_length(header, seg_index);
    return (header.flags & kBlockExponentOnly) ? full_len / 2u : full_len;
}

size_t payload_start(uint32_t segments) {
    return sizeof(BlockHeader) + static_cast<size_t>(segments) * sizeof(SegmentEntry);
}

uint32_t resolve_segment_size(uint32_t configured_segment_size, uint32_t orig_size,
                              uint32_t src_cap) {
    if (configured_segment_size > 0)
        return std::min<uint32_t>(configured_segment_size, std::max<uint32_t>(orig_size, 1u));
    for (int i = 0; i < envs.IAXL_ZIP_SEGMENT_SIZE_COUNT; i++) {
        uint64_t size = static_cast<uint64_t>(envs.IAXL_ZIP_SEGMENT_SIZE_KB[i]) * 1024u;
        if (size == 0)
            break;
        if (size <= orig_size)
            return static_cast<uint32_t>(size);
    }
    if (orig_size <= src_cap)
        return std::max<uint32_t>(orig_size, 1u);
    return std::min<uint32_t>(kDefaultSegmentBytes, src_cap);
}

uint16_t compute_lossy_mask(iaxl_zip_dtype_t dtype, int32_t lossy_trunc_bits) {
    if (lossy_trunc_bits <= 0)
        return 0xFFFFu;
    if (dtype == IAXL_ZIP_DTYPE_BF16)
        return static_cast<uint16_t>(0xFFFFu << lossy_trunc_bits);
    return 0xFFFFu;
}

uint16_t compute_block_flags(iaxl_zip_dtype_t dtype, iaxl_zip_shuffle_mode_t shuffle_mode) {
    if (dtype != IAXL_ZIP_DTYPE_BF16)
        return 0;
    if (shuffle_mode == IAXL_ZIP_SHUFFLE_ALL)
        return kBlockShuffled;
    if (shuffle_mode == IAXL_ZIP_SHUFFLE_EXPONENT_ONLY)
        return kBlockShuffled | kBlockExponentOnly;
    return 0;
}

bool build_numa_cpuset(int numa_node, cpu_set_t *out_mask) {
    if (numa_node < 0 || !out_mask)
        return false;
    std::string path =
        "/sys/devices/system/node/node" + std::to_string(numa_node) + "/cpulist";
    std::ifstream file(path);
    std::string line;
    if (!file.is_open() || !std::getline(file, line) || line.empty())
        return false;

    cpu_set_t node_mask;
    CPU_ZERO(&node_mask);
    const char *cursor = line.c_str();
    while (*cursor != '\0') {
        char *end = nullptr;
        long start_cpu = std::strtol(cursor, &end, 10);
        if (end == cursor || start_cpu < 0)
            return false;
        long end_cpu = start_cpu;
        if (*end == '-') {
            cursor = end + 1;
            end_cpu = std::strtol(cursor, &end, 10);
            if (end == cursor || end_cpu < start_cpu)
                return false;
        }
        for (long cpu = start_cpu; cpu <= end_cpu && cpu < CPU_SETSIZE; cpu++)
            CPU_SET(static_cast<int>(cpu), &node_mask);
        if (*end == ',')
            cursor = end + 1;
        else
            break;
    }

    cpu_set_t proc_mask;
    CPU_ZERO(&proc_mask);
    if (sched_getaffinity(0, sizeof(proc_mask), &proc_mask) != 0)
        return false;

    CPU_ZERO(out_mask);
    CPU_AND(out_mask, &node_mask, &proc_mask);
    return CPU_COUNT(out_mask) > 0;
}

class LocalThreadPool {
  public:
    LocalThreadPool(int num_threads, int numa_node, iaxl_zip_affinity_mode_t affinity_mode)
        : size_(num_threads) {
        cpu_set_t affinity_mask;
        bool use_affinity =
            (affinity_mode == IAXL_ZIP_AFFINITY_QAT_NUMA) &&
            build_numa_cpuset(numa_node, &affinity_mask);

        for (int tid = 1; tid < size_; tid++) {
            workers_.emplace_back([this, tid, use_affinity, affinity_mask]() {
                if (use_affinity) {
                    pthread_setaffinity_np(pthread_self(), sizeof(affinity_mask), &affinity_mask);
                }
                loop(tid);
            });
        }
    }

    ~LocalThreadPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            generation_++;
        }
        wake_.notify_all();
        for (std::thread &worker : workers_) {
            if (worker.joinable())
                worker.join();
        }
    }

    LocalThreadPool(const LocalThreadPool &) = delete;
    LocalThreadPool &operator=(const LocalThreadPool &) = delete;

    void run(int team_size, const std::function<void(int)> &fn) {
        if (team_size <= 1) {
            fn(0);
            return;
        }
        int active = std::min(team_size, size_);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            fn_ = &fn;
            team_ = active;
            pending_ = active - 1;
            generation_++;
        }
        wake_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [this]() { return pending_ == 0; });
    }

  private:
    void loop(int tid) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock, [this, seen]() { return generation_ != seen; });
            seen = generation_;
            if (stop_)
                return;
            if (tid >= team_)
                continue;
            const std::function<void(int)> *fn = fn_;
            lock.unlock();
            (*fn)(tid);
            lock.lock();
            if (--pending_ == 0)
                done_.notify_one();
        }
    }

    int size_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable done_;
    const std::function<void(int)> *fn_ = nullptr;
    int team_ = 0;
    int pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

struct CpuSlot {
    std::vector<unsigned char> in;
    std::vector<unsigned char> out;
    int produced = 0;
    int status = -1;
};

struct Lane {
    int slot;
    size_t item;
    int owner;
};

struct CompressBlockState {
    const char *src_data = nullptr;
    char *scratch_base = nullptr;
    uint16_t mask = 0xFFFFu;
    BlockHeader header{};
    uint32_t first_seg = 0;
    std::atomic<uint32_t> pending{0};
};

} // namespace

struct iaxl_zip_ctx {
    iaxl_zip_backend_t backend = IAXL_ZIP_BACKEND_QAT;
    qat_zip_ctx_t *qat_ctx = nullptr;
    std::vector<CpuSlot> cpu_slots;
    int32_t num_slots = 0;
    int32_t queue_depth = 1;
    int32_t num_threads = 1;
    int32_t numa_node = -1;
    uint32_t src_cap = 0;
    uint32_t dst_cap = 0;
    uint32_t segment_size = 0;
    int32_t comp_level = 1;
    iaxl_zip_shuffle_mode_t shuffle_mode = IAXL_ZIP_SHUFFLE_NONE;
    int32_t lossy_trunc_bits = 0;
    std::vector<Lane> lane_template;
    std::unique_ptr<LocalThreadPool> pool;
    char *scratch_buf = nullptr;
    size_t scratch_cap = 0;
    std::mutex op_mutex;

    ~iaxl_zip_ctx() {
        pool.reset();
        std::free(scratch_buf);
        scratch_buf = nullptr;
        scratch_cap = 0;
        if (qat_ctx) {
            qat_zip_ctx_destroy(qat_ctx);
            qat_ctx = nullptr;
        }
    }

    void *slot_src_buf(int slot) {
        if (backend == IAXL_ZIP_BACKEND_QAT)
            return qat_zip_ctx_src_buf(qat_ctx, slot);
        return cpu_slots[static_cast<size_t>(slot)].in.data();
    }

    int slot_compress(int slot, const void *src, int len) {
        if (backend == IAXL_ZIP_BACKEND_QAT)
            return qat_zip_ctx_compress(qat_ctx, slot, src, len);

        CpuSlot &state = cpu_slots[static_cast<size_t>(slot)];
        state.status = -1;
        state.produced = 0;
        if (!src || len <= 0 || static_cast<uint32_t>(len) > src_cap)
            return -1;
        z_stream stream;
        std::memset(&stream, 0, sizeof(stream));
        if (deflateInit2(&stream, comp_level, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) !=
            Z_OK)
            return -1;
        stream.next_in = const_cast<Bytef *>(static_cast<const Bytef *>(src));
        stream.avail_in = static_cast<uInt>(len);
        stream.next_out = state.out.data();
        stream.avail_out = static_cast<uInt>(dst_cap);
        int zrc = deflate(&stream, Z_FINISH);
        int out_len = static_cast<int>(stream.total_out);
        deflateEnd(&stream);
        if (zrc != Z_STREAM_END) {
            // Incompressible input may overflow dst_cap; report len so caller stores raw segment.
            if (zrc == Z_OK || zrc == Z_BUF_ERROR) {
                state.produced = len;
                state.status = 0;
                return 0;
            }
            return -1;
        }
        state.produced = out_len;
        state.status = 0;
        return 0;
    }

    int slot_decompress(int slot, const void *src, int len) {
        if (backend == IAXL_ZIP_BACKEND_QAT)
            return qat_zip_ctx_decompress(qat_ctx, slot, src, len);

        CpuSlot &state = cpu_slots[static_cast<size_t>(slot)];
        state.status = -1;
        state.produced = 0;
        if (!src || len <= 0 || static_cast<uint32_t>(len) > dst_cap)
            return -1;
        z_stream stream;
        std::memset(&stream, 0, sizeof(stream));
        if (inflateInit2(&stream, -MAX_WBITS) != Z_OK)
            return -1;
        stream.next_in = const_cast<Bytef *>(static_cast<const Bytef *>(src));
        stream.avail_in = static_cast<uInt>(len);
        stream.next_out = state.out.data();
        stream.avail_out = static_cast<uInt>(src_cap);
        int zrc = inflate(&stream, Z_FINISH);
        int out_len = static_cast<int>(stream.total_out);
        inflateEnd(&stream);
        if (zrc != Z_STREAM_END)
            return -1;
        state.produced = out_len;
        state.status = 0;
        return 0;
    }

    int slot_wait(int slot, void **dest, int *len, int non_block) {
        if (backend == IAXL_ZIP_BACKEND_QAT)
            return qat_zip_ctx_wait(qat_ctx, slot, dest, len, non_block);

        CpuSlot &state = cpu_slots[static_cast<size_t>(slot)];
        if (state.status != 0)
            return -1;
        if (dest)
            *dest = state.out.data();
        if (len)
            *len = state.produced;
        return 0;
    }

    bool ensure_scratch(size_t required) {
        if (required <= scratch_cap)
            return true;
        char *new_buf = static_cast<char *>(std::malloc(required));
        if (!new_buf)
            return false;
        std::free(scratch_buf);
        scratch_buf = new_buf;
        scratch_cap = required;
        return true;
    }

    void trim_scratch_if_large() {
        if (scratch_cap > kMaxRetainedScratchBytes) {
            std::free(scratch_buf);
            scratch_buf = nullptr;
            scratch_cap = 0;
        }
    }
};

namespace {

template <class Next, class Submit, class Complete>
int run_ctx_pipeline(iaxl_zip_ctx_t *ctx, Next &&get_next, Submit &&submit, Complete &&complete) {
    std::atomic<bool> failed{false};

    auto drive = [&](int tid) {
        std::vector<Lane> lanes;
        lanes.reserve(static_cast<size_t>(ctx->num_slots));

        for (const Lane &tmpl : ctx->lane_template) {
            if (tmpl.owner != tid)
                continue;
            if (failed.load(std::memory_order_acquire))
                break;
            size_t item = get_next();
            if (item == kNoTask)
                break;
            if (submit(tmpl.slot, item) != 0) {
                failed.store(true, std::memory_order_release);
                break;
            }
            lanes.push_back({tmpl.slot, item, tid});
        }

        while (!lanes.empty()) {
            for (size_t s = 0; s < lanes.size();) {
                Lane &lane = lanes[s];
                void *out = nullptr;
                int out_len = 0;
                int status = ctx->slot_wait(lane.slot, &out, &out_len, 1);
                if (status == IAXL_ZIP_PENDING) {
                    s++;
                    continue;
                }
                if (status != 0) {
                    failed.store(true, std::memory_order_release);
                } else if (!failed.load(std::memory_order_acquire)) {
                    if (complete(lane.slot, lane.item, out, out_len) != 0)
                        failed.store(true, std::memory_order_release);
                }

                if (failed.load(std::memory_order_acquire)) {
                    lane = lanes.back();
                    lanes.pop_back();
                    continue;
                }

                lane.item = get_next();
                if (lane.item == kNoTask) {
                    lane = lanes.back();
                    lanes.pop_back();
                    continue;
                }
                if (submit(lane.slot, lane.item) != 0) {
                    failed.store(true, std::memory_order_release);
                    lane = lanes.back();
                    lanes.pop_back();
                    continue;
                }
                s++;
            }
        }
    };

    ctx->pool->run(ctx->num_threads, drive);
    return failed.load(std::memory_order_acquire) ? -1 : 0;
}

std::vector<Lane> build_lane_template(int worker_count, int queue_depth, int num_threads) {
    std::vector<Lane> all;
    all.reserve(static_cast<size_t>(worker_count * queue_depth));
    for (int k = 0; k < queue_depth; k++) {
        for (int w = 0; w < worker_count; w++) {
            all.push_back({w * queue_depth + k, kNoTask, w});
        }
    }
    for (size_t j = 0; j < all.size(); j++) {
        all[j].owner =
            num_threads <= worker_count ? (all[j].owner % num_threads)
                                        : static_cast<int>(j % static_cast<size_t>(num_threads));
    }
    return all;
}

} // namespace

int iaxl_qat_device_count(void) { return qat_zip_device_count(); }

int iaxl_qat_device_info(int32_t device_index, iaxl_qat_device_info_t *out_info) {
    if (!out_info)
        return -1;
    qat_zip_device_info_t raw;
    std::memset(&raw, 0, sizeof(raw));
    if (qat_zip_device_info(static_cast<int>(device_index), &raw) != 0)
        return -1;
    out_info->device_index = raw.device_index;
    out_info->pcie_bus = raw.pcie_bus;
    out_info->accel_id = raw.accel_id;
    out_info->numa_node = raw.numa_node;
    out_info->total_instances = raw.total_instances;
    out_info->available_instances = raw.available_instances;
    return 0;
}

int iaxl_zip_ctx_create(const iaxl_zip_ctx_config_t *config, iaxl_zip_ctx_t **out_ctx) {
    if (!config || !out_ctx)
        return -1;
    *out_ctx = nullptr;

    if (config->backend != IAXL_ZIP_BACKEND_QAT && config->backend != IAXL_ZIP_BACKEND_CPU)
        return -1;
    if (config->shuffle_mode != IAXL_ZIP_SHUFFLE_NONE &&
        config->shuffle_mode != IAXL_ZIP_SHUFFLE_ALL &&
        config->shuffle_mode != IAXL_ZIP_SHUFFLE_EXPONENT_ONLY)
        return -1;
    if (config->affinity_mode != IAXL_ZIP_AFFINITY_NONE &&
        config->affinity_mode != IAXL_ZIP_AFFINITY_QAT_NUMA)
        return -1;
    if (config->lossy_trunc_bits < 0 || config->lossy_trunc_bits > 15)
        return -1;
    if (config->num_threads < 0 || config->num_threads > kMaxCtxThreads)
        return -1;

    uint32_t src_cap =
        config->src_cap == 0 ? static_cast<uint32_t>(envs.IAXL_ZIP_SRC_CAP) : config->src_cap;
    uint32_t dst_cap =
        config->dst_cap == 0 ? static_cast<uint32_t>(envs.IAXL_ZIP_DST_CAP) : config->dst_cap;
    int32_t comp_level = config->comp_level == 0 ? envs.IAXL_ZIP_LEVEL : config->comp_level;

    if (src_cap == 0 || dst_cap == 0 || src_cap > static_cast<uint32_t>(INT_MAX) ||
        dst_cap > static_cast<uint32_t>(INT_MAX))
        return -1;
    if (comp_level < 1 || comp_level > 9)
        return -1;
    if (config->segment_size > src_cap)
        return -1;

    std::unique_ptr<iaxl_zip_ctx> ctx(new (std::nothrow) iaxl_zip_ctx());
    if (!ctx)
        return -1;

    ctx->backend = config->backend;
    ctx->src_cap = src_cap;
    ctx->dst_cap = dst_cap;
    ctx->segment_size = config->segment_size;
    ctx->comp_level = comp_level;
    ctx->shuffle_mode = config->shuffle_mode;
    ctx->lossy_trunc_bits = config->lossy_trunc_bits;

    int worker_count = 0;
    if (config->backend == IAXL_ZIP_BACKEND_QAT) {
        qat_zip_ctx_config_t qcfg;
        std::memset(&qcfg, 0, sizeof(qcfg));
        std::vector<int> dev_list;
        if (config->num_devices < 0)
            return -1;
        if (config->num_devices > 0) {
            if (!config->device_indices)
                return -1;
            dev_list.resize(static_cast<size_t>(config->num_devices));
            for (int32_t i = 0; i < config->num_devices; i++)
                dev_list[static_cast<size_t>(i)] = static_cast<int>(config->device_indices[i]);
            qcfg.device_indices = dev_list.data();
            qcfg.num_devices = static_cast<int>(config->num_devices);
        }
        qcfg.instances_per_device = static_cast<int>(config->instances_per_device);
        qcfg.queue_depth = static_cast<int>(config->queue_depth);
        qcfg.src_cap = src_cap;
        qcfg.dst_cap = dst_cap;
        qcfg.comp_level = static_cast<int>(comp_level);

        if (qat_zip_ctx_create(&qcfg, &ctx->qat_ctx) != 0)
            return -1;

        ctx->num_slots = qat_zip_ctx_num_slots(ctx->qat_ctx);
        ctx->queue_depth = qat_zip_ctx_queue_depth(ctx->qat_ctx);
        ctx->numa_node = qat_zip_ctx_numa_node(ctx->qat_ctx);
        worker_count = ctx->num_slots / ctx->queue_depth;
    } else {
        if (config->num_devices < 0)
            return -1;
        if (config->queue_depth < 0 || config->queue_depth > 4)
            return -1;
        int32_t cpu_workers = config->instances_per_device;
        if (cpu_workers == 0) {
            if (config->num_threads > 0)
                cpu_workers = config->num_threads;
            else
                cpu_workers = envs.IAXL_CPU_ZIP_THREADS > 0 ? envs.IAXL_CPU_ZIP_THREADS : 4;
        }
        if (cpu_workers < 1 || cpu_workers > kMaxCpuWorkers)
            return -1;

        uint32_t buf_cap = std::max(src_cap, dst_cap);
        ctx->cpu_slots.resize(static_cast<size_t>(cpu_workers));
        for (CpuSlot &slot : ctx->cpu_slots) {
            slot.in.resize(src_cap);
            slot.out.resize(buf_cap);
        }
        ctx->num_slots = cpu_workers;
        ctx->queue_depth = 1;
        ctx->numa_node = -1;
        worker_count = cpu_workers;
    }

    int32_t requested_threads = config->num_threads == 0 ? worker_count : config->num_threads;
    ctx->num_threads = std::min<int32_t>(requested_threads, ctx->num_slots);
    if (ctx->num_threads < 1)
        ctx->num_threads = 1;

    ctx->lane_template = build_lane_template(worker_count, ctx->queue_depth, ctx->num_threads);
    ctx->pool = std::make_unique<LocalThreadPool>(ctx->num_threads, ctx->numa_node,
                                                  config->affinity_mode);

    *out_ctx = ctx.release();
    return 0;
}

void iaxl_zip_ctx_destroy(iaxl_zip_ctx_t *ctx) { delete ctx; }

int iaxl_zip_ctx_info(const iaxl_zip_ctx_t *ctx, iaxl_zip_ctx_info_t *out_info) {
    if (!ctx || !out_info)
        return -1;
    out_info->backend = ctx->backend;
    out_info->num_slots = ctx->num_slots;
    out_info->queue_depth = ctx->queue_depth;
    out_info->num_threads = ctx->num_threads;
    out_info->numa_node = ctx->numa_node;
    out_info->src_cap = ctx->src_cap;
    out_info->dst_cap = ctx->dst_cap;
    out_info->segment_size = ctx->segment_size;
    return 0;
}

int iaxl_zip_ctx_compress_batch(iaxl_zip_ctx_t *ctx, const void *const *in_bufs,
                                const size_t *in_sizes, size_t count, iaxl_zip_dtype_t dtype,
                                void **out_bufs, size_t *out_sizes) {
    if (!ctx)
        return -1;
    if (dtype != IAXL_ZIP_DTYPE_RAW && dtype != IAXL_ZIP_DTYPE_BF16)
        return -1;
    if (count == 0)
        return 0;
    if (!in_bufs || !in_sizes || !out_bufs || !out_sizes)
        return -1;

    for (size_t i = 0; i < count; i++) {
        out_bufs[i] = nullptr;
        out_sizes[i] = 0;
    }

    std::lock_guard<std::mutex> guard(ctx->op_mutex);

    uint16_t flags = compute_block_flags(dtype, ctx->shuffle_mode);
    uint16_t mask = compute_lossy_mask(dtype, ctx->lossy_trunc_bits);

    std::vector<CompressBlockState> blocks(count);
    std::vector<SegmentRef> segs;
    segs.reserve(count);

    size_t total_scratch = 0;
    std::vector<size_t> scratch_offsets(count, 0);

    for (size_t i = 0; i < count; i++) {
        if (!in_bufs[i] || in_sizes[i] == 0 || in_sizes[i] > static_cast<size_t>(UINT32_MAX))
            return -1;
        if (dtype == IAXL_ZIP_DTYPE_BF16 && (in_sizes[i] % 2u) != 0)
            return -1;
        uint32_t orig_size = static_cast<uint32_t>(in_sizes[i]);
        uint32_t seg_size = resolve_segment_size(ctx->segment_size, orig_size, ctx->src_cap);
        uint32_t seg_num = segment_count(orig_size, seg_size);

        BlockHeader header{kBlockMagic, kBlockVersion, flags, orig_size, seg_size, seg_num};
        if (segment_length(header, header.segments - 1) > ctx->src_cap)
            return -1;
        if (zip_length(header, 0) == 0 || zip_length(header, header.segments - 1) == 0)
            return -1;

        CompressBlockState &block = blocks[i];
        block.src_data = static_cast<const char *>(in_bufs[i]);
        block.mask = mask;
        block.header = header;
        block.first_seg = static_cast<uint32_t>(segs.size());
        block.pending.store(header.segments, std::memory_order_relaxed);

        if (header.segments > 1) {
            scratch_offsets[i] = total_scratch;
            total_scratch += orig_size;
        }
        for (uint32_t k = 0; k < header.segments; k++)
            segs.push_back({static_cast<uint32_t>(i), k});
    }

    if (total_scratch > 0) {
        if (!ctx->ensure_scratch(total_scratch))
            return -1;
        for (size_t i = 0; i < count; i++) {
            if (blocks[i].header.segments > 1)
                blocks[i].scratch_base = ctx->scratch_buf + scratch_offsets[i];
        }
    }

    std::vector<SegmentEntry> entries(segs.size());

    auto assemble = [&](uint32_t block_idx, uint32_t last_seg, const char *last_payload) -> int {
        CompressBlockState &block = blocks[block_idx];
        const BlockHeader &header = block.header;
        SegmentEntry *table = &entries[block.first_seg];
        size_t total_size = payload_start(header.segments);
        for (uint32_t k = 0; k < header.segments; k++)
            total_size += table[k].length;

        char *buf = static_cast<char *>(std::malloc(total_size));
        if (!buf)
            return -1;

        size_t offset = payload_start(header.segments);
        for (uint32_t k = 0; k < header.segments; k++) {
            const char *src = (k == last_seg && last_payload)
                                  ? last_payload
                                  : block.scratch_base + static_cast<size_t>(k) * header.segment_size;
            std::memcpy(buf + offset, src, table[k].length);
            table[k].offset = static_cast<uint32_t>(offset);
            offset += table[k].length;
        }
        std::memcpy(buf, &header, sizeof(header));
        std::memcpy(buf + sizeof(header), table, header.segments * sizeof(SegmentEntry));
        out_bufs[block_idx] = buf;
        out_sizes[block_idx] = total_size;
        return 0;
    };

    std::atomic<size_t> next{0};
    int rc = run_ctx_pipeline(
        ctx,
        [&]() -> size_t {
            size_t idx = next.fetch_add(1, std::memory_order_relaxed);
            return idx < segs.size() ? idx : kNoTask;
        },
        [&](int slot, size_t seg_idx) -> int {
            const SegmentRef ref = segs[seg_idx];
            const CompressBlockState &block = blocks[ref.block];
            const char *src =
                block.src_data + static_cast<size_t>(ref.index) * block.header.segment_size;
            uint32_t full_len = segment_length(block.header, ref.index);
            char *in = static_cast<char *>(ctx->slot_src_buf(slot));
            if (!in)
                return -1;
            if (block.header.flags & kBlockShuffled)
                kv_zip::shuffle_copy(in, src, full_len, block.mask);
            else
                kv_zip::masked_copy(in, src, full_len, block.mask);
            return ctx->slot_compress(slot, in,
                                      static_cast<int>(zip_length(block.header, ref.index)));
        },
        [&](int slot, size_t seg_idx, void *out, int out_len) -> int {
            if (out_len < 0)
                return -1;
            const SegmentRef ref = segs[seg_idx];
            CompressBlockState &block = blocks[ref.block];
            uint32_t full_len = segment_length(block.header, ref.index);
            uint32_t zlen = zip_length(block.header, ref.index);
            uint32_t stream = static_cast<uint32_t>(out_len);
            char *in = static_cast<char *>(ctx->slot_src_buf(slot));
            const char *payload = static_cast<const char *>(out);

            if (stream < zlen) {
                if (zlen < full_len) {
                    char *dst_prefix = in + zlen - stream;
                    std::memcpy(dst_prefix, out, stream);
                    payload = dst_prefix;
                }
                entries[seg_idx] = {0u, stream + full_len - zlen, 0u};
            } else {
                entries[seg_idx] = {0u, full_len, kSegmentStored};
                payload = in;
            }

            if (block.pending.load(std::memory_order_acquire) > 1) {
                std::memcpy(
                    block.scratch_base + static_cast<size_t>(ref.index) * block.header.segment_size,
                    payload, entries[seg_idx].length);
                if (block.pending.fetch_sub(1, std::memory_order_acq_rel) > 1)
                    return 0;
                payload = nullptr;
            }
            return assemble(ref.block, ref.index, payload);
        });

    ctx->trim_scratch_if_large();

    if (rc != 0) {
        for (size_t i = 0; i < count; i++) {
            std::free(out_bufs[i]);
            out_bufs[i] = nullptr;
            out_sizes[i] = 0;
        }
        return -1;
    }
    return 0;
}

int iaxl_zip_ctx_decompress_batch(iaxl_zip_ctx_t *ctx, const void *const *in_bufs,
                                  const size_t *in_sizes, void *const *out_bufs,
                                  const size_t *out_caps, size_t count, size_t *out_sizes) {
    if (!ctx)
        return -1;
    if (count == 0)
        return 0;
    if (!in_bufs || !in_sizes || !out_bufs || !out_caps)
        return -1;

    std::lock_guard<std::mutex> guard(ctx->op_mutex);

    std::vector<BlockHeader> headers(count);
    std::vector<uint32_t> table_offsets(count, 0);
    std::vector<SegmentEntry> all_entries;
    std::vector<SegmentRef> stored_segs;
    std::vector<SegmentRef> compressed_segs;

    for (size_t i = 0; i < count; i++) {
        if (!in_bufs[i] || !out_bufs[i] || in_sizes[i] < sizeof(BlockHeader))
            return -1;

        BlockHeader header;
        std::memcpy(&header, in_bufs[i], sizeof(header));
        if (header.magic != kBlockMagic || header.version != kBlockVersion)
            return -1;
        if (header.orig_size == 0 || static_cast<size_t>(header.orig_size) > out_caps[i])
            return -1;
        if (header.segment_size == 0 || header.segments == 0 ||
            header.segments != segment_count(header.orig_size, header.segment_size))
            return -1;
        if ((header.flags & kBlockExponentOnly) && !(header.flags & kBlockShuffled))
            return -1;

        uint64_t table_end = sizeof(BlockHeader) +
                             static_cast<uint64_t>(header.segments) * sizeof(SegmentEntry);
        if (table_end > in_sizes[i])
            return -1;

        headers[i] = header;
        table_offsets[i] = static_cast<uint32_t>(all_entries.size());

        const char *block_bytes = static_cast<const char *>(in_bufs[i]);
        for (uint32_t k = 0; k < header.segments; k++) {
            SegmentEntry entry;
            std::memcpy(&entry,
                        block_bytes + sizeof(BlockHeader) +
                            static_cast<size_t>(k) * sizeof(SegmentEntry),
                        sizeof(entry));
            if (static_cast<uint64_t>(entry.offset) < table_end ||
                static_cast<uint64_t>(entry.offset) + static_cast<uint64_t>(entry.length) >
                    in_sizes[i])
                return -1;
            if (entry.flags & kSegmentIaa)
                return -1;

            uint32_t full_len = segment_length(header, k);
            uint32_t zlen = zip_length(header, k);
            uint32_t raw_tail = full_len - zlen;

            if (entry.flags & kSegmentStored) {
                if (entry.length != full_len)
                    return -1;
                stored_segs.push_back({static_cast<uint32_t>(i), k});
            } else {
                if (entry.length <= raw_tail)
                    return -1;
                if (entry.length - raw_tail > ctx->dst_cap || zlen > ctx->src_cap)
                    return -1;
                compressed_segs.push_back({static_cast<uint32_t>(i), k});
            }
            all_entries.push_back(entry);
        }
    }

    auto place = [&](SegmentRef ref, const void *src, size_t len) -> int {
        const BlockHeader &header = headers[ref.block];
        const SegmentEntry &entry = all_entries[table_offsets[ref.block] + ref.index];
        uint32_t full_len = segment_length(header, ref.index);
        bool split = !(entry.flags & kSegmentStored) && (header.flags & kBlockExponentOnly);
        uint32_t expected_len = split ? zip_length(header, ref.index) : full_len;
        if (len != expected_len)
            return -1;

        const char *head = static_cast<const char *>(src);
        const char *block_bytes = static_cast<const char *>(in_bufs[ref.block]);
        const char *tail = split ? (block_bytes + entry.offset + entry.length - (full_len - len))
                                 : (head + full_len / 2u);
        char *dst = static_cast<char *>(out_bufs[ref.block]) +
                    static_cast<size_t>(ref.index) * header.segment_size;
        if (header.flags & kBlockShuffled)
            kv_zip::shuffle_copy(dst, head, tail, full_len);
        else
            std::memcpy(dst, head, full_len);
        return 0;
    };

    if (!stored_segs.empty()) {
        std::atomic<size_t> stored_next{0};
        std::atomic<bool> stored_failed{false};
        int team = std::min<int>(ctx->num_threads, static_cast<int>(stored_segs.size()));
        ctx->pool->run(team, [&](int) {
            for (;;) {
                size_t idx = stored_next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= stored_segs.size())
                    return;
                const SegmentRef ref = stored_segs[idx];
                const SegmentEntry &entry = all_entries[table_offsets[ref.block] + ref.index];
                const char *src = static_cast<const char *>(in_bufs[ref.block]) + entry.offset;
                if (place(ref, src, entry.length) != 0)
                    stored_failed.store(true, std::memory_order_release);
            }
        });
        if (stored_failed.load(std::memory_order_acquire))
            return -1;
    }

    if (!compressed_segs.empty()) {
        std::atomic<size_t> next{0};
        int rc = run_ctx_pipeline(
            ctx,
            [&]() -> size_t {
                size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                return idx < compressed_segs.size() ? idx : kNoTask;
            },
            [&](int slot, size_t seg_idx) -> int {
                const SegmentRef ref = compressed_segs[seg_idx];
                const BlockHeader &header = headers[ref.block];
                const SegmentEntry &entry = all_entries[table_offsets[ref.block] + ref.index];
                uint32_t raw_tail = segment_length(header, ref.index) - zip_length(header, ref.index);
                const char *payload = static_cast<const char *>(in_bufs[ref.block]) + entry.offset;
                return ctx->slot_decompress(slot, payload, static_cast<int>(entry.length - raw_tail));
            },
            [&](int, size_t seg_idx, void *out, int out_len) -> int {
                if (out_len < 0)
                    return -1;
                return place(compressed_segs[seg_idx], out, static_cast<size_t>(out_len));
            });
        if (rc != 0)
            return -1;
    }

    if (out_sizes) {
        for (size_t i = 0; i < count; i++)
            out_sizes[i] = headers[i].orig_size;
    }
    return 0;
}

void iaxl_zip_free(void *ptr) { std::free(ptr); }
