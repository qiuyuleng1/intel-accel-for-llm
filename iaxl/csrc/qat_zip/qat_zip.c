// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpa.h"
#include "cpa_dc.h"
#include "icp_sal_poll.h"
#include "icp_sal_user.h"
#include "qae_mem.h"

#include "env.h"
#include "iaxl_common.h"
#include "qat_zip.h"

#define MAX_DEVICES 8
#define MAX_INSTANCES_PER_DEVICE 64
#define MAX_RAW_INSTANCES 256
#define MAX_QUEUE_DEPTH 4

#define DEFAULT_DEVICES "0"

typedef enum {
    QAT_OP_COMPRESS = 0,
    QAT_OP_DECOMPRESS = 1,
} QatOpType;

typedef enum {
    QAT_CLAIM_STRICT = 0,
    QAT_CLAIM_ALLOW_PARTIAL = 1,
} QatClaimPolicy;

typedef struct {
    void *src_meta;
    void *dst_meta;
    CpaFlatBuffer fsrc;
    CpaFlatBuffer fdst;
    CpaBufferList lsrc;
    CpaBufferList ldst;
    CpaDcRqResults res;
    CpaDcOpData op;
    int done;
    unsigned char *in;
    unsigned char *out;
} Slot;

typedef struct {
    CpaInstanceHandle inst;
    CpaDcSessionHandle sess;
    int node;
    int pcie_bus;
    int accel_id;
    int started;
    int session_ready;
    CpaBoolean cnv_strict;
    Slot slot[MAX_QUEUE_DEPTH];
} Instance;

struct qat_zip_ctx {
    Instance *insts;
    int *raw_indices;
    int inst_count;
    int queue_depth;
    uint32_t src_cap;
    uint32_t dst_cap;
    uint32_t buf_cap;
    int comp_level;
    int numa_node;
};

typedef struct {
    CpaInstanceHandle inst;
    int pcie_bus;
    int accel_id;
    int node;
} RawInst;

static pthread_mutex_t g_qat_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_qat_started = 0;
static int g_atexit_registered = 0;
static int g_active_ctx_count = 0;

static RawInst g_all[MAX_RAW_INSTANCES];
static int g_raw_claimed[MAX_RAW_INSTANCES];
static int g_all_count = 0;

static int g_dev_bus[MAX_DEVICES];
static int g_dev_node[MAX_DEVICES];
static int g_dev_accel[MAX_DEVICES];
static int g_dev_count = 0;

static qat_zip_ctx_t *g_default_ctx = NULL;

static void dc_callback(void *cb_param, CpaStatus status) {
    (void)status;
    __atomic_store_n((int *)cb_param, 1, __ATOMIC_RELEASE);
}

static int submit_op(Instance *d, int si, QatOpType op_type, void *src, uint32_t src_len,
                     void *dst, uint32_t dst_cap) {
    Slot *sl = &d->slot[si];
    sl->fsrc.dataLenInBytes = src_len;
    sl->fsrc.pData = src;
    sl->fdst.dataLenInBytes = dst_cap;
    sl->fdst.pData = dst;
    sl->lsrc.numBuffers = 1;
    sl->lsrc.pBuffers = &sl->fsrc;
    sl->lsrc.pPrivateMetaData = sl->src_meta;
    sl->ldst.numBuffers = 1;
    sl->ldst.pBuffers = &sl->fdst;
    sl->ldst.pPrivateMetaData = sl->dst_meta;
    memset(&sl->res, 0, sizeof(sl->res));
    memset(&sl->op, 0, sizeof(sl->op));
    sl->op.flushFlag = CPA_DC_FLUSH_FINAL;

    if (op_type == QAT_OP_COMPRESS)
        sl->op.compressAndVerify = d->cnv_strict;

    __atomic_store_n(&sl->done, 0, __ATOMIC_RELEASE);
    CpaStatus s = (op_type == QAT_OP_COMPRESS)
                      ? cpaDcCompressData2(d->inst, d->sess, &sl->lsrc, &sl->ldst, &sl->op,
                                           &sl->res, &sl->done)
                      : cpaDcDecompressData2(d->inst, d->sess, &sl->lsrc, &sl->ldst, &sl->op,
                                             &sl->res, &sl->done);
    return (s == CPA_STATUS_SUCCESS) ? 0 : -1;
}

static int wait_op(Instance *d, int si, int non_block, uint32_t *produced) {
    Slot *sl = &d->slot[si];
    while (!__atomic_load_n(&sl->done, __ATOMIC_ACQUIRE)) {
        icp_sal_DcPollInstance(d->inst, 0);
        if (non_block && !__atomic_load_n(&sl->done, __ATOMIC_ACQUIRE))
            return IAXL_ZIP_PENDING;
    }
    if (sl->res.status != CPA_DC_OK)
        return -1;
    if (produced)
        *produced = sl->res.produced;
    return 0;
}

static void qat_runtime_atexit(void) {
    pthread_mutex_lock(&g_qat_mu);
    if (g_qat_started && g_active_ctx_count == 0) {
        icp_sal_userStop();
        g_qat_started = 0;
        g_all_count = 0;
        g_dev_count = 0;
    }
    pthread_mutex_unlock(&g_qat_mu);
}

static int qat_start_locked(void) {
    if (icp_sal_userStartMultiProcess("SHIM", CPA_FALSE) == CPA_STATUS_SUCCESS)
        return 0;
    if (icp_sal_userStartMultiProcess("SSL", CPA_FALSE) == CPA_STATUS_SUCCESS)
        return 0;
    if (icp_sal_userStart("DEFAULT") == CPA_STATUS_SUCCESS)
        return 0;
    fprintf(stderr, "qat_zip: failed to start QAT user space\n");
    return -1;
}

static int discover_all_locked(void) {
    Cpa16U total = 0;
    if (cpaDcGetNumInstances(&total) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcGetNumInstances failed\n");
        return -1;
    }
    if (total == 0 || total > MAX_RAW_INSTANCES) {
        fprintf(stderr, "qat_zip: invalid QAT instance count %u\n", (unsigned)total);
        return -1;
    }

    CpaInstanceHandle *handles = (CpaInstanceHandle *)calloc(total, sizeof(*handles));
    if (!handles) {
        fprintf(stderr, "qat_zip: instance handle allocation failed\n");
        return -1;
    }
    if (cpaDcGetInstances(total, handles) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcGetInstances failed\n");
        free(handles);
        return -1;
    }

    g_all_count = 0;
    g_dev_count = 0;
    memset(g_raw_claimed, 0, sizeof(g_raw_claimed));

    fprintf(stderr, "[discovery] found %d QAT instance(s)\n", (int)total);
    for (int i = 0; i < (int)total; i++) {
        CpaInstanceInfo2 info;
        memset(&info, 0, sizeof(info));
        if (cpaDcInstanceGetInfo2(handles[i], &info) != CPA_STATUS_SUCCESS) {
            fprintf(stderr, "qat_zip: cpaDcInstanceGetInfo2 failed\n");
            free(handles);
            g_all_count = 0;
            g_dev_count = 0;
            return -1;
        }

        int bus = (info.physInstId.busAddress >> 8) & 0xFF;

        g_all[g_all_count].inst = handles[i];
        g_all[g_all_count].pcie_bus = bus;
        g_all[g_all_count].accel_id = info.physInstId.acceleratorId;
        g_all[g_all_count].node = info.nodeAffinity;
        g_all_count++;

        int known = 0;
        for (int j = 0; j < g_dev_count; j++) {
            if (g_dev_bus[j] == bus) {
                known = 1;
                break;
            }
        }
        if (!known && g_dev_count < MAX_DEVICES) {
            int d = g_dev_count++;
            g_dev_bus[d] = bus;
            g_dev_node[d] = info.nodeAffinity;
            g_dev_accel[d] = info.physInstId.acceleratorId;
            fprintf(stderr, "  device[%d]: PCIe bus=0x%02x  accel_id=%d  NUMA=%d\n", d, bus,
                    g_dev_accel[d], g_dev_node[d]);
        }
    }
    free(handles);
    return 0;
}

static int qat_runtime_ensure_started_locked(void) {
    if (g_qat_started)
        return 0;
    if (qat_start_locked() != 0)
        return -1;
    if (discover_all_locked() != 0) {
        icp_sal_userStop();
        return -1;
    }
    g_qat_started = 1;
    if (!g_atexit_registered) {
        atexit(qat_runtime_atexit);
        g_atexit_registered = 1;
    }
    return 0;
}

static int parse_selection_safe(const char *env, int discovered, int *sel, int max_sel) {
    if (!env || !*env)
        env = DEFAULT_DEVICES;

    int count = 0;
    const char *cursor = env;
    while (*cursor != '\0') {
        if (count >= max_sel)
            return -1;
        char *end = NULL;
        long value = strtol(cursor, &end, 10);
        if (end == cursor || value < 0 || value >= discovered)
            return -1;
        if (*end != ',' && *end != '\0')
            return -1;
        sel[count++] = (int)value;
        if (*end == '\0')
            break;
        cursor = end + 1;
        if (*cursor == '\0')
            return -1;
    }
    return count > 0 ? count : -1;
}

static void instance_teardown_ctx(Instance *d, int queue_depth) {
    if (d->session_ready) {
        cpaDcRemoveSession(d->inst, d->sess);
        d->session_ready = 0;
    }
    if (d->started) {
        cpaDcStopInstance(d->inst);
        d->started = 0;
    }
    if (d->sess) {
        qaeMemFreeNUMA(&d->sess);
        d->sess = NULL;
    }
    for (int si = 0; si < queue_depth; si++) {
        Slot *sl = &d->slot[si];
        if (sl->src_meta) {
            qaeMemFreeNUMA(&sl->src_meta);
            sl->src_meta = NULL;
        }
        if (sl->dst_meta) {
            qaeMemFreeNUMA(&sl->dst_meta);
            sl->dst_meta = NULL;
        }
        if (sl->in) {
            void *in_ptr = sl->in;
            qaeMemFreeNUMA(&in_ptr);
            sl->in = NULL;
        }
        if (sl->out) {
            void *out_ptr = sl->out;
            qaeMemFreeNUMA(&out_ptr);
            sl->out = NULL;
        }
    }
}

static int instance_init_ctx(Instance *d, const RawInst *r, int queue_depth, uint32_t buf_cap,
                             int comp_level) {
    memset(d, 0, sizeof(*d));

    CpaDcSessionSetupData sd;
    memset(&sd, 0, sizeof(sd));

    sd.compLevel = (CpaDcCompLvl)(CPA_DC_L1 + comp_level - 1);
    sd.compType = CPA_DC_DEFLATE;
    sd.huffType = CPA_DC_HT_FULL_DYNAMIC;
    sd.sessDirection = CPA_DC_DIR_COMBINED;
    sd.sessState = CPA_DC_STATELESS;
    sd.checksum = CPA_DC_CRC32;
    // gen4 always compresses with a 32 KB history window so IAA cannot decode QAT streams.
    sd.windowSize = CPA_DC_WINSIZE_32K;

    d->inst = r->inst;
    d->node = r->node;
    d->pcie_bus = r->pcie_bus;
    d->accel_id = r->accel_id;

    if (cpaDcSetAddressTranslation(d->inst, qaeVirtToPhysNUMA) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcSetAddressTranslation failed\n");
        return -1;
    }
    if (cpaDcStartInstance(d->inst, 0, NULL) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcStartInstance failed\n");
        return -1;
    }
    d->started = 1;

    CpaDcInstanceCapabilities caps;
    memset(&caps, 0, sizeof(caps));
    if (cpaDcQueryCapabilities(d->inst, &caps) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcQueryCapabilities failed\n");
        instance_teardown_ctx(d, queue_depth);
        return -1;
    }
    d->cnv_strict = caps.compressAndVerifyStrict;

    Cpa32U sess_size = 0;
    Cpa32U ctx_size = 0;
    Cpa32U meta_size = 0;
    if (cpaDcGetSessionSize(d->inst, &sd, &sess_size, &ctx_size) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcGetSessionSize failed\n");
        instance_teardown_ctx(d, queue_depth);
        return -1;
    }
    if (cpaDcBufferListGetMetaSize(d->inst, 1, &meta_size) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcBufferListGetMetaSize failed\n");
        instance_teardown_ctx(d, queue_depth);
        return -1;
    }

    d->sess = qaeMemAllocNUMA(sess_size, d->node, 64);
    if (!d->sess) {
        fprintf(stderr, "qat_zip: session allocation failed\n");
        instance_teardown_ctx(d, queue_depth);
        return -1;
    }

    if (cpaDcInitSession(d->inst, d->sess, &sd, NULL, dc_callback) != CPA_STATUS_SUCCESS) {
        fprintf(stderr, "qat_zip: cpaDcInitSession failed\n");
        instance_teardown_ctx(d, queue_depth);
        return -1;
    }
    d->session_ready = 1;

    for (int si = 0; si < queue_depth; si++) {
        Slot *sl = &d->slot[si];
        sl->src_meta = qaeMemAllocNUMA(meta_size, d->node, 64);
        sl->dst_meta = qaeMemAllocNUMA(meta_size, d->node, 64);
        sl->in = (unsigned char *)qaeMemAllocNUMA(buf_cap, d->node, 64);
        sl->out = (unsigned char *)qaeMemAllocNUMA(buf_cap, d->node, 64);
        if (!sl->src_meta || !sl->dst_meta || !sl->in || !sl->out) {
            fprintf(stderr, "qat_zip: slot buffer allocation failed\n");
            instance_teardown_ctx(d, queue_depth);
            return -1;
        }
    }
    return 0;
}

static int ctx_create_locked(const int *sel, int nsel, int instances_per_device, int queue_depth,
                             uint32_t src_cap, uint32_t dst_cap, int comp_level,
                             QatClaimPolicy claim_policy, qat_zip_ctx_t **out_ctx) {
    *out_ctx = NULL;

    for (int i = 0; i < nsel; i++) {
        if (sel[i] < 0 || sel[i] >= g_dev_count)
            return -1;
        for (int j = i + 1; j < nsel; j++) {
            if (sel[i] == sel[j])
                return -1;
        }
    }

    int max_total_insts = nsel * instances_per_device;
    qat_zip_ctx_t *ctx = (qat_zip_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx)
        return -1;

    ctx->insts = (Instance *)calloc((size_t)max_total_insts, sizeof(*ctx->insts));
    ctx->raw_indices = (int *)calloc((size_t)max_total_insts, sizeof(*ctx->raw_indices));
    if (!ctx->insts || !ctx->raw_indices) {
        free(ctx->insts);
        free(ctx->raw_indices);
        free(ctx);
        return -1;
    }

    ctx->queue_depth = queue_depth;
    ctx->src_cap = src_cap;
    ctx->dst_cap = dst_cap;
    ctx->buf_cap = src_cap > dst_cap ? src_cap : dst_cap;
    ctx->comp_level = comp_level;
    ctx->numa_node = -1;

    int chosen_raw[MAX_RAW_INSTANCES];
    int chosen_dev[MAX_RAW_INSTANCES];
    int chosen_count = 0;

    for (int s = 0; s < nsel; s++) {
        int bus = g_dev_bus[sel[s]];
        int got = 0;
        for (int k = 0; k < g_all_count && got < instances_per_device; k++) {
            if (g_raw_claimed[k] || g_all[k].pcie_bus != bus)
                continue;
            chosen_raw[chosen_count] = k;
            chosen_dev[chosen_count] = sel[s];
            chosen_count++;
            got++;
        }
        if (got < instances_per_device) {
            if (claim_policy == QAT_CLAIM_STRICT) {
                free(ctx->insts);
                free(ctx->raw_indices);
                free(ctx);
                return -1;
            }
            fprintf(stderr, "[select] device[%d] only provided %d instance(s) (wanted %d)\n",
                    sel[s], got, instances_per_device);
        }
    }

    if (chosen_count == 0) {
        free(ctx->insts);
        free(ctx->raw_indices);
        free(ctx);
        return -1;
    }

    int initialized = 0;
    for (int i = 0; i < chosen_count; i++) {
        int raw_idx = chosen_raw[i];
        Instance *in = &ctx->insts[initialized];
        if (instance_init_ctx(in, &g_all[raw_idx], queue_depth, ctx->buf_cap, comp_level) != 0) {
            for (int j = 0; j < initialized; j++) {
                instance_teardown_ctx(&ctx->insts[j], queue_depth);
                g_raw_claimed[ctx->raw_indices[j]] = 0;
            }
            free(ctx->insts);
            free(ctx->raw_indices);
            free(ctx);
            return -1;
        }
        g_raw_claimed[raw_idx] = 1;
        ctx->raw_indices[initialized] = raw_idx;
        if (initialized == 0)
            ctx->numa_node = in->node;
        else if (ctx->numa_node != in->node)
            ctx->numa_node = -1;
        fprintf(stderr,
                "[select] instance[%d] on device[%d]: PCIe bus=0x%02x  accel_id=%d  NUMA=%d\n",
                initialized, chosen_dev[i], in->pcie_bus, in->accel_id, in->node);
        initialized++;
    }

    ctx->inst_count = initialized;
    g_active_ctx_count++;
    *out_ctx = ctx;
    return 0;
}

static void ctx_destroy_locked(qat_zip_ctx_t *ctx) {
    if (!ctx)
        return;
    for (int i = 0; i < ctx->inst_count; i++) {
        instance_teardown_ctx(&ctx->insts[i], ctx->queue_depth);
        g_raw_claimed[ctx->raw_indices[i]] = 0;
    }
    if (g_active_ctx_count > 0)
        g_active_ctx_count--;
    free(ctx->insts);
    free(ctx->raw_indices);
    free(ctx);
}

int qat_zip_device_count(void) {
    pthread_mutex_lock(&g_qat_mu);
    if (qat_runtime_ensure_started_locked() != 0) {
        pthread_mutex_unlock(&g_qat_mu);
        return -1;
    }
    int count = g_dev_count;
    pthread_mutex_unlock(&g_qat_mu);
    return count;
}

int qat_zip_device_info(int device_index, qat_zip_device_info_t *out_info) {
    if (!out_info)
        return -1;
    pthread_mutex_lock(&g_qat_mu);
    if (qat_runtime_ensure_started_locked() != 0) {
        pthread_mutex_unlock(&g_qat_mu);
        return -1;
    }
    if (device_index < 0 || device_index >= g_dev_count) {
        pthread_mutex_unlock(&g_qat_mu);
        return -1;
    }

    int bus = g_dev_bus[device_index];
    int total = 0;
    int available = 0;
    for (int k = 0; k < g_all_count; k++) {
        if (g_all[k].pcie_bus != bus)
            continue;
        total++;
        if (!g_raw_claimed[k])
            available++;
    }

    out_info->device_index = device_index;
    out_info->pcie_bus = bus;
    out_info->accel_id = g_dev_accel[device_index];
    out_info->numa_node = g_dev_node[device_index];
    out_info->total_instances = total;
    out_info->available_instances = available;
    pthread_mutex_unlock(&g_qat_mu);
    return 0;
}

int qat_zip_ctx_create(const qat_zip_ctx_config_t *config, qat_zip_ctx_t **out_ctx) {
    if (!config || !out_ctx)
        return -1;
    *out_ctx = NULL;

    int instances_per_device =
        config->instances_per_device == 0 ? envs.IAXL_QAT_ZIP_INSTANCES_PER_DEVICE
                                          : config->instances_per_device;
    int queue_depth =
        config->queue_depth == 0 ? envs.IAXL_QAT_ZIP_QUEUE_DEPTH : config->queue_depth;
    uint32_t src_cap =
        config->src_cap == 0 ? (uint32_t)envs.IAXL_ZIP_SRC_CAP : config->src_cap;
    uint32_t dst_cap =
        config->dst_cap == 0 ? (uint32_t)envs.IAXL_ZIP_DST_CAP : config->dst_cap;
    int comp_level = config->comp_level == 0 ? envs.IAXL_ZIP_LEVEL : config->comp_level;

    if (instances_per_device < 1 || instances_per_device > MAX_INSTANCES_PER_DEVICE)
        return -1;
    if (queue_depth < 1 || queue_depth > MAX_QUEUE_DEPTH)
        return -1;
    if (src_cap == 0 || dst_cap == 0 || src_cap > (uint32_t)INT_MAX || dst_cap > (uint32_t)INT_MAX)
        return -1;
    if (comp_level < 1 || comp_level > 9)
        return -1;
    if (config->num_devices < 0 || config->num_devices > MAX_DEVICES)
        return -1;
    if (config->num_devices > 0 && !config->device_indices)
        return -1;

    pthread_mutex_lock(&g_qat_mu);
    if (qat_runtime_ensure_started_locked() != 0) {
        pthread_mutex_unlock(&g_qat_mu);
        return -1;
    }

    int sel[MAX_DEVICES];
    int nsel = 0;
    if (config->num_devices > 0) {
        nsel = config->num_devices;
        for (int i = 0; i < nsel; i++)
            sel[i] = config->device_indices[i];
    } else {
        nsel = parse_selection_safe(envs.IAXL_QAT_DEVICES(), g_dev_count, sel, MAX_DEVICES);
        if (nsel <= 0) {
            pthread_mutex_unlock(&g_qat_mu);
            return -1;
        }
    }

    int rc = ctx_create_locked(sel, nsel, instances_per_device, queue_depth, src_cap, dst_cap,
                               comp_level, QAT_CLAIM_STRICT, out_ctx);
    pthread_mutex_unlock(&g_qat_mu);
    return rc;
}

void qat_zip_ctx_destroy(qat_zip_ctx_t *ctx) {
    if (!ctx)
        return;
    pthread_mutex_lock(&g_qat_mu);
    ctx_destroy_locked(ctx);
    pthread_mutex_unlock(&g_qat_mu);
}

int qat_zip_ctx_num_slots(const qat_zip_ctx_t *ctx) {
    return ctx ? ctx->inst_count * ctx->queue_depth : 0;
}

int qat_zip_ctx_queue_depth(const qat_zip_ctx_t *ctx) { return ctx ? ctx->queue_depth : 0; }

int qat_zip_ctx_src_cap(const qat_zip_ctx_t *ctx) { return ctx ? (int)ctx->src_cap : 0; }

int qat_zip_ctx_dst_cap(const qat_zip_ctx_t *ctx) { return ctx ? (int)ctx->dst_cap : 0; }

int qat_zip_ctx_numa_node(const qat_zip_ctx_t *ctx) { return ctx ? ctx->numa_node : -1; }

void *qat_zip_ctx_src_buf(const qat_zip_ctx_t *ctx, int slot) {
    if (!ctx || slot < 0 || slot >= ctx->inst_count * ctx->queue_depth)
        return NULL;
    return ctx->insts[slot / ctx->queue_depth].slot[slot % ctx->queue_depth].in;
}

static int submit_slot_ctx(qat_zip_ctx_t *ctx, int slot, QatOpType op_type, const void *src,
                           int len) {
    if (!ctx || slot < 0 || slot >= ctx->inst_count * ctx->queue_depth)
        return -1;
    if (!src || len <= 0)
        return -1;

    uint32_t input_cap = (op_type == QAT_OP_COMPRESS) ? ctx->src_cap : ctx->dst_cap;
    uint32_t output_cap = (op_type == QAT_OP_COMPRESS) ? ctx->dst_cap : ctx->src_cap;
    if ((uint32_t)len > input_cap)
        return -1;

    Instance *in = &ctx->insts[slot / ctx->queue_depth];
    int si = slot % ctx->queue_depth;
    Slot *sl = &in->slot[si];

    if (src != sl->in)
        memcpy(sl->in, src, (size_t)len);
    return submit_op(in, si, op_type, sl->in, (uint32_t)len, sl->out, output_cap);
}

int qat_zip_ctx_compress(qat_zip_ctx_t *ctx, int slot, const void *src, int len) {
    return submit_slot_ctx(ctx, slot, QAT_OP_COMPRESS, src, len);
}

int qat_zip_ctx_decompress(qat_zip_ctx_t *ctx, int slot, const void *src, int len) {
    return submit_slot_ctx(ctx, slot, QAT_OP_DECOMPRESS, src, len);
}

int qat_zip_ctx_wait(qat_zip_ctx_t *ctx, int slot, void **dest, int *len, int non_block) {
    if (!ctx || slot < 0 || slot >= ctx->inst_count * ctx->queue_depth)
        return -1;

    Instance *in = &ctx->insts[slot / ctx->queue_depth];
    int si = slot % ctx->queue_depth;

    uint32_t produced = 0;
    int status = wait_op(in, si, non_block, &produced);
    if (status != 0)
        return status;
    if (dest)
        *dest = in->slot[si].out;
    if (len)
        *len = (int)produced;
    return 0;
}

int qat_zip_init(void) {
    pthread_mutex_lock(&g_qat_mu);
    if (g_default_ctx) {
        pthread_mutex_unlock(&g_qat_mu);
        return 0;
    }

    int instances_per_device = envs.IAXL_QAT_ZIP_INSTANCES_PER_DEVICE;
    uint32_t src_cap = (uint32_t)envs.IAXL_ZIP_SRC_CAP;
    uint32_t dst_cap = (uint32_t)envs.IAXL_ZIP_DST_CAP;
    int queue_depth = envs.IAXL_QAT_ZIP_QUEUE_DEPTH;

    if (instances_per_device < 1)
        instances_per_device = 1;
    if (instances_per_device > MAX_INSTANCES_PER_DEVICE)
        instances_per_device = MAX_INSTANCES_PER_DEVICE;
    if (queue_depth < 1)
        queue_depth = 1;
    if (queue_depth > MAX_QUEUE_DEPTH)
        queue_depth = MAX_QUEUE_DEPTH;

    const char *dev_sel = envs.IAXL_QAT_DEVICES();

    fprintf(stderr,
            "[config] instances/device=%d  src_cap=%u B  dst_cap=%u B  queue_depth=%d  "
            "devices=%s\n",
            instances_per_device, src_cap, dst_cap, queue_depth, dev_sel);

    IAXL_CHECK(qat_runtime_ensure_started_locked() == 0,
               "qat_zip: failed to initialize QAT runtime");

    int sel[MAX_DEVICES];
    int nsel = parse_selection_safe(dev_sel, g_dev_count, sel, MAX_DEVICES);
    IAXL_CHECK(nsel > 0, "qat_zip: invalid or out-of-range device selection");

    int rc = ctx_create_locked(sel, nsel, instances_per_device, queue_depth, src_cap, dst_cap,
                               envs.IAXL_ZIP_LEVEL, QAT_CLAIM_ALLOW_PARTIAL, &g_default_ctx);
    IAXL_CHECK(rc == 0 && g_default_ctx != NULL, "qat_zip: no usable instance");

    fprintf(stderr, "[qat_zip] init done: %d instance(s) on devices=%s  cnv_strict=%d\n",
            g_default_ctx->inst_count, dev_sel, g_default_ctx->insts[0].cnv_strict);
    pthread_mutex_unlock(&g_qat_mu);
    return 0;
}

int qat_zip_num_slots(void) { return qat_zip_ctx_num_slots(g_default_ctx); }
int qat_zip_queue_depth(void) { return qat_zip_ctx_queue_depth(g_default_ctx); }
int qat_zip_src_cap(void) { return qat_zip_ctx_src_cap(g_default_ctx); }
void *qat_zip_src_buf(int slot) { return qat_zip_ctx_src_buf(g_default_ctx, slot); }

int qat_zip_compress(int slot, void *src, int len) {
    if (!g_default_ctx || !src || len <= 0)
        return -1;
    IAXL_CHECK((uint32_t)len <= g_default_ctx->src_cap,
               "qat_zip: input length exceeds configured capacity");
    return qat_zip_ctx_compress(g_default_ctx, slot, src, len);
}

int qat_zip_decompress(int slot, void *src, int len) {
    if (!g_default_ctx || !src || len <= 0)
        return -1;
    IAXL_CHECK((uint32_t)len <= g_default_ctx->dst_cap,
               "qat_zip: input length exceeds configured capacity");
    return qat_zip_ctx_decompress(g_default_ctx, slot, src, len);
}

int qat_zip_wait(int slot, void **dest, int *len, int non_block) {
    return qat_zip_ctx_wait(g_default_ctx, slot, dest, len, non_block);
}

void qat_zip_shutdown(void) {
    pthread_mutex_lock(&g_qat_mu);
    if (g_default_ctx) {
        ctx_destroy_locked(g_default_ctx);
        g_default_ctx = NULL;
    }
    if (g_active_ctx_count == 0 && g_qat_started) {
        icp_sal_userStop();
        g_qat_started = 0;
        g_all_count = 0;
        g_dev_count = 0;
    }
    pthread_mutex_unlock(&g_qat_mu);
}
