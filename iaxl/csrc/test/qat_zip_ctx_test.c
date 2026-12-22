// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "env.h"
#include "iaxl_common.h"
#include "qat_zip.h"

#define TEST_BLOCK_SIZE (64 * 1024)
#define TEST_ITERS 200
#define MAX_TEST_DEVICES 8

typedef struct {
    int device_index;
    qat_zip_ctx_t *ctx;
    int iters;
    int failed;
} WorkerArg;

static void fill_pattern(unsigned char *buf, size_t len, uint8_t seed) {
    for (size_t i = 0; i < len; i++) {
        buf[i] = (uint8_t)(((i / 16) + seed) & 0x3F);
    }
}

static int run_roundtrips(qat_zip_ctx_t *ctx, int iters, uint8_t seed) {
    int num_slots = qat_zip_ctx_num_slots(ctx);
    int queue_depth = qat_zip_ctx_queue_depth(ctx);
    if (num_slots <= 0 || queue_depth <= 0)
        return -1;

    unsigned char *src = (unsigned char *)malloc(TEST_BLOCK_SIZE);
    unsigned char *src_copy = (unsigned char *)malloc(TEST_BLOCK_SIZE);
    unsigned char *compressed = (unsigned char *)malloc(TEST_BLOCK_SIZE * 2);
    if (!src || !src_copy || !compressed) {
        free(src);
        free(src_copy);
        free(compressed);
        return -1;
    }

    fill_pattern(src, TEST_BLOCK_SIZE, seed);
    memcpy(src_copy, src, TEST_BLOCK_SIZE);

    int rc = 0;
    for (int iter = 0; iter < iters; iter++) {
        int inflight = num_slots;
        for (int slot = 0; slot < inflight; slot++) {
            if (qat_zip_ctx_compress(ctx, slot, src, TEST_BLOCK_SIZE) != 0) {
                rc = -1;
                inflight = slot;
                break;
            }
        }

        int compressed_len = 0;
        for (int slot = 0; slot < inflight; slot++) {
            void *out_ptr = NULL;
            int out_len = 0;
            if (qat_zip_ctx_wait(ctx, slot, &out_ptr, &out_len, 0) != 0) {
                rc = -1;
                continue;
            }
            if (slot == 0) {
                if (out_len <= 0 || out_len >= TEST_BLOCK_SIZE * 2) {
                    rc = -1;
                } else {
                    memcpy(compressed, out_ptr, (size_t)out_len);
                    compressed_len = out_len;
                }
            }
        }
        if (rc != 0)
            break;

        inflight = num_slots;
        for (int slot = 0; slot < inflight; slot++) {
            if (qat_zip_ctx_decompress(ctx, slot, compressed, compressed_len) != 0) {
                rc = -1;
                inflight = slot;
                break;
            }
        }
        for (int slot = 0; slot < inflight; slot++) {
            void *out_ptr = NULL;
            int out_len = 0;
            if (qat_zip_ctx_wait(ctx, slot, &out_ptr, &out_len, 0) != 0) {
                rc = -1;
                continue;
            }
            if (out_len != TEST_BLOCK_SIZE || memcmp(out_ptr, src_copy, TEST_BLOCK_SIZE) != 0)
                rc = -1;
        }
        if (rc != 0)
            break;
    }

    if (memcmp(src, src_copy, TEST_BLOCK_SIZE) != 0)
        rc = -1;

    free(compressed);
    free(src_copy);
    free(src);
    return rc;
}

static void *worker_thread(void *arg) {
    WorkerArg *work = (WorkerArg *)arg;
    work->failed =
        run_roundtrips(work->ctx, work->iters, (uint8_t)(work->device_index * 7 + 1)) != 0;
    return NULL;
}

static int test_invalid_configs(int dev_count) {
    qat_zip_ctx_t *ctx = NULL;
    qat_zip_ctx_config_t cfg;

    memset(&cfg, 0, sizeof(cfg));
    int bad_dev = dev_count + 5;
    cfg.device_indices = &bad_dev;
    cfg.num_devices = 1;
    if (qat_zip_ctx_create(&cfg, &ctx) == 0 || ctx != NULL)
        return -1;

    int dup_devs[2] = {0, 0};
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_indices = dup_devs;
    cfg.num_devices = 2;
    if (qat_zip_ctx_create(&cfg, &ctx) == 0 || ctx != NULL)
        return -1;

    int dev0 = 0;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_indices = &dev0;
    cfg.num_devices = 1;
    cfg.comp_level = 10;
    if (qat_zip_ctx_create(&cfg, &ctx) == 0 || ctx != NULL)
        return -1;

    memset(&cfg, 0, sizeof(cfg));
    cfg.device_indices = &dev0;
    cfg.num_devices = 1;
    cfg.queue_depth = 16;
    if (qat_zip_ctx_create(&cfg, &ctx) == 0 || ctx != NULL)
        return -1;

    return 0;
}

static int test_claim_accounting(void) {
    qat_zip_device_info_t info;
    if (qat_zip_device_info(0, &info) != 0 || info.total_instances <= 0)
        return -1;
    if (info.available_instances != info.total_instances)
        return -1;

    int dev0 = 0;
    int first_count = info.total_instances > 1 ? info.total_instances / 2 : 1;
    int second_count = info.total_instances - first_count;

    qat_zip_ctx_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.device_indices = &dev0;
    cfg.num_devices = 1;
    cfg.instances_per_device = first_count;
    cfg.queue_depth = 4;
    cfg.src_cap = 256 * 1024;
    cfg.dst_cap = 256 * 1024;
    cfg.comp_level = 1;

    qat_zip_ctx_t *ctx_a = NULL;
    if (qat_zip_ctx_create(&cfg, &ctx_a) != 0 || !ctx_a)
        return -1;

    qat_zip_device_info_t after_a;
    if (qat_zip_device_info(0, &after_a) != 0 ||
        after_a.available_instances != info.total_instances - first_count) {
        qat_zip_ctx_destroy(ctx_a);
        return -1;
    }

    qat_zip_ctx_t *ctx_b = NULL;
    if (second_count > 0) {
        cfg.instances_per_device = second_count;
        if (qat_zip_ctx_create(&cfg, &ctx_b) != 0 || !ctx_b) {
            qat_zip_ctx_destroy(ctx_a);
            return -1;
        }
    }

    qat_zip_ctx_t *ctx_overflow = NULL;
    cfg.instances_per_device = 1;
    if (qat_zip_ctx_create(&cfg, &ctx_overflow) == 0 || ctx_overflow != NULL) {
        qat_zip_ctx_destroy(ctx_b);
        qat_zip_ctx_destroy(ctx_a);
        return -1;
    }

    qat_zip_ctx_destroy(ctx_a);
    qat_zip_ctx_destroy(ctx_b);

    qat_zip_device_info_t after_free;
    if (qat_zip_device_info(0, &after_free) != 0 ||
        after_free.available_instances != info.total_instances)
        return -1;

    return 0;
}

static int test_concurrent_multi_device(int dev_count) {
    int active_devs = dev_count > MAX_TEST_DEVICES ? MAX_TEST_DEVICES : dev_count;
    qat_zip_ctx_t *ctxs[MAX_TEST_DEVICES];
    pthread_t threads[MAX_TEST_DEVICES];
    WorkerArg args[MAX_TEST_DEVICES];
    memset(ctxs, 0, sizeof(ctxs));

    for (int d = 0; d < active_devs; d++) {
        qat_zip_device_info_t info;
        if (qat_zip_device_info(d, &info) != 0 || info.available_instances <= 0)
            goto fail;
        int want = info.available_instances >= 4 ? 4 : info.available_instances;

        qat_zip_ctx_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.device_indices = &d;
        cfg.num_devices = 1;
        cfg.instances_per_device = want;
        cfg.queue_depth = 4;
        cfg.src_cap = 256 * 1024;
        cfg.dst_cap = 256 * 1024;
        cfg.comp_level = 1;

        if (qat_zip_ctx_create(&cfg, &ctxs[d]) != 0 || !ctxs[d])
            goto fail;
        if (qat_zip_ctx_numa_node(ctxs[d]) != info.numa_node)
            goto fail;
    }

    int created = 0;
    for (int d = 0; d < active_devs; d++) {
        args[d].device_index = d;
        args[d].ctx = ctxs[d];
        args[d].iters = TEST_ITERS;
        args[d].failed = 0;
        if (pthread_create(&threads[d], NULL, worker_thread, &args[d]) != 0) {
            for (int j = 0; j < created; j++)
                pthread_join(threads[j], NULL);
            goto fail;
        }
        created++;
    }

    int any_failed = 0;
    for (int d = 0; d < created; d++) {
        pthread_join(threads[d], NULL);
        if (args[d].failed)
            any_failed = 1;
    }
    if (any_failed)
        goto fail;

    if (active_devs >= 2) {
        int bg_created = 0;
        for (int d = 1; d < active_devs; d++) {
            args[d].device_index = d;
            args[d].ctx = ctxs[d];
            args[d].iters = TEST_ITERS;
            args[d].failed = 0;
            if (pthread_create(&threads[d], NULL, worker_thread, &args[d]) != 0) {
                for (int j = 1; j < 1 + bg_created; j++)
                    pthread_join(threads[j], NULL);
                goto fail;
            }
            bg_created++;
        }

        for (int cycle = 0; cycle < 3; cycle++) {
            qat_zip_ctx_destroy(ctxs[0]);
            ctxs[0] = NULL;

            int dev0 = 0;
            qat_zip_device_info_t info0;
            if (qat_zip_device_info(0, &info0) != 0) {
                any_failed = 1;
                break;
            }
            int want = info0.available_instances >= 4 ? 4 : info0.available_instances;
            qat_zip_ctx_config_t cfg0;
            memset(&cfg0, 0, sizeof(cfg0));
            cfg0.device_indices = &dev0;
            cfg0.num_devices = 1;
            cfg0.instances_per_device = want;
            cfg0.queue_depth = 4;
            cfg0.src_cap = 256 * 1024;
            cfg0.dst_cap = 256 * 1024;
            cfg0.comp_level = 1;

            if (qat_zip_ctx_create(&cfg0, &ctxs[0]) != 0 ||
                run_roundtrips(ctxs[0], 20, (uint8_t)(cycle + 11)) != 0) {
                any_failed = 1;
                break;
            }
        }

        for (int d = 1; d < active_devs; d++) {
            pthread_join(threads[d], NULL);
            if (args[d].failed)
                any_failed = 1;
        }
        if (any_failed)
            goto fail;
    }

    for (int d = 0; d < active_devs; d++) {
        qat_zip_ctx_destroy(ctxs[d]);
        ctxs[d] = NULL;
    }

    for (int d = 0; d < active_devs; d++) {
        qat_zip_device_info_t info;
        if (qat_zip_device_info(d, &info) != 0 || info.available_instances != info.total_instances)
            return -1;
    }
    return 0;

fail:
    for (int d = 0; d < active_devs; d++) {
        qat_zip_ctx_destroy(ctxs[d]);
    }
    return -1;
}

static int test_legacy_api_compat(void) {
    if (qat_zip_init() != 0)
        return -1;
    int block = qat_zip_src_cap();
    if (block > TEST_BLOCK_SIZE)
        block = TEST_BLOCK_SIZE;

    unsigned char *src = (unsigned char *)malloc((size_t)block);
    unsigned char *comp = (unsigned char *)malloc((size_t)block * 2);
    if (!src || !comp) {
        free(src);
        free(comp);
        qat_zip_shutdown();
        return -1;
    }
    fill_pattern(src, (size_t)block, 3);

    void *cptr = NULL;
    int clen = 0;
    int rc = 0;
    if (qat_zip_compress(0, src, block) != 0 || qat_zip_wait(0, &cptr, &clen, 0) != 0)
        rc = -1;
    if (rc == 0) {
        memcpy(comp, cptr, (size_t)clen);
        void *dptr = NULL;
        int dlen = 0;
        if (qat_zip_decompress(0, comp, clen) != 0 || qat_zip_wait(0, &dptr, &dlen, 0) != 0 ||
            dlen != block || memcmp(dptr, src, (size_t)block) != 0)
            rc = -1;
    }

    free(comp);
    free(src);
    qat_zip_shutdown();
    return rc;
}

int main(void) {
    envs_init();

    int dev_count = qat_zip_device_count();
    if (dev_count <= 0) {
        fprintf(stderr, "[qat_zip_ctx_test] no QAT devices found\n");
        return 1;
    }
    printf("[qat_zip_ctx_test] discovered %d QAT device(s)\n", dev_count);

    if (test_invalid_configs(dev_count) != 0) {
        fprintf(stderr, "[qat_zip_ctx_test] FAIL: test_invalid_configs\n");
        return 1;
    }
    printf("[qat_zip_ctx_test] PASS: test_invalid_configs\n");

    if (test_claim_accounting() != 0) {
        fprintf(stderr, "[qat_zip_ctx_test] FAIL: test_claim_accounting\n");
        return 1;
    }
    printf("[qat_zip_ctx_test] PASS: test_claim_accounting\n");

    if (test_concurrent_multi_device(dev_count) != 0) {
        fprintf(stderr, "[qat_zip_ctx_test] FAIL: test_concurrent_multi_device\n");
        return 1;
    }
    printf("[qat_zip_ctx_test] PASS: test_concurrent_multi_device (%d device(s))\n", dev_count);

    if (test_legacy_api_compat() != 0) {
        fprintf(stderr, "[qat_zip_ctx_test] FAIL: test_legacy_api_compat\n");
        return 1;
    }
    printf("[qat_zip_ctx_test] PASS: test_legacy_api_compat\n");
    return 0;
}
