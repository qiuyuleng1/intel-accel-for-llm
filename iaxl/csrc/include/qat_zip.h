// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef QAT_ZIP_H
#define QAT_ZIP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qat_zip_ctx qat_zip_ctx_t;

typedef struct {
    int device_index;
    int pcie_bus;
    int accel_id;
    int numa_node;
    int total_instances;
    int available_instances;
} qat_zip_device_info_t;

typedef struct {
    const int *device_indices;
    int num_devices;
    int instances_per_device;
    int queue_depth;
    uint32_t src_cap;
    uint32_t dst_cap;
    int comp_level;
} qat_zip_ctx_config_t;

int qat_zip_device_count(void);
int qat_zip_device_info(int device_index, qat_zip_device_info_t *out_info);

int qat_zip_ctx_create(const qat_zip_ctx_config_t *config, qat_zip_ctx_t **out_ctx);
void qat_zip_ctx_destroy(qat_zip_ctx_t *ctx);

int qat_zip_ctx_num_slots(const qat_zip_ctx_t *ctx);
int qat_zip_ctx_queue_depth(const qat_zip_ctx_t *ctx);
int qat_zip_ctx_src_cap(const qat_zip_ctx_t *ctx);
int qat_zip_ctx_dst_cap(const qat_zip_ctx_t *ctx);
int qat_zip_ctx_numa_node(const qat_zip_ctx_t *ctx);
void *qat_zip_ctx_src_buf(const qat_zip_ctx_t *ctx, int slot);

int qat_zip_ctx_compress(qat_zip_ctx_t *ctx, int slot, const void *src, int len);
int qat_zip_ctx_decompress(qat_zip_ctx_t *ctx, int slot, const void *src, int len);
int qat_zip_ctx_wait(qat_zip_ctx_t *ctx, int slot, void **dest, int *len, int non_block);

int qat_zip_init(void);

int qat_zip_num_slots(void);

int qat_zip_queue_depth(void);

int qat_zip_src_cap(void);

// The slot's input buffer, at least IAXL_ZIP_SRC_CAP bytes. A src pointing to it is not copied.
void *qat_zip_src_buf(int slot);

int qat_zip_compress(int slot, void *src, int len);
int qat_zip_decompress(int slot, void *src, int len);

// Returns 0 on completion, -1 on failure, or IAXL_ZIP_PENDING if non_block and still in flight.
int qat_zip_wait(int slot, void **dest, int *len, int non_block);

void qat_zip_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
