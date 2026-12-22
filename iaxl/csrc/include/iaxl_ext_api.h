// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef IAXL_EXT_API_H
#define IAXL_EXT_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IAXL_EXT_API_CAPSULE_NAME "iaxl._ext_api"
#define IAXL_EXT_API_VERSION 1u

typedef struct iaxl_zip_ctx iaxl_zip_ctx_t;

typedef enum {
    IAXL_ZIP_BACKEND_QAT = 0,
    IAXL_ZIP_BACKEND_CPU = 1,
} iaxl_zip_backend_t;

typedef enum {
    IAXL_ZIP_DTYPE_RAW = 0,
    IAXL_ZIP_DTYPE_BF16 = 1,
} iaxl_zip_dtype_t;

typedef enum {
    IAXL_ZIP_SHUFFLE_NONE = 0,
    IAXL_ZIP_SHUFFLE_ALL = 1,
    IAXL_ZIP_SHUFFLE_EXPONENT_ONLY = 2,
} iaxl_zip_shuffle_mode_t;

typedef enum {
    IAXL_ZIP_AFFINITY_NONE = 0,
    IAXL_ZIP_AFFINITY_QAT_NUMA = 1,
} iaxl_zip_affinity_mode_t;

typedef struct {
    int32_t device_index;
    int32_t pcie_bus;
    int32_t accel_id;
    int32_t numa_node;
    int32_t total_instances;
    int32_t available_instances;
} iaxl_qat_device_info_t;

typedef struct {
    iaxl_zip_backend_t backend;
    const int32_t *device_indices;
    int32_t num_devices;
    int32_t instances_per_device;
    int32_t queue_depth;
    int32_t num_threads;
    uint32_t src_cap;
    uint32_t dst_cap;
    uint32_t segment_size;
    int32_t comp_level;
    iaxl_zip_shuffle_mode_t shuffle_mode;
    int32_t lossy_trunc_bits;
    iaxl_zip_affinity_mode_t affinity_mode;
} iaxl_zip_ctx_config_t;

typedef struct {
    iaxl_zip_backend_t backend;
    int32_t num_slots;
    int32_t queue_depth;
    int32_t num_threads;
    int32_t numa_node;
    uint32_t src_cap;
    uint32_t dst_cap;
    uint32_t segment_size;
} iaxl_zip_ctx_info_t;

typedef struct IaxlExtApi {
    uint32_t api_version;
    uint32_t struct_size;

    int (*qat_device_count)(void);
    int (*qat_device_info)(int32_t device_index, iaxl_qat_device_info_t *out_info);

    int (*zip_ctx_create)(const iaxl_zip_ctx_config_t *config, iaxl_zip_ctx_t **out_ctx);
    void (*zip_ctx_destroy)(iaxl_zip_ctx_t *ctx);
    int (*zip_ctx_info)(const iaxl_zip_ctx_t *ctx, iaxl_zip_ctx_info_t *out_info);

    int (*zip_ctx_compress_batch)(iaxl_zip_ctx_t *ctx, const void *const *in_bufs,
                                  const size_t *in_sizes, size_t count, iaxl_zip_dtype_t dtype,
                                  void **out_bufs, size_t *out_sizes);

    int (*zip_ctx_decompress_batch)(iaxl_zip_ctx_t *ctx, const void *const *in_bufs,
                                    const size_t *in_sizes, void *const *out_bufs,
                                    const size_t *out_caps, size_t count, size_t *out_sizes);

    void (*zip_free)(void *ptr);
} IaxlExtApi;

#ifdef __cplusplus
}
#endif

#endif
