// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

#ifndef KV_ZIP_CTX_H
#define KV_ZIP_CTX_H

#include "iaxl_ext_api.h"

#ifdef __cplusplus
extern "C" {
#endif

int iaxl_qat_device_count(void);
int iaxl_qat_device_info(int32_t device_index, iaxl_qat_device_info_t *out_info);

int iaxl_zip_ctx_create(const iaxl_zip_ctx_config_t *config, iaxl_zip_ctx_t **out_ctx);
void iaxl_zip_ctx_destroy(iaxl_zip_ctx_t *ctx);
int iaxl_zip_ctx_info(const iaxl_zip_ctx_t *ctx, iaxl_zip_ctx_info_t *out_info);

int iaxl_zip_ctx_compress_batch(iaxl_zip_ctx_t *ctx, const void *const *in_bufs,
                                const size_t *in_sizes, size_t count, iaxl_zip_dtype_t dtype,
                                void **out_bufs, size_t *out_sizes);

int iaxl_zip_ctx_decompress_batch(iaxl_zip_ctx_t *ctx, const void *const *in_bufs,
                                  const size_t *in_sizes, void *const *out_bufs,
                                  const size_t *out_caps, size_t count, size_t *out_sizes);

void iaxl_zip_free(void *ptr);

#ifdef __cplusplus
}
#endif

#endif
