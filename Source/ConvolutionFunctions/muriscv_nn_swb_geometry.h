/* SPDX-License-Identifier: Apache-2.0 */
#ifndef MURISCV_NN_SWB_GEOMETRY_H
#define MURISCV_NN_SWB_GEOMETRY_H

#include "muriscv_nn_types.h"
#include <riscv_vector.h>
#include <stdbool.h>

typedef struct
{
    size_t row_width;
    size_t span;
    bool padded;
} swb_geometry;

/* A zero span selects im2col in both scratch planning and execution. */
static inline swb_geometry swb_get_geometry(const muriscv_nn_conv_params *params, const muriscv_nn_dims *in,
                                            const muriscv_nn_dims *filter, const muriscv_nn_dims *out)
{
    swb_geometry geometry = {0};
    if (params->stride.w != 1 || params->stride.h != 1 || params->dilation.w != 1 || params->dilation.h != 1 ||
        params->padding.w < 0 || params->padding.h < 0 || filter->w <= 0 || filter->h <= 0 ||
        params->input_offset < INT8_MIN || params->input_offset > INT8_MAX)
        return geometry;

    const int64_t width = (int64_t)params->padding.w + in->w;
    const int64_t needed_width = (int64_t)out->w - 1 + filter->w;
    const int64_t needed_height = (int64_t)out->h - 1 + filter->h;
    const int64_t row_width = width > needed_width ? width : needed_width;
    const bool padded = params->padding.w || params->padding.h || needed_width > width ||
                        needed_height > (int64_t)params->padding.h + in->h;
    const int64_t span = (filter->h - 1) * row_width + filter->w;
    if ((padded && params->input_offset == INT8_MIN) || span > __riscv_vsetvlmax_e8m4() ||
        (uint64_t)filter->w * filter->h > __riscv_vsetvlmax_e32m8())
        return geometry;

    geometry.row_width = (size_t)row_width;
    geometry.span = (size_t)span;
    geometry.padded = padded;
    return geometry;
}
#endif
