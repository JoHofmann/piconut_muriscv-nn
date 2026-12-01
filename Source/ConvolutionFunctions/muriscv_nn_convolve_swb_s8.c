/*
 * Copyright (C) 2026 Johannes Hofmann, THA <johannes.hofmann1@tha.de>
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the License); you may
 * not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an AS IS BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "muriscv_nn_functions.h"
#include "muriscv_nn_support_functions.h"

#include "pn_profiler.h"

#define USE_VEXT

#if defined(USE_VEXT)
#include "muriscv_nn_swb_geometry.h"

#if defined(MURISCV_NN_SWB_TRACE)
#include "rvv_print.h"
#endif

// TBD: is this really needed?
/* Check once before writing any output so an overflowing sum can use im2col. */
static int offset_fits_s8(const int8_t *input, size_t count, int32_t offset)
{
    if (offset == 0)
        return 1;
    if (offset < INT8_MIN || offset > INT8_MAX)
        return 0;

    while (count > 0)
    {
        const size_t vl = __riscv_vsetvl_e8m4(count);
        const vint8m4_t samples = __riscv_vle8_v_i8m4(input, vl);
        const vbool2_t overflow = offset > 0
            ? __riscv_vmsgt_vx_i8m4_b2(samples, INT8_MAX - offset, vl)
            : __riscv_vmslt_vx_i8m4_b2(samples, INT8_MIN - offset, vl);
        if (__riscv_vfirst_m_b2(overflow, vl) >= 0)
            return 0;
        input += vl;
        count -= vl;
    }
    return 1;
}

/* Start with quantized zeros, then overlay the real NHWC row segments. */
static vint8m4_t preload_padded(const int8_t *channel, size_t channels, size_t width, size_t height,
                              size_t left, size_t top, size_t row_width, size_t span, int8_t pad)
{
    vint8m4_t window = __riscv_vmv_v_x_i8m4(pad, span);
    for (size_t py = top; py - top < height && py <= (span - 1) / row_width; ++py)
    {
        const size_t start = py * row_width + left;
        if (start >= span)
            break;
        const size_t count = MIN(width, span - start);
        const int8_t *row = channel + (py - top) * width * channels;
        const vint8m4_t samples = __riscv_vlse8_v_i8m4(row, channels, count);
        window = __riscv_vslideup_vx_i8m4_tu(window, samples, start, start + count);
    }
    return window;
}
#endif

/**
 * @ingroup NNConv
 *
 * Register-resident sliding window for NHWC inputs and OHWI filters.
 * Process one output channel at a time, keeping one partial sum per pixel
 * between input-channel passes.
 */
muriscv_nn_status muriscv_nn_convolve_swb_s8(const muriscv_nn_context *ctx,
                                             const muriscv_nn_conv_params *conv_params,
                                             const muriscv_nn_per_channel_quant_params *quant_params,
                                             const muriscv_nn_dims *input_dims,
                                             const int8_t *input_data,
                                             const muriscv_nn_dims *filter_dims,
                                             const int8_t *filter_data,
                                             const muriscv_nn_dims *bias_dims,
                                             const int32_t *bias_data,
                                             const muriscv_nn_dims *output_dims,
                                             int8_t *output_data)
{
    pn_profiler profiler;
    pn_profiler_init(&profiler);
    int handle = pn_profiler_begin_event(&profiler, "all");

    (void)bias_dims;

    if (ctx == NULL || filter_dims->c != input_dims->c ||
        input_dims->n <= 0 || input_dims->w <= 0 || input_dims->h <= 0 || input_dims->c <= 0 ||
        filter_dims->w <= 0 || filter_dims->h <= 0 ||
        output_dims->w <= 0 || output_dims->h <= 0 || output_dims->c <= 0)
    {
        return MURISCV_NN_ARG_ERROR;
    }

#if defined(USE_VEXT)
    // TBD: remove this geometry struct.
    const swb_geometry geometry = swb_get_geometry(conv_params, input_dims, filter_dims, output_dims);
    const size_t input_x = input_dims->w;
    const size_t input_y = input_dims->h;
    const size_t input_ch = input_dims->c;
    const size_t input_batch_size = input_y * input_x * input_ch;
    const int32_t input_offset = conv_params->input_offset;

    if (geometry.span && offset_fits_s8(input_data, input_dims->n * input_batch_size, input_offset))
    {
        const size_t output_x = output_dims->w;
        const size_t output_y = output_dims->h;
        const size_t output_ch = output_dims->c;
        const size_t pixels = output_y * output_x;
        int32_t *const partial = ctx->buf;

        if (input_ch > 1)
        {
            // If there are more than one input channel we have to temporary safe
            // each sum for each input channel to be accumulated with all output channel sums.

            /* TFLM can leave size zero after reserving the queried buffer. */
            if (partial == NULL || (uintptr_t)partial % _Alignof(int32_t) != 0 ||
                output_y > INT32_MAX / sizeof(*partial) / output_x ||
                (ctx->size > 0 && (size_t)ctx->size < pixels * sizeof(*partial)))
            {
                return MURISCV_NN_ARG_ERROR;
            }
        }

        const size_t kernel_x = filter_dims->w;
        const size_t kernel_y = filter_dims->w;
        const size_t kernel_len = kernel_x * kernel_y;
        const size_t row_len = geometry.row_width;
        const size_t swb_len = geometry.span;
        const size_t pad_x = conv_params->padding.w;
        const size_t pad_y = conv_params->padding.h;
        const bool is_padded = pad_x || pad_y;
        const int8_t pad = is_padded ? (int8_t)-input_offset : 0;

        /* Gather indices for the kernel taps in the flattened sliding window. */
        const vuint16m8_t taps = __riscv_vid_v_u16m8(kernel_len);
        const vuint16m8_t rows = __riscv_vdivu_vx_u16m8(taps, kernel_x, kernel_len);
        const vuint16m8_t cols = __riscv_vremu_vx_u16m8(taps, kernel_x, kernel_len);
        const vuint16m8_t indices = __riscv_vadd_vv_u16m8(__riscv_vmul_vx_u16m8(rows, row_len, kernel_len), cols, kernel_len);

        for (int32_t batch = 0; batch < input_dims->n; ++batch)
        {
            const int8_t *image = input_data + (size_t)batch * input_batch_size;
            int8_t *output = output_data + (size_t)batch * pixels * output_ch;
            
            // TBD: parallize across mulitple output channels
            // oc_chunk_len = VLEN/32*kernel_len
            for (size_t oc = 0; oc < output_ch; ++oc)
            {
                const int8_t *filter = filter_data + oc * kernel_len * input_ch;
                const int32_t bias = bias_data ? bias_data[oc] : 0;
                const int32_t multiplier = quant_params->multiplier[oc];
                const int32_t shift = quant_params->shift[oc];

                for (size_t ic = 0; ic < input_ch; ++ic)
                {
                    const bool first_channel = ic == 0;
                    const bool last_channel = ic + 1 == input_ch;
                    const int8_t *channel = image + ic;

                    // Load weights (Layout: OHWI) ...
                    const vint8m2_t weights = __riscv_vlse8_v_i8m2(filter + ic, input_ch, kernel_len);

                    // Preload swb (Layout: NHWC) ...
                    vint8m4_t swb = geometry.padded
                        ? preload_padded(channel, input_ch, input_x, input_y, pad_x, pad_y, row_len, swb_len, pad)
                        : __riscv_vlse8_v_i8m4(channel, input_ch, swb_len);

#if defined(MURISCV_NN_SWB_TRACE)
                    rvv_print(weights, kernel_len);
                    rvv_print(swb, swb_len);
#endif

                    /* Coordinates of the sample that enters the window next. */
                    size_t next_pixel = swb_len;
                    size_t px = swb_len % row_len;
                    size_t py = swb_len / row_len;
                    size_t pixel = 0;

                    for (size_t y = 0; y < output_y; ++y)
                    {
                        for (size_t x = 0; x < output_x; ++x, ++pixel)
                        {
                            const vint8m4_t gathered = __riscv_vrgatherei16_vv_i8m4(swb, indices, kernel_len);
                            const vint8m2_t window = __riscv_vadd_vx_i8m2(
                                __riscv_vlmul_trunc_v_i8m4_i8m2(gathered), input_offset, kernel_len);
                            const vint16m4_t products = __riscv_vwmul_vv_i16m4(window, weights, kernel_len);

                            /* Seed the reduction with bias or this pixel's saved sum. */
                            const int32_t previous = first_channel ? bias : partial[pixel];
                            const vint32m1_t seed = __riscv_vmv_s_x_i32m1(previous, 1);
                            /* Extend explicitly so PicoNut reads the seed at its full 32-bit width. */
                            const vint32m8_t wide_products = __riscv_vsext_vf2_i32m8(products, kernel_len);
                            const vint32m1_t reduced = __riscv_vredsum_vs_i32m8_i32m1(wide_products, seed, kernel_len);
                            const int32_t sum = __riscv_vmv_x_s_i32m1_i32(reduced);
#if defined(MURISCV_NN_SWB_TRACE)
                            rvv_print(products, kernel_len);
                            rvv_print(reduced, 1);
#endif

                            if (last_channel)
                            {
                                int32_t value = muriscv_nn_requantize(sum, multiplier, shift);
                                value += conv_params->output_offset;
                                value = MAX(value, conv_params->activation.min);
                                output[pixel * output_ch + oc] = MIN(value, conv_params->activation.max);
                            }
                            else
                            {
                                partial[pixel] = sum;
                            }

                            size_t advance = 1;
                            if (x + 1 == output_x)
                            {
                                if (y + 1 == output_y)
                                    break;
                                advance = row_len - x;
                            }
                            for (size_t step = 0; step < advance; ++step)
                            {
                                int8_t sample;
                                if (geometry.padded)
                                {
                                    const size_t ix = px - pad_x;
                                    const size_t iy = py - pad_y;
                                    sample = ix < input_x && iy < input_y ? channel[(iy * input_x + ix) * input_ch] : pad;
                                    if (++px == row_len)
                                    {
                                        px = 0;
                                        ++py;
                                    }
                                }
                                else
                                {
                                    sample = channel[next_pixel++ * input_ch];
                                }
                                swb = __riscv_vslide1down_vx_i8m4(swb, sample, swb_len);
                            }
                        }
                    }
                }
            }
        }

        pn_profiler_end_event(&profiler, handle);
        pn_profiler_report(&profiler);
        return MURISCV_NN_SUCCESS;
    }
#endif
    if (ctx->size > 0 && ctx->size < muriscv_nn_convolve_s8_get_buffer_size(input_dims, filter_dims))
        return MURISCV_NN_ARG_ERROR;

    printf("Exec baseline conv\n");

    muriscv_nn_status ret = muriscv_nn_convolve_s8(ctx,
                                  conv_params,
                                  quant_params,
                                  input_dims,
                                  input_data,
                                  filter_dims,
                                  filter_data,
                                  bias_dims,
                                  bias_data,
                                  output_dims,
                                  output_data);

    pn_profiler_end_event(&profiler, handle);
    pn_profiler_report(&profiler);

    return ret;
}
