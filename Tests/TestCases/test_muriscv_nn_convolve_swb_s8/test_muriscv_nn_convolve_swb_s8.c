/* SPDX-License-Identifier: Apache-2.0 */
#include <stdlib.h>
#include <string.h>
#include <unity.h>
#include "muriscv_nn_functions.h"
#include "muriscv_nn_support_functions.h"

void setUp(void) {}
void tearDown(void) {}

/* Independent direct convolution: exercises stream indices, borders and batches
 * without sharing the SWB or im2col implementations' data rearrangement. */
static void check_case_with_output(int n, int h, int w, int channels, int kh, int kw,
                                   muriscv_nn_dims out, int stride, int pad, int dilation,
                                   int with_bias, int offset, int single_channel_scratch)
{
    const int out_channels = out.c;
    muriscv_nn_dims in = {n, h, w, channels};
    muriscv_nn_dims filter = {out_channels, kh, kw, channels};
    muriscv_nn_conv_params params = {offset, -7, {stride, stride}, {pad, pad}, {dilation, dilation}, {-101, 103}};
    const int input_size = n * h * w * channels;
    const int kernel_size = kh * kw * channels;
    const int output_size = n * out.h * out.w * out_channels;
    int8_t *input = malloc(input_size);
    int8_t *weights = malloc(out_channels * kernel_size);
    int8_t *actual = malloc(output_size + 1);
    int8_t *expected = malloc(output_size);
    int32_t *bias = malloc(out_channels * sizeof(int32_t));
    muriscv_nn_per_channel_quant_params quant;
    quant.multiplier = malloc(out_channels * sizeof(int32_t));
    quant.shift = malloc(out_channels * sizeof(int32_t));
    TEST_ASSERT_NOT_NULL(input);
    TEST_ASSERT_NOT_NULL(weights);
    TEST_ASSERT_NOT_NULL(actual);
    TEST_ASSERT_NOT_NULL(expected);
    TEST_ASSERT_NOT_NULL(bias);
    TEST_ASSERT_NOT_NULL(quant.multiplier);
    TEST_ASSERT_NOT_NULL(quant.shift);
    for (int i = 0; i < input_size; ++i) input[i] = (i * 37 % 256) - 128;
    for (int i = 0; i < out_channels * kernel_size; ++i) weights[i] = (i * 19 % 256) - 128;
    for (int i = 0; i < out_channels; ++i)
    {
        bias[i] = i * 101 - 257;
        quant.multiplier[i] = 1073741824 + i * 7919;
        quant.shift[i] = -11 + i % 4;
    }
    int pos = 0;
    for (int b = 0; b < n; ++b)
        for (int y = 0; y < out.h; ++y)
            for (int x = 0; x < out.w; ++x)
                for (int oc = 0; oc < out_channels; ++oc)
                {
                    int32_t sum = with_bias ? bias[oc] : 0;
                    for (int ky = 0; ky < kh; ++ky)
                        for (int kx = 0; kx < kw; ++kx)
                        {
                            int iy = y * stride - pad + ky * dilation;
                            int ix = x * stride - pad + kx * dilation;
                            if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                            for (int c = 0; c < channels; ++c)
                                sum += (input[((b * h + iy) * w + ix) * channels + c] + offset) *
                                       weights[oc * kernel_size + (ky * kw + kx) * channels + c];
                        }
                    sum = muriscv_nn_requantize(sum, quant.multiplier[oc], quant.shift[oc]) + params.output_offset;
                    expected[pos++] = MIN(MAX(sum, params.activation.min), params.activation.max);
                }
    muriscv_nn_context ctx = {NULL, muriscv_nn_convolve_swb_s8_get_buffer_size(&params, &in, &filter, &out)};
    if (channels > 1)
        TEST_ASSERT_TRUE(ctx.size > 0);
    if ((channels > 1 || single_channel_scratch) && ctx.size > 0)
    {
        ctx.buf = malloc(ctx.size);
        TEST_ASSERT_NOT_NULL(ctx.buf);
    }
    /* A value outside the activation range also detects unwritten pixels. */
    for (int i = 0; i < output_size; ++i) actual[i] = INT8_MAX;
    actual[output_size] = 42;
    TEST_ASSERT_EQUAL(MURISCV_NN_SUCCESS, muriscv_nn_convolve_swb_s8(
        &ctx, &params, &quant, &in, input, &filter, weights, NULL,
        with_bias ? bias : NULL, &out, actual));
    TEST_ASSERT_EQUAL_INT8_ARRAY(expected, actual, output_size);
    TEST_ASSERT_EQUAL_INT8(42, actual[output_size]);
    free(ctx.buf);
    free(input);
    free(weights);
    free(actual);
    free(expected);
    free(bias);
    free(quant.multiplier);
    free(quant.shift);
}

static void check_case(int n, int h, int w, int channels, int kh, int kw,
                       int out_channels, int stride, int pad, int dilation,
                       int with_bias, int offset, int single_channel_scratch)
{
    const muriscv_nn_dims out = {n, (h + 2 * pad - dilation * (kh - 1) - 1) / stride + 1,
                                (w + 2 * pad - dilation * (kw - 1) - 1) / stride + 1, out_channels};
    check_case_with_output(n, h, w, channels, kh, kw, out, stride, pad, dilation,
                           with_bias, offset, single_channel_scratch);
}

static void swb_padding_without_scratch(void)
{
    /* No im2col scratch: success requires the padded SWB path. The nine
     * generated samples fit in int8 after applying the nonzero offset. */
    const muriscv_nn_dims square = {1, 3, 3, 3};
    const muriscv_nn_dims pixel = {1, 1, 1, 3};
    check_case_with_output(1, 3, 3, 1, 3, 3, square, 1, 1, 1, 1, 5, 0);
    check_case_with_output(1, 3, 3, 1, 2, 2, square, 1, 0, 1, 1, 5, 0);
    check_case_with_output(1, 1, 1, 1, 3, 3, pixel, 1, 1, 1, 1, 5, 0);
}

static void swb_same_padding(void)
{
    const muriscv_nn_dims rectangle = {2, 4, 7, 3};
    const muriscv_nn_dims single_pixel = {1, 1, 1, 2};
    const muriscv_nn_dims strided = {1, 3, 4, 2};
    const muriscv_nn_dims dilated = {1, 4, 7, 1};

    /* Use the input's exact NHWC shape as the output shape. */
    check_case_with_output(rectangle.n, rectangle.h, rectangle.w, rectangle.c,
                           3, 3, rectangle, 1, 1, 1, 1, 43, 1);
    check_case_with_output(rectangle.n, rectangle.h, rectangle.w, rectangle.c,
                           3, 3, rectangle, 1, 2, 2, 0, -29, 0);
    check_case_with_output(dilated.n, dilated.h, dilated.w, dilated.c,
                           3, 3, dilated, 1, 2, 2, 0, -29, 1);

    /* Odd total padding puts the extra row and column at the bottom and right. */
    check_case_with_output(rectangle.n, rectangle.h, rectangle.w, rectangle.c,
                           2, 2, rectangle, 1, 0, 1, 0, -29, 1);
    check_case_with_output(1, 6, 8, 2, 3, 3, strided, 2, 0, 1, 1, 43, 1);

    /* Only the center tap overlaps the image. */
    check_case_with_output(single_pixel.n, single_pixel.h, single_pixel.w, single_pixel.c,
                           3, 3, single_pixel, 1, 1, 1, 1, 128, 1);
    check_case_with_output(single_pixel.n, single_pixel.h, single_pixel.w, single_pixel.c,
                           3, 3, single_pixel, 1, 1, 1, 1, 5, 0);
}

static void swb_same_padding_80x80x64(void)
{
    enum { HEIGHT = 80, WIDTH = 80, CHANNELS = 64, KERNEL = 3 };
    const muriscv_nn_dims shape = {1, HEIGHT, WIDTH, CHANNELS};
    const muriscv_nn_dims filter = {CHANNELS, KERNEL, KERNEL, CHANNELS};
    const muriscv_nn_conv_params params = {43, -7, {1, 1}, {1, 1}, {1, 1}, {-101, 103}};
    enum { IMAGE_SIZE = HEIGHT * WIDTH * CHANNELS };
    static int8_t input[IMAGE_SIZE], weights[CHANNELS * KERNEL * KERNEL * CHANNELS];
    static int8_t actual[IMAGE_SIZE + 1];
    /* Scratch holds one spatial plane of partial sums. */
    static int32_t scratch[HEIGHT * WIDTH];
    const struct
    {
        int ky;
        int kx;
        int channel_offset;
        int8_t weight;
    } taps[] = {{0, 0, 0, 5}, {1, 1, 17, -7}, {1, 2, 25, 11}, {2, 1, 37, 3}};

    int32_t bias[CHANNELS], multiplier[CHANNELS], shift[CHANNELS];
    const muriscv_nn_per_channel_quant_params quant = {multiplier, shift};
    const int32_t required = muriscv_nn_convolve_swb_s8_get_buffer_size(&params, &shape, &filter, &shape);
    TEST_ASSERT_TRUE(required > 0 && (size_t)required <= sizeof(scratch));
    /* TFLM passes the prepared buffer without setting its size. */
    muriscv_nn_context ctx = {scratch, 0};

    for (int y = 0; y < HEIGHT; ++y)
        for (int x = 0; x < WIDTH; ++x)
            for (int ic = 0; ic < CHANNELS; ++ic)
                input[(y * WIDTH + x) * CHANNELS + ic] = (y * 17 + x * 29 + ic * 13) % 213 - 128;

    for (int oc = 0; oc < CHANNELS; ++oc)
    {
        bias[oc] = oc * 7 - 200;
        multiplier[oc] = 1073741824 + oc * 7919;
        shift[oc] = -5 - oc % 3;
        for (size_t t = 0; t < sizeof(taps) / sizeof(taps[0]); ++t)
        {
            const int ic = (oc + taps[t].channel_offset) % CHANNELS;
            const int index = ((oc * KERNEL + taps[t].ky) * KERNEL + taps[t].kx) * CHANNELS + ic;
            weights[index] = taps[t].weight;
        }
    }

    memset(actual, INT8_MAX, IMAGE_SIZE);
    actual[IMAGE_SIZE] = 42;
    TEST_ASSERT_EQUAL(MURISCV_NN_SUCCESS, muriscv_nn_convolve_swb_s8(
        &ctx, &params, &quant, &shape, input, &filter, weights, NULL, bias, &shape, actual));

    /* Four nonzero taps per filter let us check each pixel without a second output tensor. */
    for (int y = 0; y < HEIGHT; ++y)
        for (int x = 0; x < WIDTH; ++x)
        {
            int8_t expected[CHANNELS];
            for (int oc = 0; oc < CHANNELS; ++oc)
            {
                int32_t sum = bias[oc];
                for (size_t t = 0; t < sizeof(taps) / sizeof(taps[0]); ++t)
                {
                    const int iy = y + taps[t].ky - 1;
                    const int ix = x + taps[t].kx - 1;
                    if (iy >= 0 && iy < HEIGHT && ix >= 0 && ix < WIDTH)
                    {
                        const int ic = (oc + taps[t].channel_offset) % CHANNELS;
                        sum += (input[(iy * WIDTH + ix) * CHANNELS + ic] + params.input_offset) * taps[t].weight;
                    }
                }
                sum = muriscv_nn_requantize(sum, multiplier[oc], shift[oc]) + params.output_offset;
                expected[oc] = MIN(MAX(sum, params.activation.min), params.activation.max);
            }
            TEST_ASSERT_EQUAL_INT8_ARRAY(expected, actual + (y * WIDTH + x) * CHANNELS, CHANNELS);
        }

    TEST_ASSERT_EQUAL_INT8(42, actual[IMAGE_SIZE]);
}

static void swb_windows(void)
{
    check_case(2, 32, 32, 1, 5, 5, 6, 1, 0, 1, 1, 128, 1);
    check_case(2, 7, 8, 3, 2, 3, 7, 1, 0, 1, 0, -127, 1);
    check_case(2, 4, 7, 2, 1, 1, 3, 1, 0, 1, 0, 17, 1);
    check_case(1, 3, 4, 2, 3, 4, 5, 1, 0, 1, 1, 0, 1);
    check_case(1, 6, 3, 1, 2, 3, 1, 1, 0, 1, 0, -3, 1);
#if defined(USE_VEXT)
    /* This fits even the minimum RVV VLEN; success proves no scratch is used. */
    check_case(2, 3, 3, 1, 2, 2, 3, 1, 0, 1, 1, 0, 0);
#endif
}

static void swb_many_output_channels(void)
{
    check_case(2, 5, 8, 2, 3, 3, 64, 1, 0, 1, 1, 0, 1);
    check_case(1, 4, 7, 1, 2, 4, 64, 1, 0, 1, 0, 128, 1);
}

static void swb_general_windows(void)
{
#if defined(USE_VEXT)
    /* Multi-channel padded and dilated cases use the queried scratch size. */
    check_case(2, 5, 527, 3, 3, 3, 5, 2, 2, 2, 1, -127, 0);
    check_case(1, 3, 7, 2, 1, 1, 2, 1, 4, 1, 0, 128, 0);
#endif
    /* Long horizontal footprint exercises the scratch fallback at short VLEN. */
    check_case(1, 1, 311, 1, 1, 3, 2, 1, 0, 149, 1, 0, 1);
    check_case(2, 7, 8, 3, 3, 2, 5, 2, 1, 1, 1, 11, 1);
    check_case(1, 7, 8, 2, 2, 3, 3, 1, 0, 2, 0, -9, 1);
    /* Wide multi-channel kernel requires several vector chunks, including a tail. */
    check_case(2, 9, 17, 33, 3, 3, 7, 2, 1, 1, 0, 128, 1);
    /* Aligned dilated stride retains two sampled columns per step. */
    check_case(1, 8, 11, 3, 3, 3, 5, 2, 2, 2, 1, -127, 1);
    /* Kernel fits, but the stream exceeds e16m4 even with VLEN=65536. */
    check_case(1, 2, 20000, 1, 2, 1, 1, 1, 0, 1, 1, 0, 1);
}

static void grouped_filter_is_rejected(void)
{
    muriscv_nn_dims input = {1, 1, 1, 4};
    muriscv_nn_dims filter = {2, 1, 1, 2};
    TEST_ASSERT_EQUAL(MURISCV_NN_ARG_ERROR, muriscv_nn_convolve_swb_s8(
        NULL, NULL, NULL, &input, NULL, &filter, NULL, NULL, NULL, NULL, NULL));
}

int main(void)
{
    UNITY_BEGIN();
    RUN_TEST(grouped_filter_is_rejected);
    RUN_TEST(swb_windows);
    RUN_TEST(swb_many_output_channels);
#if defined(USE_VEXT)
    RUN_TEST(swb_padding_without_scratch);
#endif
    RUN_TEST(swb_same_padding);
    RUN_TEST(swb_general_windows);
    RUN_TEST(swb_same_padding_80x80x64);
    int failures = UNITY_END();
#if defined(__riscv)
    if (failures) __asm__ volatile("unimp");
#endif
    return failures;
}
