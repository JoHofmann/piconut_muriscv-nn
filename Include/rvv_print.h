
#ifndef RVV_PRINT_H
#define RVV_PRINT_H

#include <inttypes.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <riscv_vector.h>

/*
 * rvv_print(vector, vl) prints vl integer lanes to stdout in decimal.
 * Pass the vl that was used to produce the vector, or a smaller count.
 * Returns 0 on success and -1 for vl > VLMAX, allocation failure,
 * or a stdio error. A zero count prints [].
 */

#define RVV_PRINT_INTEGER_PAIR(X, WIDTH, LMUL)                             \
    X(WIDTH, LMUL, i, int, PRId##WIDTH)                                    \
    X(WIDTH, LMUL, u, uint, PRIu##WIDTH)

#define RVV_PRINT_INTEGER_GROUP(X, WIDTH)                                 \
    RVV_PRINT_INTEGER_PAIR(X, WIDTH, m1)                                   \
    RVV_PRINT_INTEGER_PAIR(X, WIDTH, m2)                                   \
    RVV_PRINT_INTEGER_PAIR(X, WIDTH, m4)                                   \
    RVV_PRINT_INTEGER_PAIR(X, WIDTH, m8)

#if __riscv_v_elen >= 64
#define RVV_PRINT_ELEN64_TYPES(X)                                         \
    RVV_PRINT_INTEGER_PAIR(X, 8, mf8)                                      \
    RVV_PRINT_INTEGER_PAIR(X, 16, mf4)                                     \
    RVV_PRINT_INTEGER_PAIR(X, 32, mf2)                                     \
    RVV_PRINT_INTEGER_GROUP(X, 64)
#else
#define RVV_PRINT_ELEN64_TYPES(X)
#endif

#define RVV_PRINT_INTEGER_TYPES(X)                                        \
    RVV_PRINT_INTEGER_PAIR(X, 8, mf4)                                      \
    RVV_PRINT_INTEGER_PAIR(X, 8, mf2)                                      \
    RVV_PRINT_INTEGER_GROUP(X, 8)                                          \
    RVV_PRINT_INTEGER_PAIR(X, 16, mf2)                                     \
    RVV_PRINT_INTEGER_GROUP(X, 16)                                         \
    RVV_PRINT_INTEGER_GROUP(X, 32)                                         \
    RVV_PRINT_ELEN64_TYPES(X)

#define RVV_PRINT_DEFINE(WIDTH, LMUL, SIGN, SCALAR, FORMAT)                 \
    static inline int rvv_print_##SIGN##WIDTH##LMUL(                      \
        v##SCALAR##WIDTH##LMUL##_t vector, size_t vl)                      \
    {                                                                     \
        if (vl == 0)                                                      \
            return puts("[]") < 0 ? -1 : 0;                               \
        if (vl > __riscv_vsetvlmax_e##WIDTH##LMUL())                       \
            return -1;                                                    \
                                                                          \
        SCALAR##WIDTH##_t *lanes = malloc(vl * sizeof *lanes);             \
        if (lanes == NULL)                                                \
            return -1;                                                    \
        __riscv_vse##WIDTH##_v_##SIGN##WIDTH##LMUL(lanes, vector, vl);     \
                                                                          \
        int result = putchar('[');                                        \
        for (size_t i = 0; i < vl && result >= 0; ++i)                     \
            result = printf("%s%" FORMAT, i ? ", " : "", lanes[i]);        \
        free(lanes);                                                      \
        return result < 0 || puts("]") < 0 ? -1 : 0;                       \
    }

RVV_PRINT_INTEGER_TYPES(RVV_PRINT_DEFINE)
#undef RVV_PRINT_DEFINE

#define RVV_PRINT_SELECT(WIDTH, LMUL, SIGN, SCALAR, FORMAT)                 \
    v##SCALAR##WIDTH##LMUL##_t: rvv_print_##SIGN##WIDTH##LMUL,

/* The controlling expression of _Generic is unevaluated. */
#define rvv_print(vector, vl)                                             \
    _Generic((vector),                                                    \
             RVV_PRINT_INTEGER_TYPES(RVV_PRINT_SELECT)                     \
             default: (void)0)((vector), (vl))

#endif /* RVV_PRINT_H */
