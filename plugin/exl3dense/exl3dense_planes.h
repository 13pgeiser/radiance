/* exl3dense_planes.h -- the two plane shapes both of this library's ops read.
 *
 * suh (and suh1) is one element a column: rank 2 [1, n] or rank 1 [n], contiguous. svh is one
 * element a row: rank 2 [n, 1] or rank 1 [n]. The canonical encoding keeps each as a
 * single-plane view of a weight, so both spellings occur in the containers; one definition keeps
 * the two ops refusing the same things.
 */
#ifndef EXL3DENSE_PLANES_H
#define EXL3DENSE_PLANES_H

#include "rad_plugin.h"

static inline int exl3dense_row_plane(const RadTensor* t, uint32_t dtype, int64_t n) {
    if (!t || !t->data || t->dtype != dtype) return RAD_E_DTYPE;
    if (t->rank == 1) {
        if (t->shape[0] != n) return RAD_E_SHAPE;
        if (t->stride[0] != 1) return RAD_E_STRIDE;
    } else if (t->rank == 2) {
        if (t->shape[0] != 1 || t->shape[1] != n) return RAD_E_SHAPE;
        if (t->stride[1] != 1 || t->stride[0] != t->shape[1]) return RAD_E_STRIDE;
    } else {
        return RAD_E_SHAPE;
    }
    if (!rad_ptr_aligned(t->data, 2)) return RAD_E_ALIGN;
    return RAD_OK;
}

static inline int exl3dense_col_plane(const RadTensor* t, uint32_t dtype, int64_t n) {
    if (!t || !t->data || t->dtype != dtype) return RAD_E_DTYPE;
    if (t->rank == 1) {
        if (t->shape[0] != n) return RAD_E_SHAPE;
        if (t->stride[0] != 1) return RAD_E_STRIDE;
    } else if (t->rank == 2) {
        if (t->shape[0] != n || t->shape[1] != 1) return RAD_E_SHAPE;
        if (t->stride[1] != 1 || t->stride[0] != 1) return RAD_E_STRIDE;
    } else {
        return RAD_E_SHAPE;
    }
    if (!rad_ptr_aligned(t->data, 2)) return RAD_E_ALIGN;
    return RAD_OK;
}

#endif  /* EXL3DENSE_PLANES_H */
