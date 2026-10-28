/* exl3dense_dump.h -- `exl3dense_dump`: append one activation's values to a file, for debugging.
 *
 * A debugging instrument, not a serving op: it produces nothing (no output operand), it reads one
 * activation, and it does nothing at all unless EXL3DENSE_DUMP names a file.
 *
 *   params   M (a capacity, like every banded op's row count), n (the row width), tag (optional int)
 *   operands x (in, bf16 or f32, a matrix view: `rows` rows of n contiguous elements)
 *
 * On every issue it appends a one-line header and then the rows x n values as raw little-endian
 * f32, whatever the input's dtype, so a run's dumps concatenate unambiguously and compare
 * byte-for-byte with another run's:
 *
 *     exl3dense_dump tag=17 rows=152 n=5120<newline>
 *     <152*5120 f32, little-endian, row-major>
 *
 * Enabled by the environment variable, read on every issue: `EXL3DENSE_DUMP=/path/file`. Unset or
 * empty means the row returns RAD_OK and touches nothing -- no file, no copy, no sync.
 *
 * TWO ROWS, ONE WRITER. The host row converts in place and appends. The device row copies the
 * operand's rows off the stream (a 2-D host copy of the native dtype, then the same conversion and
 * the same writer), so both rows produce identical bytes. The device row **synchronises the stream**
 * when -- and only when -- the variable is set: a launch may not do that (rad_abi.h), and this is
 * the deliberate, documented exception for a debug row that is inert otherwise.
 *
 * The host row reads host memory; a device-domain operand needs the device row. The engine picks the
 * device row by default, and an architecture that issues this op on the device domain gets it.
 */
#ifndef EXL3DENSE_DUMP_H
#define EXL3DENSE_DUMP_H

#include "rad_abi.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EXL3DENSE_DUMP_OP "exl3dense_dump"
#define EXL3DENSE_DUMP_ENV "EXL3DENSE_DUMP"

enum { EXL3DENSE_D_X = 0, EXL3DENSE_D_N_OPD };

/* One issue's operand: `x` is bf16 or f32 (by `dtype`), `rows` rows of `n` contiguous elements,
 * rows `pitch` elements apart. */
typedef struct Exl3DumpCall {
    const void* x;
    uint32_t    dtype;
    int64_t     rows, n, pitch;
    int64_t     tag;
} Exl3DumpCall;

/* Read and validate the call from RadArgs. RAD_OK, or a negative RAD_E_* (a wrong dtype, a row
 * narrower than n, non-contiguous rows, rows beyond the band's capacity). */
int exl3dense_dump_args(const RadArgs* a, Exl3DumpCall* out);

/* The file the variable names, or null when the dump is off. */
const char* exl3dense_dump_path(void);

/* Append the header line and `rows * n` f32 (little-endian) values. Open for append, create if
 * missing. RAD_OK, RAD_E_INVAL for a null path/values, RAD_E_IO when the file cannot be written. */
int exl3dense_dump_append(int64_t tag, int64_t rows, int64_t n, const float* values);

/* The host reference: read the (host) operand, convert to f32, append. */
int exl3dense_dump_host(const Exl3DumpCall* c);

/* The schema and the two rows. */
int                exl3dense_dump_schema_count(void);
const RadOpSchema* exl3dense_dump_schema_at(int i);
int                exl3dense_dump_shape(const RadParam* p, int n_p, int operand, RadOpdDesc* out);
int                exl3dense_dump_ref_launch(const RadArgs* a, RadStream stream);
int                exl3dense_dump_device_launch(const RadArgs* a, RadStream stream);

#ifdef __cplusplus
}
#endif

#endif  /* EXL3DENSE_DUMP_H */
