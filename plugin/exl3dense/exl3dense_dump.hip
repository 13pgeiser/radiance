/* exl3dense_dump.hip -- the gfx1201 row of exl3dense_dump.
 *
 * There is no kernel: the operand's rows are copied off the stream into a host buffer (a 2-D copy of
 * the native dtype, honouring the row pitch), converted to f32 by the same rule the host row uses,
 * and appended by the same writer -- so the two rows cannot produce different bytes.
 *
 * The stream is synchronised when, and only when, EXL3DENSE_DUMP is set. A launch may not do that
 * (rad_abi.h), and this is the deliberate exception for a debug row that does nothing otherwise: a
 * dump not read before the next step overwrites its source would be worthless.
 */
#include <hip/hip_runtime.h>

#include "exl3dense_dump.h"
#include "rad_plugin.h"

#include <string.h>
#include <vector>

int exl3dense_dump_device_launch(const RadArgs* a, RadStream stream) {
    if (!exl3dense_dump_path()) return RAD_OK;     /* inert, whatever the arguments say */
    Exl3DumpCall c{};
    int rc = exl3dense_dump_args(a, &c);
    if (rc != RAD_OK) return rc;

    const int64_t elem = c.dtype == RAD_F32 ? 4 : 2;
    std::vector<uint8_t> raw((size_t)(c.rows * c.n) * (size_t)elem);
    if (hipMemcpy2DAsync(raw.data(), (size_t)(c.n * elem), c.x, (size_t)(c.pitch * elem),
                         (size_t)(c.n * elem), (size_t)c.rows, hipMemcpyDeviceToHost,
                         (hipStream_t)stream) != hipSuccess)
        return RAD_E_DEVICE;
    if (hipStreamSynchronize((hipStream_t)stream) != hipSuccess) return RAD_E_DEVICE;

    /* The copy is dense: one row of n values, `elem` bytes each. */
    std::vector<float> v((size_t)(c.rows * c.n));
    for (int64_t m = 0; m < c.rows; ++m)
        for (int64_t k = 0; k < c.n; ++k) {
            const uint8_t* p = raw.data() + (size_t)(m * c.n + k) * (size_t)elem;
            if (c.dtype == RAD_F32) {
                float f;
                memcpy(&f, p, 4);
                v[(size_t)(m * c.n + k)] = f;
            } else {
                uint16_t h;
                memcpy(&h, p, 2);
                v[(size_t)(m * c.n + k)] = rad_bf16_to_f32(h);
            }
        }
    return exl3dense_dump_append(c.tag, c.rows, c.n, v.data());
}
