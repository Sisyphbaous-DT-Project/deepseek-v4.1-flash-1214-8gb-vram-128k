#include "ggml-impl.h"

float ggml_table_f32_f16[1 << 16];

void init_fp16(void) {
    for (unsigned i = 0; i < (1u << 16); ++i)
        ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32((ggml_fp16_t)i);
}
