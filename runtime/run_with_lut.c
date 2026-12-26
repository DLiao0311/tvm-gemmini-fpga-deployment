#include <quant_lut.h>

#include "runtime_common.h"

// 前處理 B：用 RGB 通道與原始像素值查表，一次完成正規化與量化。
// 每個通道有 256 個 INT8 值，量化參數須與模型一致。
static void apply_lut_nhwc(const uint8_t* image, void* input) {
    int8_t* buffer = (int8_t*)input;
    for (int i = 0; i < INPUT_H * INPUT_W; ++i) {
        for (int channel = 0; channel < INPUT_C; ++channel) {
            int index = i * INPUT_C + channel;
            buffer[index] = quant_lut[channel][image[index]];   // 直接進行 lut 查表
        }
    }
}

// 程式入口：解析圖片路徑、暖機次數與量測次數。
int main(int argc, char** argv) {
    struct run_options options;
    if (parse_options(argc, argv, &options) != 0) {
        return 1;
    }
    // 把 INT8 輸入大小與查表函式交給 runtime_common.h 的 run_model()。
    return run_model(&options,
                     INPUT_ELEMS * sizeof(int8_t),
                     apply_lut_nhwc,
                     "INT8-input LUT benchmark");
}


// e.g. ./model.elf test.jpg --warmup 5 --iterations 20
