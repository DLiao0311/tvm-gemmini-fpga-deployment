#include "runtime_common.h"

static const float k_mean[INPUT_C] = {0.485f, 0.456f, 0.406f};
static const float k_std[INPUT_C] = {0.229f, 0.224f, 0.225f};

// 前處理 A：將 RGB 像素縮放到 [0, 1]，再依通道做正規化。
// 這個版本傳入 FP32，輸入量化由模型內部執行。
static void normalize_rgb_nhwc(const uint8_t* image, void* input) {
    float* buffer = (float*)input;
    for (int i = 0; i < INPUT_H * INPUT_W; ++i) {
        for (int channel = 0; channel < INPUT_C; ++channel) {
            int index = i * INPUT_C + channel;
            float pixel = (float)image[index] / 255.0f;
            buffer[index] = (pixel - k_mean[channel]) / k_std[channel];  // 原始版本使用 FP32 Input，CPU 需要逐一對 RGB Pixel 執行浮點數正規化運算，再交給模型內部進行量化。
        }
    }
}

// 程式入口：解析圖片路徑、暖機次數與量測次數。
int main(int argc, char** argv) {
    struct run_options options;
    if (parse_options(argc, argv, &options) != 0) {
        return 1;
    }
    // 把 FP32 輸入大小與正規化函式交給 runtime_common.h 的 run_model()。
    return run_model(&options,
                     INPUT_ELEMS * sizeof(float),
                     normalize_rgb_nhwc,
                     "Float-input benchmark");
}

// e.g. ./model.elf test.jpg --warmup 5 --iterations 20
