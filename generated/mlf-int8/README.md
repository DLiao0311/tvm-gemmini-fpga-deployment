# INT8 inference on Gemmini

This snapshot contains the [TVM Model Library Format archive](mlf.tar), its
[extracted files](runs/0817_1109/), and the preprocessing data. The
[statically linked RISC-V ELF](../elf/) is a prebuilt artifact.

## From RGB pixels to the model entry point

1. [main() and apply_lut_nhwc()](../../runtime/run_with_lut.c) select the INT8 path.
   The [RGB lookup table](include/quant_lut.h) maps each channel and pixel value
   to an INT8 value using the [preprocessing settings](preprocessing.json).
2. [run_model()](../../runtime/runtime_common.h) allocates the input and output
   buffers, fills the input, and calls `tvmgen_default_run`.
3. [tvmgen_default.h](runs/0817_1109/codegen/host/include/tvmgen_default.h)
   declares the interface. This export names the input field `.image`.
   The runtime declares its own single-pointer struct with the field `.input`.
   Use `.image` when compiling against this generated header directly.

## Memory and execution

[metadata.json](runs/0817_1109/metadata.json) gives the following sizes.

| Buffer | Bytes | Storage |
| --- | ---: | --- |
| INT8 input (1 × 512 × 512 × 3) | 786,432 | Application |
| FP32 density map (1 × 128 × 128 × 1) | 65,536 | Application |
| Weights and biases | 427,300 | Generated constants |
| Intermediate tensors | 4,194,304 | Reusable static workspace |

[default_lib0.c](runs/0817_1109/codegen/host/src/default_lib0.c) embeds the
weights. If GitHub skips the large file preview, the key lines near the end
are reproduced below with formatting adjusted.

```c
static uint8_t global_workspace[4194304];

int32_t tvmgen_default_run(struct tvmgen_default_inputs* inputs,
                           struct tvmgen_default_outputs* outputs) {
    return tvmgen_default___tvm_main__(inputs->image, outputs->output,
                                      &global_const_workspace, &global_workspace);
}
```

In [default_lib1.c](runs/0817_1109/codegen/host/src/default_lib1.c#L123-L135),
the first convolution writes into the workspace at offset 0. Follow the
[first Gemmini call](runs/0817_1109/codegen/host/src/default_lib1.c#L24-L29)
to the [tiled_conv_auto signature](../../third_party/gemmini-rocc-tests/include/gemmini.h#L2834).
