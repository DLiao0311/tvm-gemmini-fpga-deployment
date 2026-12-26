// tvm target: c -keys=gemmini,cpu -device=gemmini
#define TVM_EXPORTS
#include "tvm/runtime/c_runtime_api.h"
#include "tvm/runtime/c_backend_api.h"
#include <math.h>
#include <stdbool.h>
#include "gemmini_testutils.h"
#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_cast_multiply(int8_t* p0, float* T_multiply, uint8_t* global_const_workspace_20_var, uint8_t* global_workspace_21_var) {
  for (int32_t ax0_ax1_fused = 0; ax0_ax1_fused < 128; ++ax0_ax1_fused) {
    for (int32_t ax2 = 0; ax2 < 128; ++ax2) {
      int32_t cse_var_1 = ((ax0_ax1_fused * 128) + ax2);
      T_multiply[cse_var_1] = (((float)p0[cse_var_1]) * 1.577733e-02f);
    }
  }
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_2_var, uint8_t* global_workspace_3_var) {
  void* fused_constant_1_let = (&(global_const_workspace_2_var[427104]));
  void* fused_constant_let = (&(global_const_workspace_2_var[423936]));
  tiled_conv_auto(1, 512, 512, 3, 32, 256, 256, 2, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_let)[0])), (&(((int32_t*)fused_constant_1_let)[0])), (&(res[0])), 1, 5.653968e-03f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_1(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_4_var, uint8_t* global_workspace_5_var) {
  void* fused_constant_3_let = (&(global_const_workspace_4_var[426592]));
  void* fused_constant_2_let = (&(global_const_workspace_4_var[405504]));
  tiled_conv_auto(1, 256, 256, 32, 64, 128, 128, 2, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_2_let)[0])), (&(((int32_t*)fused_constant_3_let)[0])), (&(res[0])), 1, 3.006860e-03f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_2(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_6_var, uint8_t* global_workspace_7_var) {
  void* fused_constant_5_let = (&(global_const_workspace_6_var[426336]));
  void* fused_constant_4_let = (&(global_const_workspace_6_var[368640]));
  tiled_conv_auto(1, 128, 128, 64, 64, 128, 128, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_4_let)[0])), (&(((int32_t*)fused_constant_5_let)[0])), (&(res[0])), 1, 1.404531e-03f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_3(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_8_var, uint8_t* global_workspace_9_var) {
  void* fused_constant_7_let = (&(global_const_workspace_8_var[426080]));
  void* fused_constant_6_let = (&(global_const_workspace_8_var[331776]));
  tiled_conv_auto(1, 128, 128, 64, 64, 128, 128, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_6_let)[0])), (&(((int32_t*)fused_constant_7_let)[0])), (&(res[0])), 1, 1.805584e-03f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_4(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_10_var, uint8_t* global_workspace_11_var) {
  void* fused_constant_9_let = (&(global_const_workspace_10_var[425824]));
  void* fused_constant_8_let = (&(global_const_workspace_10_var[294912]));
  tiled_conv_auto(1, 128, 128, 64, 64, 128, 128, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_8_let)[0])), (&(((int32_t*)fused_constant_9_let)[0])), (&(res[0])), 1, 1.580796e-03f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_5(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_12_var, uint8_t* global_workspace_13_var) {
  void* fused_constant_11_let = (&(global_const_workspace_12_var[425312]));
  void* fused_constant_10_let = (&(global_const_workspace_12_var[221184]));
  tiled_conv_auto(1, 128, 128, 64, 128, 128, 128, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_10_let)[0])), (&(((int32_t*)fused_constant_11_let)[0])), (&(res[0])), 1, 8.345910e-04f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_6(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_14_var, uint8_t* global_workspace_15_var) {
  void* fused_constant_13_let = (&(global_const_workspace_14_var[424800]));
  void* fused_constant_12_let = (&(global_const_workspace_14_var[0]));
  tiled_conv_auto(1, 128, 128, 128, 128, 128, 128, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_12_let)[0])), (&(((int32_t*)fused_constant_13_let)[0])), (&(res[0])), 1, 9.516526e-04f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_7(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_16_var, uint8_t* global_workspace_17_var) {
  void* fused_constant_15_let = (&(global_const_workspace_16_var[426848]));
  void* fused_constant_14_let = (&(global_const_workspace_16_var[147456]));
  tiled_conv_auto(1, 128, 128, 128, 64, 128, 128, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_14_let)[0])), (&(((int32_t*)fused_constant_15_let)[0])), (&(res[0])), 1, 4.087345e-04f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default_fused_contrib_gemmini_conv2d_8(int8_t* p0, int8_t* res, uint8_t* global_const_workspace_18_var, uint8_t* global_workspace_19_var) {
  void* fused_constant_17_let = (&(global_const_workspace_18_var[427296]));
  void* fused_constant_16_let = (&(global_const_workspace_18_var[427232]));
  tiled_conv_auto(1, 128, 128, 64, 1, 128, 128, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, (&(p0[0])), (&(((int8_t*)fused_constant_16_let)[0])), (&(((int32_t*)fused_constant_17_let)[0])), (&(res[0])), 0, 1.217693e-03f, 0, 0, 0, 1);
  gemmini_fence();
  return 0;
}

#ifdef __cplusplus
extern "C"
#endif
TVM_DLL int32_t tvmgen_default___tvm_main__(int8_t* image_buffer_var, float* output_buffer_var, uint8_t* global_const_workspace_0_var, uint8_t* global_workspace_1_var) {
  void* sid_6_let = (&(global_workspace_1_var[2097152]));
  void* sid_4_let = (&(global_workspace_1_var[1048576]));
  void* sid_3_let = (&(global_workspace_1_var[0]));
  void* sid_2_let = (&(global_workspace_1_var[2097152]));
  void* sid_5_let = (&(global_workspace_1_var[0]));
  void* sid_1_let = (&(global_workspace_1_var[0]));
  void* sid_7_let = (&(global_workspace_1_var[0]));
  void* sid_8_let = (&(global_workspace_1_var[2097152]));
  void* sid_9_let = (&(global_workspace_1_var[0]));
  if (tvmgen_default_fused_contrib_gemmini_conv2d(image_buffer_var, sid_1_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_1(sid_1_let, sid_2_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_2(sid_2_let, sid_3_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_3(sid_3_let, sid_4_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_4(sid_4_let, sid_5_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_5(sid_5_let, sid_6_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_6(sid_6_let, sid_7_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_7(sid_7_let, sid_8_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_contrib_gemmini_conv2d_8(sid_8_let, sid_9_let, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  if (tvmgen_default_fused_cast_multiply(sid_9_let, output_buffer_var, global_const_workspace_0_var, global_workspace_1_var) != 0 ) return -1;
  return 0;
}

