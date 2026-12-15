#include "mlx/backend/metal/kernels/utils.h"

template <typename T>
[[kernel]] void qwen35_ane_pack_input_tiled(
    const device T *x [[buffer(0)]], device float16_t *planar [[buffer(1)]],
    constant int &M [[buffer(2)]], constant int &K [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]]) {
  threadgroup float16_t tile[32][33];
  const uint tile_k = tgid.x * 32u;
  const uint tile_m = tgid.y * 32u;
  const uint tx = tid.x;
  const uint ty = tid.y;
  for (uint r = 0u; r < 32u; r += 8u) {
    const uint m = tile_m + ty + r;
    const uint k = tile_k + tx;
    if (m < static_cast<uint>(M) && k < static_cast<uint>(K)) {
      tile[ty + r][tx] = static_cast<float16_t>(x[m * static_cast<uint>(K) + k]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0u; r < 32u; r += 8u) {
    const uint k_out = tile_k + ty + r;
    const uint m_out = tile_m + tx;
    if (k_out < static_cast<uint>(K) && m_out < static_cast<uint>(M)) {
      planar[k_out * static_cast<uint>(M) + m_out] = tile[tx][ty + r];
    }
  }
}

instantiate_kernel("qwen35_ane_pack_input_tiled_float16_t", qwen35_ane_pack_input_tiled, float16_t);

kernel void mtp_pack_scaled(device const half *x,device half *plane,device const float *scale,
 constant uint4& shape,uint2 gid [[thread_position_in_grid]],uint2 tid [[thread_position_in_threadgroup]],uint2 group [[threadgroup_position_in_grid]]){
 threadgroup half tile[16][17];
 uint col=gid.x,row=gid.y;
 half v=0;
 if(row<shape.x){
    v=x[row*shape.y+col];
    v=half(float(v)*scale[row]);
 }
 tile[tid.y][tid.x]=v;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 plane[(group.x*16+tid.y)*shape.z+group.y*16+tid.x]=tile[tid.x][tid.y];
}
kernel void mtp_unpack_scaled(device const half *plane,device half *y,device const float *scale,
 constant uint4& shape,uint2 gid [[thread_position_in_grid]],uint2 tid [[thread_position_in_threadgroup]],uint2 group [[threadgroup_position_in_grid]]){
 threadgroup half tile[16][17];
 tile[tid.y][tid.x]=plane[gid.y*shape.z+gid.x];
 threadgroup_barrier(mem_flags::mem_threadgroup);
 uint row=group.x*16+tid.y,col=group.y*16+tid.x;
 if(row<shape.x){
    half v=tile[tid.x][tid.y];
    v=half(float(v)/scale[row]);
    y[row*shape.y+col]=v;
 }
}
