// IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS dot products against Q8_1 activations for the MMVQ-style kernels,
// ported from llama.cpp vecdotq.cuh (MIT). Include after block_q8_1, QK_K, ggml_cuda_dp4a and
// get_int_from_uint8{,_aligned} are defined.
#pragma once

#include "iq_tables.cuh"

#define QK4_NL 32
#define QR3_XXS 4
#define QI3_XXS (QK_K / (4 * QR3_XXS))
#define QR3_S 4
#define QI3_S (QK_K / (4 * QR3_S))
#define QR4_NL 2
#define QI4_NL (QK4_NL / (4 * QR4_NL))
#define QR4_XS 2
#define QI4_XS (QK_K / (4 * QR4_XS))

#define VDR_IQ3_XXS_Q8_1_MMVQ 2
#define VDR_IQ3_S_Q8_1_MMVQ 2
#define VDR_IQ4_NL_Q8_1_MMVQ 2
#define VDR_IQ4_XS_Q8_1_MMVQ 4

typedef struct {
  half d;
  uint8_t qs[3 * QK_K / 8];
} block_iq3_xxs;

typedef struct {
  half d;
  uint8_t qs[QK_K / 4];
  uint8_t qh[QK_K / 32];
  uint8_t signs[QK_K / 8];
  uint8_t scales[QK_K / 64];
} block_iq3_s;

typedef struct {
  half d;
  uint8_t qs[QK4_NL / 2];
} block_iq4_nl;

typedef struct {
  half d;
  uint16_t scales_h;
  uint8_t scales_l[QK_K / 64];
  uint8_t qs[QK_K / 2];
} block_iq4_xs;

static const __device__ int8_t iq_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Branch-free byte ops, the same on nvcc and hipcc.
static __device__ __forceinline__ int iq_vcmpne4_zero(const uint32_t a) {
  const uint32_t nz = (((a & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | a) >> 7 & 0x01010101u;
  return (int)(nz * 0xFFu);
}

static __device__ __forceinline__ int iq_vsub4(const uint32_t a, const uint32_t b) {
  return (int)(((a | 0x80808080u) - (b & 0x7F7F7F7Fu)) ^ ((a ^ ~b) & 0x80808080u));
}

// Negates the bytes of `grid` whose bit in `signs & mask` is set.
static __device__ __forceinline__ int iq_apply_signs(const uint32_t grid, const uint32_t selected) {
  const int m = iq_vcmpne4_zero(selected);
  return iq_vsub4(grid ^ (uint32_t)m, (uint32_t)m);
}

// The 8th sign of a ksigns group is the parity of the other 7; bit 7 of `v` may hold anything.
static __device__ __forceinline__ uint32_t iq_unpack_ksigns(const uint8_t v) {
  const uint32_t p = __popc(v) & 1;
  const uint32_t s = v ^ p << 7;
  return s * 0x01010101u;
}

static __device__ __forceinline__ int2 iq_int_from_table_16(const int q4, const int8_t *table) {
  const uint8_t *q = (const uint8_t *)&q4;
  const char4 lo = make_char4(table[q[0] & 0xF], table[q[1] & 0xF], table[q[2] & 0xF],
                              table[q[3] & 0xF]);
  const char4 hi = make_char4(table[q[0] >> 4], table[q[1] >> 4], table[q[2] >> 4],
                              table[q[3] >> 4]);
  return make_int2(*((const int *)&lo), *((const int *)&hi));
}

static __device__ __forceinline__ float
vec_dot_iq3_xxs_q8_1(const void *__restrict__ vbq, const block_q8_1 *__restrict__ bq8_1,
                     const int &iqs) {
  const block_iq3_xxs *bq3 = (const block_iq3_xxs *)vbq;
  const int2 q3_packed =
      make_int2(get_int_from_uint8(bq3->qs, iqs), get_int_from_uint8(bq3->qs, iqs + 1));
  const uint8_t *q3 = (const uint8_t *)&q3_packed;
  const uint32_t aux32 = get_int_from_uint8(bq3->qs, QK_K / 16 + iqs / 2);
  const int8_t *q8 = bq8_1[iqs / 2].qs;

  int sumi = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint32_t signs = iq_unpack_ksigns(aux32 >> (7 * l0 / 2));
    const int grid_l = iq_apply_signs(iq3xxs_grid[q3[l0 + 0]], signs & 0x08040201u);
    const int grid_h = iq_apply_signs(iq3xxs_grid[q3[l0 + 1]], signs & 0x80402010u);
    sumi = ggml_cuda_dp4a(grid_l, get_int_from_int8_aligned(q8, l0 + 0), sumi);
    sumi = ggml_cuda_dp4a(grid_h, get_int_from_int8_aligned(q8, l0 + 1), sumi);
  }
  const int ls = aux32 >> 28;
  sumi = (ls * sumi + sumi / 2) / 2;
  return __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds) * sumi;
}

static __device__ __forceinline__ float
vec_dot_iq3_s_q8_1(const void *__restrict__ vbq, const block_q8_1 *__restrict__ bq8_1,
                   const int &iqs) {
  const block_iq3_s *bq3 = (const block_iq3_s *)vbq;
  const int2 qs_packed =
      make_int2(get_int_from_uint8(bq3->qs, iqs + 0), get_int_from_uint8(bq3->qs, iqs + 1));
  const uint8_t *qs = (const uint8_t *)&qs_packed;
  const int qh = bq3->qh[iqs / 2];
  const int signs_packed_32 = get_int_from_uint8(bq3->signs, iqs / 2);
  const uint8_t *signs8 = (const uint8_t *)&signs_packed_32;
  const int8_t *q8 = bq8_1[iqs / 2].qs;

  int sumi = 0;
#pragma unroll
  for (int l0 = 0; l0 < 8; l0 += 2) {
    const uint32_t s = signs8[l0 / 2];
    const int grid_l = iq_apply_signs(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                      ((s & 0x03) << 7) | ((s & 0x0C) << 21));
    const int grid_h = iq_apply_signs(iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)],
                                      ((s & 0x30) << 3) | ((s & 0xC0) << 17));
    sumi = ggml_cuda_dp4a(grid_l, get_int_from_int8_aligned(q8, l0 + 0), sumi);
    sumi = ggml_cuda_dp4a(grid_h, get_int_from_int8_aligned(q8, l0 + 1), sumi);
  }
  sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
  return __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds) * sumi;
}

static __device__ __forceinline__ float
vec_dot_iq4_nl_q8_1(const void *__restrict__ vbq, const block_q8_1 *__restrict__ bq8_1,
                    const int &iqs) {
  const block_iq4_nl *bq4 = (const block_iq4_nl *)vbq;
  const int8_t *q8 = bq8_1->qs;

  int sumi = 0;
#pragma unroll
  for (int l = 0; l < VDR_IQ4_NL_Q8_1_MMVQ; ++l) {
    const int2 v = iq_int_from_table_16(get_int_from_uint8(bq4->qs, iqs + l), iq_kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v.x, get_int_from_int8_aligned(q8, iqs + l + 0), sumi);
    sumi = ggml_cuda_dp4a(v.y, get_int_from_int8_aligned(q8, iqs + l + 4), sumi);
  }
  return __half2float(bq4->d) * __low2float(bq8_1->ds) * sumi;
}

static __device__ __forceinline__ float
vec_dot_iq4_xs_q8_1(const void *__restrict__ vbq, const block_q8_1 *__restrict__ bq8_1,
                    const int &iqs) {
  const block_iq4_xs *bq4 = (const block_iq4_xs *)vbq;
  const int8_t *q8 = bq8_1[iqs / 4].qs;

  int sumi = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int2 v =
        iq_int_from_table_16(get_int_from_uint8_aligned(bq4->qs, iqs + j), iq_kvalues_iq4nl);
    sumi = ggml_cuda_dp4a(v.x, get_int_from_int8_aligned(q8, j + 0), sumi);
    sumi = ggml_cuda_dp4a(v.y, get_int_from_int8_aligned(q8, j + 4), sumi);
  }
  const int ls = ((bq4->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0F) |
                 (((bq4->scales_h >> (iqs / 2)) & 0x03) << 4);
  return __half2float(bq4->d) * __low2float(bq8_1[iqs / 4].ds) * (sumi * (ls - 32));
}
