/*
 * The copyright in this software is being made available under the 2-clauses
 * BSD License, included below. This software may be subject to other third
 * party and contributor rights, including patent rights, and no such rights
 * are granted under this license.
 *
 * Copyright (c) 2002-2014, Universite catholique de Louvain (UCL), Belgium
 * Copyright (c) 2002-2014, Professor Benoit Macq
 * Copyright (c) 2001-2003, David Janssens
 * Copyright (c) 2002-2003, Yannick Verschueren
 * Copyright (c) 2003-2007, Francois-Olivier Devaux
 * Copyright (c) 2003-2014, Antonin Descampe
 * Copyright (c) 2005, Herve Drolon, FreeImage Team
 * Copyright (c) 2007, Jonathan Ballard <dzonatas@dzonux.net>
 * Copyright (c) 2007, Callum Lerwick <seg@haxxed.com>
 * Copyright (c) 2017, IntoPIX SA <support@intopix.com>
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS `AS IS'
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 */

#include <assert.h>

#define OPJ_SKIP_POISON
#include "opj_includes.h"

#ifdef __SSE__
#include <xmmintrin.h>
#endif
#ifdef __SSE2__
#include <emmintrin.h>
#endif
#ifdef __SSSE3__
#include <tmmintrin.h>
#endif
#if (defined(__AVX2__) || defined(__AVX512F__))
#include <immintrin.h>
#endif

/* With MSVC for x86-64, the 9-7 lifting of whole lines, and the */
/* transposes around it in the horizontal pass, are also compiled with */
/* AVX, and used when the CPU and the OS support it, whatever the /arch */
/* option (unless OPJ_DWT_NO_AVX_DISPATCH is defined) */
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC) && \
        defined(__SSE__) && !defined(OPJ_DWT_NO_AVX_DISPATCH)
#define OPJ_DWT_AVX_DISPATCH
#include <intrin.h>
#include <immintrin.h>
#endif

#if defined(__GNUC__)
#pragma GCC poison malloc calloc realloc free
#endif

#ifdef OPJ_DWT_AVX_DISPATCH
/** Whether the CPU and the OS support AVX: 0 not known yet, 1 yes, 2 no */
static volatile int opj_dwt_avx_cpu = 0;

static OPJ_BOOL opj_dwt_avx_ok(void)
{
    int cpu = opj_dwt_avx_cpu;
    if (cpu == 0) {
        int regs[4];
        cpu = 2;
        __cpuid(regs, 1);
        /* ECX bit 27 OSXSAVE, bit 28 AVX, then the OS saves the */
        /* XMM (bit 1) and YMM (bit 2) states */
        if ((regs[2] & (1 << 27)) && (regs[2] & (1 << 28)) &&
                (_xgetbv(0) & 6) == 6) {
            cpu = 1;
        }
        opj_dwt_avx_cpu = cpu;
    }
    return cpu == 1;
}
#endif

/** @defgroup DWT DWT - Implementation of a discrete wavelet transform */
/*@{*/

#define OPJ_WS(i) v->mem[(i)*2]
#define OPJ_WD(i) v->mem[(1+(i)*2)]

#if defined(__AVX512F__)
/** Number of int32 values in a AVX512 register */
#define VREG_INT_COUNT       16
#elif defined(__AVX2__)
/** Number of int32 values in a AVX2 register */
#define VREG_INT_COUNT       8
#else
/** Number of int32 values in a SSE2 register */
#define VREG_INT_COUNT       4
#endif

/** Number of columns that we can process in parallel in the vertical pass */
#define PARALLEL_COLS_53     (2*VREG_INT_COUNT)

/* With MSVC for x86-64 and SSE2 only, the vertical 5-3 pass also works on */
/* 16 columns at a time, so that whole cache lines are read and written */
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC) && \
        !defined(__AVX2__) && !defined(__AVX512F__)
#define OPJ_IDWT53_V_16COLS_SSE2
/** Number of columns done at a time by the vertical pass */
#define OPJ_IDWT53_V_COLS    16
#else
#define OPJ_IDWT53_V_COLS    PARALLEL_COLS_53
#endif

/** @name Local data structures */
/*@{*/

typedef struct dwt_local {
    OPJ_INT32* mem;
    OPJ_INT32 dn;   /* number of elements in high pass band */
    OPJ_INT32 sn;   /* number of elements in low pass band */
    OPJ_INT32 cas;  /* 0 = start on even coord, 1 = start on odd coord */
} opj_dwt_t;

#define NB_ELTS_V8  8

typedef union {
    OPJ_FLOAT32 f[NB_ELTS_V8];
} opj_v8_t;

typedef struct v8dwt_local {
    opj_v8_t*   wavelet ;
    OPJ_INT32       dn ;  /* number of elements in high pass band */
    OPJ_INT32       sn ;  /* number of elements in low pass band */
    OPJ_INT32       cas ; /* 0 = start on even coord, 1 = start on odd coord */
    OPJ_UINT32      win_l_x0; /* start coord in low pass band */
    OPJ_UINT32      win_l_x1; /* end coord in low pass band */
    OPJ_UINT32      win_h_x0; /* start coord in high pass band */
    OPJ_UINT32      win_h_x1; /* end coord in high pass band */
} opj_v8dwt_t ;

/* From table F.4 from the standard */
static const OPJ_FLOAT32 opj_dwt_alpha =  -1.586134342f;
static const OPJ_FLOAT32 opj_dwt_beta  =  -0.052980118f;
static const OPJ_FLOAT32 opj_dwt_gamma = 0.882911075f;
static const OPJ_FLOAT32 opj_dwt_delta = 0.443506852f;

static const OPJ_FLOAT32 opj_K      = 1.230174105f;
static const OPJ_FLOAT32 opj_invK   = (OPJ_FLOAT32)(1.0 / 1.230174105);

/*@}*/

/** @name Local static functions */
/*@{*/

/**
Forward lazy transform (horizontal)
*/
static void opj_dwt_deinterleave_h(const OPJ_INT32 * OPJ_RESTRICT a,
                                   OPJ_INT32 * OPJ_RESTRICT b,
                                   OPJ_INT32 dn,
                                   OPJ_INT32 sn, OPJ_INT32 cas);

/**
Forward 9-7 wavelet transform in 1-D
*/
static void opj_dwt_encode_1_real(void *a, OPJ_INT32 dn, OPJ_INT32 sn,
                                  OPJ_INT32 cas);
/**
Explicit calculation of the Quantization Stepsizes
*/
static void opj_dwt_encode_stepsize(OPJ_INT32 stepsize, OPJ_INT32 numbps,
                                    opj_stepsize_t *bandno_stepsize);
/**
Inverse wavelet transform in 2-D.
*/
static OPJ_BOOL opj_dwt_decode_tile(opj_thread_pool_t* tp,
                                    opj_tcd_tilecomp_t* tilec, OPJ_UINT32 i);

static OPJ_BOOL opj_dwt_decode_partial_tile(
    opj_tcd_tilecomp_t* tilec,
    OPJ_UINT32 numres);

/* Forward transform, for the vertical pass, processing cols columns */
/* where cols <= NB_ELTS_V8 */
/* Where void* is a OPJ_INT32* for 5x3 and OPJ_FLOAT32* for 9x7 */
typedef void (*opj_encode_and_deinterleave_v_fnptr_type)(
    void *array,
    void *tmp,
    OPJ_UINT32 height,
    OPJ_BOOL even,
    OPJ_UINT32 stride_width,
    OPJ_UINT32 cols);

/* Where void* is a OPJ_INT32* for 5x3 and OPJ_FLOAT32* for 9x7 */
typedef void (*opj_encode_and_deinterleave_h_one_row_fnptr_type)(
    void *row,
    void *tmp,
    OPJ_UINT32 width,
    OPJ_BOOL even);

static OPJ_BOOL opj_dwt_encode_procedure(opj_thread_pool_t* tp,
        opj_tcd_tilecomp_t * tilec,
        opj_encode_and_deinterleave_v_fnptr_type p_encode_and_deinterleave_v,
        opj_encode_and_deinterleave_h_one_row_fnptr_type
        p_encode_and_deinterleave_h_one_row);

static OPJ_UINT32 opj_dwt_max_resolution(opj_tcd_resolution_t* OPJ_RESTRICT r,
        OPJ_UINT32 i);

/* <summary>                             */
/* Inverse 9-7 wavelet transform in 1-D. */
/* </summary>                            */

/*@}*/

/*@}*/

#define OPJ_S(i) a[(i)*2]
#define OPJ_D(i) a[(1+(i)*2)]
#define OPJ_S_(i) ((i)<0?OPJ_S(0):((i)>=sn?OPJ_S(sn-1):OPJ_S(i)))
#define OPJ_D_(i) ((i)<0?OPJ_D(0):((i)>=dn?OPJ_D(dn-1):OPJ_D(i)))
/* new */
#define OPJ_SS_(i) ((i)<0?OPJ_S(0):((i)>=dn?OPJ_S(dn-1):OPJ_S(i)))
#define OPJ_DD_(i) ((i)<0?OPJ_D(0):((i)>=sn?OPJ_D(sn-1):OPJ_D(i)))

/* <summary>                                                              */
/* This table contains the norms of the 5-3 wavelets for different bands. */
/* </summary>                                                             */
/* FIXME! the array should really be extended up to 33 resolution levels */
/* See https://github.com/uclouvain/openjpeg/issues/493 */
static const OPJ_FLOAT64 opj_dwt_norms[4][10] = {
    {1.000, 1.500, 2.750, 5.375, 10.68, 21.34, 42.67, 85.33, 170.7, 341.3},
    {1.038, 1.592, 2.919, 5.703, 11.33, 22.64, 45.25, 90.48, 180.9},
    {1.038, 1.592, 2.919, 5.703, 11.33, 22.64, 45.25, 90.48, 180.9},
    {.7186, .9218, 1.586, 3.043, 6.019, 12.01, 24.00, 47.97, 95.93}
};

/* <summary>                                                              */
/* This table contains the norms of the 9-7 wavelets for different bands. */
/* </summary>                                                             */
/* FIXME! the array should really be extended up to 33 resolution levels */
/* See https://github.com/uclouvain/openjpeg/issues/493 */
static const OPJ_FLOAT64 opj_dwt_norms_real[4][10] = {
    {1.000, 1.965, 4.177, 8.403, 16.90, 33.84, 67.69, 135.3, 270.6, 540.9},
    {2.022, 3.989, 8.355, 17.04, 34.27, 68.63, 137.3, 274.6, 549.0},
    {2.022, 3.989, 8.355, 17.04, 34.27, 68.63, 137.3, 274.6, 549.0},
    {2.080, 3.865, 8.307, 17.18, 34.71, 69.59, 139.3, 278.6, 557.2}
};

/*
==========================================================
   local functions
==========================================================
*/

/* <summary>                             */
/* Forward lazy transform (horizontal).  */
/* </summary>                            */
static void opj_dwt_deinterleave_h(const OPJ_INT32 * OPJ_RESTRICT a,
                                   OPJ_INT32 * OPJ_RESTRICT b,
                                   OPJ_INT32 dn,
                                   OPJ_INT32 sn, OPJ_INT32 cas)
{
    OPJ_INT32 i;
    OPJ_INT32 * OPJ_RESTRICT l_dest = b;
    const OPJ_INT32 * OPJ_RESTRICT l_src = a + cas;

    for (i = 0; i < sn; ++i) {
        *l_dest++ = *l_src;
        l_src += 2;
    }

    l_dest = b + sn;
    l_src = a + 1 - cas;

    for (i = 0; i < dn; ++i)  {
        *l_dest++ = *l_src;
        l_src += 2;
    }
}

#ifdef STANDARD_SLOW_VERSION
/* <summary>                             */
/* Inverse lazy transform (horizontal).  */
/* </summary>                            */
static void opj_dwt_interleave_h(const opj_dwt_t* h, OPJ_INT32 *a)
{
    const OPJ_INT32 *ai = a;
    OPJ_INT32 *bi = h->mem + h->cas;
    OPJ_INT32  i    = h->sn;
    while (i--) {
        *bi = *(ai++);
        bi += 2;
    }
    ai  = a + h->sn;
    bi  = h->mem + 1 - h->cas;
    i   = h->dn ;
    while (i--) {
        *bi = *(ai++);
        bi += 2;
    }
}

/* <summary>                             */
/* Inverse lazy transform (vertical).    */
/* </summary>                            */
static void opj_dwt_interleave_v(const opj_dwt_t* v, OPJ_INT32 *a, OPJ_INT32 x)
{
    const OPJ_INT32 *ai = a;
    OPJ_INT32 *bi = v->mem + v->cas;
    OPJ_INT32  i = v->sn;
    while (i--) {
        *bi = *ai;
        bi += 2;
        ai += x;
    }
    ai = a + (v->sn * (OPJ_SIZE_T)x);
    bi = v->mem + 1 - v->cas;
    i = v->dn ;
    while (i--) {
        *bi = *ai;
        bi += 2;
        ai += x;
    }
}

#endif /* STANDARD_SLOW_VERSION */

#ifdef STANDARD_SLOW_VERSION
/* <summary>                            */
/* Inverse 5-3 wavelet transform in 1-D. */
/* </summary>                           */
static void opj_dwt_decode_1_(OPJ_INT32 *a, OPJ_INT32 dn, OPJ_INT32 sn,
                              OPJ_INT32 cas)
{
    OPJ_INT32 i;

    if (!cas) {
        if ((dn > 0) || (sn > 1)) { /* NEW :  CASE ONE ELEMENT */
            for (i = 0; i < sn; i++) {
                OPJ_S(i) -= (OPJ_D_(i - 1) + OPJ_D_(i) + 2) >> 2;
            }
            for (i = 0; i < dn; i++) {
                OPJ_D(i) += (OPJ_S_(i) + OPJ_S_(i + 1)) >> 1;
            }
        }
    } else {
        if (!sn  && dn == 1) {        /* NEW :  CASE ONE ELEMENT */
            OPJ_S(0) /= 2;
        } else {
            for (i = 0; i < sn; i++) {
                OPJ_D(i) -= (OPJ_SS_(i) + OPJ_SS_(i + 1) + 2) >> 2;
            }
            for (i = 0; i < dn; i++) {
                OPJ_S(i) += (OPJ_DD_(i) + OPJ_DD_(i - 1)) >> 1;
            }
        }
    }
}

static void opj_dwt_decode_1(const opj_dwt_t *v)
{
    opj_dwt_decode_1_(v->mem, v->dn, v->sn, v->cas);
}

#endif /* STANDARD_SLOW_VERSION */

#if defined(__AVX512F__)
static int32_t loop_short_sse(int32_t len, const int32_t** lf_ptr,
                              const int32_t** hf_ptr, int32_t** out_ptr,
                              int32_t* prev_even)
{
    int32_t next_even;
    __m128i odd, even_m1, unpack1, unpack2;
    const int32_t batch = (len - 2) / 8;
    const __m128i two = _mm_set1_epi32(2);

    for (int32_t i = 0; i < batch; i++) {
        const __m128i lf_ = _mm_loadu_si128((__m128i*)(*lf_ptr + 1));
        const __m128i hf1_ = _mm_loadu_si128((__m128i*)(*hf_ptr));
        const __m128i hf2_ = _mm_loadu_si128((__m128i*)(*hf_ptr + 1));

        __m128i even = _mm_add_epi32(hf1_, hf2_);
        even = _mm_add_epi32(even, two);
        even = _mm_srai_epi32(even, 2);
        even = _mm_sub_epi32(lf_, even);

        next_even = _mm_extract_epi32(even, 3);
        even_m1 = _mm_bslli_si128(even, 4);
        even_m1 = _mm_insert_epi32(even_m1, *prev_even, 0);

        //out[0] + out[2]
        odd = _mm_add_epi32(even_m1, even);
        odd = _mm_srai_epi32(odd, 1);
        odd = _mm_add_epi32(odd, hf1_);

        unpack1 = _mm_unpacklo_epi32(even_m1, odd);
        unpack2 = _mm_unpackhi_epi32(even_m1, odd);

        _mm_storeu_si128((__m128i*)(*out_ptr + 0), unpack1);
        _mm_storeu_si128((__m128i*)(*out_ptr + 4), unpack2);

        *prev_even = next_even;

        *out_ptr += 8;
        *lf_ptr += 4;
        *hf_ptr += 4;
    }
    return batch;
}
#endif

#if !defined(STANDARD_SLOW_VERSION)
static void  opj_idwt53_h_cas0(OPJ_INT32* tmp,
                               const OPJ_INT32 sn,
                               const OPJ_INT32 len,
                               OPJ_INT32* tiledp)
{
    OPJ_INT32 i, j;
    const OPJ_INT32* in_even = &tiledp[0];
    const OPJ_INT32* in_odd = &tiledp[sn];

#ifdef TWO_PASS_VERSION
    /* For documentation purpose: performs lifting in two iterations, */
    /* but without explicit interleaving */

    assert(len > 1);

    /* Even */
    tmp[0] = in_even[0] - ((in_odd[0] + 1) >> 1);
    for (i = 2, j = 0; i <= len - 2; i += 2, j++) {
        tmp[i] = in_even[j + 1] - ((in_odd[j] + in_odd[j + 1] + 2) >> 2);
    }
    if (len & 1) { /* if len is odd */
        tmp[len - 1] = in_even[(len - 1) / 2] - ((in_odd[(len - 2) / 2] + 1) >> 1);
    }

    /* Odd */
    for (i = 1, j = 0; i < len - 1; i += 2, j++) {
        tmp[i] = in_odd[j] + ((tmp[i - 1] + tmp[i + 1]) >> 1);
    }
    if (!(len & 1)) { /* if len is even */
        tmp[len - 1] = in_odd[(len - 1) / 2] + tmp[len - 2];
    }
#else
#if defined(__AVX512F__)
    OPJ_INT32* out_ptr = tmp;
    int32_t prev_even = in_even[0] - ((in_odd[0] + 1) >> 1);

    const __m512i permutevar_mask = _mm512_setr_epi32(
                                        0x10, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b,
                                        0x0c, 0x0d, 0x0e);
    const __m512i store1_perm = _mm512_setr_epi64(0x00, 0x01, 0x08, 0x09, 0x02,
                                0x03, 0x0a, 0x0b);
    const __m512i store2_perm = _mm512_setr_epi64(0x04, 0x05, 0x0c, 0x0d, 0x06,
                                0x07, 0x0e, 0x0f);

    const __m512i two = _mm512_set1_epi32(2);

    int32_t simd_batch_512 = (len - 2) / 32;
    int32_t leftover;

    for (i = 0; i < simd_batch_512; i++) {
        const __m512i lf_avx2 = _mm512_loadu_si512((__m512i*)(in_even + 1));
        const __m512i hf1_avx2 = _mm512_loadu_si512((__m512i*)(in_odd));
        const __m512i hf2_avx2 = _mm512_loadu_si512((__m512i*)(in_odd + 1));
        int32_t next_even;
        __m512i duplicate, even_m1, odd, unpack1, unpack2, store1, store2;

        __m512i even = _mm512_add_epi32(hf1_avx2, hf2_avx2);
        even = _mm512_add_epi32(even, two);
        even = _mm512_srai_epi32(even, 2);
        even = _mm512_sub_epi32(lf_avx2, even);

        next_even = _mm_extract_epi32(_mm512_extracti32x4_epi32(even, 3), 3);

        duplicate = _mm512_set1_epi32(prev_even);
        even_m1 = _mm512_permutex2var_epi32(even, permutevar_mask, duplicate);

        //out[0] + out[2]
        odd = _mm512_add_epi32(even_m1, even);
        odd = _mm512_srai_epi32(odd, 1);
        odd = _mm512_add_epi32(odd, hf1_avx2);

        unpack1 = _mm512_unpacklo_epi32(even_m1, odd);
        unpack2 = _mm512_unpackhi_epi32(even_m1, odd);

        store1 = _mm512_permutex2var_epi64(unpack1, store1_perm, unpack2);
        store2 = _mm512_permutex2var_epi64(unpack1, store2_perm, unpack2);

        _mm512_storeu_si512(out_ptr, store1);
        _mm512_storeu_si512(out_ptr + 16, store2);

        prev_even = next_even;

        out_ptr += 32;
        in_even += 16;
        in_odd += 16;
    }

    leftover = len - simd_batch_512 * 32;
    if (leftover > 8) {
        leftover -= 8 * loop_short_sse(leftover, &in_even, &in_odd, &out_ptr,
                                       &prev_even);
    }
    out_ptr[0] = prev_even;

    for (j = 1; j < (leftover - 2); j += 2) {
        out_ptr[2] = in_even[1] - ((in_odd[0] + (in_odd[1]) + 2) >> 2);
        out_ptr[1] = in_odd[0] + ((out_ptr[0] + out_ptr[2]) >> 1);
        in_even++;
        in_odd++;
        out_ptr += 2;
    }

    if (len & 1) {
        out_ptr[2] = in_even[1] - ((in_odd[0] + 1) >> 1);
        out_ptr[1] = in_odd[0] + ((out_ptr[0] + out_ptr[2]) >> 1);
    } else { //!(len & 1)
        out_ptr[1] = in_odd[0] + out_ptr[0];
    }
#elif  defined(__AVX2__)
    OPJ_INT32* out_ptr = tmp;
    int32_t prev_even = in_even[0] - ((in_odd[0] + 1) >> 1);

    const __m256i reg_permutevar_mask_move_right = _mm256_setr_epi32(0x00, 0x00,
            0x01, 0x02, 0x03, 0x04, 0x05, 0x06);
    const __m256i two = _mm256_set1_epi32(2);

    int32_t simd_batch = (len - 2) / 16;
    int32_t next_even;
    __m256i even_m1, odd, unpack1_avx2, unpack2_avx2;

    for (i = 0; i < simd_batch; i++) {
        const __m256i lf_avx2 = _mm256_loadu_si256((__m256i*)(in_even + 1));
        const __m256i hf1_avx2 = _mm256_loadu_si256((__m256i*)(in_odd));
        const __m256i hf2_avx2 = _mm256_loadu_si256((__m256i*)(in_odd + 1));

        __m256i even = _mm256_add_epi32(hf1_avx2, hf2_avx2);
        even = _mm256_add_epi32(even, two);
        even = _mm256_srai_epi32(even, 2);
        even = _mm256_sub_epi32(lf_avx2, even);

        next_even = _mm_extract_epi32(_mm256_extracti128_si256(even, 1), 3);
        even_m1 = _mm256_permutevar8x32_epi32(even, reg_permutevar_mask_move_right);
        even_m1 = _mm256_blend_epi32(even_m1, _mm256_set1_epi32(prev_even), (1 << 0));

        //out[0] + out[2]
        odd = _mm256_add_epi32(even_m1, even);
        odd = _mm256_srai_epi32(odd, 1);
        odd = _mm256_add_epi32(odd, hf1_avx2);

        unpack1_avx2 = _mm256_unpacklo_epi32(even_m1, odd);
        unpack2_avx2 = _mm256_unpackhi_epi32(even_m1, odd);

        _mm_storeu_si128((__m128i*)(out_ptr + 0), _mm256_castsi256_si128(unpack1_avx2));
        _mm_storeu_si128((__m128i*)(out_ptr + 4), _mm256_castsi256_si128(unpack2_avx2));
        _mm_storeu_si128((__m128i*)(out_ptr + 8), _mm256_extracti128_si256(unpack1_avx2,
                         0x1));
        _mm_storeu_si128((__m128i*)(out_ptr + 12),
                         _mm256_extracti128_si256(unpack2_avx2, 0x1));

        prev_even = next_even;

        out_ptr += 16;
        in_even += 8;
        in_odd += 8;
    }
    out_ptr[0] = prev_even;
    for (j = simd_batch * 16 + 1; j < (len - 2); j += 2) {
        out_ptr[2] = in_even[1] - ((in_odd[0] + in_odd[1] + 2) >> 2);
        out_ptr[1] = in_odd[0] + ((out_ptr[0] + out_ptr[2]) >> 1);
        in_even++;
        in_odd++;
        out_ptr += 2;
    }

    if (len & 1) {
        out_ptr[2] = in_even[1] - ((in_odd[0] + 1) >> 1);
        out_ptr[1] = in_odd[0] + ((out_ptr[0] + out_ptr[2]) >> 1);
    } else { //!(len & 1)
        out_ptr[1] = in_odd[0] + out_ptr[0];
    }
#else
    OPJ_INT32 d1c, d1n, s1n, s0c, s0n;

    assert(len > 1);

    /* Improved version of the TWO_PASS_VERSION: */
    /* Performs lifting in one single iteration. Saves memory */
    /* accesses and explicit interleaving. */
    s1n = in_even[0];
    d1n = in_odd[0];
    s0n = s1n - ((d1n + 1) >> 1);

    for (i = 0, j = 1; i < (len - 3); i += 2, j++) {
        d1c = d1n;
        s0c = s0n;

        s1n = in_even[j];
        d1n = in_odd[j];

        s0n = s1n - ((d1c + d1n + 2) >> 2);

        tmp[i  ] = s0c;
        tmp[i + 1] = opj_int_add_no_overflow(d1c, opj_int_add_no_overflow(s0c,
                                             s0n) >> 1);
    }

    tmp[i] = s0n;

    if (len & 1) {
        tmp[len - 1] = in_even[(len - 1) / 2] - ((d1n + 1) >> 1);
        tmp[len - 2] = d1n + ((s0n + tmp[len - 1]) >> 1);
    } else {
        tmp[len - 1] = d1n + s0n;
    }
#endif /*(__AVX512F__ || __AVX2__)*/
#endif /*TWO_PASS_VERSION*/
    memcpy(tiledp, tmp, (OPJ_UINT32)len * sizeof(OPJ_INT32));
}

static void  opj_idwt53_h_cas1(OPJ_INT32* tmp,
                               const OPJ_INT32 sn,
                               const OPJ_INT32 len,
                               OPJ_INT32* tiledp)
{
    OPJ_INT32 i, j;
    const OPJ_INT32* in_even = &tiledp[sn];
    const OPJ_INT32* in_odd = &tiledp[0];

#ifdef TWO_PASS_VERSION
    /* For documentation purpose: performs lifting in two iterations, */
    /* but without explicit interleaving */

    assert(len > 2);

    /* Odd */
    for (i = 1, j = 0; i < len - 1; i += 2, j++) {
        tmp[i] = in_odd[j] - ((in_even[j] + in_even[j + 1] + 2) >> 2);
    }
    if (!(len & 1)) {
        tmp[len - 1] = in_odd[len / 2 - 1] - ((in_even[len / 2 - 1] + 1) >> 1);
    }

    /* Even */
    tmp[0] = in_even[0] + tmp[1];
    for (i = 2, j = 1; i < len - 1; i += 2, j++) {
        tmp[i] = in_even[j] + ((tmp[i + 1] + tmp[i - 1]) >> 1);
    }
    if (len & 1) {
        tmp[len - 1] = in_even[len / 2] + tmp[len - 2];
    }
#else
    OPJ_INT32 s1, s2, dc, dn;

    assert(len > 2);

    /* Improved version of the TWO_PASS_VERSION: */
    /* Performs lifting in one single iteration. Saves memory */
    /* accesses and explicit interleaving. */

    s1 = in_even[1];
    dc = in_odd[0] - ((in_even[0] + s1 + 2) >> 2);
    tmp[0] = in_even[0] + dc;

    for (i = 1, j = 1; i < (len - 2 - !(len & 1)); i += 2, j++) {

        s2 = in_even[j + 1];

        dn = in_odd[j] - ((s1 + s2 + 2) >> 2);
        tmp[i  ] = dc;
        tmp[i + 1] = opj_int_add_no_overflow(s1, opj_int_add_no_overflow(dn, dc) >> 1);

        dc = dn;
        s1 = s2;
    }

    tmp[i] = dc;

    if (!(len & 1)) {
        dn = in_odd[len / 2 - 1] - ((s1 + 1) >> 1);
        tmp[len - 2] = s1 + ((dn + dc) >> 1);
        tmp[len - 1] = dn;
    } else {
        tmp[len - 1] = s1 + dc;
    }
#endif
    memcpy(tiledp, tmp, (OPJ_UINT32)len * sizeof(OPJ_INT32));
}


#endif /* !defined(STANDARD_SLOW_VERSION) */

/* <summary>                            */
/* Inverse 5-3 wavelet transform in 1-D for one row. */
/* </summary>                           */
/* Performs interleave, inverse wavelet transform and copy back to buffer */
static void opj_idwt53_h(const opj_dwt_t *dwt,
                         OPJ_INT32* tiledp)
{
#ifdef STANDARD_SLOW_VERSION
    /* For documentation purpose */
    opj_dwt_interleave_h(dwt, tiledp);
    opj_dwt_decode_1(dwt);
    memcpy(tiledp, dwt->mem, (OPJ_UINT32)(dwt->sn + dwt->dn) * sizeof(OPJ_INT32));
#else
    const OPJ_INT32 sn = dwt->sn;
    const OPJ_INT32 len = sn + dwt->dn;
    if (dwt->cas == 0) { /* Left-most sample is on even coordinate */
        if (len > 1) {
            opj_idwt53_h_cas0(dwt->mem, sn, len, tiledp);
        } else {
            /* Unmodified value */
        }
    } else { /* Left-most sample is on odd coordinate */
        if (len == 1) {
            tiledp[0] /= 2;
        } else if (len == 2) {
            OPJ_INT32* out = dwt->mem;
            const OPJ_INT32* in_even = &tiledp[sn];
            const OPJ_INT32* in_odd = &tiledp[0];
            out[1] = in_odd[0] - ((in_even[0] + 1) >> 1);
            out[0] = in_even[0] + out[1];
            memcpy(tiledp, dwt->mem, (OPJ_UINT32)len * sizeof(OPJ_INT32));
        } else if (len > 2) {
            opj_idwt53_h_cas1(dwt->mem, sn, len, tiledp);
        }
    }
#endif
}

#if (defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__)) && !defined(STANDARD_SLOW_VERSION)

/* Conveniency macros to improve the readability of the formulas */
#if defined(__AVX512F__)
#define VREG        __m512i
#define LOAD_CST(x) _mm512_set1_epi32(x)
#define LOAD(x)     _mm512_loadu_si512((const VREG*)(x))
#define LOADU(x)    _mm512_loadu_si512((const VREG*)(x))
#define STORE(x,y)  _mm512_storeu_si512((VREG*)(x),(y))
#define STOREU(x,y) _mm512_storeu_si512((VREG*)(x),(y))
#define ADD(x,y)    _mm512_add_epi32((x),(y))
#define SUB(x,y)    _mm512_sub_epi32((x),(y))
#define SAR(x,y)    _mm512_srai_epi32((x),(y))
#elif defined(__AVX2__)
#define VREG        __m256i
#define LOAD_CST(x) _mm256_set1_epi32(x)
#define LOAD(x)     _mm256_load_si256((const VREG*)(x))
#define LOADU(x)    _mm256_loadu_si256((const VREG*)(x))
#define STORE(x,y)  _mm256_store_si256((VREG*)(x),(y))
#define STOREU(x,y) _mm256_storeu_si256((VREG*)(x),(y))
#define ADD(x,y)    _mm256_add_epi32((x),(y))
#define SUB(x,y)    _mm256_sub_epi32((x),(y))
#define SAR(x,y)    _mm256_srai_epi32((x),(y))
#else
#define VREG        __m128i
#define LOAD_CST(x) _mm_set1_epi32(x)
#define LOAD(x)     _mm_load_si128((const VREG*)(x))
#define LOADU(x)    _mm_loadu_si128((const VREG*)(x))
#define STORE(x,y)  _mm_store_si128((VREG*)(x),(y))
#define STOREU(x,y) _mm_storeu_si128((VREG*)(x),(y))
#define ADD(x,y)    _mm_add_epi32((x),(y))
#define SUB(x,y)    _mm_sub_epi32((x),(y))
#define SAR(x,y)    _mm_srai_epi32((x),(y))
#endif
#define ADD3(x,y,z) ADD(ADD(x,y),z)

static
void opj_idwt53_v_final_memcpy(OPJ_INT32* tiledp_col,
                               const OPJ_INT32* tmp,
                               OPJ_INT32 len,
                               OPJ_SIZE_T stride)
{
    OPJ_INT32 i;
    for (i = 0; i < len; ++i) {
        /* A memcpy(&tiledp_col[i * stride + 0],
                    &tmp[PARALLEL_COLS_53 * i + 0],
                    PARALLEL_COLS_53 * sizeof(OPJ_INT32))
           would do but would be a tiny bit slower.
           We can take here advantage of our knowledge of alignment */
        STOREU(&tiledp_col[(OPJ_SIZE_T)i * stride + 0],
               LOAD(&tmp[PARALLEL_COLS_53 * i + 0]));
        STOREU(&tiledp_col[(OPJ_SIZE_T)i * stride + VREG_INT_COUNT],
               LOAD(&tmp[PARALLEL_COLS_53 * i + VREG_INT_COUNT]));
    }
}

/** Vertical inverse 5x3 wavelet transform for 8 columns in SSE2, or
 * 16 in AVX2, when top-most pixel is on even coordinate */
static void opj_idwt53_v_cas0_mcols_SSE2_OR_AVX2(
    OPJ_INT32* tmp,
    const OPJ_INT32 sn,
    const OPJ_INT32 len,
    OPJ_INT32* tiledp_col,
    const OPJ_SIZE_T stride)
{
    const OPJ_INT32* in_even = &tiledp_col[0];
    const OPJ_INT32* in_odd = &tiledp_col[(OPJ_SIZE_T)sn * stride];

    OPJ_INT32 i;
    OPJ_SIZE_T j;
    VREG d1c_0, d1n_0, s1n_0, s0c_0, s0n_0;
    VREG d1c_1, d1n_1, s1n_1, s0c_1, s0n_1;
    const VREG two = LOAD_CST(2);

    assert(len > 1);
#if defined(__AVX512F__)
    assert(PARALLEL_COLS_53 == 32);
    assert(VREG_INT_COUNT == 16);
#elif defined(__AVX2__)
    assert(PARALLEL_COLS_53 == 16);
    assert(VREG_INT_COUNT == 8);
#else
    assert(PARALLEL_COLS_53 == 8);
    assert(VREG_INT_COUNT == 4);
#endif

//For AVX512 code aligned load/store is set to it's unaligned equivalents
#if !defined(__AVX512F__)
    /* Note: loads of input even/odd values must be done in a unaligned */
    /* fashion. But stores in tmp can be done with aligned store, since */
    /* the temporary buffer is properly aligned */
    assert((OPJ_SIZE_T)tmp % (sizeof(OPJ_INT32) * VREG_INT_COUNT) == 0);
#endif

    s1n_0 = LOADU(in_even + 0);
    s1n_1 = LOADU(in_even + VREG_INT_COUNT);
    d1n_0 = LOADU(in_odd);
    d1n_1 = LOADU(in_odd + VREG_INT_COUNT);

    /* s0n = s1n - ((d1n + 1) >> 1); <==> */
    /* s0n = s1n - ((d1n + d1n + 2) >> 2); */
    s0n_0 = SUB(s1n_0, SAR(ADD3(d1n_0, d1n_0, two), 2));
    s0n_1 = SUB(s1n_1, SAR(ADD3(d1n_1, d1n_1, two), 2));

    for (i = 0, j = 1; i < (len - 3); i += 2, j++) {
        d1c_0 = d1n_0;
        s0c_0 = s0n_0;
        d1c_1 = d1n_1;
        s0c_1 = s0n_1;

        s1n_0 = LOADU(in_even + j * stride);
        s1n_1 = LOADU(in_even + j * stride + VREG_INT_COUNT);
        d1n_0 = LOADU(in_odd + j * stride);
        d1n_1 = LOADU(in_odd + j * stride + VREG_INT_COUNT);

        /*s0n = s1n - ((d1c + d1n + 2) >> 2);*/
        s0n_0 = SUB(s1n_0, SAR(ADD3(d1c_0, d1n_0, two), 2));
        s0n_1 = SUB(s1n_1, SAR(ADD3(d1c_1, d1n_1, two), 2));

        STORE(tmp + PARALLEL_COLS_53 * (i + 0), s0c_0);
        STORE(tmp + PARALLEL_COLS_53 * (i + 0) + VREG_INT_COUNT, s0c_1);

        /* d1c + ((s0c + s0n) >> 1) */
        STORE(tmp + PARALLEL_COLS_53 * (i + 1) + 0,
              ADD(d1c_0, SAR(ADD(s0c_0, s0n_0), 1)));
        STORE(tmp + PARALLEL_COLS_53 * (i + 1) + VREG_INT_COUNT,
              ADD(d1c_1, SAR(ADD(s0c_1, s0n_1), 1)));
    }

    STORE(tmp + PARALLEL_COLS_53 * (i + 0) + 0, s0n_0);
    STORE(tmp + PARALLEL_COLS_53 * (i + 0) + VREG_INT_COUNT, s0n_1);

    if (len & 1) {
        VREG tmp_len_minus_1;
        s1n_0 = LOADU(in_even + (OPJ_SIZE_T)((len - 1) / 2) * stride);
        /* tmp_len_minus_1 = s1n - ((d1n + 1) >> 1); */
        tmp_len_minus_1 = SUB(s1n_0, SAR(ADD3(d1n_0, d1n_0, two), 2));
        STORE(tmp + PARALLEL_COLS_53 * (len - 1), tmp_len_minus_1);
        /* d1n + ((s0n + tmp_len_minus_1) >> 1) */
        STORE(tmp + PARALLEL_COLS_53 * (len - 2),
              ADD(d1n_0, SAR(ADD(s0n_0, tmp_len_minus_1), 1)));

        s1n_1 = LOADU(in_even + (OPJ_SIZE_T)((len - 1) / 2) * stride + VREG_INT_COUNT);
        /* tmp_len_minus_1 = s1n - ((d1n + 1) >> 1); */
        tmp_len_minus_1 = SUB(s1n_1, SAR(ADD3(d1n_1, d1n_1, two), 2));
        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + VREG_INT_COUNT,
              tmp_len_minus_1);
        /* d1n + ((s0n + tmp_len_minus_1) >> 1) */
        STORE(tmp + PARALLEL_COLS_53 * (len - 2) + VREG_INT_COUNT,
              ADD(d1n_1, SAR(ADD(s0n_1, tmp_len_minus_1), 1)));


    } else {
        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + 0,
              ADD(d1n_0, s0n_0));
        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + VREG_INT_COUNT,
              ADD(d1n_1, s0n_1));
    }

    opj_idwt53_v_final_memcpy(tiledp_col, tmp, len, stride);
}


/** Vertical inverse 5x3 wavelet transform for 8 columns in SSE2, or
 * 16 in AVX2, when top-most pixel is on odd coordinate */
static void opj_idwt53_v_cas1_mcols_SSE2_OR_AVX2(
    OPJ_INT32* tmp,
    const OPJ_INT32 sn,
    const OPJ_INT32 len,
    OPJ_INT32* tiledp_col,
    const OPJ_SIZE_T stride)
{
    OPJ_INT32 i;
    OPJ_SIZE_T j;

    VREG s1_0, s2_0, dc_0, dn_0;
    VREG s1_1, s2_1, dc_1, dn_1;
    const VREG two = LOAD_CST(2);

    const OPJ_INT32* in_even = &tiledp_col[(OPJ_SIZE_T)sn * stride];
    const OPJ_INT32* in_odd = &tiledp_col[0];

    assert(len > 2);
#if defined(__AVX512F__)
    assert(PARALLEL_COLS_53 == 32);
    assert(VREG_INT_COUNT == 16);
#elif defined(__AVX2__)
    assert(PARALLEL_COLS_53 == 16);
    assert(VREG_INT_COUNT == 8);
#else
    assert(PARALLEL_COLS_53 == 8);
    assert(VREG_INT_COUNT == 4);
#endif

//For AVX512 code aligned load/store is set to it's unaligned equivalents
#if !defined(__AVX512F__)
    /* Note: loads of input even/odd values must be done in a unaligned */
    /* fashion. But stores in tmp can be done with aligned store, since */
    /* the temporary buffer is properly aligned */
    assert((OPJ_SIZE_T)tmp % (sizeof(OPJ_INT32) * VREG_INT_COUNT) == 0);
#endif

    s1_0 = LOADU(in_even + stride);
    /* in_odd[0] - ((in_even[0] + s1 + 2) >> 2); */
    dc_0 = SUB(LOADU(in_odd + 0),
               SAR(ADD3(LOADU(in_even + 0), s1_0, two), 2));
    STORE(tmp + PARALLEL_COLS_53 * 0, ADD(LOADU(in_even + 0), dc_0));

    s1_1 = LOADU(in_even + stride + VREG_INT_COUNT);
    /* in_odd[0] - ((in_even[0] + s1 + 2) >> 2); */
    dc_1 = SUB(LOADU(in_odd + VREG_INT_COUNT),
               SAR(ADD3(LOADU(in_even + VREG_INT_COUNT), s1_1, two), 2));
    STORE(tmp + PARALLEL_COLS_53 * 0 + VREG_INT_COUNT,
          ADD(LOADU(in_even + VREG_INT_COUNT), dc_1));

    for (i = 1, j = 1; i < (len - 2 - !(len & 1)); i += 2, j++) {

        s2_0 = LOADU(in_even + (j + 1) * stride);
        s2_1 = LOADU(in_even + (j + 1) * stride + VREG_INT_COUNT);

        /* dn = in_odd[j * stride] - ((s1 + s2 + 2) >> 2); */
        dn_0 = SUB(LOADU(in_odd + j * stride),
                   SAR(ADD3(s1_0, s2_0, two), 2));
        dn_1 = SUB(LOADU(in_odd + j * stride + VREG_INT_COUNT),
                   SAR(ADD3(s1_1, s2_1, two), 2));

        STORE(tmp + PARALLEL_COLS_53 * i, dc_0);
        STORE(tmp + PARALLEL_COLS_53 * i + VREG_INT_COUNT, dc_1);

        /* tmp[i + 1] = s1 + ((dn + dc) >> 1); */
        STORE(tmp + PARALLEL_COLS_53 * (i + 1) + 0,
              ADD(s1_0, SAR(ADD(dn_0, dc_0), 1)));
        STORE(tmp + PARALLEL_COLS_53 * (i + 1) + VREG_INT_COUNT,
              ADD(s1_1, SAR(ADD(dn_1, dc_1), 1)));

        dc_0 = dn_0;
        s1_0 = s2_0;
        dc_1 = dn_1;
        s1_1 = s2_1;
    }
    STORE(tmp + PARALLEL_COLS_53 * i, dc_0);
    STORE(tmp + PARALLEL_COLS_53 * i + VREG_INT_COUNT, dc_1);

    if (!(len & 1)) {
        /*dn = in_odd[(len / 2 - 1) * stride] - ((s1 + 1) >> 1); */
        dn_0 = SUB(LOADU(in_odd + (OPJ_SIZE_T)(len / 2 - 1) * stride),
                   SAR(ADD3(s1_0, s1_0, two), 2));
        dn_1 = SUB(LOADU(in_odd + (OPJ_SIZE_T)(len / 2 - 1) * stride + VREG_INT_COUNT),
                   SAR(ADD3(s1_1, s1_1, two), 2));

        /* tmp[len - 2] = s1 + ((dn + dc) >> 1); */
        STORE(tmp + PARALLEL_COLS_53 * (len - 2) + 0,
              ADD(s1_0, SAR(ADD(dn_0, dc_0), 1)));
        STORE(tmp + PARALLEL_COLS_53 * (len - 2) + VREG_INT_COUNT,
              ADD(s1_1, SAR(ADD(dn_1, dc_1), 1)));

        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + 0, dn_0);
        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + VREG_INT_COUNT, dn_1);
    } else {
        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + 0, ADD(s1_0, dc_0));
        STORE(tmp + PARALLEL_COLS_53 * (len - 1) + VREG_INT_COUNT,
              ADD(s1_1, dc_1));
    }

    opj_idwt53_v_final_memcpy(tiledp_col, tmp, len, stride);
}

#ifdef OPJ_IDWT53_V_16COLS_SSE2
/* With SSE2 only, the vertical 5-3 pass works on 16 columns at a time, */
/* 4 registers per row: whole 64 bytes cache lines of the tile are then */
/* read and written, instead of halves that are read again later, once */
/* the line has likely been evicted. Same operations as */
/* opj_idwt53_v_cas0_mcols_SSE2_OR_AVX2() and */
/* opj_idwt53_v_cas1_mcols_SSE2_OR_AVX2(), so the same results. */

static void opj_idwt53_v_final_memcpy_16cols(OPJ_INT32* tiledp_col,
        const OPJ_INT32* tmp,
        OPJ_INT32 len,
        OPJ_SIZE_T stride)
{
    OPJ_INT32 i;
    for (i = 0; i < len; ++i) {
        OPJ_INT32* dst = &tiledp_col[(OPJ_SIZE_T)i * stride];
        const OPJ_INT32* src = &tmp[OPJ_IDWT53_V_COLS * i];
        STOREU(dst + 0, LOAD(src + 0));
        STOREU(dst + 4, LOAD(src + 4));
        STOREU(dst + 8, LOAD(src + 8));
        STOREU(dst + 12, LOAD(src + 12));
    }
}

/** Vertical inverse 5x3 wavelet transform for 16 columns in SSE2, when */
/* top-most pixel is on even coordinate */
static void opj_idwt53_v_cas0_16cols_SSE2(
    OPJ_INT32* tmp,
    const OPJ_INT32 sn,
    const OPJ_INT32 len,
    OPJ_INT32* tiledp_col,
    const OPJ_SIZE_T stride)
{
    const OPJ_INT32* in_even = &tiledp_col[0];
    const OPJ_INT32* in_odd = &tiledp_col[(OPJ_SIZE_T)sn * stride];

    OPJ_INT32 i, c;
    OPJ_SIZE_T j;
    VREG d1n_0, s0n_0, d1n_1, s0n_1, d1n_2, s0n_2, d1n_3, s0n_3;
    const VREG two = LOAD_CST(2);

    assert(len > 1);
    assert(VREG_INT_COUNT == 4);
    /* Note: loads of input even/odd values must be done in a unaligned */
    /* fashion. But stores in tmp can be done with aligned store, since */
    /* the temporary buffer is properly aligned */
    assert((OPJ_SIZE_T)tmp % (sizeof(OPJ_INT32) * VREG_INT_COUNT) == 0);

    d1n_0 = LOADU(in_odd);
    d1n_1 = LOADU(in_odd + 4);
    d1n_2 = LOADU(in_odd + 8);
    d1n_3 = LOADU(in_odd + 12);

    /* s0n = s1n - ((d1n + 1) >> 1); <==> */
    /* s0n = s1n - ((d1n + d1n + 2) >> 2); */
    s0n_0 = SUB(LOADU(in_even + 0), SAR(ADD3(d1n_0, d1n_0, two), 2));
    s0n_1 = SUB(LOADU(in_even + 4), SAR(ADD3(d1n_1, d1n_1, two), 2));
    s0n_2 = SUB(LOADU(in_even + 8), SAR(ADD3(d1n_2, d1n_2, two), 2));
    s0n_3 = SUB(LOADU(in_even + 12), SAR(ADD3(d1n_3, d1n_3, two), 2));

#define OPJ_IDWT53_CAS0_STEP(k) \
    do { \
        const VREG d1c = d1n_##k; \
        const VREG s0c = s0n_##k; \
        d1n_##k = LOADU(in_odd + j * stride + 4 * k); \
        /*s0n = s1n - ((d1c + d1n + 2) >> 2);*/ \
        s0n_##k = SUB(LOADU(in_even + j * stride + 4 * k), \
                      SAR(ADD3(d1c, d1n_##k, two), 2)); \
        STORE(tmp + OPJ_IDWT53_V_COLS * (i + 0) + 4 * k, s0c); \
        /* d1c + ((s0c + s0n) >> 1) */ \
        STORE(tmp + OPJ_IDWT53_V_COLS * (i + 1) + 4 * k, \
              ADD(d1c, SAR(ADD(s0c, s0n_##k), 1))); \
    } while (0)

    for (i = 0, j = 1; i < (len - 3); i += 2, j++) {
        OPJ_IDWT53_CAS0_STEP(0);
        OPJ_IDWT53_CAS0_STEP(1);
        OPJ_IDWT53_CAS0_STEP(2);
        OPJ_IDWT53_CAS0_STEP(3);
    }
#undef OPJ_IDWT53_CAS0_STEP

    STORE(tmp + OPJ_IDWT53_V_COLS * i + 0, s0n_0);
    STORE(tmp + OPJ_IDWT53_V_COLS * i + 4, s0n_1);
    STORE(tmp + OPJ_IDWT53_V_COLS * i + 8, s0n_2);
    STORE(tmp + OPJ_IDWT53_V_COLS * i + 12, s0n_3);

    for (c = 0; c < 4; c++) {
        const VREG d1n = c == 0 ? d1n_0 : c == 1 ? d1n_1 : c == 2 ? d1n_2 : d1n_3;
        const VREG s0n = c == 0 ? s0n_0 : c == 1 ? s0n_1 : c == 2 ? s0n_2 : s0n_3;
        if (len & 1) {
            /* tmp_len_minus_1 = s1n - ((d1n + 1) >> 1); */
            const VREG tmp_len_minus_1 =
                SUB(LOADU(in_even + (OPJ_SIZE_T)((len - 1) / 2) * stride + 4 * c),
                    SAR(ADD3(d1n, d1n, two), 2));
            STORE(tmp + OPJ_IDWT53_V_COLS * (len - 1) + 4 * c, tmp_len_minus_1);
            /* d1n + ((s0n + tmp_len_minus_1) >> 1) */
            STORE(tmp + OPJ_IDWT53_V_COLS * (len - 2) + 4 * c,
                  ADD(d1n, SAR(ADD(s0n, tmp_len_minus_1), 1)));
        } else {
            STORE(tmp + OPJ_IDWT53_V_COLS * (len - 1) + 4 * c, ADD(d1n, s0n));
        }
    }

    opj_idwt53_v_final_memcpy_16cols(tiledp_col, tmp, len, stride);
}

/** Vertical inverse 5x3 wavelet transform for 16 columns in SSE2, when */
/* top-most pixel is on odd coordinate */
static void opj_idwt53_v_cas1_16cols_SSE2(
    OPJ_INT32* tmp,
    const OPJ_INT32 sn,
    const OPJ_INT32 len,
    OPJ_INT32* tiledp_col,
    const OPJ_SIZE_T stride)
{
    OPJ_INT32 i, c;
    OPJ_SIZE_T j;
    VREG s1_0, dc_0, s1_1, dc_1, s1_2, dc_2, s1_3, dc_3;
    const VREG two = LOAD_CST(2);

    const OPJ_INT32* in_even = &tiledp_col[(OPJ_SIZE_T)sn * stride];
    const OPJ_INT32* in_odd = &tiledp_col[0];

    assert(len > 2);
    assert(VREG_INT_COUNT == 4);
    assert((OPJ_SIZE_T)tmp % (sizeof(OPJ_INT32) * VREG_INT_COUNT) == 0);

#define OPJ_IDWT53_CAS1_FIRST(k) \
    do { \
        const VREG e0 = LOADU(in_even + 4 * k); \
        s1_##k = LOADU(in_even + stride + 4 * k); \
        /* in_odd[0] - ((in_even[0] + s1 + 2) >> 2); */ \
        dc_##k = SUB(LOADU(in_odd + 4 * k), SAR(ADD3(e0, s1_##k, two), 2)); \
        STORE(tmp + OPJ_IDWT53_V_COLS * 0 + 4 * k, ADD(e0, dc_##k)); \
    } while (0)
    OPJ_IDWT53_CAS1_FIRST(0);
    OPJ_IDWT53_CAS1_FIRST(1);
    OPJ_IDWT53_CAS1_FIRST(2);
    OPJ_IDWT53_CAS1_FIRST(3);
#undef OPJ_IDWT53_CAS1_FIRST

#define OPJ_IDWT53_CAS1_STEP(k) \
    do { \
        const VREG s2 = LOADU(in_even + (j + 1) * stride + 4 * k); \
        /* dn = in_odd[j * stride] - ((s1 + s2 + 2) >> 2); */ \
        const VREG dn = SUB(LOADU(in_odd + j * stride + 4 * k), \
                            SAR(ADD3(s1_##k, s2, two), 2)); \
        STORE(tmp + OPJ_IDWT53_V_COLS * i + 4 * k, dc_##k); \
        /* tmp[i + 1] = s1 + ((dn + dc) >> 1); */ \
        STORE(tmp + OPJ_IDWT53_V_COLS * (i + 1) + 4 * k, \
              ADD(s1_##k, SAR(ADD(dn, dc_##k), 1))); \
        dc_##k = dn; \
        s1_##k = s2; \
    } while (0)

    for (i = 1, j = 1; i < (len - 2 - !(len & 1)); i += 2, j++) {
        OPJ_IDWT53_CAS1_STEP(0);
        OPJ_IDWT53_CAS1_STEP(1);
        OPJ_IDWT53_CAS1_STEP(2);
        OPJ_IDWT53_CAS1_STEP(3);
    }
#undef OPJ_IDWT53_CAS1_STEP

    for (c = 0; c < 4; c++) {
        const VREG s1 = c == 0 ? s1_0 : c == 1 ? s1_1 : c == 2 ? s1_2 : s1_3;
        const VREG dc = c == 0 ? dc_0 : c == 1 ? dc_1 : c == 2 ? dc_2 : dc_3;
        STORE(tmp + OPJ_IDWT53_V_COLS * i + 4 * c, dc);
        if (!(len & 1)) {
            /*dn = in_odd[(len / 2 - 1) * stride] - ((s1 + 1) >> 1); */
            const VREG dn = SUB(LOADU(in_odd + (OPJ_SIZE_T)(len / 2 - 1) * stride +
                                      4 * c),
                                SAR(ADD3(s1, s1, two), 2));
            /* tmp[len - 2] = s1 + ((dn + dc) >> 1); */
            STORE(tmp + OPJ_IDWT53_V_COLS * (len - 2) + 4 * c,
                  ADD(s1, SAR(ADD(dn, dc), 1)));
            STORE(tmp + OPJ_IDWT53_V_COLS * (len - 1) + 4 * c, dn);
        } else {
            STORE(tmp + OPJ_IDWT53_V_COLS * (len - 1) + 4 * c, ADD(s1, dc));
        }
    }

    opj_idwt53_v_final_memcpy_16cols(tiledp_col, tmp, len, stride);
}
#endif /* OPJ_IDWT53_V_16COLS_SSE2 */

#undef VREG
#undef LOAD_CST
#undef LOADU
#undef LOAD
#undef STORE
#undef STOREU
#undef ADD
#undef ADD3
#undef SUB
#undef SAR

#endif /* (defined(__SSE2__) || defined(__AVX2__)) && !defined(STANDARD_SLOW_VERSION) */

#if !defined(STANDARD_SLOW_VERSION)
/** Vertical inverse 5x3 wavelet transform for one column, when top-most
 * pixel is on even coordinate */
static void opj_idwt3_v_cas0(OPJ_INT32* tmp,
                             const OPJ_INT32 sn,
                             const OPJ_INT32 len,
                             OPJ_INT32* tiledp_col,
                             const OPJ_SIZE_T stride)
{
    OPJ_INT32 i, j;
    OPJ_INT32 d1c, d1n, s1n, s0c, s0n;

    assert(len > 1);

    /* Performs lifting in one single iteration. Saves memory */
    /* accesses and explicit interleaving. */

    s1n = tiledp_col[0];
    d1n = tiledp_col[(OPJ_SIZE_T)sn * stride];
    s0n = s1n - ((d1n + 1) >> 1);

    for (i = 0, j = 0; i < (len - 3); i += 2, j++) {
        d1c = d1n;
        s0c = s0n;

        s1n = tiledp_col[(OPJ_SIZE_T)(j + 1) * stride];
        d1n = tiledp_col[(OPJ_SIZE_T)(sn + j + 1) * stride];

        s0n = opj_int_sub_no_overflow(s1n,
                                      opj_int_add_no_overflow(opj_int_add_no_overflow(d1c, d1n), 2) >> 2);

        tmp[i  ] = s0c;
        tmp[i + 1] = opj_int_add_no_overflow(d1c, opj_int_add_no_overflow(s0c,
                                             s0n) >> 1);
    }

    tmp[i] = s0n;

    if (len & 1) {
        tmp[len - 1] =
            tiledp_col[(OPJ_SIZE_T)((len - 1) / 2) * stride] -
            ((d1n + 1) >> 1);
        tmp[len - 2] = d1n + ((s0n + tmp[len - 1]) >> 1);
    } else {
        tmp[len - 1] = d1n + s0n;
    }

    for (i = 0; i < len; ++i) {
        tiledp_col[(OPJ_SIZE_T)i * stride] = tmp[i];
    }
}


/** Vertical inverse 5x3 wavelet transform for one column, when top-most
 * pixel is on odd coordinate */
static void opj_idwt3_v_cas1(OPJ_INT32* tmp,
                             const OPJ_INT32 sn,
                             const OPJ_INT32 len,
                             OPJ_INT32* tiledp_col,
                             const OPJ_SIZE_T stride)
{
    OPJ_INT32 i, j;
    OPJ_INT32 s1, s2, dc, dn;
    const OPJ_INT32* in_even = &tiledp_col[(OPJ_SIZE_T)sn * stride];
    const OPJ_INT32* in_odd = &tiledp_col[0];

    assert(len > 2);

    /* Performs lifting in one single iteration. Saves memory */
    /* accesses and explicit interleaving. */

    s1 = in_even[stride];
    dc = in_odd[0] - ((in_even[0] + s1 + 2) >> 2);
    tmp[0] = in_even[0] + dc;
    for (i = 1, j = 1; i < (len - 2 - !(len & 1)); i += 2, j++) {

        s2 = in_even[(OPJ_SIZE_T)(j + 1) * stride];

        dn = in_odd[(OPJ_SIZE_T)j * stride] - ((s1 + s2 + 2) >> 2);
        tmp[i  ] = dc;
        tmp[i + 1] = s1 + ((dn + dc) >> 1);

        dc = dn;
        s1 = s2;
    }
    tmp[i] = dc;
    if (!(len & 1)) {
        dn = in_odd[(OPJ_SIZE_T)(len / 2 - 1) * stride] - ((s1 + 1) >> 1);
        tmp[len - 2] = s1 + ((dn + dc) >> 1);
        tmp[len - 1] = dn;
    } else {
        tmp[len - 1] = s1 + dc;
    }

    for (i = 0; i < len; ++i) {
        tiledp_col[(OPJ_SIZE_T)i * stride] = tmp[i];
    }
}
#endif /* !defined(STANDARD_SLOW_VERSION) */

/* <summary>                            */
/* Inverse vertical 5-3 wavelet transform in 1-D for several columns. */
/* </summary>                           */
/* Performs interleave, inverse wavelet transform and copy back to buffer */
static void opj_idwt53_v(const opj_dwt_t *dwt,
                         OPJ_INT32* tiledp_col,
                         OPJ_SIZE_T stride,
                         OPJ_INT32 nb_cols)
{
#ifdef STANDARD_SLOW_VERSION
    /* For documentation purpose */
    OPJ_INT32 k, c;
    for (c = 0; c < nb_cols; c ++) {
        opj_dwt_interleave_v(dwt, tiledp_col + c, stride);
        opj_dwt_decode_1(dwt);
        for (k = 0; k < dwt->sn + dwt->dn; ++k) {
            tiledp_col[c + k * stride] = dwt->mem[k];
        }
    }
#else
    const OPJ_INT32 sn = dwt->sn;
    const OPJ_INT32 len = sn + dwt->dn;
    if (dwt->cas == 0) {
        /* If len == 1, unmodified value */

#ifdef OPJ_IDWT53_V_16COLS_SSE2
        if (len > 1 && nb_cols == OPJ_IDWT53_V_COLS) {
            opj_idwt53_v_cas0_16cols_SSE2(dwt->mem, sn, len, tiledp_col, stride);
            return;
        }
#endif
#if (defined(__SSE2__) || defined(__AVX2__))
        if (len > 1 && nb_cols == PARALLEL_COLS_53) {
            /* Same as below general case, except that thanks to SSE2/AVX2 */
            /* we can efficiently process 8/16 columns in parallel */
            opj_idwt53_v_cas0_mcols_SSE2_OR_AVX2(dwt->mem, sn, len, tiledp_col, stride);
            return;
        }
#endif
        if (len > 1) {
            OPJ_INT32 c;
            for (c = 0; c < nb_cols; c++, tiledp_col++) {
                opj_idwt3_v_cas0(dwt->mem, sn, len, tiledp_col, stride);
            }
            return;
        }
    } else {
        if (len == 1) {
            OPJ_INT32 c;
            for (c = 0; c < nb_cols; c++, tiledp_col++) {
                tiledp_col[0] /= 2;
            }
            return;
        }

        if (len == 2) {
            OPJ_INT32 c;
            OPJ_INT32* out = dwt->mem;
            for (c = 0; c < nb_cols; c++, tiledp_col++) {
                OPJ_INT32 i;
                const OPJ_INT32* in_even = &tiledp_col[(OPJ_SIZE_T)sn * stride];
                const OPJ_INT32* in_odd = &tiledp_col[0];

                out[1] = in_odd[0] - ((in_even[0] + 1) >> 1);
                out[0] = in_even[0] + out[1];

                for (i = 0; i < len; ++i) {
                    tiledp_col[(OPJ_SIZE_T)i * stride] = out[i];
                }
            }

            return;
        }

#ifdef OPJ_IDWT53_V_16COLS_SSE2
        if (len > 2 && nb_cols == OPJ_IDWT53_V_COLS) {
            opj_idwt53_v_cas1_16cols_SSE2(dwt->mem, sn, len, tiledp_col, stride);
            return;
        }
#endif
#if (defined(__SSE2__) || defined(__AVX2__))
        if (len > 2 && nb_cols == PARALLEL_COLS_53) {
            /* Same as below general case, except that thanks to SSE2/AVX2 */
            /* we can efficiently process 8/16 columns in parallel */
            opj_idwt53_v_cas1_mcols_SSE2_OR_AVX2(dwt->mem, sn, len, tiledp_col, stride);
            return;
        }
#endif
        if (len > 2) {
            OPJ_INT32 c;
            for (c = 0; c < nb_cols; c++, tiledp_col++) {
                opj_idwt3_v_cas1(dwt->mem, sn, len, tiledp_col, stride);
            }
            return;
        }
    }
#endif
}

#if 0
static void opj_dwt_encode_step1(OPJ_FLOAT32* fw,
                                 OPJ_UINT32 end,
                                 const OPJ_FLOAT32 c)
{
    OPJ_UINT32 i = 0;
    for (; i < end; ++i) {
        fw[0] *= c;
        fw += 2;
    }
}
#else
static void opj_dwt_encode_step1_combined(OPJ_FLOAT32* fw,
        OPJ_UINT32 iters_c1,
        OPJ_UINT32 iters_c2,
        const OPJ_FLOAT32 c1,
        const OPJ_FLOAT32 c2)
{
    OPJ_UINT32 i = 0;
    const OPJ_UINT32 iters_common =  opj_uint_min(iters_c1, iters_c2);
    assert((((OPJ_SIZE_T)fw) & 0xf) == 0);
    assert(opj_int_abs((OPJ_INT32)iters_c1 - (OPJ_INT32)iters_c2) <= 1);
    for (; i + 3 < iters_common; i += 4) {
#ifdef __SSE__
        const __m128 vcst = _mm_set_ps(c2, c1, c2, c1);
        *(__m128*)fw = _mm_mul_ps(*(__m128*)fw, vcst);
        *(__m128*)(fw + 4) = _mm_mul_ps(*(__m128*)(fw + 4), vcst);
#else
        fw[0] *= c1;
        fw[1] *= c2;
        fw[2] *= c1;
        fw[3] *= c2;
        fw[4] *= c1;
        fw[5] *= c2;
        fw[6] *= c1;
        fw[7] *= c2;
#endif
        fw += 8;
    }
    for (; i < iters_common; i++) {
        fw[0] *= c1;
        fw[1] *= c2;
        fw += 2;
    }
    if (i < iters_c1) {
        fw[0] *= c1;
    } else if (i < iters_c2) {
        fw[1] *= c2;
    }
}

#endif

static void opj_dwt_encode_step2(OPJ_FLOAT32* fl, OPJ_FLOAT32* fw,
                                 OPJ_UINT32 end,
                                 OPJ_UINT32 m,
                                 OPJ_FLOAT32 c)
{
    OPJ_UINT32 i;
    OPJ_UINT32 imax = opj_uint_min(end, m);
    if (imax > 0) {
        fw[-1] += (fl[0] + fw[0]) * c;
        fw += 2;
        i = 1;
        for (; i + 3 < imax; i += 4) {
            fw[-1] += (fw[-2] + fw[0]) * c;
            fw[1] += (fw[0] + fw[2]) * c;
            fw[3] += (fw[2] + fw[4]) * c;
            fw[5] += (fw[4] + fw[6]) * c;
            fw += 8;
        }
        for (; i < imax; ++i) {
            fw[-1] += (fw[-2] + fw[0]) * c;
            fw += 2;
        }
    }
    if (m < end) {
        assert(m + 1 == end);
        fw[-1] += (2 * fw[-2]) * c;
    }
}

static void opj_dwt_encode_1_real(void *aIn, OPJ_INT32 dn, OPJ_INT32 sn,
                                  OPJ_INT32 cas)
{
    OPJ_FLOAT32* w = (OPJ_FLOAT32*)aIn;
    OPJ_INT32 a, b;
    assert(dn + sn > 1);
    if (cas == 0) {
        a = 0;
        b = 1;
    } else {
        a = 1;
        b = 0;
    }
    opj_dwt_encode_step2(w + a, w + b + 1,
                         (OPJ_UINT32)dn,
                         (OPJ_UINT32)opj_int_min(dn, sn - b),
                         opj_dwt_alpha);
    opj_dwt_encode_step2(w + b, w + a + 1,
                         (OPJ_UINT32)sn,
                         (OPJ_UINT32)opj_int_min(sn, dn - a),
                         opj_dwt_beta);
    opj_dwt_encode_step2(w + a, w + b + 1,
                         (OPJ_UINT32)dn,
                         (OPJ_UINT32)opj_int_min(dn, sn - b),
                         opj_dwt_gamma);
    opj_dwt_encode_step2(w + b, w + a + 1,
                         (OPJ_UINT32)sn,
                         (OPJ_UINT32)opj_int_min(sn, dn - a),
                         opj_dwt_delta);
#if 0
    opj_dwt_encode_step1(w + b, (OPJ_UINT32)dn,
                         opj_K);
    opj_dwt_encode_step1(w + a, (OPJ_UINT32)sn,
                         opj_invK);
#else
    if (a == 0) {
        opj_dwt_encode_step1_combined(w,
                                      (OPJ_UINT32)sn,
                                      (OPJ_UINT32)dn,
                                      opj_invK,
                                      opj_K);
    } else {
        opj_dwt_encode_step1_combined(w,
                                      (OPJ_UINT32)dn,
                                      (OPJ_UINT32)sn,
                                      opj_K,
                                      opj_invK);
    }
#endif
}

static void opj_dwt_encode_stepsize(OPJ_INT32 stepsize, OPJ_INT32 numbps,
                                    opj_stepsize_t *bandno_stepsize)
{
    OPJ_INT32 p, n;
    p = opj_int_floorlog2(stepsize) - 13;
    n = 11 - opj_int_floorlog2(stepsize);
    bandno_stepsize->mant = (n < 0 ? stepsize >> -n : stepsize << n) & 0x7ff;
    bandno_stepsize->expn = numbps - p;
}

/*
==========================================================
   DWT interface
==========================================================
*/

/** Process one line for the horizontal pass of the 5x3 forward transform */
static
void opj_dwt_encode_and_deinterleave_h_one_row(void* rowIn,
        void* tmpIn,
        OPJ_UINT32 width,
        OPJ_BOOL even)
{
    OPJ_INT32* OPJ_RESTRICT row = (OPJ_INT32*)rowIn;
    OPJ_INT32* OPJ_RESTRICT tmp = (OPJ_INT32*)tmpIn;
    const OPJ_INT32 sn = (OPJ_INT32)((width + (even ? 1 : 0)) >> 1);
    const OPJ_INT32 dn = (OPJ_INT32)(width - (OPJ_UINT32)sn);

    if (even) {
        if (width > 1) {
            OPJ_INT32 i;
            for (i = 0; i < sn - 1; i++) {
                tmp[sn + i] = row[2 * i + 1] - ((row[(i) * 2] + row[(i + 1) * 2]) >> 1);
            }
            if ((width % 2) == 0) {
                tmp[sn + i] = row[2 * i + 1] - row[(i) * 2];
            }
            row[0] += (tmp[sn] + tmp[sn] + 2) >> 2;
            for (i = 1; i < dn; i++) {
                row[i] = row[2 * i] + ((tmp[sn + (i - 1)] + tmp[sn + i] + 2) >> 2);
            }
            if ((width % 2) == 1) {
                row[i] = row[2 * i] + ((tmp[sn + (i - 1)] + tmp[sn + (i - 1)] + 2) >> 2);
            }
            memcpy(row + sn, tmp + sn, (OPJ_SIZE_T)dn * sizeof(OPJ_INT32));
        }
    } else {
        if (width == 1) {
            row[0] *= 2;
        } else {
            OPJ_INT32 i;
            tmp[sn + 0] = row[0] - row[1];
            for (i = 1; i < sn; i++) {
                tmp[sn + i] = row[2 * i] - ((row[2 * i + 1] + row[2 * (i - 1) + 1]) >> 1);
            }
            if ((width % 2) == 1) {
                tmp[sn + i] = row[2 * i] - row[2 * (i - 1) + 1];
            }

            for (i = 0; i < dn - 1; i++) {
                row[i] = row[2 * i + 1] + ((tmp[sn + i] + tmp[sn + i + 1] + 2) >> 2);
            }
            if ((width % 2) == 0) {
                row[i] = row[2 * i + 1] + ((tmp[sn + i] + tmp[sn + i] + 2) >> 2);
            }
            memcpy(row + sn, tmp + sn, (OPJ_SIZE_T)dn * sizeof(OPJ_INT32));
        }
    }
}

/** Process one line for the horizontal pass of the 9x7 forward transform */
static
void opj_dwt_encode_and_deinterleave_h_one_row_real(void* rowIn,
        void* tmpIn,
        OPJ_UINT32 width,
        OPJ_BOOL even)
{
    OPJ_FLOAT32* OPJ_RESTRICT row = (OPJ_FLOAT32*)rowIn;
    OPJ_FLOAT32* OPJ_RESTRICT tmp = (OPJ_FLOAT32*)tmpIn;
    const OPJ_INT32 sn = (OPJ_INT32)((width + (even ? 1 : 0)) >> 1);
    const OPJ_INT32 dn = (OPJ_INT32)(width - (OPJ_UINT32)sn);
    if (width == 1) {
        return;
    }
    memcpy(tmp, row, width * sizeof(OPJ_FLOAT32));
    opj_dwt_encode_1_real(tmp, dn, sn, even ? 0 : 1);
    opj_dwt_deinterleave_h((OPJ_INT32 * OPJ_RESTRICT)tmp,
                           (OPJ_INT32 * OPJ_RESTRICT)row,
                           dn, sn, even ? 0 : 1);
}

typedef struct {
    opj_dwt_t h;
    OPJ_UINT32 rw; /* Width of the resolution to process */
    OPJ_UINT32 w; /* Width of tiledp */
    OPJ_INT32 * OPJ_RESTRICT tiledp;
    OPJ_UINT32 min_j;
    OPJ_UINT32 max_j;
    opj_encode_and_deinterleave_h_one_row_fnptr_type p_function;
} opj_dwt_encode_h_job_t;

static void opj_dwt_encode_h_func(void* user_data, opj_tls_t* tls)
{
    OPJ_UINT32 j;
    opj_dwt_encode_h_job_t* job;
    (void)tls;

    job = (opj_dwt_encode_h_job_t*)user_data;
    for (j = job->min_j; j < job->max_j; j++) {
        OPJ_INT32* OPJ_RESTRICT aj = job->tiledp + j * job->w;
        (*job->p_function)(aj, job->h.mem, job->rw,
                           job->h.cas == 0 ? OPJ_TRUE : OPJ_FALSE);
    }

    opj_aligned_free(job->h.mem);
    opj_free(job);
}

typedef struct {
    opj_dwt_t v;
    OPJ_UINT32 rh;
    OPJ_UINT32 w;
    OPJ_INT32 * OPJ_RESTRICT tiledp;
    OPJ_UINT32 min_j;
    OPJ_UINT32 max_j;
    opj_encode_and_deinterleave_v_fnptr_type p_encode_and_deinterleave_v;
} opj_dwt_encode_v_job_t;

static void opj_dwt_encode_v_func(void* user_data, opj_tls_t* tls)
{
    OPJ_UINT32 j;
    opj_dwt_encode_v_job_t* job;
    (void)tls;

    job = (opj_dwt_encode_v_job_t*)user_data;
    for (j = job->min_j; j + NB_ELTS_V8 - 1 < job->max_j; j += NB_ELTS_V8) {
        (*job->p_encode_and_deinterleave_v)(job->tiledp + j,
                                            job->v.mem,
                                            job->rh,
                                            job->v.cas == 0,
                                            job->w,
                                            NB_ELTS_V8);
    }
    if (j < job->max_j) {
        (*job->p_encode_and_deinterleave_v)(job->tiledp + j,
                                            job->v.mem,
                                            job->rh,
                                            job->v.cas == 0,
                                            job->w,
                                            job->max_j - j);
    }

    opj_aligned_free(job->v.mem);
    opj_free(job);
}

/** Fetch up to cols <= NB_ELTS_V8 for each line, and put them in tmpOut */
/* that has a NB_ELTS_V8 interleave factor. */
static void opj_dwt_fetch_cols_vertical_pass(const void *arrayIn,
        void *tmpOut,
        OPJ_UINT32 height,
        OPJ_UINT32 stride_width,
        OPJ_UINT32 cols)
{
    const OPJ_INT32* OPJ_RESTRICT array = (const OPJ_INT32 * OPJ_RESTRICT)arrayIn;
    OPJ_INT32* OPJ_RESTRICT tmp = (OPJ_INT32 * OPJ_RESTRICT)tmpOut;
    if (cols == NB_ELTS_V8) {
        OPJ_UINT32 k;
        for (k = 0; k < height; ++k) {
            memcpy(tmp + NB_ELTS_V8 * k,
                   array + k * stride_width,
                   NB_ELTS_V8 * sizeof(OPJ_INT32));
        }
    } else {
        OPJ_UINT32 k;
        for (k = 0; k < height; ++k) {
            OPJ_UINT32 c;
            for (c = 0; c < cols; c++) {
                tmp[NB_ELTS_V8 * k + c] = array[c + k * stride_width];
            }
            for (; c < NB_ELTS_V8; c++) {
                tmp[NB_ELTS_V8 * k + c] = 0;
            }
        }
    }
}

/* Deinterleave result of forward transform, where cols <= NB_ELTS_V8 */
/* and src contains NB_ELTS_V8 consecutive values for up to NB_ELTS_V8 */
/* columns. */
static INLINE void opj_dwt_deinterleave_v_cols(
    const OPJ_INT32 * OPJ_RESTRICT src,
    OPJ_INT32 * OPJ_RESTRICT dst,
    OPJ_INT32 dn,
    OPJ_INT32 sn,
    OPJ_UINT32 stride_width,
    OPJ_INT32 cas,
    OPJ_UINT32 cols)
{
    OPJ_INT32 k;
    OPJ_INT32 i = sn;
    OPJ_INT32 * OPJ_RESTRICT l_dest = dst;
    const OPJ_INT32 * OPJ_RESTRICT l_src = src + cas * NB_ELTS_V8;
    OPJ_UINT32 c;

    for (k = 0; k < 2; k++) {
        while (i--) {
            if (cols == NB_ELTS_V8) {
                memcpy(l_dest, l_src, NB_ELTS_V8 * sizeof(OPJ_INT32));
            } else {
                c = 0;
                switch (cols) {
                case 7:
                    l_dest[c] = l_src[c];
                    c++; /* fallthru */
                case 6:
                    l_dest[c] = l_src[c];
                    c++; /* fallthru */
                case 5:
                    l_dest[c] = l_src[c];
                    c++; /* fallthru */
                case 4:
                    l_dest[c] = l_src[c];
                    c++; /* fallthru */
                case 3:
                    l_dest[c] = l_src[c];
                    c++; /* fallthru */
                case 2:
                    l_dest[c] = l_src[c];
                    c++; /* fallthru */
                default:
                    l_dest[c] = l_src[c];
                    break;
                }
            }
            l_dest += stride_width;
            l_src += 2 * NB_ELTS_V8;
        }

        l_dest = dst + (OPJ_SIZE_T)sn * (OPJ_SIZE_T)stride_width;
        l_src = src + (1 - cas) * NB_ELTS_V8;
        i = dn;
    }
}


/* Forward 5-3 transform, for the vertical pass, processing cols columns */
/* where cols <= NB_ELTS_V8 */
static void opj_dwt_encode_and_deinterleave_v(
    void *arrayIn,
    void *tmpIn,
    OPJ_UINT32 height,
    OPJ_BOOL even,
    OPJ_UINT32 stride_width,
    OPJ_UINT32 cols)
{
    OPJ_INT32* OPJ_RESTRICT array = (OPJ_INT32 * OPJ_RESTRICT)arrayIn;
    OPJ_INT32* OPJ_RESTRICT tmp = (OPJ_INT32 * OPJ_RESTRICT)tmpIn;
    const OPJ_UINT32 sn = (height + (even ? 1 : 0)) >> 1;
    const OPJ_UINT32 dn = height - sn;

    opj_dwt_fetch_cols_vertical_pass(arrayIn, tmpIn, height, stride_width, cols);

#define OPJ_Sc(i) tmp[(i)*2* NB_ELTS_V8 + c]
#define OPJ_Dc(i) tmp[((1+(i)*2))* NB_ELTS_V8 + c]

#ifdef __SSE2__
    if (height == 1) {
        if (!even) {
            OPJ_UINT32 c;
            for (c = 0; c < NB_ELTS_V8; c++) {
                tmp[c] *= 2;
            }
        }
    } else if (even) {
        OPJ_UINT32 c;
        OPJ_UINT32 i;
        i = 0;
        if (i + 1 < sn) {
            __m128i xmm_Si_0 = *(const __m128i*)(tmp + 4 * 0);
            __m128i xmm_Si_1 = *(const __m128i*)(tmp + 4 * 1);
            for (; i + 1 < sn; i++) {
                __m128i xmm_Sip1_0 = *(const __m128i*)(tmp +
                                                       (i + 1) * 2 * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Sip1_1 = *(const __m128i*)(tmp +
                                                       (i + 1) * 2 * NB_ELTS_V8 + 4 * 1);
                __m128i xmm_Di_0 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Di_1 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 1);
                xmm_Di_0 = _mm_sub_epi32(xmm_Di_0,
                                         _mm_srai_epi32(_mm_add_epi32(xmm_Si_0, xmm_Sip1_0), 1));
                xmm_Di_1 = _mm_sub_epi32(xmm_Di_1,
                                         _mm_srai_epi32(_mm_add_epi32(xmm_Si_1, xmm_Sip1_1), 1));
                *(__m128i*)(tmp + (1 + i * 2) * NB_ELTS_V8 + 4 * 0) =  xmm_Di_0;
                *(__m128i*)(tmp + (1 + i * 2) * NB_ELTS_V8 + 4 * 1) =  xmm_Di_1;
                xmm_Si_0 = xmm_Sip1_0;
                xmm_Si_1 = xmm_Sip1_1;
            }
        }
        if (((height) % 2) == 0) {
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Dc(i) -= OPJ_Sc(i);
            }
        }
        for (c = 0; c < NB_ELTS_V8; c++) {
            OPJ_Sc(0) += (OPJ_Dc(0) + OPJ_Dc(0) + 2) >> 2;
        }
        i = 1;
        if (i < dn) {
            __m128i xmm_Dim1_0 = *(const __m128i*)(tmp + (1 +
                                                   (i - 1) * 2) * NB_ELTS_V8 + 4 * 0);
            __m128i xmm_Dim1_1 = *(const __m128i*)(tmp + (1 +
                                                   (i - 1) * 2) * NB_ELTS_V8 + 4 * 1);
            const __m128i xmm_two = _mm_set1_epi32(2);
            for (; i < dn; i++) {
                __m128i xmm_Di_0 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Di_1 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 1);
                __m128i xmm_Si_0 = *(const __m128i*)(tmp +
                                                     (i * 2) * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Si_1 = *(const __m128i*)(tmp +
                                                     (i * 2) * NB_ELTS_V8 + 4 * 1);
                xmm_Si_0 = _mm_add_epi32(xmm_Si_0,
                                         _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(xmm_Dim1_0, xmm_Di_0), xmm_two), 2));
                xmm_Si_1 = _mm_add_epi32(xmm_Si_1,
                                         _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(xmm_Dim1_1, xmm_Di_1), xmm_two), 2));
                *(__m128i*)(tmp + (i * 2) * NB_ELTS_V8 + 4 * 0) = xmm_Si_0;
                *(__m128i*)(tmp + (i * 2) * NB_ELTS_V8 + 4 * 1) = xmm_Si_1;
                xmm_Dim1_0 = xmm_Di_0;
                xmm_Dim1_1 = xmm_Di_1;
            }
        }
        if (((height) % 2) == 1) {
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Sc(i) += (OPJ_Dc(i - 1) + OPJ_Dc(i - 1) + 2) >> 2;
            }
        }
    } else {
        OPJ_UINT32 c;
        OPJ_UINT32 i;
        for (c = 0; c < NB_ELTS_V8; c++) {
            OPJ_Sc(0) -= OPJ_Dc(0);
        }
        i = 1;
        if (i < sn) {
            __m128i xmm_Dim1_0 = *(const __m128i*)(tmp + (1 +
                                                   (i - 1) * 2) * NB_ELTS_V8 + 4 * 0);
            __m128i xmm_Dim1_1 = *(const __m128i*)(tmp + (1 +
                                                   (i - 1) * 2) * NB_ELTS_V8 + 4 * 1);
            for (; i < sn; i++) {
                __m128i xmm_Di_0 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Di_1 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 1);
                __m128i xmm_Si_0 = *(const __m128i*)(tmp +
                                                     (i * 2) * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Si_1 = *(const __m128i*)(tmp +
                                                     (i * 2) * NB_ELTS_V8 + 4 * 1);
                xmm_Si_0 = _mm_sub_epi32(xmm_Si_0,
                                         _mm_srai_epi32(_mm_add_epi32(xmm_Di_0, xmm_Dim1_0), 1));
                xmm_Si_1 = _mm_sub_epi32(xmm_Si_1,
                                         _mm_srai_epi32(_mm_add_epi32(xmm_Di_1, xmm_Dim1_1), 1));
                *(__m128i*)(tmp + (i * 2) * NB_ELTS_V8 + 4 * 0) = xmm_Si_0;
                *(__m128i*)(tmp + (i * 2) * NB_ELTS_V8 + 4 * 1) = xmm_Si_1;
                xmm_Dim1_0 = xmm_Di_0;
                xmm_Dim1_1 = xmm_Di_1;
            }
        }
        if (((height) % 2) == 1) {
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Sc(i) -= OPJ_Dc(i - 1);
            }
        }
        i = 0;
        if (i + 1 < dn) {
            __m128i xmm_Si_0 = *((const __m128i*)(tmp + 4 * 0));
            __m128i xmm_Si_1 = *((const __m128i*)(tmp + 4 * 1));
            const __m128i xmm_two = _mm_set1_epi32(2);
            for (; i + 1 < dn; i++) {
                __m128i xmm_Sip1_0 = *(const __m128i*)(tmp +
                                                       (i + 1) * 2 * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Sip1_1 = *(const __m128i*)(tmp +
                                                       (i + 1) * 2 * NB_ELTS_V8 + 4 * 1);
                __m128i xmm_Di_0 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 0);
                __m128i xmm_Di_1 = *(const __m128i*)(tmp +
                                                     (1 + i * 2) * NB_ELTS_V8 + 4 * 1);
                xmm_Di_0 = _mm_add_epi32(xmm_Di_0,
                                         _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(xmm_Si_0, xmm_Sip1_0), xmm_two), 2));
                xmm_Di_1 = _mm_add_epi32(xmm_Di_1,
                                         _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(xmm_Si_1, xmm_Sip1_1), xmm_two), 2));
                *(__m128i*)(tmp + (1 + i * 2) * NB_ELTS_V8 + 4 * 0) = xmm_Di_0;
                *(__m128i*)(tmp + (1 + i * 2) * NB_ELTS_V8 + 4 * 1) = xmm_Di_1;
                xmm_Si_0 = xmm_Sip1_0;
                xmm_Si_1 = xmm_Sip1_1;
            }
        }
        if (((height) % 2) == 0) {
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Dc(i) += (OPJ_Sc(i) + OPJ_Sc(i) + 2) >> 2;
            }
        }
    }
#else
    if (even) {
        OPJ_UINT32 c;
        if (height > 1) {
            OPJ_UINT32 i;
            for (i = 0; i + 1 < sn; i++) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Dc(i) -= (OPJ_Sc(i) + OPJ_Sc(i + 1)) >> 1;
                }
            }
            if (((height) % 2) == 0) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Dc(i) -= OPJ_Sc(i);
                }
            }
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Sc(0) += (OPJ_Dc(0) + OPJ_Dc(0) + 2) >> 2;
            }
            for (i = 1; i < dn; i++) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Sc(i) += (OPJ_Dc(i - 1) + OPJ_Dc(i) + 2) >> 2;
                }
            }
            if (((height) % 2) == 1) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Sc(i) += (OPJ_Dc(i - 1) + OPJ_Dc(i - 1) + 2) >> 2;
                }
            }
        }
    } else {
        OPJ_UINT32 c;
        if (height == 1) {
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Sc(0) *= 2;
            }
        } else {
            OPJ_UINT32 i;
            for (c = 0; c < NB_ELTS_V8; c++) {
                OPJ_Sc(0) -= OPJ_Dc(0);
            }
            for (i = 1; i < sn; i++) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Sc(i) -= (OPJ_Dc(i) + OPJ_Dc(i - 1)) >> 1;
                }
            }
            if (((height) % 2) == 1) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Sc(i) -= OPJ_Dc(i - 1);
                }
            }
            for (i = 0; i + 1 < dn; i++) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Dc(i) += (OPJ_Sc(i) + OPJ_Sc(i + 1) + 2) >> 2;
                }
            }
            if (((height) % 2) == 0) {
                for (c = 0; c < NB_ELTS_V8; c++) {
                    OPJ_Dc(i) += (OPJ_Sc(i) + OPJ_Sc(i) + 2) >> 2;
                }
            }
        }
    }
#endif

    if (cols == NB_ELTS_V8) {
        opj_dwt_deinterleave_v_cols(tmp, array, (OPJ_INT32)dn, (OPJ_INT32)sn,
                                    stride_width, even ? 0 : 1, NB_ELTS_V8);
    } else {
        opj_dwt_deinterleave_v_cols(tmp, array, (OPJ_INT32)dn, (OPJ_INT32)sn,
                                    stride_width, even ? 0 : 1, cols);
    }
}

static void opj_v8dwt_encode_step1(OPJ_FLOAT32* fw,
                                   OPJ_UINT32 end,
                                   const OPJ_FLOAT32 cst)
{
    OPJ_UINT32 i;
#ifdef __SSE__
    __m128* vw = (__m128*) fw;
    const __m128 vcst = _mm_set1_ps(cst);
    for (i = 0; i < end; ++i) {
        vw[0] = _mm_mul_ps(vw[0], vcst);
        vw[1] = _mm_mul_ps(vw[1], vcst);
        vw += 2 * (NB_ELTS_V8 * sizeof(OPJ_FLOAT32) / sizeof(__m128));
    }
#else
    OPJ_UINT32 c;
    for (i = 0; i < end; ++i) {
        for (c = 0; c < NB_ELTS_V8; c++) {
            fw[i * 2 * NB_ELTS_V8 + c] *= cst;
        }
    }
#endif
}

static void opj_v8dwt_encode_step2(OPJ_FLOAT32* fl, OPJ_FLOAT32* fw,
                                   OPJ_UINT32 end,
                                   OPJ_UINT32 m,
                                   OPJ_FLOAT32 cst)
{
    OPJ_UINT32 i;
    OPJ_UINT32 imax = opj_uint_min(end, m);
#ifdef __SSE__
    __m128* vw = (__m128*) fw;
    __m128 vcst = _mm_set1_ps(cst);
    if (imax > 0) {
        __m128* vl = (__m128*) fl;
        vw[-2] = _mm_add_ps(vw[-2], _mm_mul_ps(_mm_add_ps(vl[0], vw[0]), vcst));
        vw[-1] = _mm_add_ps(vw[-1], _mm_mul_ps(_mm_add_ps(vl[1], vw[1]), vcst));
        vw += 2 * (NB_ELTS_V8 * sizeof(OPJ_FLOAT32) / sizeof(__m128));
        i = 1;

        for (; i < imax; ++i) {
            vw[-2] = _mm_add_ps(vw[-2], _mm_mul_ps(_mm_add_ps(vw[-4], vw[0]), vcst));
            vw[-1] = _mm_add_ps(vw[-1], _mm_mul_ps(_mm_add_ps(vw[-3], vw[1]), vcst));
            vw += 2 * (NB_ELTS_V8 * sizeof(OPJ_FLOAT32) / sizeof(__m128));
        }
    }
    if (m < end) {
        assert(m + 1 == end);
        vcst = _mm_add_ps(vcst, vcst);
        vw[-2] = _mm_add_ps(vw[-2], _mm_mul_ps(vw[-4], vcst));
        vw[-1] = _mm_add_ps(vw[-1], _mm_mul_ps(vw[-3], vcst));
    }
#else
    OPJ_INT32 c;
    if (imax > 0) {
        for (c = 0; c < NB_ELTS_V8; c++) {
            fw[-1 * NB_ELTS_V8 + c] += (fl[0 * NB_ELTS_V8 + c] + fw[0 * NB_ELTS_V8 + c]) *
                                       cst;
        }
        fw += 2 * NB_ELTS_V8;
        i = 1;
        for (; i < imax; ++i) {
            for (c = 0; c < NB_ELTS_V8; c++) {
                fw[-1 * NB_ELTS_V8 + c] += (fw[-2 * NB_ELTS_V8 + c] + fw[0 * NB_ELTS_V8 + c]) *
                                           cst;
            }
            fw += 2 * NB_ELTS_V8;
        }
    }
    if (m < end) {
        assert(m + 1 == end);
        for (c = 0; c < NB_ELTS_V8; c++) {
            fw[-1 * NB_ELTS_V8 + c] += (2 * fw[-2 * NB_ELTS_V8 + c]) * cst;
        }
    }
#endif
}

/* Forward 9-7 transform, for the vertical pass, processing cols columns */
/* where cols <= NB_ELTS_V8 */
static void opj_dwt_encode_and_deinterleave_v_real(
    void *arrayIn,
    void *tmpIn,
    OPJ_UINT32 height,
    OPJ_BOOL even,
    OPJ_UINT32 stride_width,
    OPJ_UINT32 cols)
{
    OPJ_FLOAT32* OPJ_RESTRICT array = (OPJ_FLOAT32 * OPJ_RESTRICT)arrayIn;
    OPJ_FLOAT32* OPJ_RESTRICT tmp = (OPJ_FLOAT32 * OPJ_RESTRICT)tmpIn;
    const OPJ_INT32 sn = (OPJ_INT32)((height + (even ? 1 : 0)) >> 1);
    const OPJ_INT32 dn = (OPJ_INT32)(height - (OPJ_UINT32)sn);
    OPJ_INT32 a, b;

    if (height == 1) {
        return;
    }

    opj_dwt_fetch_cols_vertical_pass(arrayIn, tmpIn, height, stride_width, cols);

    if (even) {
        a = 0;
        b = 1;
    } else {
        a = 1;
        b = 0;
    }
    opj_v8dwt_encode_step2(tmp + a * NB_ELTS_V8,
                           tmp + (b + 1) * NB_ELTS_V8,
                           (OPJ_UINT32)dn,
                           (OPJ_UINT32)opj_int_min(dn, sn - b),
                           opj_dwt_alpha);
    opj_v8dwt_encode_step2(tmp + b * NB_ELTS_V8,
                           tmp + (a + 1) * NB_ELTS_V8,
                           (OPJ_UINT32)sn,
                           (OPJ_UINT32)opj_int_min(sn, dn - a),
                           opj_dwt_beta);
    opj_v8dwt_encode_step2(tmp + a * NB_ELTS_V8,
                           tmp + (b + 1) * NB_ELTS_V8,
                           (OPJ_UINT32)dn,
                           (OPJ_UINT32)opj_int_min(dn, sn - b),
                           opj_dwt_gamma);
    opj_v8dwt_encode_step2(tmp + b * NB_ELTS_V8,
                           tmp + (a + 1) * NB_ELTS_V8,
                           (OPJ_UINT32)sn,
                           (OPJ_UINT32)opj_int_min(sn, dn - a),
                           opj_dwt_delta);
    opj_v8dwt_encode_step1(tmp + b * NB_ELTS_V8, (OPJ_UINT32)dn,
                           opj_K);
    opj_v8dwt_encode_step1(tmp + a * NB_ELTS_V8, (OPJ_UINT32)sn,
                           opj_invK);


    if (cols == NB_ELTS_V8) {
        opj_dwt_deinterleave_v_cols((OPJ_INT32*)tmp,
                                    (OPJ_INT32*)array,
                                    (OPJ_INT32)dn, (OPJ_INT32)sn,
                                    stride_width, even ? 0 : 1, NB_ELTS_V8);
    } else {
        opj_dwt_deinterleave_v_cols((OPJ_INT32*)tmp,
                                    (OPJ_INT32*)array,
                                    (OPJ_INT32)dn, (OPJ_INT32)sn,
                                    stride_width, even ? 0 : 1, cols);
    }
}


/* <summary>                            */
/* Forward 5-3 wavelet transform in 2-D. */
/* </summary>                           */
static INLINE OPJ_BOOL opj_dwt_encode_procedure(opj_thread_pool_t* tp,
        opj_tcd_tilecomp_t * tilec,
        opj_encode_and_deinterleave_v_fnptr_type p_encode_and_deinterleave_v,
        opj_encode_and_deinterleave_h_one_row_fnptr_type
        p_encode_and_deinterleave_h_one_row)
{
    OPJ_INT32 i;
    OPJ_INT32 *bj = 00;
    OPJ_UINT32 w;
    OPJ_INT32 l;

    OPJ_SIZE_T l_data_size;

    opj_tcd_resolution_t * l_cur_res = 0;
    opj_tcd_resolution_t * l_last_res = 0;
    const int num_threads = opj_thread_pool_get_thread_count(tp);
    OPJ_INT32 * OPJ_RESTRICT tiledp = tilec->data;

    w = (OPJ_UINT32)(tilec->x1 - tilec->x0);
    l = (OPJ_INT32)tilec->numresolutions - 1;

    l_cur_res = tilec->resolutions + l;
    l_last_res = l_cur_res - 1;

    l_data_size = opj_dwt_max_resolution(tilec->resolutions, tilec->numresolutions);
    /* overflow check */
    if (l_data_size > (SIZE_MAX / (NB_ELTS_V8 * sizeof(OPJ_INT32)))) {
        /* FIXME event manager error callback */
        return OPJ_FALSE;
    }
    l_data_size *= NB_ELTS_V8 * sizeof(OPJ_INT32);
    bj = (OPJ_INT32*)opj_aligned_32_malloc(l_data_size);
    /* l_data_size is equal to 0 when numresolutions == 1 but bj is not used */
    /* in that case, so do not error out */
    if (l_data_size != 0 && ! bj) {
        return OPJ_FALSE;
    }
    i = l;

    while (i--) {
        OPJ_UINT32 j;
        OPJ_UINT32 rw;           /* width of the resolution level computed   */
        OPJ_UINT32 rh;           /* height of the resolution level computed  */
        OPJ_UINT32
        rw1;      /* width of the resolution level once lower than computed one                                       */
        OPJ_UINT32
        rh1;      /* height of the resolution level once lower than computed one                                      */
        OPJ_INT32 cas_col;  /* 0 = non inversion on horizontal filtering 1 = inversion between low-pass and high-pass filtering */
        OPJ_INT32 cas_row;  /* 0 = non inversion on vertical filtering 1 = inversion between low-pass and high-pass filtering   */
        OPJ_INT32 dn, sn;

        rw  = (OPJ_UINT32)(l_cur_res->x1 - l_cur_res->x0);
        rh  = (OPJ_UINT32)(l_cur_res->y1 - l_cur_res->y0);
        rw1 = (OPJ_UINT32)(l_last_res->x1 - l_last_res->x0);
        rh1 = (OPJ_UINT32)(l_last_res->y1 - l_last_res->y0);

        cas_row = l_cur_res->x0 & 1;
        cas_col = l_cur_res->y0 & 1;

        sn = (OPJ_INT32)rh1;
        dn = (OPJ_INT32)(rh - rh1);

        /* Perform vertical pass */
        if (num_threads <= 1 || rw < 2 * NB_ELTS_V8) {
            for (j = 0; j + NB_ELTS_V8 - 1 < rw; j += NB_ELTS_V8) {
                p_encode_and_deinterleave_v(tiledp + j,
                                            bj,
                                            rh,
                                            cas_col == 0,
                                            w,
                                            NB_ELTS_V8);
            }
            if (j < rw) {
                p_encode_and_deinterleave_v(tiledp + j,
                                            bj,
                                            rh,
                                            cas_col == 0,
                                            w,
                                            rw - j);
            }
        }  else {
            OPJ_UINT32 num_jobs = (OPJ_UINT32)num_threads;
            OPJ_UINT32 step_j;

            if (rw < num_jobs) {
                num_jobs = rw;
            }
            step_j = ((rw / num_jobs) / NB_ELTS_V8) * NB_ELTS_V8;

            for (j = 0; j < num_jobs; j++) {
                opj_dwt_encode_v_job_t* job;

                job = (opj_dwt_encode_v_job_t*) opj_malloc(sizeof(opj_dwt_encode_v_job_t));
                if (!job) {
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_aligned_free(bj);
                    return OPJ_FALSE;
                }
                job->v.mem = (OPJ_INT32*)opj_aligned_32_malloc(l_data_size);
                if (!job->v.mem) {
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_free(job);
                    opj_aligned_free(bj);
                    return OPJ_FALSE;
                }
                job->v.dn = dn;
                job->v.sn = sn;
                job->v.cas = cas_col;
                job->rh = rh;
                job->w = w;
                job->tiledp = tiledp;
                job->min_j = j * step_j;
                job->max_j = (j + 1 == num_jobs) ? rw : (j + 1) * step_j;
                job->p_encode_and_deinterleave_v = p_encode_and_deinterleave_v;
                opj_thread_pool_submit_job(tp, opj_dwt_encode_v_func, job);
            }
            opj_thread_pool_wait_completion(tp, 0);
        }

        sn = (OPJ_INT32)rw1;
        dn = (OPJ_INT32)(rw - rw1);

        /* Perform horizontal pass */
        if (num_threads <= 1 || rh <= 1) {
            for (j = 0; j < rh; j++) {
                OPJ_INT32* OPJ_RESTRICT aj = tiledp + j * w;
                (*p_encode_and_deinterleave_h_one_row)(aj, bj, rw,
                                                       cas_row == 0 ? OPJ_TRUE : OPJ_FALSE);
            }
        }  else {
            OPJ_UINT32 num_jobs = (OPJ_UINT32)num_threads;
            OPJ_UINT32 step_j;

            if (rh < num_jobs) {
                num_jobs = rh;
            }
            step_j = (rh / num_jobs);

            for (j = 0; j < num_jobs; j++) {
                opj_dwt_encode_h_job_t* job;

                job = (opj_dwt_encode_h_job_t*) opj_malloc(sizeof(opj_dwt_encode_h_job_t));
                if (!job) {
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_aligned_free(bj);
                    return OPJ_FALSE;
                }
                job->h.mem = (OPJ_INT32*)opj_aligned_32_malloc(l_data_size);
                if (!job->h.mem) {
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_free(job);
                    opj_aligned_free(bj);
                    return OPJ_FALSE;
                }
                job->h.dn = dn;
                job->h.sn = sn;
                job->h.cas = cas_row;
                job->rw = rw;
                job->w = w;
                job->tiledp = tiledp;
                job->min_j = j * step_j;
                job->max_j = (j + 1U) * step_j; /* this can overflow */
                if (j == (num_jobs - 1U)) {  /* this will take care of the overflow */
                    job->max_j = rh;
                }
                job->p_function = p_encode_and_deinterleave_h_one_row;
                opj_thread_pool_submit_job(tp, opj_dwt_encode_h_func, job);
            }
            opj_thread_pool_wait_completion(tp, 0);
        }

        l_cur_res = l_last_res;

        --l_last_res;
    }

    opj_aligned_free(bj);
    return OPJ_TRUE;
}

/* Forward 5-3 wavelet transform in 2-D. */
/* </summary>                           */
OPJ_BOOL opj_dwt_encode(opj_tcd_t *p_tcd,
                        opj_tcd_tilecomp_t * tilec)
{
    return opj_dwt_encode_procedure(p_tcd->thread_pool, tilec,
                                    opj_dwt_encode_and_deinterleave_v,
                                    opj_dwt_encode_and_deinterleave_h_one_row);
}

/* <summary>                            */
/* Inverse 5-3 wavelet transform in 2-D. */
/* </summary>                           */
OPJ_BOOL opj_dwt_decode(opj_tcd_t *p_tcd, opj_tcd_tilecomp_t* tilec,
                        OPJ_UINT32 numres)
{
    if (p_tcd->whole_tile_decoding) {
        return opj_dwt_decode_tile(p_tcd->thread_pool, tilec, numres);
    } else {
        return opj_dwt_decode_partial_tile(tilec, numres);
    }
}

/* <summary>                */
/* Get norm of 5-3 wavelet. */
/* </summary>               */
OPJ_FLOAT64 opj_dwt_getnorm(OPJ_UINT32 level, OPJ_UINT32 orient)
{
    /* FIXME ! This is just a band-aid to avoid a buffer overflow */
    /* but the array should really be extended up to 33 resolution levels */
    /* See https://github.com/uclouvain/openjpeg/issues/493 */
    if (orient == 0 && level >= 10) {
        level = 9;
    } else if (orient > 0 && level >= 9) {
        level = 8;
    }
    return opj_dwt_norms[orient][level];
}

/* <summary>                             */
/* Forward 9-7 wavelet transform in 2-D. */
/* </summary>                            */
OPJ_BOOL opj_dwt_encode_real(opj_tcd_t *p_tcd,
                             opj_tcd_tilecomp_t * tilec)
{
    return opj_dwt_encode_procedure(p_tcd->thread_pool, tilec,
                                    opj_dwt_encode_and_deinterleave_v_real,
                                    opj_dwt_encode_and_deinterleave_h_one_row_real);
}

/* <summary>                */
/* Get norm of 9-7 wavelet. */
/* </summary>               */
OPJ_FLOAT64 opj_dwt_getnorm_real(OPJ_UINT32 level, OPJ_UINT32 orient)
{
    /* FIXME ! This is just a band-aid to avoid a buffer overflow */
    /* but the array should really be extended up to 33 resolution levels */
    /* See https://github.com/uclouvain/openjpeg/issues/493 */
    if (orient == 0 && level >= 10) {
        level = 9;
    } else if (orient > 0 && level >= 9) {
        level = 8;
    }
    return opj_dwt_norms_real[orient][level];
}

void opj_dwt_calc_explicit_stepsizes(opj_tccp_t * tccp, OPJ_UINT32 prec)
{
    OPJ_UINT32 numbands, bandno;
    numbands = 3 * tccp->numresolutions - 2;
    for (bandno = 0; bandno < numbands; bandno++) {
        OPJ_FLOAT64 stepsize;
        OPJ_UINT32 resno, level, orient, gain;

        resno = (bandno == 0) ? 0 : ((bandno - 1) / 3 + 1);
        orient = (bandno == 0) ? 0 : ((bandno - 1) % 3 + 1);
        level = tccp->numresolutions - 1 - resno;
        gain = (tccp->qmfbid == 0) ? 0 : ((orient == 0) ? 0 : (((orient == 1) ||
                                          (orient == 2)) ? 1 : 2));
        if (tccp->qntsty == J2K_CCP_QNTSTY_NOQNT) {
            stepsize = 1.0;
        } else {
            OPJ_FLOAT64 norm = opj_dwt_getnorm_real(level, orient);
            stepsize = (1 << (gain)) / norm;
        }
        opj_dwt_encode_stepsize((OPJ_INT32) floor(stepsize * 8192.0),
                                (OPJ_INT32)(prec + gain), &tccp->stepsizes[bandno]);
    }
}

/* <summary>                             */
/* Determine maximum computed resolution level for inverse wavelet transform */
/* </summary>                            */
static OPJ_UINT32 opj_dwt_max_resolution(opj_tcd_resolution_t* OPJ_RESTRICT r,
        OPJ_UINT32 i)
{
    OPJ_UINT32 mr   = 0;
    OPJ_UINT32 w;
    while (--i) {
        ++r;
        if (mr < (w = (OPJ_UINT32)(r->x1 - r->x0))) {
            mr = w ;
        }
        if (mr < (w = (OPJ_UINT32)(r->y1 - r->y0))) {
            mr = w ;
        }
    }
    return mr ;
}

typedef struct {
    opj_dwt_t h;
    OPJ_UINT32 rw;
    OPJ_UINT32 w;
    OPJ_INT32 * OPJ_RESTRICT tiledp;
    OPJ_UINT32 min_j;
    OPJ_UINT32 max_j;
} opj_dwt_decode_h_job_t;

static void opj_dwt_decode_h_func(void* user_data, opj_tls_t* tls)
{
    OPJ_UINT32 j;
    opj_dwt_decode_h_job_t* job;
    (void)tls;

    job = (opj_dwt_decode_h_job_t*)user_data;
    for (j = job->min_j; j < job->max_j; j++) {
        opj_idwt53_h(&job->h, &job->tiledp[j * job->w]);
    }

    opj_aligned_free(job->h.mem);
    opj_free(job);
}

typedef struct {
    opj_dwt_t v;
    OPJ_UINT32 rh;
    OPJ_UINT32 w;
    OPJ_INT32 * OPJ_RESTRICT tiledp;
    OPJ_UINT32 min_j;
    OPJ_UINT32 max_j;
} opj_dwt_decode_v_job_t;

static void opj_dwt_decode_v_func(void* user_data, opj_tls_t* tls)
{
    OPJ_UINT32 j;
    opj_dwt_decode_v_job_t* job;
    (void)tls;

    job = (opj_dwt_decode_v_job_t*)user_data;
    for (j = job->min_j; j + OPJ_IDWT53_V_COLS <= job->max_j;
            j += OPJ_IDWT53_V_COLS) {
        opj_idwt53_v(&job->v, &job->tiledp[j], (OPJ_SIZE_T)job->w,
                     OPJ_IDWT53_V_COLS);
    }
#ifdef OPJ_IDWT53_V_16COLS_SSE2
    if (j + PARALLEL_COLS_53 <= job->max_j) {
        opj_idwt53_v(&job->v, &job->tiledp[j], (OPJ_SIZE_T)job->w,
                     PARALLEL_COLS_53);
        j += PARALLEL_COLS_53;
    }
#endif
    if (j < job->max_j)
        opj_idwt53_v(&job->v, &job->tiledp[j], (OPJ_SIZE_T)job->w,
                     (OPJ_INT32)(job->max_j - j));

    opj_aligned_free(job->v.mem);
    opj_free(job);
}


/* <summary>                            */
/* Inverse wavelet transform in 2-D.    */
/* </summary>                           */
static OPJ_BOOL opj_dwt_decode_tile(opj_thread_pool_t* tp,
                                    opj_tcd_tilecomp_t* tilec, OPJ_UINT32 numres)
{
    opj_dwt_t h;
    opj_dwt_t v;

    opj_tcd_resolution_t* tr = tilec->resolutions;

    OPJ_UINT32 rw = (OPJ_UINT32)(tr->x1 -
                                 tr->x0);  /* width of the resolution level computed */
    OPJ_UINT32 rh = (OPJ_UINT32)(tr->y1 -
                                 tr->y0);  /* height of the resolution level computed */

    OPJ_UINT32 w = (OPJ_UINT32)(tilec->resolutions[tilec->minimum_num_resolutions -
                                                               1].x1 -
                                tilec->resolutions[tilec->minimum_num_resolutions - 1].x0);
    OPJ_SIZE_T h_mem_size;
    int num_threads;

    /* Not entirely sure for the return code of w == 0 which is triggered per */
    /* https://github.com/uclouvain/openjpeg/issues/1505 */
    if (numres == 1U || w == 0) {
        return OPJ_TRUE;
    }
    num_threads = opj_thread_pool_get_thread_count(tp);
    h_mem_size = opj_dwt_max_resolution(tr, numres);
    /* overflow check */
    if (h_mem_size > (SIZE_MAX / OPJ_IDWT53_V_COLS / sizeof(OPJ_INT32))) {
        /* FIXME event manager error callback */
        return OPJ_FALSE;
    }
    /* We need PARALLEL_COLS_53 times the height of the array, */
    /* since for the vertical pass */
    /* we process PARALLEL_COLS_53 columns at a time */
    h_mem_size *= OPJ_IDWT53_V_COLS * sizeof(OPJ_INT32);
    h.mem = (OPJ_INT32*)opj_aligned_32_malloc(h_mem_size);
    if (! h.mem) {
        /* FIXME event manager error callback */
        return OPJ_FALSE;
    }

    v.mem = h.mem;

    while (--numres) {
        OPJ_INT32 * OPJ_RESTRICT tiledp = tilec->data;
        OPJ_UINT32 j;

        ++tr;
        h.sn = (OPJ_INT32)rw;
        v.sn = (OPJ_INT32)rh;

        rw = (OPJ_UINT32)(tr->x1 - tr->x0);
        rh = (OPJ_UINT32)(tr->y1 - tr->y0);

        h.dn = (OPJ_INT32)(rw - (OPJ_UINT32)h.sn);
        h.cas = tr->x0 % 2;

        if (num_threads <= 1 || rh <= 1) {
            for (j = 0; j < rh; ++j) {
                opj_idwt53_h(&h, &tiledp[(OPJ_SIZE_T)j * w]);
            }
        } else {
            OPJ_UINT32 num_jobs = (OPJ_UINT32)num_threads;
            OPJ_UINT32 step_j;

            if (rh < num_jobs) {
                num_jobs = rh;
            }
            step_j = (rh / num_jobs);

            for (j = 0; j < num_jobs; j++) {
                opj_dwt_decode_h_job_t* job;

                job = (opj_dwt_decode_h_job_t*) opj_malloc(sizeof(opj_dwt_decode_h_job_t));
                if (!job) {
                    /* It would be nice to fallback to single thread case, but */
                    /* unfortunately some jobs may be launched and have modified */
                    /* tiledp, so it is not practical to recover from that error */
                    /* FIXME event manager error callback */
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_aligned_free(h.mem);
                    return OPJ_FALSE;
                }
                job->h = h;
                job->rw = rw;
                job->w = w;
                job->tiledp = tiledp;
                job->min_j = j * step_j;
                job->max_j = (j + 1U) * step_j; /* this can overflow */
                if (j == (num_jobs - 1U)) {  /* this will take care of the overflow */
                    job->max_j = rh;
                }
                job->h.mem = (OPJ_INT32*)opj_aligned_32_malloc(h_mem_size);
                if (!job->h.mem) {
                    /* FIXME event manager error callback */
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_free(job);
                    opj_aligned_free(h.mem);
                    return OPJ_FALSE;
                }
                opj_thread_pool_submit_job(tp, opj_dwt_decode_h_func, job);
            }
            opj_thread_pool_wait_completion(tp, 0);
        }

        v.dn = (OPJ_INT32)(rh - (OPJ_UINT32)v.sn);
        v.cas = tr->y0 % 2;

        if (num_threads <= 1 || rw <= 1) {
            for (j = 0; j + OPJ_IDWT53_V_COLS <= rw;
                    j += OPJ_IDWT53_V_COLS) {
                opj_idwt53_v(&v, &tiledp[j], (OPJ_SIZE_T)w, OPJ_IDWT53_V_COLS);
            }
#ifdef OPJ_IDWT53_V_16COLS_SSE2
            if (j + PARALLEL_COLS_53 <= rw) {
                opj_idwt53_v(&v, &tiledp[j], (OPJ_SIZE_T)w, PARALLEL_COLS_53);
                j += PARALLEL_COLS_53;
            }
#endif
            if (j < rw) {
                opj_idwt53_v(&v, &tiledp[j], (OPJ_SIZE_T)w, (OPJ_INT32)(rw - j));
            }
        } else {
            OPJ_UINT32 num_jobs = (OPJ_UINT32)num_threads;
            OPJ_UINT32 step_j;

            if (rw < num_jobs) {
                num_jobs = rw;
            }
            step_j = (rw / num_jobs);

            for (j = 0; j < num_jobs; j++) {
                opj_dwt_decode_v_job_t* job;

                job = (opj_dwt_decode_v_job_t*) opj_malloc(sizeof(opj_dwt_decode_v_job_t));
                if (!job) {
                    /* It would be nice to fallback to single thread case, but */
                    /* unfortunately some jobs may be launched and have modified */
                    /* tiledp, so it is not practical to recover from that error */
                    /* FIXME event manager error callback */
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_aligned_free(v.mem);
                    return OPJ_FALSE;
                }
                job->v = v;
                job->rh = rh;
                job->w = w;
                job->tiledp = tiledp;
                job->min_j = j * step_j;
                job->max_j = (j + 1U) * step_j; /* this can overflow */
                if (j == (num_jobs - 1U)) {  /* this will take care of the overflow */
                    job->max_j = rw;
                }
                job->v.mem = (OPJ_INT32*)opj_aligned_32_malloc(h_mem_size);
                if (!job->v.mem) {
                    /* FIXME event manager error callback */
                    opj_thread_pool_wait_completion(tp, 0);
                    opj_free(job);
                    opj_aligned_free(v.mem);
                    return OPJ_FALSE;
                }
                opj_thread_pool_submit_job(tp, opj_dwt_decode_v_func, job);
            }
            opj_thread_pool_wait_completion(tp, 0);
        }
    }
    opj_aligned_free(h.mem);
    return OPJ_TRUE;
}

static void opj_dwt_interleave_partial_h(OPJ_INT32 *dest,
        OPJ_INT32 cas,
        opj_sparse_array_int32_t* sa,
        OPJ_UINT32 sa_line,
        OPJ_UINT32 sn,
        OPJ_UINT32 win_l_x0,
        OPJ_UINT32 win_l_x1,
        OPJ_UINT32 win_h_x0,
        OPJ_UINT32 win_h_x1)
{
    OPJ_BOOL ret;
    ret = opj_sparse_array_int32_read(sa,
                                      win_l_x0, sa_line,
                                      win_l_x1, sa_line + 1,
                                      dest + cas + 2 * win_l_x0,
                                      2, 0, OPJ_TRUE);
    assert(ret);
    ret = opj_sparse_array_int32_read(sa,
                                      sn + win_h_x0, sa_line,
                                      sn + win_h_x1, sa_line + 1,
                                      dest + 1 - cas + 2 * win_h_x0,
                                      2, 0, OPJ_TRUE);
    assert(ret);
    OPJ_UNUSED(ret);
}


static void opj_dwt_interleave_partial_v(OPJ_INT32 *dest,
        OPJ_INT32 cas,
        opj_sparse_array_int32_t* sa,
        OPJ_UINT32 sa_col,
        OPJ_UINT32 nb_cols,
        OPJ_UINT32 sn,
        OPJ_UINT32 win_l_y0,
        OPJ_UINT32 win_l_y1,
        OPJ_UINT32 win_h_y0,
        OPJ_UINT32 win_h_y1)
{
    OPJ_BOOL ret;
    ret  = opj_sparse_array_int32_read(sa,
                                       sa_col, win_l_y0,
                                       sa_col + nb_cols, win_l_y1,
                                       dest + cas * 4 + 2 * 4 * win_l_y0,
                                       1, 2 * 4, OPJ_TRUE);
    assert(ret);
    ret = opj_sparse_array_int32_read(sa,
                                      sa_col, sn + win_h_y0,
                                      sa_col + nb_cols, sn + win_h_y1,
                                      dest + (1 - cas) * 4 + 2 * 4 * win_h_y0,
                                      1, 2 * 4, OPJ_TRUE);
    assert(ret);
    OPJ_UNUSED(ret);
}

static void opj_dwt_decode_partial_1(OPJ_INT32 *a, OPJ_INT32 dn, OPJ_INT32 sn,
                                     OPJ_INT32 cas,
                                     OPJ_INT32 win_l_x0,
                                     OPJ_INT32 win_l_x1,
                                     OPJ_INT32 win_h_x0,
                                     OPJ_INT32 win_h_x1)
{
    OPJ_INT32 i;

    if (!cas) {
        if ((dn > 0) || (sn > 1)) { /* NEW :  CASE ONE ELEMENT */

            /* Naive version is :
            for (i = win_l_x0; i < i_max; i++) {
                OPJ_S(i) -= (OPJ_D_(i - 1) + OPJ_D_(i) + 2) >> 2;
            }
            for (i = win_h_x0; i < win_h_x1; i++) {
                OPJ_D(i) += (OPJ_S_(i) + OPJ_S_(i + 1)) >> 1;
            }
            but the compiler doesn't manage to unroll it to avoid bound
            checking in OPJ_S_ and OPJ_D_ macros
            */

            i = win_l_x0;
            if (i < win_l_x1) {
                OPJ_INT32 i_max;

                /* Left-most case */
                OPJ_S(i) -= (OPJ_D_(i - 1) + OPJ_D_(i) + 2) >> 2;
                i ++;

                i_max = win_l_x1;
                if (i_max > dn) {
                    i_max = dn;
                }
                for (; i < i_max; i++) {
                    /* No bound checking */
                    OPJ_S(i) -= (OPJ_D(i - 1) + OPJ_D(i) + 2) >> 2;
                }
                for (; i < win_l_x1; i++) {
                    /* Right-most case */
                    OPJ_S(i) -= (OPJ_D_(i - 1) + OPJ_D_(i) + 2) >> 2;
                }
            }

            i = win_h_x0;
            if (i < win_h_x1) {
                OPJ_INT32 i_max = win_h_x1;
                if (i_max >= sn) {
                    i_max = sn - 1;
                }
                for (; i < i_max; i++) {
                    /* No bound checking */
                    OPJ_D(i) += (OPJ_S(i) + OPJ_S(i + 1)) >> 1;
                }
                for (; i < win_h_x1; i++) {
                    /* Right-most case */
                    OPJ_D(i) += (OPJ_S_(i) + OPJ_S_(i + 1)) >> 1;
                }
            }
        }
    } else {
        if (!sn  && dn == 1) {        /* NEW :  CASE ONE ELEMENT */
            OPJ_S(0) /= 2;
        } else {
            for (i = win_l_x0; i < win_l_x1; i++) {
                OPJ_D(i) = opj_int_sub_no_overflow(OPJ_D(i),
                                                   opj_int_add_no_overflow(opj_int_add_no_overflow(OPJ_SS_(i), OPJ_SS_(i + 1)),
                                                           2) >> 2);
            }
            for (i = win_h_x0; i < win_h_x1; i++) {
                OPJ_S(i) = opj_int_add_no_overflow(OPJ_S(i),
                                                   opj_int_add_no_overflow(OPJ_DD_(i), OPJ_DD_(i - 1)) >> 1);
            }
        }
    }
}

#define OPJ_S_off(i,off) a[(OPJ_UINT32)(i)*2*4+off]
#define OPJ_D_off(i,off) a[(1+(OPJ_UINT32)(i)*2)*4+off]
#define OPJ_S__off(i,off) ((i)<0?OPJ_S_off(0,off):((i)>=sn?OPJ_S_off(sn-1,off):OPJ_S_off(i,off)))
#define OPJ_D__off(i,off) ((i)<0?OPJ_D_off(0,off):((i)>=dn?OPJ_D_off(dn-1,off):OPJ_D_off(i,off)))
#define OPJ_SS__off(i,off) ((i)<0?OPJ_S_off(0,off):((i)>=dn?OPJ_S_off(dn-1,off):OPJ_S_off(i,off)))
#define OPJ_DD__off(i,off) ((i)<0?OPJ_D_off(0,off):((i)>=sn?OPJ_D_off(sn-1,off):OPJ_D_off(i,off)))

static void opj_dwt_decode_partial_1_parallel(OPJ_INT32 *a,
        OPJ_UINT32 nb_cols,
        OPJ_INT32 dn, OPJ_INT32 sn,
        OPJ_INT32 cas,
        OPJ_INT32 win_l_x0,
        OPJ_INT32 win_l_x1,
        OPJ_INT32 win_h_x0,
        OPJ_INT32 win_h_x1)
{
    OPJ_INT32 i;
    OPJ_UINT32 off;

    (void)nb_cols;

    if (!cas) {
        if ((dn > 0) || (sn > 1)) { /* NEW :  CASE ONE ELEMENT */

            /* Naive version is :
            for (i = win_l_x0; i < i_max; i++) {
                OPJ_S(i) -= (OPJ_D_(i - 1) + OPJ_D_(i) + 2) >> 2;
            }
            for (i = win_h_x0; i < win_h_x1; i++) {
                OPJ_D(i) += (OPJ_S_(i) + OPJ_S_(i + 1)) >> 1;
            }
            but the compiler doesn't manage to unroll it to avoid bound
            checking in OPJ_S_ and OPJ_D_ macros
            */

            i = win_l_x0;
            if (i < win_l_x1) {
                OPJ_INT32 i_max;

                /* Left-most case */
                for (off = 0; off < 4; off++) {
                    OPJ_S_off(i, off) -= (OPJ_D__off(i - 1, off) + OPJ_D__off(i, off) + 2) >> 2;
                }
                i ++;

                i_max = win_l_x1;
                if (i_max > dn) {
                    i_max = dn;
                }

#ifdef __SSE2__
                if (i + 1 < i_max) {
                    const __m128i two = _mm_set1_epi32(2);
                    __m128i Dm1 = _mm_load_si128((__m128i * const)(a + 4 + (i - 1) * 8));
                    for (; i + 1 < i_max; i += 2) {
                        /* No bound checking */
                        __m128i S = _mm_load_si128((__m128i * const)(a + i * 8));
                        __m128i D = _mm_load_si128((__m128i * const)(a + 4 + i * 8));
                        __m128i S1 = _mm_load_si128((__m128i * const)(a + (i + 1) * 8));
                        __m128i D1 = _mm_load_si128((__m128i * const)(a + 4 + (i + 1) * 8));
                        S = _mm_sub_epi32(S,
                                          _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(Dm1, D), two), 2));
                        S1 = _mm_sub_epi32(S1,
                                           _mm_srai_epi32(_mm_add_epi32(_mm_add_epi32(D, D1), two), 2));
                        _mm_store_si128((__m128i*)(a + i * 8), S);
                        _mm_store_si128((__m128i*)(a + (i + 1) * 8), S1);
                        Dm1 = D1;
                    }
                }
#endif

                for (; i < i_max; i++) {
                    /* No bound checking */
                    for (off = 0; off < 4; off++) {
                        OPJ_S_off(i, off) -= (OPJ_D_off(i - 1, off) + OPJ_D_off(i, off) + 2) >> 2;
                    }
                }
                for (; i < win_l_x1; i++) {
                    /* Right-most case */
                    for (off = 0; off < 4; off++) {
                        OPJ_S_off(i, off) -= (OPJ_D__off(i - 1, off) + OPJ_D__off(i, off) + 2) >> 2;
                    }
                }
            }

            i = win_h_x0;
            if (i < win_h_x1) {
                OPJ_INT32 i_max = win_h_x1;
                if (i_max >= sn) {
                    i_max = sn - 1;
                }

#ifdef __SSE2__
                if (i + 1 < i_max) {
                    __m128i S =  _mm_load_si128((__m128i * const)(a + i * 8));
                    for (; i + 1 < i_max; i += 2) {
                        /* No bound checking */
                        __m128i D = _mm_load_si128((__m128i * const)(a + 4 + i * 8));
                        __m128i S1 = _mm_load_si128((__m128i * const)(a + (i + 1) * 8));
                        __m128i D1 = _mm_load_si128((__m128i * const)(a + 4 + (i + 1) * 8));
                        __m128i S2 = _mm_load_si128((__m128i * const)(a + (i + 2) * 8));
                        D = _mm_add_epi32(D, _mm_srai_epi32(_mm_add_epi32(S, S1), 1));
                        D1 = _mm_add_epi32(D1, _mm_srai_epi32(_mm_add_epi32(S1, S2), 1));
                        _mm_store_si128((__m128i*)(a + 4 + i * 8), D);
                        _mm_store_si128((__m128i*)(a + 4 + (i + 1) * 8), D1);
                        S = S2;
                    }
                }
#endif

                for (; i < i_max; i++) {
                    /* No bound checking */
                    for (off = 0; off < 4; off++) {
                        OPJ_D_off(i, off) += (OPJ_S_off(i, off) + OPJ_S_off(i + 1, off)) >> 1;
                    }
                }
                for (; i < win_h_x1; i++) {
                    /* Right-most case */
                    for (off = 0; off < 4; off++) {
                        OPJ_D_off(i, off) += (OPJ_S__off(i, off) + OPJ_S__off(i + 1, off)) >> 1;
                    }
                }
            }
        }
    } else {
        if (!sn  && dn == 1) {        /* NEW :  CASE ONE ELEMENT */
            for (off = 0; off < 4; off++) {
                OPJ_S_off(0, off) /= 2;
            }
        } else {
            for (i = win_l_x0; i < win_l_x1; i++) {
                for (off = 0; off < 4; off++) {
                    OPJ_D_off(i, off) = opj_int_sub_no_overflow(
                                            OPJ_D_off(i, off),
                                            opj_int_add_no_overflow(
                                                opj_int_add_no_overflow(OPJ_SS__off(i, off), OPJ_SS__off(i + 1, off)), 2) >> 2);
                }
            }
            for (i = win_h_x0; i < win_h_x1; i++) {
                for (off = 0; off < 4; off++) {
                    OPJ_S_off(i, off) = opj_int_add_no_overflow(
                                            OPJ_S_off(i, off),
                                            opj_int_add_no_overflow(OPJ_DD__off(i, off), OPJ_DD__off(i - 1, off)) >> 1);
                }
            }
        }
    }
}

static void opj_dwt_get_band_coordinates(opj_tcd_tilecomp_t* tilec,
        OPJ_UINT32 resno,
        OPJ_UINT32 bandno,
        OPJ_UINT32 tcx0,
        OPJ_UINT32 tcy0,
        OPJ_UINT32 tcx1,
        OPJ_UINT32 tcy1,
        OPJ_UINT32* tbx0,
        OPJ_UINT32* tby0,
        OPJ_UINT32* tbx1,
        OPJ_UINT32* tby1)
{
    /* Compute number of decomposition for this band. See table F-1 */
    OPJ_UINT32 nb = (resno == 0) ?
                    tilec->numresolutions - 1 :
                    tilec->numresolutions - resno;
    /* Map above tile-based coordinates to sub-band-based coordinates per */
    /* equation B-15 of the standard */
    OPJ_UINT32 x0b = bandno & 1;
    OPJ_UINT32 y0b = bandno >> 1;
    if (tbx0) {
        *tbx0 = (nb == 0) ? tcx0 :
                (tcx0 <= (1U << (nb - 1)) * x0b) ? 0 :
                opj_uint_ceildivpow2(tcx0 - (1U << (nb - 1)) * x0b, nb);
    }
    if (tby0) {
        *tby0 = (nb == 0) ? tcy0 :
                (tcy0 <= (1U << (nb - 1)) * y0b) ? 0 :
                opj_uint_ceildivpow2(tcy0 - (1U << (nb - 1)) * y0b, nb);
    }
    if (tbx1) {
        *tbx1 = (nb == 0) ? tcx1 :
                (tcx1 <= (1U << (nb - 1)) * x0b) ? 0 :
                opj_uint_ceildivpow2(tcx1 - (1U << (nb - 1)) * x0b, nb);
    }
    if (tby1) {
        *tby1 = (nb == 0) ? tcy1 :
                (tcy1 <= (1U << (nb - 1)) * y0b) ? 0 :
                opj_uint_ceildivpow2(tcy1 - (1U << (nb - 1)) * y0b, nb);
    }
}

static void opj_dwt_segment_grow(OPJ_UINT32 filter_width,
                                 OPJ_UINT32 max_size,
                                 OPJ_UINT32* start,
                                 OPJ_UINT32* end)
{
    *start = opj_uint_subs(*start, filter_width);
    *end = opj_uint_adds(*end, filter_width);
    *end = opj_uint_min(*end, max_size);
}


static opj_sparse_array_int32_t* opj_dwt_init_sparse_array(
    opj_tcd_tilecomp_t* tilec,
    OPJ_UINT32 numres)
{
    opj_tcd_resolution_t* tr_max = &(tilec->resolutions[numres - 1]);
    OPJ_UINT32 w = (OPJ_UINT32)(tr_max->x1 - tr_max->x0);
    OPJ_UINT32 h = (OPJ_UINT32)(tr_max->y1 - tr_max->y0);
    OPJ_UINT32 resno, bandno, precno, cblkno;
    opj_sparse_array_int32_t* sa = opj_sparse_array_int32_create(
                                       w, h, opj_uint_min(w, 64), opj_uint_min(h, 64));
    if (sa == NULL) {
        return NULL;
    }

    for (resno = 0; resno < numres; ++resno) {
        opj_tcd_resolution_t* res = &tilec->resolutions[resno];

        for (bandno = 0; bandno < res->numbands; ++bandno) {
            opj_tcd_band_t* band = &res->bands[bandno];

            for (precno = 0; precno < res->pw * res->ph; ++precno) {
                opj_tcd_precinct_t* precinct = &band->precincts[precno];
                for (cblkno = 0; cblkno < precinct->cw * precinct->ch; ++cblkno) {
                    opj_tcd_cblk_dec_t* cblk = &precinct->cblks.dec[cblkno];
                    if (cblk->decoded_data != NULL) {
                        OPJ_UINT32 x = (OPJ_UINT32)(cblk->x0 - band->x0);
                        OPJ_UINT32 y = (OPJ_UINT32)(cblk->y0 - band->y0);
                        OPJ_UINT32 cblk_w = (OPJ_UINT32)(cblk->x1 - cblk->x0);
                        OPJ_UINT32 cblk_h = (OPJ_UINT32)(cblk->y1 - cblk->y0);

                        if (band->bandno & 1) {
                            opj_tcd_resolution_t* pres = &tilec->resolutions[resno - 1];
                            x += (OPJ_UINT32)(pres->x1 - pres->x0);
                        }
                        if (band->bandno & 2) {
                            opj_tcd_resolution_t* pres = &tilec->resolutions[resno - 1];
                            y += (OPJ_UINT32)(pres->y1 - pres->y0);
                        }

                        if (!opj_sparse_array_int32_write(sa, x, y,
                                                          x + cblk_w, y + cblk_h,
                                                          cblk->decoded_data,
                                                          1, cblk_w, OPJ_TRUE)) {
                            opj_sparse_array_int32_free(sa);
                            return NULL;
                        }
                    }
                }
            }
        }
    }

    return sa;
}


static OPJ_BOOL opj_dwt_decode_partial_tile(
    opj_tcd_tilecomp_t* tilec,
    OPJ_UINT32 numres)
{
    opj_sparse_array_int32_t* sa;
    opj_dwt_t h;
    opj_dwt_t v;
    OPJ_UINT32 resno;
    /* This value matches the maximum left/right extension given in tables */
    /* F.2 and F.3 of the standard. */
    const OPJ_UINT32 filter_width = 2U;

    opj_tcd_resolution_t* tr = tilec->resolutions;
    opj_tcd_resolution_t* tr_max = &(tilec->resolutions[numres - 1]);

    OPJ_UINT32 rw = (OPJ_UINT32)(tr->x1 -
                                 tr->x0);  /* width of the resolution level computed */
    OPJ_UINT32 rh = (OPJ_UINT32)(tr->y1 -
                                 tr->y0);  /* height of the resolution level computed */

    OPJ_SIZE_T h_mem_size;

    /* Compute the intersection of the area of interest, expressed in tile coordinates */
    /* with the tile coordinates */
    OPJ_UINT32 win_tcx0 = tilec->win_x0;
    OPJ_UINT32 win_tcy0 = tilec->win_y0;
    OPJ_UINT32 win_tcx1 = tilec->win_x1;
    OPJ_UINT32 win_tcy1 = tilec->win_y1;

    if (tr_max->x0 == tr_max->x1 || tr_max->y0 == tr_max->y1) {
        return OPJ_TRUE;
    }

    sa = opj_dwt_init_sparse_array(tilec, numres);
    if (sa == NULL) {
        return OPJ_FALSE;
    }

    if (numres == 1U) {
        OPJ_BOOL ret = opj_sparse_array_int32_read(sa,
                       tr_max->win_x0 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y0 - (OPJ_UINT32)tr_max->y0,
                       tr_max->win_x1 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y1 - (OPJ_UINT32)tr_max->y0,
                       tilec->data_win,
                       1, tr_max->win_x1 - tr_max->win_x0,
                       OPJ_TRUE);
        assert(ret);
        OPJ_UNUSED(ret);
        opj_sparse_array_int32_free(sa);
        return OPJ_TRUE;
    }
    h_mem_size = opj_dwt_max_resolution(tr, numres);
    /* overflow check */
    /* in vertical pass, we process 4 columns at a time */
    if (h_mem_size > (SIZE_MAX / (4 * sizeof(OPJ_INT32)))) {
        /* FIXME event manager error callback */
        opj_sparse_array_int32_free(sa);
        return OPJ_FALSE;
    }

    h_mem_size *= 4 * sizeof(OPJ_INT32);
    h.mem = (OPJ_INT32*)opj_aligned_32_malloc(h_mem_size);
    if (! h.mem) {
        /* FIXME event manager error callback */
        opj_sparse_array_int32_free(sa);
        return OPJ_FALSE;
    }

    v.mem = h.mem;

    for (resno = 1; resno < numres; resno ++) {
        OPJ_UINT32 i, j;
        /* Window of interest subband-based coordinates */
        OPJ_UINT32 win_ll_x0, win_ll_y0, win_ll_x1, win_ll_y1;
        OPJ_UINT32 win_hl_x0, win_hl_x1;
        OPJ_UINT32 win_lh_y0, win_lh_y1;
        /* Window of interest tile-resolution-based coordinates */
        OPJ_UINT32 win_tr_x0, win_tr_x1, win_tr_y0, win_tr_y1;
        /* Tile-resolution subband-based coordinates */
        OPJ_UINT32 tr_ll_x0, tr_ll_y0, tr_hl_x0, tr_lh_y0;

        ++tr;

        h.sn = (OPJ_INT32)rw;
        v.sn = (OPJ_INT32)rh;

        rw = (OPJ_UINT32)(tr->x1 - tr->x0);
        rh = (OPJ_UINT32)(tr->y1 - tr->y0);

        h.dn = (OPJ_INT32)(rw - (OPJ_UINT32)h.sn);
        h.cas = tr->x0 % 2;

        v.dn = (OPJ_INT32)(rh - (OPJ_UINT32)v.sn);
        v.cas = tr->y0 % 2;

        /* Get the subband coordinates for the window of interest */
        /* LL band */
        opj_dwt_get_band_coordinates(tilec, resno, 0,
                                     win_tcx0, win_tcy0, win_tcx1, win_tcy1,
                                     &win_ll_x0, &win_ll_y0,
                                     &win_ll_x1, &win_ll_y1);

        /* HL band */
        opj_dwt_get_band_coordinates(tilec, resno, 1,
                                     win_tcx0, win_tcy0, win_tcx1, win_tcy1,
                                     &win_hl_x0, NULL, &win_hl_x1, NULL);

        /* LH band */
        opj_dwt_get_band_coordinates(tilec, resno, 2,
                                     win_tcx0, win_tcy0, win_tcx1, win_tcy1,
                                     NULL, &win_lh_y0, NULL, &win_lh_y1);

        /* Beware: band index for non-LL0 resolution are 0=HL, 1=LH and 2=HH */
        tr_ll_x0 = (OPJ_UINT32)tr->bands[1].x0;
        tr_ll_y0 = (OPJ_UINT32)tr->bands[0].y0;
        tr_hl_x0 = (OPJ_UINT32)tr->bands[0].x0;
        tr_lh_y0 = (OPJ_UINT32)tr->bands[1].y0;

        /* Subtract the origin of the bands for this tile, to the subwindow */
        /* of interest band coordinates, so as to get them relative to the */
        /* tile */
        win_ll_x0 = opj_uint_subs(win_ll_x0, tr_ll_x0);
        win_ll_y0 = opj_uint_subs(win_ll_y0, tr_ll_y0);
        win_ll_x1 = opj_uint_subs(win_ll_x1, tr_ll_x0);
        win_ll_y1 = opj_uint_subs(win_ll_y1, tr_ll_y0);
        win_hl_x0 = opj_uint_subs(win_hl_x0, tr_hl_x0);
        win_hl_x1 = opj_uint_subs(win_hl_x1, tr_hl_x0);
        win_lh_y0 = opj_uint_subs(win_lh_y0, tr_lh_y0);
        win_lh_y1 = opj_uint_subs(win_lh_y1, tr_lh_y0);

        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)h.sn, &win_ll_x0, &win_ll_x1);
        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)h.dn, &win_hl_x0, &win_hl_x1);

        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)v.sn, &win_ll_y0, &win_ll_y1);
        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)v.dn, &win_lh_y0, &win_lh_y1);

        /* Compute the tile-resolution-based coordinates for the window of interest */
        if (h.cas == 0) {
            win_tr_x0 = opj_uint_min(2 * win_ll_x0, 2 * win_hl_x0 + 1);
            win_tr_x1 = opj_uint_min(opj_uint_max(2 * win_ll_x1, 2 * win_hl_x1 + 1), rw);
        } else {
            win_tr_x0 = opj_uint_min(2 * win_hl_x0, 2 * win_ll_x0 + 1);
            win_tr_x1 = opj_uint_min(opj_uint_max(2 * win_hl_x1, 2 * win_ll_x1 + 1), rw);
        }

        if (v.cas == 0) {
            win_tr_y0 = opj_uint_min(2 * win_ll_y0, 2 * win_lh_y0 + 1);
            win_tr_y1 = opj_uint_min(opj_uint_max(2 * win_ll_y1, 2 * win_lh_y1 + 1), rh);
        } else {
            win_tr_y0 = opj_uint_min(2 * win_lh_y0, 2 * win_ll_y0 + 1);
            win_tr_y1 = opj_uint_min(opj_uint_max(2 * win_lh_y1, 2 * win_ll_y1 + 1), rh);
        }

        for (j = 0; j < rh; ++j) {
            if ((j >= win_ll_y0 && j < win_ll_y1) ||
                    (j >= win_lh_y0 + (OPJ_UINT32)v.sn && j < win_lh_y1 + (OPJ_UINT32)v.sn)) {

                /* Avoids dwt.c:1584:44 (in opj_dwt_decode_partial_1): runtime error: */
                /* signed integer overflow: -1094795586 + -1094795586 cannot be represented in type 'int' */
                /* on opj_decompress -i  ../../openjpeg/MAPA.jp2 -o out.tif -d 0,0,256,256 */
                /* This is less extreme than memsetting the whole buffer to 0 */
                /* although we could potentially do better with better handling of edge conditions */
                if (win_tr_x1 >= 1 && win_tr_x1 < rw) {
                    h.mem[win_tr_x1 - 1] = 0;
                }
                if (win_tr_x1 < rw) {
                    h.mem[win_tr_x1] = 0;
                }

                opj_dwt_interleave_partial_h(h.mem,
                                             h.cas,
                                             sa,
                                             j,
                                             (OPJ_UINT32)h.sn,
                                             win_ll_x0,
                                             win_ll_x1,
                                             win_hl_x0,
                                             win_hl_x1);
                opj_dwt_decode_partial_1(h.mem, h.dn, h.sn, h.cas,
                                         (OPJ_INT32)win_ll_x0,
                                         (OPJ_INT32)win_ll_x1,
                                         (OPJ_INT32)win_hl_x0,
                                         (OPJ_INT32)win_hl_x1);
                if (!opj_sparse_array_int32_write(sa,
                                                  win_tr_x0, j,
                                                  win_tr_x1, j + 1,
                                                  h.mem + win_tr_x0,
                                                  1, 0, OPJ_TRUE)) {
                    /* FIXME event manager error callback */
                    opj_sparse_array_int32_free(sa);
                    opj_aligned_free(h.mem);
                    return OPJ_FALSE;
                }
            }
        }

        for (i = win_tr_x0; i < win_tr_x1;) {
            OPJ_UINT32 nb_cols = opj_uint_min(4U, win_tr_x1 - i);
            opj_dwt_interleave_partial_v(v.mem,
                                         v.cas,
                                         sa,
                                         i,
                                         nb_cols,
                                         (OPJ_UINT32)v.sn,
                                         win_ll_y0,
                                         win_ll_y1,
                                         win_lh_y0,
                                         win_lh_y1);
            opj_dwt_decode_partial_1_parallel(v.mem, nb_cols, v.dn, v.sn, v.cas,
                                              (OPJ_INT32)win_ll_y0,
                                              (OPJ_INT32)win_ll_y1,
                                              (OPJ_INT32)win_lh_y0,
                                              (OPJ_INT32)win_lh_y1);
            if (!opj_sparse_array_int32_write(sa,
                                              i, win_tr_y0,
                                              i + nb_cols, win_tr_y1,
                                              v.mem + 4 * win_tr_y0,
                                              1, 4, OPJ_TRUE)) {
                /* FIXME event manager error callback */
                opj_sparse_array_int32_free(sa);
                opj_aligned_free(h.mem);
                return OPJ_FALSE;
            }

            i += nb_cols;
        }
    }
    opj_aligned_free(h.mem);

    {
        OPJ_BOOL ret = opj_sparse_array_int32_read(sa,
                       tr_max->win_x0 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y0 - (OPJ_UINT32)tr_max->y0,
                       tr_max->win_x1 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y1 - (OPJ_UINT32)tr_max->y0,
                       tilec->data_win,
                       1, tr_max->win_x1 - tr_max->win_x0,
                       OPJ_TRUE);
        assert(ret);
        OPJ_UNUSED(ret);
    }
    opj_sparse_array_int32_free(sa);
    return OPJ_TRUE;
}

#ifdef OPJ_DWT_AVX_DISPATCH
/* Transposes 8 rows of 8 floats (moves only, so exact) */
#define OPJ_TRANSPOSE8_PS(r0, r1, r2, r3, r4, r5, r6, r7) \
    do { \
        __m256 t0_ = _mm256_unpacklo_ps(r0, r1); \
        __m256 t1_ = _mm256_unpackhi_ps(r0, r1); \
        __m256 t2_ = _mm256_unpacklo_ps(r2, r3); \
        __m256 t3_ = _mm256_unpackhi_ps(r2, r3); \
        __m256 t4_ = _mm256_unpacklo_ps(r4, r5); \
        __m256 t5_ = _mm256_unpackhi_ps(r4, r5); \
        __m256 t6_ = _mm256_unpacklo_ps(r6, r7); \
        __m256 t7_ = _mm256_unpackhi_ps(r6, r7); \
        __m256 s0_ = _mm256_shuffle_ps(t0_, t2_, 0x44); \
        __m256 s1_ = _mm256_shuffle_ps(t0_, t2_, 0xEE); \
        __m256 s2_ = _mm256_shuffle_ps(t1_, t3_, 0x44); \
        __m256 s3_ = _mm256_shuffle_ps(t1_, t3_, 0xEE); \
        __m256 s4_ = _mm256_shuffle_ps(t4_, t6_, 0x44); \
        __m256 s5_ = _mm256_shuffle_ps(t4_, t6_, 0xEE); \
        __m256 s6_ = _mm256_shuffle_ps(t5_, t7_, 0x44); \
        __m256 s7_ = _mm256_shuffle_ps(t5_, t7_, 0xEE); \
        r0 = _mm256_permute2f128_ps(s0_, s4_, 0x20); \
        r1 = _mm256_permute2f128_ps(s1_, s5_, 0x20); \
        r2 = _mm256_permute2f128_ps(s2_, s6_, 0x20); \
        r3 = _mm256_permute2f128_ps(s3_, s7_, 0x20); \
        r4 = _mm256_permute2f128_ps(s0_, s4_, 0x31); \
        r5 = _mm256_permute2f128_ps(s1_, s5_, 0x31); \
        r6 = _mm256_permute2f128_ps(s2_, s6_, 0x31); \
        r7 = _mm256_permute2f128_ps(s3_, s7_, 0x31); \
    } while (0)

/* The fast code path of opj_v8dwt_interleave_h() with AVX, for the */
/* columns i to x1 - 1 by blocks of 8: returns where it stopped */
static OPJ_UINT32 opj_v8dwt_interleave_h_avx(OPJ_FLOAT32* OPJ_RESTRICT bi,
        const OPJ_FLOAT32* OPJ_RESTRICT a,
        OPJ_SIZE_T width,
        OPJ_UINT32 i,
        OPJ_UINT32 x1)
{
    for (; i + 8 <= x1; i += 8) {
        const OPJ_FLOAT32* src = a + i;
        OPJ_FLOAT32* OPJ_RESTRICT dst = bi + i * 2 * NB_ELTS_V8;
        __m256 r0 = _mm256_loadu_ps(src);
        __m256 r1 = _mm256_loadu_ps(src + width);
        __m256 r2 = _mm256_loadu_ps(src + 2 * width);
        __m256 r3 = _mm256_loadu_ps(src + 3 * width);
        __m256 r4 = _mm256_loadu_ps(src + 4 * width);
        __m256 r5 = _mm256_loadu_ps(src + 5 * width);
        __m256 r6 = _mm256_loadu_ps(src + 6 * width);
        __m256 r7 = _mm256_loadu_ps(src + 7 * width);
        OPJ_TRANSPOSE8_PS(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_storeu_ps(dst, r0);
        _mm256_storeu_ps(dst + 2 * NB_ELTS_V8, r1);
        _mm256_storeu_ps(dst + 4 * NB_ELTS_V8, r2);
        _mm256_storeu_ps(dst + 6 * NB_ELTS_V8, r3);
        _mm256_storeu_ps(dst + 8 * NB_ELTS_V8, r4);
        _mm256_storeu_ps(dst + 10 * NB_ELTS_V8, r5);
        _mm256_storeu_ps(dst + 12 * NB_ELTS_V8, r6);
        _mm256_storeu_ps(dst + 14 * NB_ELTS_V8, r7);
    }
    _mm256_zeroupper();
    return i;
}

/* The transposing part of opj_v8dwt_store_h() with AVX, for the samples */
/* 0 to rw - 1 by blocks of 8: returns where it stopped */
static OPJ_UINT32 opj_v8dwt_store_h_avx(const opj_v8_t* OPJ_RESTRICT wavelet,
                                        OPJ_FLOAT32* OPJ_RESTRICT aj,
                                        OPJ_UINT32 rw,
                                        OPJ_SIZE_T w)
{
    OPJ_UINT32 k;
    for (k = 0; k + 8 <= rw; k += 8) {
        OPJ_FLOAT32* OPJ_RESTRICT dst = aj + k;
        __m256 r0 = _mm256_loadu_ps(wavelet[k].f);
        __m256 r1 = _mm256_loadu_ps(wavelet[k + 1].f);
        __m256 r2 = _mm256_loadu_ps(wavelet[k + 2].f);
        __m256 r3 = _mm256_loadu_ps(wavelet[k + 3].f);
        __m256 r4 = _mm256_loadu_ps(wavelet[k + 4].f);
        __m256 r5 = _mm256_loadu_ps(wavelet[k + 5].f);
        __m256 r6 = _mm256_loadu_ps(wavelet[k + 6].f);
        __m256 r7 = _mm256_loadu_ps(wavelet[k + 7].f);
        OPJ_TRANSPOSE8_PS(r0, r1, r2, r3, r4, r5, r6, r7);
        _mm256_storeu_ps(dst, r0);
        _mm256_storeu_ps(dst + w, r1);
        _mm256_storeu_ps(dst + 2 * w, r2);
        _mm256_storeu_ps(dst + 3 * w, r3);
        _mm256_storeu_ps(dst + 4 * w, r4);
        _mm256_storeu_ps(dst + 5 * w, r5);
        _mm256_storeu_ps(dst + 6 * w, r6);
        _mm256_storeu_ps(dst + 7 * w, r7);
    }
    _mm256_zeroupper();
    return k;
}
#endif /* OPJ_DWT_AVX_DISPATCH */

static void opj_v8dwt_interleave_h(opj_v8dwt_t* OPJ_RESTRICT dwt,
                                   OPJ_FLOAT32* OPJ_RESTRICT a,
                                   OPJ_UINT32 width,
                                   OPJ_UINT32 remaining_height)
{
    OPJ_FLOAT32* OPJ_RESTRICT bi = (OPJ_FLOAT32*)(dwt->wavelet + dwt->cas);
    OPJ_UINT32 i, k;
    OPJ_UINT32 x0 = dwt->win_l_x0;
    OPJ_UINT32 x1 = dwt->win_l_x1;

    for (k = 0; k < 2; ++k) {
        if (remaining_height >= NB_ELTS_V8 && ((OPJ_SIZE_T) a & 0x0f) == 0 &&
                ((OPJ_SIZE_T) bi & 0x0f) == 0) {
            /* Fast code path */
            i = x0;
#ifdef OPJ_DWT_AVX_DISPATCH
            if (opj_dwt_avx_ok()) {
                i = opj_v8dwt_interleave_h_avx(bi, a, width, i, x1);
            }
#endif
#ifdef __SSE__
            /* Transpose blocks of 4 columns x 4 rows */
            for (; i + 4 <= x1; i += 4) {
                OPJ_UINT32 r;
                OPJ_FLOAT32* OPJ_RESTRICT dst = bi + i * 2 * NB_ELTS_V8;
                for (r = 0; r < NB_ELTS_V8; r += 4) {
                    const OPJ_FLOAT32* src = a + i + r * (OPJ_SIZE_T)width;
                    __m128 r0 = _mm_loadu_ps(src);
                    __m128 r1 = _mm_loadu_ps(src + width);
                    __m128 r2 = _mm_loadu_ps(src + 2 * (OPJ_SIZE_T)width);
                    __m128 r3 = _mm_loadu_ps(src + 3 * (OPJ_SIZE_T)width);
                    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
                    _mm_store_ps(dst + r, r0);
                    _mm_store_ps(dst + r + 2 * NB_ELTS_V8, r1);
                    _mm_store_ps(dst + r + 4 * NB_ELTS_V8, r2);
                    _mm_store_ps(dst + r + 6 * NB_ELTS_V8, r3);
                }
            }
#endif
            for (; i < x1; ++i) {
                OPJ_UINT32 j = i;
                OPJ_FLOAT32* OPJ_RESTRICT dst = bi + i * 2 * NB_ELTS_V8;
                dst[0] = a[j];
                j += width;
                dst[1] = a[j];
                j += width;
                dst[2] = a[j];
                j += width;
                dst[3] = a[j];
                j += width;
                dst[4] = a[j];
                j += width;
                dst[5] = a[j];
                j += width;
                dst[6] = a[j];
                j += width;
                dst[7] = a[j];
            }
        } else {
            /* Slow code path */
            for (i = x0; i < x1; ++i) {
                OPJ_UINT32 j = i;
                OPJ_FLOAT32* OPJ_RESTRICT dst = bi + i * 2 * NB_ELTS_V8;
                dst[0] = a[j];
                j += width;
                if (remaining_height == 1) {
                    continue;
                }
                dst[1] = a[j];
                j += width;
                if (remaining_height == 2) {
                    continue;
                }
                dst[2] = a[j];
                j += width;
                if (remaining_height == 3) {
                    continue;
                }
                dst[3] = a[j];
                j += width;
                if (remaining_height == 4) {
                    continue;
                }
                dst[4] = a[j];
                j += width;
                if (remaining_height == 5) {
                    continue;
                }
                dst[5] = a[j];
                j += width;
                if (remaining_height == 6) {
                    continue;
                }
                dst[6] = a[j];
                j += width;
                if (remaining_height == 7) {
                    continue;
                }
                dst[7] = a[j];
            }
        }

        bi = (OPJ_FLOAT32*)(dwt->wavelet + 1 - dwt->cas);
        a += dwt->sn;
        x0 = dwt->win_h_x0;
        x1 = dwt->win_h_x1;
    }
}

static void opj_v8dwt_interleave_partial_h(opj_v8dwt_t* dwt,
        opj_sparse_array_int32_t* sa,
        OPJ_UINT32 sa_line,
        OPJ_UINT32 remaining_height)
{
    OPJ_UINT32 i;
    for (i = 0; i < remaining_height; i++) {
        OPJ_BOOL ret;
        ret = opj_sparse_array_int32_read(sa,
                                          dwt->win_l_x0, sa_line + i,
                                          dwt->win_l_x1, sa_line + i + 1,
                                          /* Nasty cast from float* to int32* */
                                          (OPJ_INT32*)(dwt->wavelet + dwt->cas + 2 * dwt->win_l_x0) + i,
                                          2 * NB_ELTS_V8, 0, OPJ_TRUE);
        assert(ret);
        ret = opj_sparse_array_int32_read(sa,
                                          (OPJ_UINT32)dwt->sn + dwt->win_h_x0, sa_line + i,
                                          (OPJ_UINT32)dwt->sn + dwt->win_h_x1, sa_line + i + 1,
                                          /* Nasty cast from float* to int32* */
                                          (OPJ_INT32*)(dwt->wavelet + 1 - dwt->cas + 2 * dwt->win_h_x0) + i,
                                          2 * NB_ELTS_V8, 0, OPJ_TRUE);
        assert(ret);
        OPJ_UNUSED(ret);
    }
}

static INLINE void opj_v8dwt_interleave_v(opj_v8dwt_t* OPJ_RESTRICT dwt,
        OPJ_FLOAT32* OPJ_RESTRICT a,
        OPJ_UINT32 width,
        OPJ_UINT32 nb_elts_read)
{
    opj_v8_t* OPJ_RESTRICT bi = dwt->wavelet + dwt->cas;
    OPJ_UINT32 i;

    for (i = dwt->win_l_x0; i < dwt->win_l_x1; ++i) {
        memcpy(&bi[i * 2], &a[i * (OPJ_SIZE_T)width],
               (OPJ_SIZE_T)nb_elts_read * sizeof(OPJ_FLOAT32));
    }

    a += (OPJ_UINT32)dwt->sn * (OPJ_SIZE_T)width;
    bi = dwt->wavelet + 1 - dwt->cas;

    for (i = dwt->win_h_x0; i < dwt->win_h_x1; ++i) {
        memcpy(&bi[i * 2], &a[i * (OPJ_SIZE_T)width],
               (OPJ_SIZE_T)nb_elts_read * sizeof(OPJ_FLOAT32));
    }
}

/* Number of groups of NB_ELTS_V8 columns done at a time by the vertical */
/* pass of opj_dwt_decode_tile_97() */
#define NB_GROUPS_V8 4

/* Same as opj_v8dwt_interleave_v() with nb_elts_read = NB_ELTS_V8, for */
/* NB_GROUPS_V8 groups of columns, group g going to the buffer */
/* dwt->wavelet + g * stride: each row is read in one go */
static void opj_v8dwt_interleave_v_groups(opj_v8dwt_t* OPJ_RESTRICT dwt,
        OPJ_SIZE_T stride,
        OPJ_FLOAT32* OPJ_RESTRICT a,
        OPJ_UINT32 width)
{
    opj_v8_t* OPJ_RESTRICT bi = dwt->wavelet + dwt->cas;
    OPJ_UINT32 i, g;

    for (i = dwt->win_l_x0; i < dwt->win_l_x1; ++i) {
        for (g = 0; g < NB_GROUPS_V8; ++g) {
            memcpy(&bi[g * stride + i * 2],
                   &a[i * (OPJ_SIZE_T)width + g * NB_ELTS_V8],
                   NB_ELTS_V8 * sizeof(OPJ_FLOAT32));
        }
    }

    a += (OPJ_UINT32)dwt->sn * (OPJ_SIZE_T)width;
    bi = dwt->wavelet + 1 - dwt->cas;

    for (i = dwt->win_h_x0; i < dwt->win_h_x1; ++i) {
        for (g = 0; g < NB_GROUPS_V8; ++g) {
            memcpy(&bi[g * stride + i * 2],
                   &a[i * (OPJ_SIZE_T)width + g * NB_ELTS_V8],
                   NB_ELTS_V8 * sizeof(OPJ_FLOAT32));
        }
    }
}

static void opj_v8dwt_interleave_partial_v(opj_v8dwt_t* OPJ_RESTRICT dwt,
        opj_sparse_array_int32_t* sa,
        OPJ_UINT32 sa_col,
        OPJ_UINT32 nb_elts_read)
{
    OPJ_BOOL ret;
    ret = opj_sparse_array_int32_read(sa,
                                      sa_col, dwt->win_l_x0,
                                      sa_col + nb_elts_read, dwt->win_l_x1,
                                      (OPJ_INT32*)(dwt->wavelet + dwt->cas + 2 * dwt->win_l_x0),
                                      1, 2 * NB_ELTS_V8, OPJ_TRUE);
    assert(ret);
    ret = opj_sparse_array_int32_read(sa,
                                      sa_col, (OPJ_UINT32)dwt->sn + dwt->win_h_x0,
                                      sa_col + nb_elts_read, (OPJ_UINT32)dwt->sn + dwt->win_h_x1,
                                      (OPJ_INT32*)(dwt->wavelet + 1 - dwt->cas + 2 * dwt->win_h_x0),
                                      1, 2 * NB_ELTS_V8, OPJ_TRUE);
    assert(ret);
    OPJ_UNUSED(ret);
}

#ifdef __SSE__

static void opj_v8dwt_decode_step1_sse(opj_v8_t* w,
                                       OPJ_UINT32 start,
                                       OPJ_UINT32 end,
                                       const __m128 c)
{
    __m128* OPJ_RESTRICT vw = (__m128*) w;
    OPJ_UINT32 i = start;
    /* To be adapted if NB_ELTS_V8 changes */
    vw += 4 * start;
    /* Note: attempt at loop unrolling x2 doesn't help */
    for (; i < end; ++i, vw += 4) {
        vw[0] = _mm_mul_ps(vw[0], c);
        vw[1] = _mm_mul_ps(vw[1], c);
    }
}

static void opj_v8dwt_decode_step2_sse(opj_v8_t* l, opj_v8_t* w,
                                       OPJ_UINT32 start,
                                       OPJ_UINT32 end,
                                       OPJ_UINT32 m,
                                       __m128 c)
{
    __m128* OPJ_RESTRICT vl = (__m128*) l;
    __m128* OPJ_RESTRICT vw = (__m128*) w;
    /* To be adapted if NB_ELTS_V8 changes */
    OPJ_UINT32 i;
    OPJ_UINT32 imax = opj_uint_min(end, m);
    if (start == 0) {
        if (imax >= 1) {
            vw[-2] = _mm_add_ps(vw[-2], _mm_mul_ps(_mm_add_ps(vl[0], vw[0]), c));
            vw[-1] = _mm_add_ps(vw[-1], _mm_mul_ps(_mm_add_ps(vl[1], vw[1]), c));
            vw += 4;
            start = 1;
        }
    } else {
        vw += start * 4;
    }

    i = start;
    /* Note: attempt at loop unrolling x2 doesn't help */
    for (; i < imax; ++i) {
        vw[-2] = _mm_add_ps(vw[-2], _mm_mul_ps(_mm_add_ps(vw[-4], vw[0]), c));
        vw[-1] = _mm_add_ps(vw[-1], _mm_mul_ps(_mm_add_ps(vw[-3], vw[1]), c));
        vw += 4;
    }
    if (m < end) {
        assert(m + 1 == end);
        c = _mm_add_ps(c, c);
        vw[-2] = _mm_add_ps(vw[-2], _mm_mul_ps(c, vw[-4]));
        vw[-1] = _mm_add_ps(vw[-1], _mm_mul_ps(c, vw[-3]));
    }
}

#else

static void opj_v8dwt_decode_step1(opj_v8_t* w,
                                   OPJ_UINT32 start,
                                   OPJ_UINT32 end,
                                   const OPJ_FLOAT32 c)
{
    OPJ_FLOAT32* OPJ_RESTRICT fw = (OPJ_FLOAT32*) w;
    OPJ_UINT32 i;
    /* To be adapted if NB_ELTS_V8 changes */
    for (i = start; i < end; ++i) {
        fw[i * 2 * 8    ] = fw[i * 2 * 8    ] * c;
        fw[i * 2 * 8 + 1] = fw[i * 2 * 8 + 1] * c;
        fw[i * 2 * 8 + 2] = fw[i * 2 * 8 + 2] * c;
        fw[i * 2 * 8 + 3] = fw[i * 2 * 8 + 3] * c;
        fw[i * 2 * 8 + 4] = fw[i * 2 * 8 + 4] * c;
        fw[i * 2 * 8 + 5] = fw[i * 2 * 8 + 5] * c;
        fw[i * 2 * 8 + 6] = fw[i * 2 * 8 + 6] * c;
        fw[i * 2 * 8 + 7] = fw[i * 2 * 8 + 7] * c;
    }
}

static void opj_v8dwt_decode_step2(opj_v8_t* l, opj_v8_t* w,
                                   OPJ_UINT32 start,
                                   OPJ_UINT32 end,
                                   OPJ_UINT32 m,
                                   OPJ_FLOAT32 c)
{
    OPJ_FLOAT32* fl = (OPJ_FLOAT32*) l;
    OPJ_FLOAT32* fw = (OPJ_FLOAT32*) w;
    OPJ_UINT32 i;
    OPJ_UINT32 imax = opj_uint_min(end, m);
    if (start > 0) {
        fw += 2 * NB_ELTS_V8 * start;
        fl = fw - 2 * NB_ELTS_V8;
    }
    /* To be adapted if NB_ELTS_V8 changes */
    for (i = start; i < imax; ++i) {
        fw[-8] = fw[-8] + ((fl[0] + fw[0]) * c);
        fw[-7] = fw[-7] + ((fl[1] + fw[1]) * c);
        fw[-6] = fw[-6] + ((fl[2] + fw[2]) * c);
        fw[-5] = fw[-5] + ((fl[3] + fw[3]) * c);
        fw[-4] = fw[-4] + ((fl[4] + fw[4]) * c);
        fw[-3] = fw[-3] + ((fl[5] + fw[5]) * c);
        fw[-2] = fw[-2] + ((fl[6] + fw[6]) * c);
        fw[-1] = fw[-1] + ((fl[7] + fw[7]) * c);
        fl = fw;
        fw += 2 * NB_ELTS_V8;
    }
    if (m < end) {
        assert(m + 1 == end);
        c += c;
        fw[-8] = fw[-8] + fl[0] * c;
        fw[-7] = fw[-7] + fl[1] * c;
        fw[-6] = fw[-6] + fl[2] * c;
        fw[-5] = fw[-5] + fl[3] * c;
        fw[-4] = fw[-4] + fl[4] * c;
        fw[-3] = fw[-3] + fl[5] * c;
        fw[-2] = fw[-2] + fl[6] * c;
        fw[-1] = fw[-1] + fl[7] * c;
    }
}

#endif

#ifdef __SSE__
/* One lifting update of the element at k of the n interleaved elements:
 * X[k] += (X[k - 1] + X[k + 1]) * c, mirrored at both ends exactly as
 * opj_v8dwt_decode_step2_sse() does it. Does nothing out of [0, n). */
static INLINE void opj_v8dwt_lift_sse(__m128* OPJ_RESTRICT X, OPJ_INT32 k,
                                      OPJ_INT32 n, __m128 c)
{
    __m128* OPJ_RESTRICT x = X + 2 * k;
    if (k < 0 || k >= n) {
        return;
    }
    if (k == 0) {
        x[0] = _mm_add_ps(x[0], _mm_mul_ps(_mm_add_ps(x[2], x[2]), c));
        x[1] = _mm_add_ps(x[1], _mm_mul_ps(_mm_add_ps(x[3], x[3]), c));
    } else if (k == n - 1) {
        c = _mm_add_ps(c, c);
        x[0] = _mm_add_ps(x[0], _mm_mul_ps(c, x[-2]));
        x[1] = _mm_add_ps(x[1], _mm_mul_ps(c, x[-1]));
    } else {
        x[0] = _mm_add_ps(x[0], _mm_mul_ps(_mm_add_ps(x[-2], x[2]), c));
        x[1] = _mm_add_ps(x[1], _mm_mul_ps(_mm_add_ps(x[-1], x[3]), c));
    }
}

/* Same as the scaling and the four lifting steps of opj_v8dwt_decode() for
 * a whole (not windowed) line of n >= 8 elements, in a single pass over the
 * data instead of five: at the low pass element p, X[p] and X[p + 1] are
 * scaled, then the delta step is done at p, gamma at p - 1, beta at p - 2
 * and alpha at p - 3, whose inputs are all final for their step by then.
 * Every element gets the same operations on the same values as with the
 * separate steps, so the result is identical. */
static void opj_v8dwt_decode_fused_sse(opj_v8dwt_t* OPJ_RESTRICT dwt,
                                       OPJ_INT32 a, float two_invK)
{
    __m128* OPJ_RESTRICT X = (__m128*) dwt->wavelet;
    const OPJ_INT32 n = dwt->sn + dwt->dn;
    const __m128 k_low = _mm_set1_ps(opj_K);
    const __m128 k_high = _mm_set1_ps(two_invK);
    const __m128 c_delta = _mm_set1_ps(-opj_dwt_delta);
    const __m128 c_gamma = _mm_set1_ps(-opj_dwt_gamma);
    const __m128 c_beta = _mm_set1_ps(-opj_dwt_beta);
    const __m128 c_alpha = _mm_set1_ps(-opj_dwt_alpha);
    OPJ_INT32 p = a;

    if (a == 1) {
        X[0] = _mm_mul_ps(X[0], k_high);
        X[1] = _mm_mul_ps(X[1], k_high);
    }
    /* Head and tail: with bound checks */
    for (; p < 4 && p < n + 3; p += 2) {
        if (p < n) {
            X[2 * p] = _mm_mul_ps(X[2 * p], k_low);
            X[2 * p + 1] = _mm_mul_ps(X[2 * p + 1], k_low);
        }
        if (p + 1 < n) {
            X[2 * p + 2] = _mm_mul_ps(X[2 * p + 2], k_high);
            X[2 * p + 3] = _mm_mul_ps(X[2 * p + 3], k_high);
        }
        opj_v8dwt_lift_sse(X, p, n, c_delta);
        opj_v8dwt_lift_sse(X, p - 1, n, c_gamma);
        opj_v8dwt_lift_sse(X, p - 2, n, c_beta);
        opj_v8dwt_lift_sse(X, p - 3, n, c_alpha);
    }
    /* Body: all four elements have both neighbours */
    for (; p + 2 < n; p += 2) {
        __m128* OPJ_RESTRICT x = X + 2 * p;
        x[0] = _mm_mul_ps(x[0], k_low);
        x[1] = _mm_mul_ps(x[1], k_low);
        x[2] = _mm_mul_ps(x[2], k_high);
        x[3] = _mm_mul_ps(x[3], k_high);
        x[0] = _mm_add_ps(x[0], _mm_mul_ps(_mm_add_ps(x[-2], x[2]), c_delta));
        x[1] = _mm_add_ps(x[1], _mm_mul_ps(_mm_add_ps(x[-1], x[3]), c_delta));
        x[-2] = _mm_add_ps(x[-2], _mm_mul_ps(_mm_add_ps(x[-4], x[0]), c_gamma));
        x[-1] = _mm_add_ps(x[-1], _mm_mul_ps(_mm_add_ps(x[-3], x[1]), c_gamma));
        x[-4] = _mm_add_ps(x[-4], _mm_mul_ps(_mm_add_ps(x[-6], x[-2]), c_beta));
        x[-3] = _mm_add_ps(x[-3], _mm_mul_ps(_mm_add_ps(x[-5], x[-1]), c_beta));
        x[-6] = _mm_add_ps(x[-6],
                           _mm_mul_ps(_mm_add_ps(x[-8], x[-4]), c_alpha));
        x[-5] = _mm_add_ps(x[-5],
                           _mm_mul_ps(_mm_add_ps(x[-7], x[-3]), c_alpha));
    }
    for (; p < n + 3; p += 2) {
        if (p < n) {
            X[2 * p] = _mm_mul_ps(X[2 * p], k_low);
            X[2 * p + 1] = _mm_mul_ps(X[2 * p + 1], k_low);
        }
        if (p + 1 < n) {
            X[2 * p + 2] = _mm_mul_ps(X[2 * p + 2], k_high);
            X[2 * p + 3] = _mm_mul_ps(X[2 * p + 3], k_high);
        }
        opj_v8dwt_lift_sse(X, p, n, c_delta);
        opj_v8dwt_lift_sse(X, p - 1, n, c_gamma);
        opj_v8dwt_lift_sse(X, p - 2, n, c_beta);
        opj_v8dwt_lift_sse(X, p - 3, n, c_alpha);
    }
}
#endif

#ifdef OPJ_DWT_AVX_DISPATCH
#define OPJ_V8_LD(f, k) _mm256_loadu_ps((f) + 8 * (k))
#define OPJ_V8_ST(f, k, v) _mm256_storeu_ps((f) + 8 * (k), (v))

/* Same as opj_v8dwt_lift_sse(), an element being a __m256 */
static INLINE void opj_v8dwt_lift_avx(OPJ_FLOAT32* OPJ_RESTRICT f,
                                      OPJ_INT32 k, OPJ_INT32 n, __m256 c)
{
    if (k < 0 || k >= n) {
        return;
    }
    if (k == 0) {
        OPJ_V8_ST(f, 0, _mm256_add_ps(OPJ_V8_LD(f, 0),
                                      _mm256_mul_ps(_mm256_add_ps(OPJ_V8_LD(f, 1),
                                              OPJ_V8_LD(f, 1)), c)));
    } else if (k == n - 1) {
        c = _mm256_add_ps(c, c);
        OPJ_V8_ST(f, k, _mm256_add_ps(OPJ_V8_LD(f, k),
                                      _mm256_mul_ps(c, OPJ_V8_LD(f, k - 1))));
    } else {
        OPJ_V8_ST(f, k, _mm256_add_ps(OPJ_V8_LD(f, k),
                                      _mm256_mul_ps(_mm256_add_ps(OPJ_V8_LD(f, k - 1),
                                              OPJ_V8_LD(f, k + 1)), c)));
    }
}

/* Same as opj_v8dwt_decode_fused_sse(), with AVX: the same operations on */
/* the same values, so the same results */
static void opj_v8dwt_decode_fused_avx(opj_v8dwt_t* OPJ_RESTRICT dwt,
                                       OPJ_INT32 a)
{
    OPJ_FLOAT32* OPJ_RESTRICT f = dwt->wavelet[0].f;
    const OPJ_INT32 n = dwt->sn + dwt->dn;
    /* two_invK of opj_v8dwt_decode() */
    const __m256 k_low = _mm256_set1_ps(opj_K);
    const __m256 k_high = _mm256_set1_ps(1.625732422f);
    const __m256 c_delta = _mm256_set1_ps(-opj_dwt_delta);
    const __m256 c_gamma = _mm256_set1_ps(-opj_dwt_gamma);
    const __m256 c_beta = _mm256_set1_ps(-opj_dwt_beta);
    const __m256 c_alpha = _mm256_set1_ps(-opj_dwt_alpha);
    OPJ_INT32 p = a;

    if (a == 1) {
        OPJ_V8_ST(f, 0, _mm256_mul_ps(OPJ_V8_LD(f, 0), k_high));
    }
    for (; p < 4 && p < n + 3; p += 2) {
        if (p < n) {
            OPJ_V8_ST(f, p, _mm256_mul_ps(OPJ_V8_LD(f, p), k_low));
        }
        if (p + 1 < n) {
            OPJ_V8_ST(f, p + 1, _mm256_mul_ps(OPJ_V8_LD(f, p + 1), k_high));
        }
        opj_v8dwt_lift_avx(f, p, n, c_delta);
        opj_v8dwt_lift_avx(f, p - 1, n, c_gamma);
        opj_v8dwt_lift_avx(f, p - 2, n, c_beta);
        opj_v8dwt_lift_avx(f, p - 3, n, c_alpha);
    }
    if (p + 2 < n) {
        /* the elements p - 4 to p - 1, kept in registers from one */
        /* iteration to the next */
        __m256 xm4 = OPJ_V8_LD(f, p - 4);
        __m256 xm3 = OPJ_V8_LD(f, p - 3);
        __m256 xm2 = OPJ_V8_LD(f, p - 2);
        __m256 xm1 = OPJ_V8_LD(f, p - 1);
        for (; p + 2 < n; p += 2) {
            __m256 x0 = _mm256_mul_ps(OPJ_V8_LD(f, p), k_low);
            __m256 x1 = _mm256_mul_ps(OPJ_V8_LD(f, p + 1), k_high);
            x0 = _mm256_add_ps(x0, _mm256_mul_ps(_mm256_add_ps(xm1, x1), c_delta));
            xm1 = _mm256_add_ps(xm1, _mm256_mul_ps(_mm256_add_ps(xm2, x0), c_gamma));
            xm2 = _mm256_add_ps(xm2, _mm256_mul_ps(_mm256_add_ps(xm3, xm1), c_beta));
            xm3 = _mm256_add_ps(xm3, _mm256_mul_ps(_mm256_add_ps(xm4, xm2), c_alpha));
            /* elements p - 4 and p - 3 are final */
            OPJ_V8_ST(f, p - 4, xm4);
            OPJ_V8_ST(f, p - 3, xm3);
            xm4 = xm2;
            xm3 = xm1;
            xm2 = x0;
            xm1 = x1;
        }
        OPJ_V8_ST(f, p - 4, xm4);
        OPJ_V8_ST(f, p - 3, xm3);
        OPJ_V8_ST(f, p - 2, xm2);
        OPJ_V8_ST(f, p - 1, xm1);
    }
    for (; p < n + 3; p += 2) {
        if (p < n) {
            OPJ_V8_ST(f, p, _mm256_mul_ps(OPJ_V8_LD(f, p), k_low));
        }
        if (p + 1 < n) {
            OPJ_V8_ST(f, p + 1, _mm256_mul_ps(OPJ_V8_LD(f, p + 1), k_high));
        }
        opj_v8dwt_lift_avx(f, p, n, c_delta);
        opj_v8dwt_lift_avx(f, p - 1, n, c_gamma);
        opj_v8dwt_lift_avx(f, p - 2, n, c_beta);
        opj_v8dwt_lift_avx(f, p - 3, n, c_alpha);
    }
    _mm256_zeroupper();
}
#endif /* OPJ_DWT_AVX_DISPATCH */

/* <summary>                             */
/* Inverse 9-7 wavelet transform in 1-D. */
/* </summary>                            */
static void opj_v8dwt_decode(opj_v8dwt_t* OPJ_RESTRICT dwt)
{
    OPJ_INT32 a, b;
    /* BUG_WEIRD_TWO_INVK (look for this identifier in tcd.c) */
    /* Historic value for 2 / opj_invK */
    /* Normally, we should use invK, but if we do so, we have failures in the */
    /* conformance test, due to MSE and peak errors significantly higher than */
    /* accepted value */
    /* Due to using two_invK instead of invK, we have to compensate in tcd.c */
    /* the computation of the stepsize for the non LL subbands */
    const float two_invK = 1.625732422f;
    if (dwt->cas == 0) {
        if (!((dwt->dn > 0) || (dwt->sn > 1))) {
            return;
        }
        a = 0;
        b = 1;
    } else {
        if (!((dwt->sn > 0) || (dwt->dn > 1))) {
            return;
        }
        a = 1;
        b = 0;
    }
#ifdef __SSE__
    if (dwt->win_l_x0 == 0 && dwt->win_l_x1 == (OPJ_UINT32)dwt->sn &&
            dwt->win_h_x0 == 0 && dwt->win_h_x1 == (OPJ_UINT32)dwt->dn &&
            dwt->sn + dwt->dn >= 8) {
#ifdef OPJ_DWT_AVX_DISPATCH
        if (opj_dwt_avx_ok()) {
            opj_v8dwt_decode_fused_avx(dwt, a);
            return;
        }
#endif
        opj_v8dwt_decode_fused_sse(dwt, a, two_invK);
        return;
    }
    opj_v8dwt_decode_step1_sse(dwt->wavelet + a, dwt->win_l_x0, dwt->win_l_x1,
                               _mm_set1_ps(opj_K));
    opj_v8dwt_decode_step1_sse(dwt->wavelet + b, dwt->win_h_x0, dwt->win_h_x1,
                               _mm_set1_ps(two_invK));
    opj_v8dwt_decode_step2_sse(dwt->wavelet + b, dwt->wavelet + a + 1,
                               dwt->win_l_x0, dwt->win_l_x1,
                               (OPJ_UINT32)opj_int_min(dwt->sn, dwt->dn - a),
                               _mm_set1_ps(-opj_dwt_delta));
    opj_v8dwt_decode_step2_sse(dwt->wavelet + a, dwt->wavelet + b + 1,
                               dwt->win_h_x0, dwt->win_h_x1,
                               (OPJ_UINT32)opj_int_min(dwt->dn, dwt->sn - b),
                               _mm_set1_ps(-opj_dwt_gamma));
    opj_v8dwt_decode_step2_sse(dwt->wavelet + b, dwt->wavelet + a + 1,
                               dwt->win_l_x0, dwt->win_l_x1,
                               (OPJ_UINT32)opj_int_min(dwt->sn, dwt->dn - a),
                               _mm_set1_ps(-opj_dwt_beta));
    opj_v8dwt_decode_step2_sse(dwt->wavelet + a, dwt->wavelet + b + 1,
                               dwt->win_h_x0, dwt->win_h_x1,
                               (OPJ_UINT32)opj_int_min(dwt->dn, dwt->sn - b),
                               _mm_set1_ps(-opj_dwt_alpha));
#else
    opj_v8dwt_decode_step1(dwt->wavelet + a, dwt->win_l_x0, dwt->win_l_x1,
                           opj_K);
    opj_v8dwt_decode_step1(dwt->wavelet + b, dwt->win_h_x0, dwt->win_h_x1,
                           two_invK);
    opj_v8dwt_decode_step2(dwt->wavelet + b, dwt->wavelet + a + 1,
                           dwt->win_l_x0, dwt->win_l_x1,
                           (OPJ_UINT32)opj_int_min(dwt->sn, dwt->dn - a),
                           -opj_dwt_delta);
    opj_v8dwt_decode_step2(dwt->wavelet + a, dwt->wavelet + b + 1,
                           dwt->win_h_x0, dwt->win_h_x1,
                           (OPJ_UINT32)opj_int_min(dwt->dn, dwt->sn - b),
                           -opj_dwt_gamma);
    opj_v8dwt_decode_step2(dwt->wavelet + b, dwt->wavelet + a + 1,
                           dwt->win_l_x0, dwt->win_l_x1,
                           (OPJ_UINT32)opj_int_min(dwt->sn, dwt->dn - a),
                           -opj_dwt_beta);
    opj_v8dwt_decode_step2(dwt->wavelet + a, dwt->wavelet + b + 1,
                           dwt->win_h_x0, dwt->win_h_x1,
                           (OPJ_UINT32)opj_int_min(dwt->dn, dwt->sn - b),
                           -opj_dwt_alpha);
#endif
}

/* Write back NB_ELTS_V8 rows of rw samples from the interleaved buffer */
static void opj_v8dwt_store_h(const opj_v8_t* OPJ_RESTRICT wavelet,
                              OPJ_FLOAT32* OPJ_RESTRICT aj,
                              OPJ_UINT32 rw,
                              OPJ_SIZE_T w)
{
    OPJ_UINT32 k = 0;
#ifdef OPJ_DWT_AVX_DISPATCH
    if (opj_dwt_avx_ok()) {
        k = opj_v8dwt_store_h_avx(wavelet, aj, rw, w);
    }
#endif
#ifdef __SSE__
    /* Transpose blocks of 4 samples x 4 rows */
    for (; k + 4 <= rw; k += 4) {
        OPJ_UINT32 r;
        for (r = 0; r < NB_ELTS_V8; r += 4) {
            OPJ_FLOAT32* OPJ_RESTRICT dst = aj + k + r * w;
            __m128 r0 = _mm_load_ps(wavelet[k].f + r);
            __m128 r1 = _mm_load_ps(wavelet[k + 1].f + r);
            __m128 r2 = _mm_load_ps(wavelet[k + 2].f + r);
            __m128 r3 = _mm_load_ps(wavelet[k + 3].f + r);
            _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
            _mm_storeu_ps(dst, r0);
            _mm_storeu_ps(dst + w, r1);
            _mm_storeu_ps(dst + 2 * w, r2);
            _mm_storeu_ps(dst + 3 * w, r3);
        }
    }
#endif
    /* To be adapted if NB_ELTS_V8 changes */
    for (; k < rw; k++) {
        aj[k      ] = wavelet[k].f[0];
        aj[k + w  ] = wavelet[k].f[1];
        aj[k + w * 2] = wavelet[k].f[2];
        aj[k + w * 3] = wavelet[k].f[3];
        aj[k + w * 4] = wavelet[k].f[4];
        aj[k + w * 5] = wavelet[k].f[5];
        aj[k + w * 6] = wavelet[k].f[6];
        aj[k + w * 7] = wavelet[k].f[7];
    }
}

/* Horizontal pass of nb_rows rows of rw samples */
static void opj_dwt97_decode_h_rows(opj_v8dwt_t* h,
                                    OPJ_FLOAT32* OPJ_RESTRICT aj,
                                    OPJ_UINT32 rw, OPJ_UINT32 w,
                                    OPJ_UINT32 nb_rows)
{
    OPJ_UINT32 j, k, l;

    for (j = 0; j + (NB_ELTS_V8 - 1) < nb_rows; j += NB_ELTS_V8) {
        opj_v8dwt_interleave_h(h, aj, w, NB_ELTS_V8);
        opj_v8dwt_decode(h);
        opj_v8dwt_store_h(h->wavelet, aj, rw, w);

        aj += (OPJ_SIZE_T)w * NB_ELTS_V8;
    }
    if (j < nb_rows) {
        /* the transform also computes the unused rows */
        memset(h->wavelet, 0, rw * sizeof(opj_v8_t));
        opj_v8dwt_interleave_h(h, aj, w, nb_rows - j);
        opj_v8dwt_decode(h);
        for (k = 0; k < rw; k++) {
            for (l = 0; l < nb_rows - j; l++) {
                aj[k + (OPJ_SIZE_T)w * l] = h->wavelet[k].f[l];
            }
        }
    }
}

/* Vertical pass of nb_columns columns of rh samples. v->wavelet has */
/* NB_GROUPS_V8 buffers of stride elements */
static void opj_dwt97_decode_v_columns(opj_v8dwt_t* v, OPJ_SIZE_T stride,
                                       OPJ_FLOAT32* OPJ_RESTRICT aj,
                                       OPJ_UINT32 rh, OPJ_UINT32 w,
                                       OPJ_UINT32 nb_columns)
{
    opj_v8dwt_t vg = *v;
    OPJ_UINT32 j, k, g;

    /* NB_GROUPS_V8 groups of NB_ELTS_V8 columns at a time, so */
    /* that whole cache lines of the tile are read and written */
    for (j = nb_columns; j > (NB_GROUPS_V8 * NB_ELTS_V8 - 1);
            j -= NB_GROUPS_V8 * NB_ELTS_V8) {
        opj_v8dwt_interleave_v_groups(v, stride, aj, w);
        for (g = 0; g < NB_GROUPS_V8; ++g) {
            vg.wavelet = v->wavelet + g * stride;
            opj_v8dwt_decode(&vg);
        }

        for (k = 0; k < rh; ++k) {
            for (g = 0; g < NB_GROUPS_V8; ++g) {
                memcpy(&aj[k * (OPJ_SIZE_T)w + g * NB_ELTS_V8],
                       &v->wavelet[g * stride + k],
                       NB_ELTS_V8 * sizeof(OPJ_FLOAT32));
            }
        }
        aj += NB_GROUPS_V8 * NB_ELTS_V8;
    }
    while (j > 0) {
        const OPJ_UINT32 n = opj_uint_min(j, NB_ELTS_V8);

        if (n < NB_ELTS_V8) {
            /* the transform also computes the unused columns */
            memset(v->wavelet, 0, rh * sizeof(opj_v8_t));
        }
        opj_v8dwt_interleave_v(v, aj, w, n);
        opj_v8dwt_decode(v);

        for (k = 0; k < rh; ++k) {
            memcpy(&aj[k * (OPJ_SIZE_T)w], &v->wavelet[k], n * sizeof(OPJ_FLOAT32));
        }
        aj += n;
        j -= n;
    }
}

/* Set up the transform of one dimension of a resolution level */
static void opj_dwt97_set_level(opj_v8dwt_t* d, OPJ_INT32 prev0,
                                OPJ_INT32 prev1, OPJ_INT32 cur0, OPJ_INT32 cur1)
{
    d->sn = prev1 - prev0;
    d->dn = (cur1 - cur0) - d->sn;
    d->cas = cur0 % 2;
    d->win_l_x0 = 0;
    d->win_l_x1 = (OPJ_UINT32)d->sn;
    d->win_h_x0 = 0;
    d->win_h_x1 = (OPJ_UINT32)d->dn;
}

/* Part of a pass of the level that computes resolution resno: count rows */
/* (horizontal) or columns (vertical) from first on */
static OPJ_BOOL opj_dwt97_decode_part(opj_tcd_tilecomp_t* OPJ_RESTRICT tilec,
                                      OPJ_UINT32 resno, OPJ_BOOL vertical,
                                      OPJ_UINT32 first, OPJ_UINT32 count)
{
    const opj_tcd_resolution_t* res = tilec->resolutions + resno;
    const opj_tcd_resolution_t* full = tilec->resolutions +
                                       tilec->minimum_num_resolutions - 1;
    const OPJ_UINT32 w = (OPJ_UINT32)(full->x1 - full->x0);
    const OPJ_UINT32 rw = (OPJ_UINT32)(res->x1 - res->x0);
    const OPJ_UINT32 rh = (OPJ_UINT32)(res->y1 - res->y0);
    const OPJ_SIZE_T len = vertical ? rh : rw;
    OPJ_FLOAT32* data = (OPJ_FLOAT32*) tilec->data;
    opj_v8dwt_t d;

    if (len == 0 || count == 0) {
        return OPJ_TRUE;
    }
    if (len > SIZE_MAX / (NB_GROUPS_V8 * sizeof(opj_v8_t))) {
        return OPJ_FALSE;
    }
    d.wavelet = (opj_v8_t*) opj_aligned_malloc((vertical ? NB_GROUPS_V8 : 1) *
                len * sizeof(opj_v8_t));
    if (!d.wavelet) {
        /* FIXME event manager error callback */
        return OPJ_FALSE;
    }
    if (vertical) {
        opj_dwt97_set_level(&d, res[-1].y0, res[-1].y1, res->y0, res->y1);
        opj_dwt97_decode_v_columns(&d, len, data + first, rh, w, count);
    } else {
        opj_dwt97_set_level(&d, res[-1].x0, res[-1].x1, res->x0, res->x1);
        opj_dwt97_decode_h_rows(&d, data + first * (OPJ_SIZE_T)w, rw, w, count);
    }
    opj_aligned_free(d.wavelet);
    return OPJ_TRUE;
}

/* <summary>                             */
/* Inverse 9-7 wavelet transform in 2-D. */
/* </summary>                            */
static
OPJ_BOOL opj_dwt_decode_tile_97(opj_tcd_tilecomp_t* OPJ_RESTRICT tilec,
                                OPJ_UINT32 numres)
{
    OPJ_UINT32 resno;

    for (resno = 1; resno < numres; ++resno) {
        const opj_tcd_resolution_t* res = tilec->resolutions + resno;
        if (!opj_dwt97_decode_part(tilec, resno, OPJ_FALSE, 0,
                                   (OPJ_UINT32)(res->y1 - res->y0)) ||
                !opj_dwt97_decode_part(tilec, resno, OPJ_TRUE, 0,
                                       (OPJ_UINT32)(res->x1 - res->x0))) {
            return OPJ_FALSE;
        }
    }
    return OPJ_TRUE;
}

/* With several threads, the thread that ends the last job of a stage (the */
/* code-blocks, then each pass of each level) submits the next one, so the */
/* threads don't wait for all the components to be at the same stage. */
#define OPJ_DWT97_MAX_JOBS 32
/* Levels up to this number of samples are not worth a job of their own */
#define OPJ_DWT97_SMALL (128 * 128)

typedef struct {
    opj_dwt97_chain_t* chain;
    OPJ_UINT32 first;
    OPJ_UINT32 count;
} opj_dwt97_job_t;

struct opj_dwt97_chain {
    opj_thread_pool_t* tp;
    opj_tcd_tilecomp_t* tilec;
    OPJ_UINT32 numres;
    volatile OPJ_BOOL* pret;
    opj_mutex_t* mutex;
    OPJ_UINT32 pending;         /* jobs of the current stage, under mutex */
    /* the current stage, set before its jobs are submitted */
    OPJ_UINT32 resno;
    OPJ_BOOL vertical;
    opj_dwt97_job_t jobs[OPJ_DWT97_MAX_JOBS];
};

static void opj_dwt97_job_func(void* user_data, opj_tls_t* tls)
{
    opj_dwt97_job_t* job = (opj_dwt97_job_t*) user_data;
    opj_dwt97_chain_t* chain = job->chain;
    (void)tls;

    if (*chain->pret && !opj_dwt97_decode_part(chain->tilec, chain->resno,
            chain->vertical, job->first, job->count)) {
        *chain->pret = OPJ_FALSE;
    }
    opj_dwt97_chain_job_done(chain);
}

static void opj_dwt97_chain_next_stage(opj_dwt97_chain_t* chain)
{
    const opj_tcd_resolution_t* res;
    OPJ_UINT32 extent, step, num_jobs, i;

    if (chain->resno == 0) {
        /* All the code-blocks are decoded */
        while (chain->resno + 1 < chain->numres) {
            res = chain->tilec->resolutions + chain->resno + 1;
            if ((OPJ_SIZE_T)(res->x1 - res->x0) * (OPJ_SIZE_T)(res->y1 - res->y0) >
                    OPJ_DWT97_SMALL) {
                break;
            }
            ++chain->resno;
        }
        if (*chain->pret &&
                !opj_dwt_decode_tile_97(chain->tilec, chain->resno + 1)) {
            *chain->pret = OPJ_FALSE;
        }
        chain->vertical = OPJ_TRUE;
    }
    if (chain->vertical) {
        ++chain->resno;
    }
    chain->vertical = !chain->vertical;
    if (chain->resno >= chain->numres || !*chain->pret) {
        return;
    }

    res = chain->tilec->resolutions + chain->resno;
    extent = (OPJ_UINT32)(chain->vertical ? res->x1 - res->x0 :
                          res->y1 - res->y0);
    num_jobs = opj_uint_min(OPJ_DWT97_MAX_JOBS,
                            2U * (OPJ_UINT32)opj_thread_pool_get_thread_count(chain->tp));
    /* Whole groups of columns or rows */
    step = opj_uint_ceildiv(extent, num_jobs);
    step = opj_uint_ceildiv(step, NB_GROUPS_V8 * NB_ELTS_V8) *
           (NB_GROUPS_V8 * NB_ELTS_V8);
    num_jobs = opj_uint_ceildiv(extent, step);

    chain->pending = num_jobs;
    for (i = 0; i < num_jobs; ++i) {
        chain->jobs[i].chain = chain;
        chain->jobs[i].first = i * step;
        chain->jobs[i].count = opj_uint_min(step, extent - i * step);
    }
    /* The last job started can end the stage and reuse chain->jobs: num_jobs */
    /* is local, and job 0 is kept for this thread, so that cannot happen */
    /* before the loop is over */
    for (i = 1; i < num_jobs; ++i) {
        if (!opj_thread_pool_submit_next_job(chain->tp, opj_dwt97_job_func,
                                             &chain->jobs[i])) {
            opj_dwt97_job_func(&chain->jobs[i], NULL);
        }
    }
    opj_dwt97_job_func(&chain->jobs[0], NULL);
}

opj_dwt97_chain_t* opj_dwt97_chain_create(opj_thread_pool_t* tp,
        opj_tcd_tilecomp_t* tilec, OPJ_UINT32 numres, volatile OPJ_BOOL* pret)
{
    opj_dwt97_chain_t* chain = (opj_dwt97_chain_t*) opj_calloc(1, sizeof(*chain));
    if (!chain) {
        return NULL;
    }
    chain->mutex = opj_mutex_create();
    if (!chain->mutex) {
        opj_free(chain);
        return NULL;
    }
    chain->tp = tp;
    chain->tilec = tilec;
    chain->numres = numres;
    chain->pret = pret;
    return chain;
}

void opj_dwt97_chain_add_job(opj_dwt97_chain_t* chain)
{
    opj_mutex_lock(chain->mutex);
    ++chain->pending;
    opj_mutex_unlock(chain->mutex);
}

void opj_dwt97_chain_job_done(opj_dwt97_chain_t* chain)
{
    OPJ_BOOL last;
    opj_mutex_lock(chain->mutex);
    last = --chain->pending == 0;
    opj_mutex_unlock(chain->mutex);
    if (last) {
        opj_dwt97_chain_next_stage(chain);
    }
}

void opj_dwt97_chain_destroy(opj_dwt97_chain_t* chain)
{
    if (chain) {
        opj_mutex_destroy(chain->mutex);
        opj_free(chain);
    }
}

#ifdef OPJ_DWT97_STRIPS
/* Inverse 9-7 transform of a whole tile, strip by strip: each level takes its */
/* next low pass rows from the level below, which computes them when they are */
/* missing, and decodes its code-blocks when it reaches them. The operations on */
/* each sample are those of opj_v8dwt_decode_fused_avx(). */

/* Low pass rows of a strip, which has twice as many rows */
#define OPJ_STRIP_N 8
/* Subband rows whose code-blocks are decoded at a time: the tallest ones */
#define OPJ_STRIP_BAND_ROWS 64
/* The most rows a strip computes: the last one goes on to the end */
#define OPJ_STRIP_MAX_ROWS (2 * OPJ_STRIP_N + 5)
/* Columns that may be read or written past the end of a row */
#define OPJ_STRIP_PAD 24

/* A resolution level of a component */
typedef struct {
    OPJ_UINT32 rw, rh;          /* size of the level */
    OPJ_UINT32 snh, dnh;        /* number of low and high pass columns */
    OPJ_UINT32 snv, dnv;        /* number of low and high pass rows */
    OPJ_UINT32 next;            /* first low pass row still to be done */
    OPJ_UINT32 done;            /* number of rows computed */
    /* HL, LH and HH: the rows of code-blocks that next is in, not dequantized. */
    /* Not set, to be taken as zeros, unless data */
    OPJ_INT16* band[3];
    OPJ_BOOL data[3];
    OPJ_SIZE_T band_stride;
    OPJ_FLOAT32 stepsize[3];
    OPJ_FLOAT32* state;         /* 4 rows that the vertical pass goes on with */
    OPJ_FLOAT32* out;           /* the last out_rows (a power of 2) rows computed */
    OPJ_UINT32 out_rows;
    OPJ_SIZE_T stride;          /* of state and out, and of tmp when computing it */
} opj_strip_level_t;

typedef struct {
    opj_tcd_t* tcd;
    opj_t1_t* t1;
    opj_event_mgr_t* manager;
    OPJ_UINT32 first;           /* first resolution computed in strips */
    OPJ_UINT32 last;            /* the one of the picture */
    OPJ_FLOAT32* tmp[2];        /* low and high pass rows after the horizontal pass */
    void* mem;
    opj_strip_level_t* levels;  /* per component, from resolution first - 1 on */
} opj_strips_t;

/* x += (a + b) * c */
#define OPJ_STRIP_LIFT(x, a, b, c) \
    x = _mm256_add_ps(x, _mm256_mul_ps(_mm256_add_ps(a, b), c))

/* The body of opj_v8dwt_decode_fused_avx(): x0 and x1 are the next low and */
/* high pass elements, already scaled, and xm4 and xm3 become final */
#define OPJ_STRIP_STEP(x0, x1, xm4, xm3, xm2, xm1) \
    do { \
        OPJ_STRIP_LIFT(x0, xm1, x1, c_delta); \
        OPJ_STRIP_LIFT(xm1, xm2, x0, c_gamma); \
        OPJ_STRIP_LIFT(xm2, xm3, xm1, c_beta); \
        OPJ_STRIP_LIFT(xm3, xm4, xm2, c_alpha); \
    } while (0)

/* The first 4 elements, scaled. As those of opj_v8dwt_lift_avx(), the first */
/* and the last element have the same neighbour on both sides */
#define OPJ_STRIP_HEAD(x0, x1, x2, x3) \
    do { \
        OPJ_STRIP_LIFT(x0, x1, x1, c_delta); \
        OPJ_STRIP_LIFT(x2, x1, x3, c_delta); \
        OPJ_STRIP_LIFT(x1, x0, x2, c_gamma); \
        OPJ_STRIP_LIFT(x0, x1, x1, c_beta); \
    } while (0)

/* The last 4 elements, of an even number */
#define OPJ_STRIP_TAIL_EVEN(xm4, xm3, xm2, xm1) \
    do { \
        OPJ_STRIP_LIFT(xm1, xm2, xm2, c_gamma); \
        OPJ_STRIP_LIFT(xm2, xm3, xm1, c_beta); \
        OPJ_STRIP_LIFT(xm3, xm4, xm2, c_alpha); \
        OPJ_STRIP_LIFT(xm1, xm2, xm2, c_alpha); \
    } while (0)

/* The last 5 elements, of an odd number, x0 being scaled */
#define OPJ_STRIP_TAIL_ODD(x0, xm4, xm3, xm2, xm1) \
    do { \
        OPJ_STRIP_STEP(x0, xm1, xm4, xm3, xm2, xm1); \
        OPJ_STRIP_LIFT(x0, xm1, xm1, c_beta); \
        OPJ_STRIP_LIFT(xm1, xm2, x0, c_alpha); \
    } while (0)

/* two_invK of opj_v8dwt_decode() is 1.625732422f */
#define OPJ_STRIP_CONSTANTS \
    const __m256 k_low = _mm256_set1_ps(opj_K); \
    const __m256 k_high = _mm256_set1_ps(1.625732422f); \
    const __m256 c_delta = _mm256_set1_ps(-opj_dwt_delta); \
    const __m256 c_gamma = _mm256_set1_ps(-opj_dwt_gamma); \
    const __m256 c_beta = _mm256_set1_ps(-opj_dwt_beta); \
    const __m256 c_alpha = _mm256_set1_ps(-opj_dwt_alpha)

#define OPJ_STRIP_TRANSPOSE(v) \
    OPJ_TRANSPOSE8_PS((v)[0], (v)[1], (v)[2], (v)[3], (v)[4], (v)[5], (v)[6], (v)[7])

/* 8 columns of 8 rows of a subband from row b of those kept, dequantized as by */
/* opj_t1_clbl_decode_processor() */
static INLINE void opj_strip_load_band(const opj_strip_level_t* lev,
                                       OPJ_UINT32 bandno, OPJ_UINT32 b,
                                       OPJ_UINT32 col, __m256* OPJ_RESTRICT v)
{
    const OPJ_SIZE_T stride = lev->band_stride;
    const OPJ_INT16* src = lev->band[bandno] + b * stride + col;
    const __m256 stepsize = _mm256_set1_ps(lev->stepsize[bandno]);
    OPJ_UINT32 k;

    if (!lev->data[bandno]) {
        for (k = 0; k < 8; ++k) {
            v[k] = _mm256_setzero_ps();
        }
        return;
    }
    for (k = 0; k < 8; ++k) {
        v[k] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
                _mm_loadu_si128((const __m128i*)(src + k * stride)))), stepsize);
    }
    OPJ_STRIP_TRANSPOSE(v);
}

/* Horizontal pass of 8 rows: of LL, at low, and HL, or of LH and HH if low is */
/* NULL. b is their first row in the subbands kept */
static void opj_strip_decode_h(const opj_strip_level_t* lev,
                               const OPJ_FLOAT32* low, OPJ_SIZE_T low_stride,
                               OPJ_UINT32 b, OPJ_FLOAT32* OPJ_RESTRICT dst)
{
    OPJ_STRIP_CONSTANTS;
    const OPJ_UINT32 sn = lev->snh;
    const OPJ_UINT32 dn = lev->dnh;
    __m256 lo[8], hi[8];
    __m256 out[32];             /* the elements computed, not written yet */
    __m256 xm4, xm3, xm2, xm1;
    OPJ_UINT32 i, q, k, num_out = 0;

    xm4 = xm3 = xm2 = xm1 = _mm256_setzero_ps();
    for (i = 0; i < sn; i += 8) {
        const OPJ_UINT32 end = opj_uint_min(8, dn - i);

        if (low) {
            for (k = 0; k < 8; ++k) {
                lo[k] = _mm256_loadu_ps(low + i + k * low_stride);
            }
            OPJ_STRIP_TRANSPOSE(lo);
        } else {
            opj_strip_load_band(lev, 1, b, i, lo);
        }
        opj_strip_load_band(lev, low ? 0 : 2, b, i, hi);

        q = 0;
        if (i == 0) {
            xm4 = _mm256_mul_ps(lo[0], k_low);
            xm3 = _mm256_mul_ps(hi[0], k_high);
            xm2 = _mm256_mul_ps(lo[1], k_low);
            xm1 = _mm256_mul_ps(hi[1], k_high);
            OPJ_STRIP_HEAD(xm4, xm3, xm2, xm1);
            q = 2;
        }
        for (; q < end; ++q) {
            __m256 x0 = _mm256_mul_ps(lo[q], k_low);
            __m256 x1 = _mm256_mul_ps(hi[q], k_high);
            OPJ_STRIP_STEP(x0, x1, xm4, xm3, xm2, xm1);
            out[num_out++] = xm4;
            out[num_out++] = xm3;
            xm4 = xm2;
            xm3 = xm1;
            xm2 = x0;
            xm1 = x1;
        }
        if (i + 8 >= sn) {
            if (sn > dn) {
                __m256 x0 = _mm256_mul_ps(lo[end], k_low);
                OPJ_STRIP_TAIL_ODD(x0, xm4, xm3, xm2, xm1);
                out[num_out + 4] = x0;
            } else {
                OPJ_STRIP_TAIL_EVEN(xm4, xm3, xm2, xm1);
            }
            out[num_out] = xm4;
            out[num_out + 1] = xm3;
            out[num_out + 2] = xm2;
            out[num_out + 3] = xm1;
            /* the last block is written whole, there is room for it */
            num_out = (num_out + 4 + (sn - dn) + 7) & ~7U;
        }

        for (q = 0; q + 8 <= num_out; q += 8) {
            OPJ_STRIP_TRANSPOSE(out + q);
            for (k = 0; k < 8; ++k) {
                _mm256_storeu_ps(dst + k * lev->stride, out[q + k]);
            }
            dst += 8;
        }
        /* 4 elements are left, but at the end */
        for (k = 0; q < num_out; ++q, ++k) {
            out[k] = out[q];
        }
        num_out = k;
    }
    _mm256_zeroupper();
}

/* Vertical pass of 16 columns of a strip: num rows of the low pass half l and */
/* of the high pass half h, and one more of l if odd. Computes the rows */
/* rows[0] to rows[2 * num - 1], but for the first 4 in the first strip, and */
/* those that are left in the last one */
static void opj_strip_decode_v(const OPJ_FLOAT32* OPJ_RESTRICT l, OPJ_SIZE_T lw,
                               const OPJ_FLOAT32* OPJ_RESTRICT h, OPJ_SIZE_T hw,
                               OPJ_FLOAT32* OPJ_RESTRICT state, OPJ_SIZE_T sw,
                               OPJ_FLOAT32* const* rows, OPJ_SIZE_T col,
                               OPJ_UINT32 num, OPJ_BOOL first, OPJ_BOOL last,
                               OPJ_BOOL odd)
{
    OPJ_STRIP_CONSTANTS;
    /* a and b are 8 columns each */
    __m256 am4, am3, am2, am1, bm4, bm3, bm2, bm1;
    OPJ_UINT32 q = 0;

    if (first) {
        am4 = _mm256_mul_ps(_mm256_loadu_ps(l), k_low);
        bm4 = _mm256_mul_ps(_mm256_loadu_ps(l + 8), k_low);
        am3 = _mm256_mul_ps(_mm256_loadu_ps(h), k_high);
        bm3 = _mm256_mul_ps(_mm256_loadu_ps(h + 8), k_high);
        am2 = _mm256_mul_ps(_mm256_loadu_ps(l + lw), k_low);
        bm2 = _mm256_mul_ps(_mm256_loadu_ps(l + lw + 8), k_low);
        am1 = _mm256_mul_ps(_mm256_loadu_ps(h + hw), k_high);
        bm1 = _mm256_mul_ps(_mm256_loadu_ps(h + hw + 8), k_high);
        OPJ_STRIP_HEAD(am4, am3, am2, am1);
        OPJ_STRIP_HEAD(bm4, bm3, bm2, bm1);
        q = 2;
        l += 2 * lw;
        h += 2 * hw;
    } else {
        am4 = _mm256_loadu_ps(state);
        bm4 = _mm256_loadu_ps(state + 8);
        am3 = _mm256_loadu_ps(state + sw);
        bm3 = _mm256_loadu_ps(state + sw + 8);
        am2 = _mm256_loadu_ps(state + 2 * sw);
        bm2 = _mm256_loadu_ps(state + 2 * sw + 8);
        am1 = _mm256_loadu_ps(state + 3 * sw);
        bm1 = _mm256_loadu_ps(state + 3 * sw + 8);
    }
    for (; q < num; ++q) {
        OPJ_FLOAT32* OPJ_RESTRICT d0 = rows[2 * q] + col;
        OPJ_FLOAT32* OPJ_RESTRICT d1 = rows[2 * q + 1] + col;
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(l), k_low);
        __m256 b0 = _mm256_mul_ps(_mm256_loadu_ps(l + 8), k_low);
        __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(h), k_high);
        __m256 b1 = _mm256_mul_ps(_mm256_loadu_ps(h + 8), k_high);
        OPJ_STRIP_STEP(a0, a1, am4, am3, am2, am1);
        OPJ_STRIP_STEP(b0, b1, bm4, bm3, bm2, bm1);
        _mm256_storeu_ps(d0, am4);
        _mm256_storeu_ps(d0 + 8, bm4);
        _mm256_storeu_ps(d1, am3);
        _mm256_storeu_ps(d1 + 8, bm3);
        am4 = am2;
        am3 = am1;
        am2 = a0;
        am1 = a1;
        bm4 = bm2;
        bm3 = bm1;
        bm2 = b0;
        bm1 = b1;
        l += lw;
        h += hw;
    }
    if (last) {
        if (odd) {
            __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(l), k_low);
            __m256 b0 = _mm256_mul_ps(_mm256_loadu_ps(l + 8), k_low);
            OPJ_STRIP_TAIL_ODD(a0, am4, am3, am2, am1);
            OPJ_STRIP_TAIL_ODD(b0, bm4, bm3, bm2, bm1);
            _mm256_storeu_ps(rows[2 * q + 4] + col, a0);
            _mm256_storeu_ps(rows[2 * q + 4] + col + 8, b0);
        } else {
            OPJ_STRIP_TAIL_EVEN(am4, am3, am2, am1);
            OPJ_STRIP_TAIL_EVEN(bm4, bm3, bm2, bm1);
        }
        _mm256_storeu_ps(rows[2 * q] + col, am4);
        _mm256_storeu_ps(rows[2 * q] + col + 8, bm4);
        _mm256_storeu_ps(rows[2 * q + 1] + col, am3);
        _mm256_storeu_ps(rows[2 * q + 1] + col + 8, bm3);
        _mm256_storeu_ps(rows[2 * q + 2] + col, am2);
        _mm256_storeu_ps(rows[2 * q + 2] + col + 8, bm2);
        _mm256_storeu_ps(rows[2 * q + 3] + col, am1);
        _mm256_storeu_ps(rows[2 * q + 3] + col + 8, bm1);
    } else {
        _mm256_storeu_ps(state, am4);
        _mm256_storeu_ps(state + 8, bm4);
        _mm256_storeu_ps(state + sw, am3);
        _mm256_storeu_ps(state + sw + 8, bm3);
        _mm256_storeu_ps(state + 2 * sw, am2);
        _mm256_storeu_ps(state + 2 * sw + 8, bm2);
        _mm256_storeu_ps(state + 3 * sw, am1);
        _mm256_storeu_ps(state + 3 * sw + 8, bm1);
    }
    _mm256_zeroupper();
}

/* Decodes the code-blocks of the next OPJ_STRIP_BAND_ROWS rows of a level */
static OPJ_BOOL opj_strip_decode_cblks(opj_strips_t* s, opj_strip_level_t* lev,
                                       const opj_tcd_resolution_t* res)
{
    OPJ_UINT32 bandno, precno, cblkno;

    for (bandno = 0; bandno < 3; ++bandno) {
        const opj_tcd_band_t* band = res->bands + bandno;

        lev->data[bandno] = OPJ_FALSE;
        for (precno = 0; precno < res->pw * res->ph; ++precno) {
            const opj_tcd_precinct_t* precinct = band->precincts + precno;

            for (cblkno = 0; cblkno < precinct->cw * precinct->ch; ++cblkno) {
                opj_tcd_cblk_dec_t* cblk = precinct->cblks.dec + cblkno;
                const OPJ_UINT32 y = (OPJ_UINT32)(cblk->y0 - band->y0) - lev->next;

                /* y wraps around for those before */
                if (y >= OPJ_STRIP_BAND_ROWS || cblk->numchunks == 0 ||
                        cblk->x0 >= cblk->x1 || cblk->y0 >= cblk->y1) {
                    continue;
                }
                if (!lev->data[bandno]) {
                    lev->data[bandno] = OPJ_TRUE;
                    memset(lev->band[bandno], 0,
                           OPJ_STRIP_BAND_ROWS * lev->band_stride * sizeof(OPJ_INT16));
                }
                if (!opj_t1_decode_cblk_int16(s->t1, cblk, band->bandno, s->manager,
                                              lev->band[bandno] + y * lev->band_stride +
                                              (cblk->x0 - band->x0),
                                              lev->band_stride)) {
                    return OPJ_FALSE;
                }
            }
        }
    }
    return OPJ_TRUE;
}

/* Computes the next strip of resolution resno */
static OPJ_BOOL opj_strip_decode_next(opj_strips_t* s, OPJ_UINT32 compno,
                                      OPJ_UINT32 resno)
{
    static const OPJ_FLOAT32 zeros[16] = { 0 };
    opj_tcd_tilecomp_t* tilec = s->tcd->tcd_image->tiles->comps + compno;
    opj_strip_level_t* lev = s->levels + compno * (s->last - s->first + 2) +
                             resno - s->first + 1;
    opj_strip_level_t* low = lev - 1;
    const OPJ_UINT32 i = lev->next;
    const OPJ_UINT32 b = i & (OPJ_STRIP_BAND_ROWS - 1);
    const OPJ_UINT32 nl = opj_uint_min(OPJ_STRIP_N, lev->snv - i);
    const OPJ_UINT32 nh = opj_uint_min(OPJ_STRIP_N, lev->dnv - i);
    const OPJ_BOOL last = i + nl == lev->snv;
    const OPJ_SIZE_T w = lev->stride;
    /* rows[r] is row 2 * i - 4 + r of the level */
    const OPJ_UINT32 first_row = i ? 0 : 4;
    const OPJ_UINT32 num_rows = 2 * nh + (last ? 4 + nl - nh : 0);
    OPJ_FLOAT32* rows[OPJ_STRIP_MAX_ROWS];
    /* for the last columns of the picture, which has no padding */
    OPJ_FLOAT32 part[OPJ_STRIP_MAX_ROWS * 16];
    OPJ_FLOAT32* part_rows[OPJ_STRIP_MAX_ROWS];
    OPJ_UINT32 r, col;
    OPJ_BOOL high;

    while (low->done < i + nl) {
        if (!opj_strip_decode_next(s, compno, resno - 1)) {
            return OPJ_FALSE;
        }
    }
    if (b == 0 && !opj_strip_decode_cblks(s, lev, tilec->resolutions + resno)) {
        return OPJ_FALSE;
    }

    high = lev->data[1] || lev->data[2];
    opj_strip_decode_h(lev, low->out + (i & (low->out_rows - 1)) * low->stride,
                       low->stride, b, s->tmp[0]);
    if (high) {
        opj_strip_decode_h(lev, NULL, 0, b, s->tmp[1]);
    }

    for (r = first_row; r < num_rows; ++r) {
        const OPJ_UINT32 y = 2 * i + r - 4;
        rows[r] = resno == s->last ?
                  (OPJ_FLOAT32*)tilec->data + y * (OPJ_SIZE_T)lev->rw :
                  lev->out + (y & (lev->out_rows - 1)) * w;
        part_rows[r] = part + r * 16;
    }
    for (col = 0; col < lev->rw; col += 16) {
        const OPJ_BOOL is_part = resno == s->last && col + 16 > lev->rw;

        opj_strip_decode_v(s->tmp[0] + col, w, high ? s->tmp[1] + col : zeros,
                           high ? w : 0, lev->state + col, w,
                           is_part ? part_rows : rows, is_part ? 0 : col,
                           nh, i == 0, last, nl > nh);
        for (r = first_row; is_part && r < num_rows; ++r) {
            memcpy(rows[r] + col, part_rows[r], (lev->rw - col) * sizeof(OPJ_FLOAT32));
        }
    }
    lev->next = i + nl;
    lev->done = last ? lev->rh : 2 * lev->next - 4;
    return OPJ_TRUE;
}

/* The next count bytes of s->mem, or only counts them if it is NULL */
static void* opj_strip_take(const opj_strips_t* s, OPJ_SIZE_T* used, OPJ_SIZE_T count)
{
    void* p = s->mem ? (OPJ_BYTE*)s->mem + *used : NULL;
    *used += (count + 63U) & ~(OPJ_SIZE_T)63U;
    return p;
}

/* Sets the sizes of the buffers, and their addresses if s->mem isn't NULL. */
/* Returns the size of s->mem */
static OPJ_SIZE_T opj_strip_set_buffers(opj_strips_t* s)
{
    opj_strip_level_t* lev = s->levels;
    OPJ_UINT32 compno, resno, bandno;
    OPJ_SIZE_T used = 0, tmp_size;

    for (compno = 0; compno < s->tcd->image->numcomps; ++compno) {
        const opj_tcd_tilecomp_t* tilec = s->tcd->tcd_image->tiles->comps + compno;
        const opj_tcd_resolution_t* res = tilec->resolutions + s->first - 1;

        for (resno = s->first - 1; resno <= s->last; ++resno, ++res, ++lev) {
            lev->rw = (OPJ_UINT32)res->x1;
            lev->rh = (OPJ_UINT32)res->y1;
            lev->stride = (lev->rw + OPJ_STRIP_PAD + 15U) & ~15U;
            if (resno < s->last) {
                /* a strip is computed when less than OPJ_STRIP_N rows are left */
                lev->out_rows = 4 * OPJ_STRIP_N;
                while (resno < s->first && lev->out_rows < lev->rh) {
                    lev->out_rows *= 2;
                }
                lev->out = (OPJ_FLOAT32*)opj_strip_take(s, &used,
                           lev->out_rows * lev->stride * sizeof(OPJ_FLOAT32));
            }
            if (resno < s->first) {
                continue;
            }
            lev->snh = (OPJ_UINT32)res[-1].x1;
            lev->dnh = lev->rw - lev->snh;
            lev->snv = (OPJ_UINT32)res[-1].y1;
            lev->dnv = lev->rh - lev->snv;
            lev->band_stride = (lev->snh + OPJ_STRIP_PAD + 31U) & ~31U;
            for (bandno = 0; bandno < 3; ++bandno) {
                lev->stepsize[bandno] = 0.5f * res->bands[bandno].stepsize;
                lev->band[bandno] = (OPJ_INT16*)opj_strip_take(s, &used,
                                    OPJ_STRIP_BAND_ROWS * lev->band_stride *
                                    sizeof(OPJ_INT16));
            }
            lev->state = (OPJ_FLOAT32*)opj_strip_take(s, &used, 4 * lev->stride *
                         sizeof(OPJ_FLOAT32));
        }
    }
    tmp_size = OPJ_STRIP_N * lev[-1].stride * sizeof(OPJ_FLOAT32);
    s->tmp[0] = (OPJ_FLOAT32*)opj_strip_take(s, &used, tmp_size);
    s->tmp[1] = (OPJ_FLOAT32*)opj_strip_take(s, &used, tmp_size);
    return used;
}

/* Decodes the tile, once the buffers are allocated */
static OPJ_BOOL opj_strip_decode_tile(opj_strips_t* s)
{
    const OPJ_UINT32 num_levels = s->last - s->first + 2;
    const OPJ_UINT32 numcomps = s->tcd->image->numcomps;
    const opj_strip_level_t* top = s->levels + num_levels - 1;
    volatile OPJ_BOOL ret = OPJ_TRUE;
    OPJ_UINT32 compno, y;

    /* The small resolutions as usual, in the tile-components */
    for (compno = 0; compno < numcomps && ret; ++compno) {
        opj_t1_decode_cblks(s->tcd, &ret, s->tcd->tcd_image->tiles->comps + compno,
                            s->first, s->tcd->tcp->tccps + compno, s->manager, NULL,
                            OPJ_FALSE, NULL);
    }
    opj_thread_pool_wait_completion(s->tcd->thread_pool, 0);
    for (compno = 0; compno < numcomps && ret; ++compno) {
        opj_tcd_tilecomp_t* tilec = s->tcd->tcd_image->tiles->comps + compno;
        opj_strip_level_t* low = s->levels + compno * num_levels;

        ret = opj_dwt_decode_tile_97(tilec, s->first);
        for (y = 0; y < low->rh; ++y) {
            memcpy(low->out + y * low->stride, tilec->data + y * (OPJ_SIZE_T)top->rw,
                   low->rw * sizeof(OPJ_FLOAT32));
        }
        low->done = low->rh;
    }

    while (ret && top->done < top->rh) {
        y = top->done;
        for (compno = 0; compno < numcomps && ret; ++compno) {
            ret = opj_strip_decode_next(s, compno, s->last);
        }
        if (ret) {
            opj_tcd_finish_rows(s->tcd, y, top->done);
        }
    }
    return ret;
}

OPJ_BOOL opj_dwt97_decode_strips(opj_tcd_t* tcd, opj_event_mgr_t* p_manager,
                                 OPJ_BOOL* p_done)
{
    const opj_tcd_tilecomp_t* tilec = tcd->tcd_image->tiles->comps;
    opj_strips_t s;
    OPJ_BOOL ret = OPJ_TRUE;

    memset(&s, 0, sizeof(s));
    s.tcd = tcd;
    s.manager = p_manager;
    s.last = tilec->minimum_num_resolutions - 1;
    /* The small levels are done as a whole */
    s.first = 1;
    while (s.first <= s.last && (tilec->resolutions[s.first].x1 <= 64 ||
                                 tilec->resolutions[s.first].y1 <= 64)) {
        ++s.first;
    }
    if (s.first > s.last) {
        return OPJ_TRUE;
    }
    s.t1 = opj_t1_create(OPJ_FALSE);
    s.levels = (opj_strip_level_t*) opj_calloc((OPJ_SIZE_T)tcd->image->numcomps *
               (s.last - s.first + 2), sizeof(opj_strip_level_t));
    if (s.t1 && s.levels) {
        s.mem = opj_aligned_32_malloc(opj_strip_set_buffers(&s));
    }
    if (s.mem) {
        opj_strip_set_buffers(&s);
        *p_done = OPJ_TRUE;
        ret = opj_strip_decode_tile(&s);
    }
    if (s.t1) {
        opj_t1_destroy(s.t1);
    }
    opj_aligned_free(s.mem);
    opj_free(s.levels);
    return ret;
}
#endif /* OPJ_DWT97_STRIPS */

static
OPJ_BOOL opj_dwt_decode_partial_97(opj_tcd_tilecomp_t* OPJ_RESTRICT tilec,
                                   OPJ_UINT32 numres)
{
    opj_sparse_array_int32_t* sa;
    opj_v8dwt_t h;
    opj_v8dwt_t v;
    OPJ_UINT32 resno;
    /* This value matches the maximum left/right extension given in tables */
    /* F.2 and F.3 of the standard. Note: in opj_tcd_is_subband_area_of_interest() */
    /* we currently use 3. */
    const OPJ_UINT32 filter_width = 4U;

    opj_tcd_resolution_t* tr = tilec->resolutions;
    opj_tcd_resolution_t* tr_max = &(tilec->resolutions[numres - 1]);

    OPJ_UINT32 rw = (OPJ_UINT32)(tr->x1 -
                                 tr->x0);    /* width of the resolution level computed */
    OPJ_UINT32 rh = (OPJ_UINT32)(tr->y1 -
                                 tr->y0);    /* height of the resolution level computed */

    OPJ_SIZE_T l_data_size;

    /* Compute the intersection of the area of interest, expressed in tile coordinates */
    /* with the tile coordinates */
    OPJ_UINT32 win_tcx0 = tilec->win_x0;
    OPJ_UINT32 win_tcy0 = tilec->win_y0;
    OPJ_UINT32 win_tcx1 = tilec->win_x1;
    OPJ_UINT32 win_tcy1 = tilec->win_y1;

    if (tr_max->x0 == tr_max->x1 || tr_max->y0 == tr_max->y1) {
        return OPJ_TRUE;
    }

    sa = opj_dwt_init_sparse_array(tilec, numres);
    if (sa == NULL) {
        return OPJ_FALSE;
    }

    if (numres == 1U) {
        OPJ_BOOL ret = opj_sparse_array_int32_read(sa,
                       tr_max->win_x0 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y0 - (OPJ_UINT32)tr_max->y0,
                       tr_max->win_x1 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y1 - (OPJ_UINT32)tr_max->y0,
                       tilec->data_win,
                       1, tr_max->win_x1 - tr_max->win_x0,
                       OPJ_TRUE);
        assert(ret);
        OPJ_UNUSED(ret);
        opj_sparse_array_int32_free(sa);
        return OPJ_TRUE;
    }

    l_data_size = opj_dwt_max_resolution(tr, numres);
    /* overflow check */
    if (l_data_size > (SIZE_MAX / sizeof(opj_v8_t))) {
        /* FIXME event manager error callback */
        opj_sparse_array_int32_free(sa);
        return OPJ_FALSE;
    }
    h.wavelet = (opj_v8_t*) opj_aligned_malloc(l_data_size * sizeof(opj_v8_t));
    if (!h.wavelet) {
        /* FIXME event manager error callback */
        opj_sparse_array_int32_free(sa);
        return OPJ_FALSE;
    }
    v.wavelet = h.wavelet;

    for (resno = 1; resno < numres; resno ++) {
        OPJ_UINT32 j;
        /* Window of interest subband-based coordinates */
        OPJ_UINT32 win_ll_x0, win_ll_y0, win_ll_x1, win_ll_y1;
        OPJ_UINT32 win_hl_x0, win_hl_x1;
        OPJ_UINT32 win_lh_y0, win_lh_y1;
        /* Window of interest tile-resolution-based coordinates */
        OPJ_UINT32 win_tr_x0, win_tr_x1, win_tr_y0, win_tr_y1;
        /* Tile-resolution subband-based coordinates */
        OPJ_UINT32 tr_ll_x0, tr_ll_y0, tr_hl_x0, tr_lh_y0;

        ++tr;

        h.sn = (OPJ_INT32)rw;
        v.sn = (OPJ_INT32)rh;

        rw = (OPJ_UINT32)(tr->x1 - tr->x0);
        rh = (OPJ_UINT32)(tr->y1 - tr->y0);

        h.dn = (OPJ_INT32)(rw - (OPJ_UINT32)h.sn);
        h.cas = tr->x0 % 2;

        v.dn = (OPJ_INT32)(rh - (OPJ_UINT32)v.sn);
        v.cas = tr->y0 % 2;

        /* Get the subband coordinates for the window of interest */
        /* LL band */
        opj_dwt_get_band_coordinates(tilec, resno, 0,
                                     win_tcx0, win_tcy0, win_tcx1, win_tcy1,
                                     &win_ll_x0, &win_ll_y0,
                                     &win_ll_x1, &win_ll_y1);

        /* HL band */
        opj_dwt_get_band_coordinates(tilec, resno, 1,
                                     win_tcx0, win_tcy0, win_tcx1, win_tcy1,
                                     &win_hl_x0, NULL, &win_hl_x1, NULL);

        /* LH band */
        opj_dwt_get_band_coordinates(tilec, resno, 2,
                                     win_tcx0, win_tcy0, win_tcx1, win_tcy1,
                                     NULL, &win_lh_y0, NULL, &win_lh_y1);

        /* Beware: band index for non-LL0 resolution are 0=HL, 1=LH and 2=HH */
        tr_ll_x0 = (OPJ_UINT32)tr->bands[1].x0;
        tr_ll_y0 = (OPJ_UINT32)tr->bands[0].y0;
        tr_hl_x0 = (OPJ_UINT32)tr->bands[0].x0;
        tr_lh_y0 = (OPJ_UINT32)tr->bands[1].y0;

        /* Subtract the origin of the bands for this tile, to the subwindow */
        /* of interest band coordinates, so as to get them relative to the */
        /* tile */
        win_ll_x0 = opj_uint_subs(win_ll_x0, tr_ll_x0);
        win_ll_y0 = opj_uint_subs(win_ll_y0, tr_ll_y0);
        win_ll_x1 = opj_uint_subs(win_ll_x1, tr_ll_x0);
        win_ll_y1 = opj_uint_subs(win_ll_y1, tr_ll_y0);
        win_hl_x0 = opj_uint_subs(win_hl_x0, tr_hl_x0);
        win_hl_x1 = opj_uint_subs(win_hl_x1, tr_hl_x0);
        win_lh_y0 = opj_uint_subs(win_lh_y0, tr_lh_y0);
        win_lh_y1 = opj_uint_subs(win_lh_y1, tr_lh_y0);

        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)h.sn, &win_ll_x0, &win_ll_x1);
        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)h.dn, &win_hl_x0, &win_hl_x1);

        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)v.sn, &win_ll_y0, &win_ll_y1);
        opj_dwt_segment_grow(filter_width, (OPJ_UINT32)v.dn, &win_lh_y0, &win_lh_y1);

        /* Compute the tile-resolution-based coordinates for the window of interest */
        if (h.cas == 0) {
            win_tr_x0 = opj_uint_min(2 * win_ll_x0, 2 * win_hl_x0 + 1);
            win_tr_x1 = opj_uint_min(opj_uint_max(2 * win_ll_x1, 2 * win_hl_x1 + 1), rw);
        } else {
            win_tr_x0 = opj_uint_min(2 * win_hl_x0, 2 * win_ll_x0 + 1);
            win_tr_x1 = opj_uint_min(opj_uint_max(2 * win_hl_x1, 2 * win_ll_x1 + 1), rw);
        }

        if (v.cas == 0) {
            win_tr_y0 = opj_uint_min(2 * win_ll_y0, 2 * win_lh_y0 + 1);
            win_tr_y1 = opj_uint_min(opj_uint_max(2 * win_ll_y1, 2 * win_lh_y1 + 1), rh);
        } else {
            win_tr_y0 = opj_uint_min(2 * win_lh_y0, 2 * win_ll_y0 + 1);
            win_tr_y1 = opj_uint_min(opj_uint_max(2 * win_lh_y1, 2 * win_ll_y1 + 1), rh);
        }

        h.win_l_x0 = win_ll_x0;
        h.win_l_x1 = win_ll_x1;
        h.win_h_x0 = win_hl_x0;
        h.win_h_x1 = win_hl_x1;
        for (j = 0; j + (NB_ELTS_V8 - 1) < rh; j += NB_ELTS_V8) {
            if ((j + (NB_ELTS_V8 - 1) >= win_ll_y0 && j < win_ll_y1) ||
                    (j + (NB_ELTS_V8 - 1) >= win_lh_y0 + (OPJ_UINT32)v.sn &&
                     j < win_lh_y1 + (OPJ_UINT32)v.sn)) {
                opj_v8dwt_interleave_partial_h(&h, sa, j, opj_uint_min(NB_ELTS_V8, rh - j));
                opj_v8dwt_decode(&h);
                if (!opj_sparse_array_int32_write(sa,
                                                  win_tr_x0, j,
                                                  win_tr_x1, j + NB_ELTS_V8,
                                                  (OPJ_INT32*)&h.wavelet[win_tr_x0].f[0],
                                                  NB_ELTS_V8, 1, OPJ_TRUE)) {
                    /* FIXME event manager error callback */
                    opj_sparse_array_int32_free(sa);
                    opj_aligned_free(h.wavelet);
                    return OPJ_FALSE;
                }
            }
        }

        if (j < rh &&
                ((j + (NB_ELTS_V8 - 1) >= win_ll_y0 && j < win_ll_y1) ||
                 (j + (NB_ELTS_V8 - 1) >= win_lh_y0 + (OPJ_UINT32)v.sn &&
                  j < win_lh_y1 + (OPJ_UINT32)v.sn))) {
            opj_v8dwt_interleave_partial_h(&h, sa, j, rh - j);
            opj_v8dwt_decode(&h);
            if (!opj_sparse_array_int32_write(sa,
                                              win_tr_x0, j,
                                              win_tr_x1, rh,
                                              (OPJ_INT32*)&h.wavelet[win_tr_x0].f[0],
                                              NB_ELTS_V8, 1, OPJ_TRUE)) {
                /* FIXME event manager error callback */
                opj_sparse_array_int32_free(sa);
                opj_aligned_free(h.wavelet);
                return OPJ_FALSE;
            }
        }

        v.win_l_x0 = win_ll_y0;
        v.win_l_x1 = win_ll_y1;
        v.win_h_x0 = win_lh_y0;
        v.win_h_x1 = win_lh_y1;
        for (j = win_tr_x0; j < win_tr_x1; j += NB_ELTS_V8) {
            OPJ_UINT32 nb_elts = opj_uint_min(NB_ELTS_V8, win_tr_x1 - j);

            opj_v8dwt_interleave_partial_v(&v, sa, j, nb_elts);
            opj_v8dwt_decode(&v);

            if (!opj_sparse_array_int32_write(sa,
                                              j, win_tr_y0,
                                              j + nb_elts, win_tr_y1,
                                              (OPJ_INT32*)&h.wavelet[win_tr_y0].f[0],
                                              1, NB_ELTS_V8, OPJ_TRUE)) {
                /* FIXME event manager error callback */
                opj_sparse_array_int32_free(sa);
                opj_aligned_free(h.wavelet);
                return OPJ_FALSE;
            }
        }
    }

    {
        OPJ_BOOL ret = opj_sparse_array_int32_read(sa,
                       tr_max->win_x0 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y0 - (OPJ_UINT32)tr_max->y0,
                       tr_max->win_x1 - (OPJ_UINT32)tr_max->x0,
                       tr_max->win_y1 - (OPJ_UINT32)tr_max->y0,
                       tilec->data_win,
                       1, tr_max->win_x1 - tr_max->win_x0,
                       OPJ_TRUE);
        assert(ret);
        OPJ_UNUSED(ret);
    }
    opj_sparse_array_int32_free(sa);

    opj_aligned_free(h.wavelet);
    return OPJ_TRUE;
}


OPJ_BOOL opj_dwt_decode_real(opj_tcd_t *p_tcd,
                             opj_tcd_tilecomp_t* OPJ_RESTRICT tilec,
                             OPJ_UINT32 numres)
{
    if (p_tcd->whole_tile_decoding) {
        return opj_dwt_decode_tile_97(tilec, numres);
    } else {
        return opj_dwt_decode_partial_97(tilec, numres);
    }
}
