/*
 * Copyright [2020] [Technical University of Munich]
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
//////////////////////////////////////////////////////////////////////////////////////
/// \file floating_point.cpp
/// \brief Chapter 13: vector floating-point instructions
//////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>
#include <cstring>

#include "softvector.h"

#include "common.hpp"
#include "dispatch.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// 13. Vector Floating-Point Instructions
// 13.2. Vector Single-Width Floating-Point Add/Subtract Instructions
F_VV_OP(vfadd_vv, add_float)
F_VF_OP(vfadd_vf, add_float)

F_VV_OP(vfsub_vv, sub_float)
F_VF_OP(vfsub_vf, sub_float)

F_VF_OP(vfrsub_vf, rsub_float)

// 13.3. Vector Widening Floating-Point Add/Subtract Instructions
W_F_VV_OP(vfwadd_vv, wadd_float)
W_F_VF_OP(vfwadd_vf, wadd_float)

W_F_VV_OP(vfwsub_vv, wsub_float)
W_F_VF_OP(vfwsub_vf, wsub_float)

W_F_WV_OP(vfwadd_wv, wadd_w_float)
W_F_WF_OP(vfwadd_wf, wadd_w_float)

W_F_WV_OP(vfwsub_wv, wsub_w_float)
W_F_WF_OP(vfwsub_wf, wsub_w_float)

// 13.4. Vector Single-Width Floating-Point Multiply/Divide Instructions
F_VV_OP(vfmul_vv, mul_float)
F_VF_OP(vfmul_vf, mul_float)

F_VV_OP(vfdiv_vv, div_float)
F_VF_OP(vfdiv_vf, div_float)

F_VF_OP(vfrdiv_vf, rdiv_float)

// 13.5. Vector Widening Floating-Point Multiply
W_F_VV_OP(vfwmul_vv, wmul_float)
W_F_VF_OP(vfwmul_vf, wmul_float)

// 13.6. Vector Single-Width Floating-Point Fused Multiply-Add Instructions
F_VV_OP(vfmacc_vv, macc_float)
F_VF_OP(vfmacc_vf, macc_float)

F_VV_OP(vfnmacc_vv, nmacc_float)
F_VF_OP(vfnmacc_vf, nmacc_float)

F_VV_OP(vfmsac_vv, msac_float)
F_VF_OP(vfmsac_vf, msac_float)

F_VV_OP(vfnmsac_vv, nmsac_float)
F_VF_OP(vfnmsac_vf, nmsac_float)

F_VV_OP(vfmadd_vv, madd_float)
F_VF_OP(vfmadd_vf, madd_float)

F_VV_OP(vfnmadd_vv, nmadd_float)
F_VF_OP(vfnmadd_vf, nmadd_float)

F_VV_OP(vfmsub_vv, msub_float)
F_VF_OP(vfmsub_vf, msub_float)

F_VV_OP(vfnmsub_vv, nmsub_float)
F_VF_OP(vfnmsub_vf, nmsub_float)

// 13.7. Vector Widening Floating-Point Fused Multiply-Add Instructions
W_F_VV_OP(vfwmacc_vv, wmacc_float)
W_F_VF_OP(vfwmacc_vf, wmacc_float)

W_F_VV_OP(vfwnmacc_vv, wnmacc_float)
W_F_VF_OP(vfwnmacc_vf, wnmacc_float)

W_F_VV_OP(vfwmsac_vv, wmsac_float)
W_F_VF_OP(vfwmsac_vf, wmsac_float)

W_F_VV_OP(vfwnmsac_vv, wnmsac_float)
W_F_VF_OP(vfwnmsac_vf, wnmsac_float)

// 13.8. Vector Floating-Point Square-Root Instruction
F_V_UNARY_OP(vfsqrt_v, sqrt_float)

// 13.9. Vector Floating-Point Reciprocal Square-Root Estimate Instruction
F_V_UNARY_OP(vfrsqrt7_v, rsqrt7_float)

// 13.10. Vector Floating-Point Reciprocal Estimate Instruction
F_V_UNARY_OP(vfrec7_v, rec7_float)

// 13.11. Vector Floating-Point MIN/MAX Instructions
F_VV_OP(vfmin_vv, min_float)
F_VF_OP(vfmin_vf, min_float)

F_VV_OP(vfmax_vv, max_float)
F_VF_OP(vfmax_vf, max_float)

// 13.12. Vector Floating-Point Sign-Injection Instructions
F_VV_OP(vfsgnj_vv, sgnj_float)
F_VF_OP(vfsgnj_vf, sgnj_float)

F_VV_OP(vfsgnjn_vv, sgnjn_float)
F_VF_OP(vfsgnjn_vf, sgnjn_float)

F_VV_OP(vfsgnjx_vv, sgnjx_float)
F_VF_OP(vfsgnjx_vf, sgnjx_float)

// 13.13. Vector Floating-Point Compare Instructions
F_VV_OP(vmfeq_vv, eq_float)
F_VF_OP(vmfeq_vf, eq_float)

F_VV_OP(vmfne_vv, ne_float)
F_VF_OP(vmfne_vf, ne_float)

F_VV_OP(vmflt_vv, lt_float)
F_VF_OP(vmflt_vf, lt_float)

F_VV_OP(vmfle_vv, le_float)
F_VF_OP(vmfle_vf, le_float)

F_VF_OP(vmfgt_vf, gt_float)

F_VF_OP(vmfge_vf, ge_float)

// 13.14. Vector Floating-Point Classify Instruction
F_V_UNARY_OP(vfclass_v, classify_float)

// 13.15. Vector Floating-Point Merge Instruction
uint8_t vfmerge_vfm(void *const vector_field, void *const float_scalar_field, uint16_t const vtype, uint8_t const vd,
                    uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,
                    uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    elementwise_dispatch<Widths::Single, SignType::Unsigned, FpSews, merge>(INSTRUCTION(0, FPRoundingMode::rnu),
                                                                            FP_SCALAR);
    return 0;
}

// 13.16. Vector Floating-Point Move Instruction
uint8_t vfmv_v_f(void *const vector_field, void *const float_scalar_field, uint16_t const vtype, uint8_t const vd,
                 uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const scalar = get_float_scalar(float_scalar_field, sew, flen, rs1);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto *const vd_ptr = vector_elements + (vd * (vlen >> 3));
    for (size_t i = vstart; i < vl; ++i)
    {
        std::memcpy(vd_ptr + (i * sew_bytes), &scalar, sew_bytes);
    }
    return 0;
}

// 13.17. Single-Width Floating-Point/Integer Type-Convert Instructions
F_V_UNARY_OP(vfcvt_xu_f_v, convert_xu_f)
F_V_UNARY_OP(vfcvt_x_f_v, convert_x_f)

F_V_UNARY_OP(vfcvt_rtz_xu_f_v, convert_rtz_xu_f)
F_V_UNARY_OP(vfcvt_rtz_x_f_v, convert_rtz_x_f)

F_V_UNARY_OP(vfcvt_f_xu_v, convert_f_xu)
F_V_UNARY_OP(vfcvt_f_x_v, convert_f_x)

// 13.18. Widening Floating-Point/Integer Type-Convert Instructions
W_F_V_UNARY_OP(vfwcvt_xu_f_v, convert_widening_xu_f)
W_F_V_UNARY_OP(vfwcvt_x_f_v, convert_widening_x_f)

W_F_V_UNARY_OP(vfwcvt_rtz_xu_f_v, convert_widening_rtz_xu_f)
W_F_V_UNARY_OP(vfwcvt_rtz_x_f_v, convert_widening_rtz_x_f)

W_F_V_UNARY_OP(vfwcvt_f_xu_v, convert_widening_f_xu)
W_F_V_UNARY_OP(vfwcvt_f_x_v, convert_widening_f_x)

W_F_V_UNARY_OP(vfwcvt_f_f_v, convert_widening_f_f)

// 13.19. Narrowing Floating-Point/Integer Type-Convert Instructions
N_F_V_UNARY_OP(vfncvt_xu_f_w, convert_narrowing_xu_f)
N_F_V_UNARY_OP(vfncvt_x_f_w, convert_narrowing_x_f)

N_F_V_UNARY_OP(vfncvt_rtz_xu_f_w, convert_narrowing_rtz_xu_f)
N_F_V_UNARY_OP(vfncvt_rtz_x_f_w, convert_narrowing_rtz_x_f)

N_F_V_UNARY_OP(vfncvt_f_xu_w, convert_narrowing_f_xu)
N_F_V_UNARY_OP(vfncvt_f_x_w, convert_narrowing_f_x)

N_F_V_UNARY_OP(vfncvt_f_f_w, convert_narrowing_f_f)

uint8_t vfncvt_rod_f_f_w(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                         uint8_t const vd, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                         uint32_t const vl, [[maybe_unused]] uint8_t const rounding_mode)
{
    if (!is_widening_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    softfloat_exceptionFlags = 0;
    softfloat_roundingMode = softfloat_round_odd;
    elementwise_dispatch<Widths::Narrowing, SignType::Unsigned, WideFpSews, convert_narrowing_f_f>(
        INSTRUCTION(instruction_mask_bit, FPRoundingMode::rnu), NoSource{});
    return 0;
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
