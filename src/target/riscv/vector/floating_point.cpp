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
F_VV_OP(vfadd_vv, Single, add_float)
F_VF_OP(vfadd_vf, Single, add_float)

F_VV_OP(vfsub_vv, Single, sub_float)
F_VF_OP(vfsub_vf, Single, sub_float)

F_VF_OP(vfrsub_vf, Single, rsub_float)

// 13.3. Vector Widening Floating-Point Add/Subtract Instructions
F_VV_OP(vfwadd_vv, Widening, wadd_float)
F_VF_OP(vfwadd_vf, Widening, wadd_float)

F_VV_OP(vfwsub_vv, Widening, wsub_float)
F_VF_OP(vfwsub_vf, Widening, wsub_float)

F_VV_OP(vfwadd_wv, WideVs2, wadd_w_float)
F_VF_OP(vfwadd_wf, WideVs2, wadd_w_float)

F_VV_OP(vfwsub_wv, WideVs2, wsub_w_float)
F_VF_OP(vfwsub_wf, WideVs2, wsub_w_float)

// 13.4. Vector Single-Width Floating-Point Multiply/Divide Instructions
F_VV_OP(vfmul_vv, Single, mul_float)
F_VF_OP(vfmul_vf, Single, mul_float)

F_VV_OP(vfdiv_vv, Single, div_float)
F_VF_OP(vfdiv_vf, Single, div_float)

F_VF_OP(vfrdiv_vf, Single, rdiv_float)

// 13.5. Vector Widening Floating-Point Multiply
F_VV_OP(vfwmul_vv, Widening, wmul_float)
F_VF_OP(vfwmul_vf, Widening, wmul_float)

// 13.6. Vector Single-Width Floating-Point Fused Multiply-Add Instructions
F_VV_OP(vfmacc_vv, Single, macc_float)
F_VF_OP(vfmacc_vf, Single, macc_float)

F_VV_OP(vfnmacc_vv, Single, nmacc_float)
F_VF_OP(vfnmacc_vf, Single, nmacc_float)

F_VV_OP(vfmsac_vv, Single, msac_float)
F_VF_OP(vfmsac_vf, Single, msac_float)

F_VV_OP(vfnmsac_vv, Single, nmsac_float)
F_VF_OP(vfnmsac_vf, Single, nmsac_float)

F_VV_OP(vfmadd_vv, Single, madd_float)
F_VF_OP(vfmadd_vf, Single, madd_float)

F_VV_OP(vfnmadd_vv, Single, nmadd_float)
F_VF_OP(vfnmadd_vf, Single, nmadd_float)

F_VV_OP(vfmsub_vv, Single, msub_float)
F_VF_OP(vfmsub_vf, Single, msub_float)

F_VV_OP(vfnmsub_vv, Single, nmsub_float)
F_VF_OP(vfnmsub_vf, Single, nmsub_float)

// 13.7. Vector Widening Floating-Point Fused Multiply-Add Instructions
F_VV_OP(vfwmacc_vv, Widening, wmacc_float)
F_VF_OP(vfwmacc_vf, Widening, wmacc_float)

F_VV_OP(vfwnmacc_vv, Widening, wnmacc_float)
F_VF_OP(vfwnmacc_vf, Widening, wnmacc_float)

F_VV_OP(vfwmsac_vv, Widening, wmsac_float)
F_VF_OP(vfwmsac_vf, Widening, wmsac_float)

F_VV_OP(vfwnmsac_vv, Widening, wnmsac_float)
F_VF_OP(vfwnmsac_vf, Widening, wnmsac_float)

// 13.8. Vector Floating-Point Square-Root Instruction
F_V_OP(vfsqrt_v, Single, sqrt_float)

// 13.9. Vector Floating-Point Reciprocal Square-Root Estimate Instruction
F_V_OP(vfrsqrt7_v, Single, rsqrt7_float)

// 13.10. Vector Floating-Point Reciprocal Estimate Instruction
F_V_OP(vfrec7_v, Single, rec7_float)

// 13.11. Vector Floating-Point MIN/MAX Instructions
F_VV_OP(vfmin_vv, Single, min_float)
F_VF_OP(vfmin_vf, Single, min_float)

F_VV_OP(vfmax_vv, Single, max_float)
F_VF_OP(vfmax_vf, Single, max_float)

// 13.12. Vector Floating-Point Sign-Injection Instructions
F_VV_OP(vfsgnj_vv, Single, sgnj_float)
F_VF_OP(vfsgnj_vf, Single, sgnj_float)

F_VV_OP(vfsgnjn_vv, Single, sgnjn_float)
F_VF_OP(vfsgnjn_vf, Single, sgnjn_float)

F_VV_OP(vfsgnjx_vv, Single, sgnjx_float)
F_VF_OP(vfsgnjx_vf, Single, sgnjx_float)

// 13.13. Vector Floating-Point Compare Instructions
F_VV_OP(vmfeq_vv, Single, eq_float)
F_VF_OP(vmfeq_vf, Single, eq_float)

F_VV_OP(vmfne_vv, Single, ne_float)
F_VF_OP(vmfne_vf, Single, ne_float)

F_VV_OP(vmflt_vv, Single, lt_float)
F_VF_OP(vmflt_vf, Single, lt_float)

F_VV_OP(vmfle_vv, Single, le_float)
F_VF_OP(vmfle_vf, Single, le_float)

F_VF_OP(vmfgt_vf, Single, gt_float)

F_VF_OP(vmfge_vf, Single, ge_float)

// 13.14. Vector Floating-Point Classify Instruction
F_V_OP(vfclass_v, Single, classify_float)

// 13.15. Vector Floating-Point Merge Instruction
uint8_t vfmerge_vfm(void *const vector_field, void *const float_scalar_field, uint16_t const vtype, uint8_t const vd,
                    uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,
                    uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    // Not through execute: vfmerge leaves the exception flags and the rounding mode alone
    auto const instruction = INSTRUCTION(0, 0);
    auto const scalar = F_RS1;
    dispatch<SignType::Unsigned, FpSews, true>(
        instruction,
        [&]<typename T, MaskType Mask>() { return elementwise<Widths::Single, Mask, merge, T>(instruction, scalar); });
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
F_V_OP(vfcvt_xu_f_v, Single, convert_xu_f)
F_V_OP(vfcvt_x_f_v, Single, convert_x_f)

F_V_OP(vfcvt_rtz_xu_f_v, Single, convert_rtz_xu_f)
F_V_OP(vfcvt_rtz_x_f_v, Single, convert_rtz_x_f)

F_V_OP(vfcvt_f_xu_v, Single, convert_f_xu)
F_V_OP(vfcvt_f_x_v, Single, convert_f_x)

// 13.18. Widening Floating-Point/Integer Type-Convert Instructions
F_V_OP(vfwcvt_xu_f_v, Widening, convert_widening_xu_f)
F_V_OP(vfwcvt_x_f_v, Widening, convert_widening_x_f)

F_V_OP(vfwcvt_rtz_xu_f_v, Widening, convert_widening_rtz_xu_f)
F_V_OP(vfwcvt_rtz_x_f_v, Widening, convert_widening_rtz_x_f)

F_V_OP(vfwcvt_f_xu_v, Widening, convert_widening_f_xu)
F_V_OP(vfwcvt_f_x_v, Widening, convert_widening_f_x)

F_V_OP(vfwcvt_f_f_v, Widening, convert_widening_f_f)

// 13.19. Narrowing Floating-Point/Integer Type-Convert Instructions
F_V_OP(vfncvt_xu_f_w, Narrowing, convert_narrowing_xu_f)
F_V_OP(vfncvt_x_f_w, Narrowing, convert_narrowing_x_f)

F_V_OP(vfncvt_rtz_xu_f_w, Narrowing, convert_narrowing_rtz_xu_f)
F_V_OP(vfncvt_rtz_x_f_w, Narrowing, convert_narrowing_rtz_x_f)

F_V_OP(vfncvt_f_xu_w, Narrowing, convert_narrowing_f_xu)
F_V_OP(vfncvt_f_x_w, Narrowing, convert_narrowing_f_x)

F_V_OP(vfncvt_f_f_w, Narrowing, convert_narrowing_f_f)

uint8_t vfncvt_rod_f_f_w(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                         uint8_t const vd, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                         uint32_t const vl, [[maybe_unused]] uint8_t const rounding_mode)
{
    // Rounds to odd, whatever frm is
    return execute<Kind::FloatingPoint, Widths::Narrowing, SignType::Unsigned, convert_narrowing_f_f>(
        INSTRUCTION(instruction_mask_bit, softfloat_round_odd), NoSource{});
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
