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
/// \file integer.cpp
/// \brief Chapter 11: vector integer arithmetic instructions
//////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>
#include <cstring>

#include "softvector.h"

#include "common.hpp"
#include "dispatch.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// 11. Vector Integer Arithmetic Instructions
// 11.1. Vector Single-Width Integer Add and Subtrac
VV_OP(vadd_vv, Single, add_int, Signed)
VI_OP(vadd_vi, Single, add_int, Signed, SignExtend)
VX_OP(vadd_vx, Single, add_int, Signed)
VV_OP(vsub_vv, Single, sub_int, Signed)
VX_OP(vsub_vx, Single, sub_int, Signed)
VX_OP(vrsub_vx, Single, rsub_int, Signed)
VI_OP(vrsub_vi, Single, rsub_int, Signed, SignExtend)

// 11.2. Vector Widening Integer Add/Subtract
VV_OP(vwaddu_vv, Widening, wadd_int, Unsigned)
VX_OP(vwaddu_vx, Widening, wadd_int, Unsigned)
VV_OP(vwsubu_vv, Widening, wsub_int, Unsigned)
VX_OP(vwsubu_vx, Widening, wsub_int, Unsigned)
VV_OP(vwadd_vv, Widening, wadd_int, Signed)
VX_OP(vwadd_vx, Widening, wadd_int, Signed)
VV_OP(vwsub_vv, Widening, wsub_int, Signed)
VX_OP(vwsub_vx, Widening, wsub_int, Signed)
VV_OP(vwaddu_w_vv, WideVs2, wadd_w_int, Unsigned)
VX_OP(vwaddu_w_vx, WideVs2, wadd_w_int, Unsigned)
VV_OP(vwsubu_w_vv, WideVs2, wsub_w_int, Unsigned)
VX_OP(vwsubu_w_vx, WideVs2, wsub_w_int, Unsigned)
VV_OP(vwadd_w_vv, WideVs2, wadd_w_int, Signed)
VX_OP(vwadd_w_vx, WideVs2, wadd_w_int, Signed)
VV_OP(vwsub_w_vv, WideVs2, wsub_w_int, Signed)
VX_OP(vwsub_w_vx, WideVs2, wsub_w_int, Signed)

// 11.3. Vector Integer Extension
// vd[i] = vs2[i], extended from SEW / Factor bits to SEW, which must be at least 8 * Factor
template <unsigned Factor, SignType Sign>
inline auto extend(VectorInstruction const &instruction) -> bool
{
    return dispatch<Sign, IntSews>(
        instruction,
        [&]<typename T, MaskType Mask>()
        {
            if constexpr (bits_of<T> >= 8 * Factor)
            {
                auto *const vd = instruction.reg<T>(instruction.vd);
                auto const *const vs2 = instruction.reg<element_t<bits_of<T> / Factor, Sign> const>(instruction.vs2);
                OpContext ctx{};
                for_each_active<Mask>(instruction, ctx, [&](size_t const i) { vd[i] = vs2[i]; });
            }
            return false;
        });
}

uint8_t vext_vf(void *const vector_field, uint16_t const vtype, uint8_t const vm, uint8_t const vd, uint8_t const vs2,
                uint8_t const extension_encoding, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const instruction = INSTRUCTION(vm, 0);
    // The vs1 field: 0b00010 vzext.vf8, 0b00011 vsext.vf8, 0b00100 vzext.vf4, ..., 0b00111 vsext.vf2
    bool const sign_extend = (extension_encoding & 1) != 0;
    switch (extension_encoding >> 1)
    {
    case 0b01:
        sign_extend ? extend<8, SignType::Signed>(instruction) : extend<8, SignType::Unsigned>(instruction);
        break;
    case 0b10:
        sign_extend ? extend<4, SignType::Signed>(instruction) : extend<4, SignType::Unsigned>(instruction);
        break;
    case 0b11:
        sign_extend ? extend<2, SignType::Signed>(instruction) : extend<2, SignType::Unsigned>(instruction);
        break;
    default:
        break;
    }
    return 0;
}

// 11.4. Vector Integer Add-with-Carry / Subtract-with-Borrow Instructions
// TODO: This could just take vm (change CoreDSL description), so the signature is the same as other VV instructions and
// we can use the same macro
VVM_OP(vadc_vvm, adc_int, Signed)
VXM_OP(vadc_vxm, adc_int, Signed)
VIM_OP(vadc_vim, adc_int, Signed, SignExtend)

VV_OP(vmadc_vv, Single, madc, Signed)
VI_OP(vmadc_vi, Single, madc, Signed, SignExtend)
VX_OP(vmadc_vx, Single, madc, Signed)

VVM_OP(vsbc_vvm, sbc_int, Signed)
VXM_OP(vsbc_vxm, sbc_int, Signed)
VIM_OP(vsbc_vim, sbc_int, Signed, SignExtend)

VV_OP(vmsbc_vv, Single, msbc, Signed)
VI_OP(vmsbc_vi, Single, msbc, Signed, SignExtend)
VX_OP(vmsbc_vx, Single, msbc, Signed)

// 11.5. Vector Bitwise Logical Instructions
VV_OP(vand_vv, Single, and_int, Signed)
VI_OP(vand_vi, Single, and_int, Signed, SignExtend)
VX_OP(vand_vx, Single, and_int, Signed)

VV_OP(vor_vv, Single, or_int, Signed)
VI_OP(vor_vi, Single, or_int, Signed, SignExtend)
VX_OP(vor_vx, Single, or_int, Signed)

VV_OP(vxor_vv, Single, xor_int, Signed)
VI_OP(vxor_vi, Single, xor_int, Signed, SignExtend)
VX_OP(vxor_vx, Single, xor_int, Signed)

// 11.6. Vector Single-Width Shift Instructions
VV_OP(vsll_vv, Single, sll_int, Unsigned)
VI_OP(vsll_vi, Single, sll_int, Unsigned, ZeroExtend)
VX_OP(vsll_vx, Single, sll_int, Unsigned)

VV_OP(vsrl_vv, Single, srl_int, Unsigned)
VI_OP(vsrl_vi, Single, srl_int, Unsigned, ZeroExtend)
VX_OP(vsrl_vx, Single, srl_int, Unsigned)

VV_OP(vsra_vv, Single, sra_int, Signed)
VI_OP(vsra_vi, Single, sra_int, Signed, ZeroExtend)
VX_OP(vsra_vx, Single, sra_int, Signed)

// 11.7. Vector Narrowing Integer Right Shift Instructions
VV_OP(vnsrl_wv, Narrowing, nsrl_int, Unsigned)
VI_OP(vnsrl_wi, Narrowing, nsrl_int, Unsigned, ZeroExtend)
VX_OP(vnsrl_wx, Narrowing, nsrl_int, Unsigned)

VV_OP(vnsra_wv, Narrowing, nsra_int, Signed)
VI_OP(vnsra_wi, Narrowing, nsra_int, Signed, ZeroExtend)
VX_OP(vnsra_wx, Narrowing, nsra_int, Signed)

// 11.8. Vector Integer Compare Instructions
VV_OP(vmseq_vv, Single, eq_int, Signed)
VI_OP(vmseq_vi, Single, eq_int, Signed, SignExtend)
VX_OP(vmseq_vx, Single, eq_int, Signed)

VV_OP(vmsne_vv, Single, ne_int, Signed)
VI_OP(vmsne_vi, Single, ne_int, Signed, SignExtend)
VX_OP(vmsne_vx, Single, ne_int, Signed)

VV_OP(vmsltu_vv, Single, ltu_int, Unsigned)
VX_OP(vmsltu_vx, Single, ltu_int, Unsigned)

VV_OP(vmslt_vv, Single, lt_int, Signed)
VX_OP(vmslt_vx, Single, lt_int, Signed)

VV_OP(vmsleu_vv, Single, leu_int, Unsigned)
VI_OP(vmsleu_vi, Single, leu_int, Unsigned, SignExtend)
VX_OP(vmsleu_vx, Single, leu_int, Unsigned)

VV_OP(vmsle_vv, Single, le_int, Signed)
VI_OP(vmsle_vi, Single, le_int, Signed, SignExtend)
VX_OP(vmsle_vx, Single, le_int, Signed)

VX_OP(vmsgtu_vx, Single, gtu_int, Unsigned)
VI_OP(vmsgtu_vi, Single, gtu_int, Unsigned, SignExtend)

VX_OP(vmsgt_vx, Single, gt_int, Signed)
VI_OP(vmsgt_vi, Single, gt_int, Signed, SignExtend)

// 11.9. Vector Integer Min/Max Instructions
VV_OP(vminu_vv, Single, minu_int, Unsigned)
VX_OP(vminu_vx, Single, minu_int, Unsigned)

VV_OP(vmin_vv, Single, min_int, Signed)
VX_OP(vmin_vx, Single, min_int, Signed)

VV_OP(vmaxu_vv, Single, maxu_int, Unsigned)
VX_OP(vmaxu_vx, Single, maxu_int, Unsigned)

VV_OP(vmax_vv, Single, max_int, Signed)
VX_OP(vmax_vx, Single, max_int, Signed)

// 11.10. Vector Single-Width Integer Multiply Instructions
VV_OP(vmul_vv, Single, mul_int, Signed)
VX_OP(vmul_vx, Single, mul_int, Signed)

VV_OP(vmulh_vv, Single, mulh_int, Signed)
VX_OP(vmulh_vx, Single, mulh_int, Signed)

VV_OP(vmulhu_vv, Single, mulhu_int, Unsigned)
VX_OP(vmulhu_vx, Single, mulhu_int, Unsigned)

// Use signed instruction, mask off unsigned operand later in mulhsu_int
VV_OP(vmulhsu_vv, Single, mulhsu_int, Signed)
VX_OP(vmulhsu_vx, Single, mulhsu_int, Signed)

// 11.11. Vector Integer Divide Instructions
VV_OP(vdivu_vv, Single, divu_int, Unsigned)
VX_OP(vdivu_vx, Single, divu_int, Unsigned)

VV_OP(vdiv_vv, Single, div_int, Signed)
VX_OP(vdiv_vx, Single, div_int, Signed)

VV_OP(vremu_vv, Single, remu_int, Unsigned)
VX_OP(vremu_vx, Single, remu_int, Unsigned)

VV_OP(vrem_vv, Single, rem_int, Signed)
VX_OP(vrem_vx, Single, rem_int, Signed)

// 11.12. Vector Widening Integer Multiply Instructions
VV_OP(vwmul_vv, Widening, wmul_int, Signed)
VX_OP(vwmul_vx, Widening, wmul_int, Signed)

VV_OP(vwmulu_vv, Widening, wmul_int, Unsigned)
VX_OP(vwmulu_vx, Widening, wmul_int, Unsigned)

VV_OP(vwmulsu_vv, Widening, wmulsu_int, Signed)
VX_OP(vwmulsu_vx, Widening, wmulsu_int, Signed)

// 11.13. Vector Single-Width Integer Multiply-Add Instructions
VV_OP(vmacc_vv, Single, macc, Signed)
VX_OP(vmacc_vx, Single, macc, Signed)

VV_OP(vnmsac_vv, Single, nmsac, Signed)
VX_OP(vnmsac_vx, Single, nmsac, Signed)

VV_OP(vmadd_vv, Single, madd, Signed)
VX_OP(vmadd_vx, Single, madd, Signed)

VV_OP(vnmsub_vv, Single, nmsub, Signed)
VX_OP(vnmsub_vx, Single, nmsub, Signed)

// 11.14. Vector Widening Integer Multiply-Add Instructions
VV_OP(vwmaccu_vv, Widening, wmacc, Unsigned)
VX_OP(vwmaccu_vx, Widening, wmacc, Unsigned)

VV_OP(vwmacc_vv, Widening, wmacc, Signed)
VX_OP(vwmacc_vx, Widening, wmacc, Signed)

VV_OP(vwmaccsu_vv, Widening, wmaccsu, Signed)
VX_OP(vwmaccsu_vx, Widening, wmaccsu, Signed)

VX_OP(vwmaccus_vx, Widening, wmaccus, Signed)

// 11.15. Vector Integer Merge Instructions
VVM_OP(vmerge_vv, merge, Unsigned)
VXM_OP(vmerge_vx, merge, Unsigned)
VIM_OP(vmerge_vi, merge, Unsigned, SignExtend)

// 11.16. Vector Integer Move Instructions
uint8_t vmv_vv(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs1,
               uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    // No element is written if vstart >= vl
    if (vstart >= vl)
    {
        return 0;
    }
    auto const sew_bytes = decode_sew(vtype) >> 3;

    // Always unmasked, so we can just memcopy all the data
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    // Add vstart in bytes to pointers, so we don't have to do it afterwards
    auto *const vd_ptr = vector_elements + (vd * (vlen >> 3)) + (vstart * sew_bytes);
    auto *const vs1_ptr = vector_elements + (vs1 * (vlen >> 3)) + (vstart * sew_bytes);

    // memmove: vd may be vs1
    std::memmove(vd_ptr, vs1_ptr, (vl - vstart) * sew_bytes);
    return 0;
}

uint8_t vmv_vi(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const imm,
               uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const scalar = sign_extend_immediate(imm);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto *const vd_ptr = vector_elements + (vd * (vlen >> 3));
    for (size_t i = vstart; i < vl; ++i)
    {
        std::memcpy(vd_ptr + (i * sew_bytes), &scalar, sew_bytes);
    }
    return 0;
}

uint8_t vmv_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const vd,
               uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const scalar = get_scalar<SignType::Signed>(scalar_field, sew, xlen, rs1);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto *const vd_ptr = vector_elements + (vd * (vlen >> 3));
    for (size_t i = vstart; i < vl; ++i)
    {
        std::memcpy(vd_ptr + (i * sew_bytes), &scalar, sew_bytes);
    }
    return 0;
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
