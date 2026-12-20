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
VV_OP(vadd_vv, add_int, SignType::Signed)
VI_OP(vadd_vi, add_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vadd_vx, add_int, SignType::Signed)
VV_OP(vsub_vv, sub_int, SignType::Signed)
VX_OP(vsub_vx, sub_int, SignType::Signed)
VX_OP(vrsub_vx, rsub_int, SignType::Signed)
VI_OP(vrsub_vi, rsub_int, SignType::Signed, ImmExtensionType::SignExtend)

// 11.2. Vector Widening Integer Add/Subtract
W_VV_OP(vwaddu_vv, wadd_int, SignType::Unsigned)
W_VX_OP(vwaddu_vx, wadd_int, SignType::Unsigned)
W_VV_OP(vwsubu_vv, wsub_int, SignType::Unsigned)
W_VX_OP(vwsubu_vx, wsub_int, SignType::Unsigned)
W_VV_OP(vwadd_vv, wadd_int, SignType::Signed)
W_VX_OP(vwadd_vx, wadd_int, SignType::Signed)
W_VV_OP(vwsub_vv, wsub_int, SignType::Signed)
W_VX_OP(vwsub_vx, wsub_int, SignType::Signed)
W_WV_OP(vwaddu_w_vv, wadd_w_int, SignType::Unsigned)
W_WX_OP(vwaddu_w_vx, wadd_w_int, SignType::Unsigned)
W_WV_OP(vwsubu_w_vv, wsub_w_int, SignType::Unsigned)
W_WX_OP(vwsubu_w_vx, wsub_w_int, SignType::Unsigned)
W_WV_OP(vwadd_w_vv, wadd_w_int, SignType::Signed)
W_WX_OP(vwadd_w_vx, wadd_w_int, SignType::Signed)
W_WV_OP(vwsub_w_vv, wsub_w_int, SignType::Signed)
W_WX_OP(vwsub_w_vx, wsub_w_int, SignType::Signed)

// 11.3. Vector Integer Extension
template <typename SourceType, typename DestType, MaskType Masked>
    requires ValidVectorElementType<SourceType> and ValidVectorElementType<DestType>
inline constexpr void vext_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                   unsigned const vd_base, unsigned const vs2_base)
{
    auto *const source_elements = static_cast<SourceType *>(vector_field);
    auto *const dest_elements = static_cast<DestType *>(vector_field);
    constexpr auto sew = sizeof(DestType) << 3;
    constexpr bool grouped = (Masked == MaskType::Masked);
    mask_foreach<DestType, sew, grouped>(
        dest_elements, vstart, vl,
        [&](size_t i) { dest_elements[vd_base + i] = static_cast<DestType>(source_elements[vs2_base + i]); });
}

template <unsigned Sew, unsigned Factor>
inline constexpr void dispatch_iterate_vext(void *const vector_field, bool const is_masked, uint8_t const vd,
                                            uint8_t const vs2, bool const is_signed, uint16_t const vstart,
                                            uint32_t const vlen, uint32_t const vl)
{
    auto const src_elements_per_register = (Factor * vlen) / Sew;
    auto const dest_elements_per_register = vlen / Sew;
    auto const vd_base = vd * dest_elements_per_register;
    auto const vs2_base = vs2 * src_elements_per_register;

    using SourceTypeSigned = int_t<Sew / Factor>;
    using DestTypeSigned = int_t<Sew>;
    using SourceTypeUnsigned = uint_t<Sew / Factor>;
    using DestTypeUnsigned = uint_t<Sew>;

    if (is_signed)
    {
        if (is_masked)
        {
            vext_iterate<SourceTypeSigned, DestTypeSigned, MaskType::Masked>(vector_field, vstart, vl, vd_base,
                                                                             vs2_base);
        }
        else
        {
            vext_iterate<SourceTypeSigned, DestTypeSigned, MaskType::Unmasked>(vector_field, vstart, vl, vd_base,
                                                                               vs2_base);
        }
    }
    else
    {
        if (is_masked)
        {
            vext_iterate<SourceTypeUnsigned, DestTypeUnsigned, MaskType::Masked>(vector_field, vstart, vl, vd_base,
                                                                                 vs2_base);
        }
        else
        {
            vext_iterate<SourceTypeUnsigned, DestTypeUnsigned, MaskType::Unmasked>(vector_field, vstart, vl, vd_base,
                                                                                   vs2_base);
        }
    }
}

uint8_t vext_vf(void *const vector_field, uint16_t const vtype, uint8_t const vm, uint8_t const vd, uint8_t const vs2,
                uint8_t const extension_encoding, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);

    constexpr auto f8 = 0b1;
    constexpr auto f4 = 0b10;
    constexpr auto f2 = 0b11;

    switch (extension_encoding >> 1)
    {
    case f8:
        switch (sew)
        {
        case 64:
            dispatch_iterate_vext<64, 8>(vector_field, is_masked_instruction(vm), vd, vs2,
                                         static_cast<bool>(extension_encoding & 1), vstart, vlen, vl);
            break;
        default:
            break;
        }
        break;
    case f4:
        switch (sew)
        {
        case 32:
            dispatch_iterate_vext<32, 4>(vector_field, is_masked_instruction(vm), vd, vs2,
                                         static_cast<bool>(extension_encoding & 1), vstart, vlen, vl);
            break;
        case 64:
            dispatch_iterate_vext<64, 4>(vector_field, is_masked_instruction(vm), vd, vs2,
                                         static_cast<bool>(extension_encoding & 1), vstart, vlen, vl);
            break;
        default:
            break;
        }
        break;
    case f2:
        switch (sew)
        {
        case 16:
            dispatch_iterate_vext<16, 2>(vector_field, is_masked_instruction(vm), vd, vs2,
                                         static_cast<bool>(extension_encoding & 1), vstart, vlen, vl);
            break;
        case 32:
            dispatch_iterate_vext<32, 2>(vector_field, is_masked_instruction(vm), vd, vs2,
                                         static_cast<bool>(extension_encoding & 1), vstart, vlen, vl);
            break;
        case 64:
            dispatch_iterate_vext<64, 2>(vector_field, is_masked_instruction(vm), vd, vs2,
                                         static_cast<bool>(extension_encoding & 1), vstart, vlen, vl);
            break;
        default:
            break;
        }
        break;
    }

    return 0;
}

// 11.4. Vector Integer Add-with-Carry / Subtract-with-Borrow Instructions
// TODO: This could just take vm (change CoreDSL description), so the signature is the same as other VV instructions and
// we can use the same macro
VV_OP_MASKED_ONLY(vadc_vvm, adc_int, SignType::Signed)
VX_OP_MASKED_ONLY(vadc_vxm, adc_int, SignType::Signed)
VI_OP_MASKED_ONLY(vadc_vim, adc_int, SignType::Signed, ImmExtensionType::SignExtend)

VV_OP(vmadc_vv, madc, SignType::Signed)
VI_OP(vmadc_vi, madc, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vmadc_vx, madc, SignType::Signed)

VV_OP_MASKED_ONLY(vsbc_vvm, sbc_int, SignType::Signed)
VX_OP_MASKED_ONLY(vsbc_vxm, sbc_int, SignType::Signed)
VI_OP_MASKED_ONLY(vsbc_vim, sbc_int, SignType::Signed, ImmExtensionType::SignExtend)

VV_OP(vmsbc_vv, msbc, SignType::Signed)
VI_OP(vmsbc_vi, msbc, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vmsbc_vx, msbc, SignType::Signed)

// 11.5. Vector Bitwise Logical Instructions
VV_OP(vand_vv, and_int, SignType::Signed)
VI_OP(vand_vi, and_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vand_vx, and_int, SignType::Signed)

VV_OP(vor_vv, or_int, SignType::Signed)
VI_OP(vor_vi, or_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vor_vx, or_int, SignType::Signed)

VV_OP(vxor_vv, xor_int, SignType::Signed)
VI_OP(vxor_vi, xor_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vxor_vx, xor_int, SignType::Signed)

// 11.6. Vector Single-Width Shift Instructions
VV_OP(vsll_vv, sll_int, SignType::Unsigned);
VI_OP(vsll_vi, sll_int, SignType::Unsigned, ImmExtensionType::ZeroExtend);
VX_OP(vsll_vx, sll_int, SignType::Unsigned);

VV_OP(vsrl_vv, srl_int, SignType::Unsigned);
VI_OP(vsrl_vi, srl_int, SignType::Unsigned, ImmExtensionType::ZeroExtend);
VX_OP(vsrl_vx, srl_int, SignType::Unsigned);

VV_OP(vsra_vv, sra_int, SignType::Signed);
VI_OP(vsra_vi, sra_int, SignType::Signed, ImmExtensionType::ZeroExtend);
VX_OP(vsra_vx, sra_int, SignType::Signed);

// 11.7. Vector Narrowing Integer Right Shift Instructions
N_WV_OP(vnsrl_wv, nsrl_int, SignType::Unsigned)
N_WI_OP(vnsrl_wi, nsrl_int, SignType::Unsigned, ImmExtensionType::ZeroExtend)
N_WX_OP(vnsrl_wx, nsrl_int, SignType::Unsigned)

N_WV_OP(vnsra_wv, nsra_int, SignType::Signed)
N_WI_OP(vnsra_wi, nsra_int, SignType::Signed, ImmExtensionType::ZeroExtend)
N_WX_OP(vnsra_wx, nsra_int, SignType::Signed)

// 11.8. Vector Integer Compare Instructions
VV_OP(vmseq_vv, eq_int, SignType::Signed)
VI_OP(vmseq_vi, eq_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vmseq_vx, eq_int, SignType::Signed)

VV_OP(vmsne_vv, ne_int, SignType::Signed)
VI_OP(vmsne_vi, ne_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vmsne_vx, ne_int, SignType::Signed)

VV_OP(vmsltu_vv, ltu_int, SignType::Unsigned)
VX_OP(vmsltu_vx, ltu_int, SignType::Unsigned)

VV_OP(vmslt_vv, lt_int, SignType::Signed)
VX_OP(vmslt_vx, lt_int, SignType::Signed)

VV_OP(vmsleu_vv, leu_int, SignType::Unsigned)
VI_OP(vmsleu_vi, leu_int, SignType::Unsigned, ImmExtensionType::SignExtend)
VX_OP(vmsleu_vx, leu_int, SignType::Unsigned)

VV_OP(vmsle_vv, le_int, SignType::Signed)
VI_OP(vmsle_vi, le_int, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vmsle_vx, le_int, SignType::Signed)

VX_OP(vmsgtu_vx, gtu_int, SignType::Unsigned)
VI_OP(vmsgtu_vi, gtu_int, SignType::Unsigned, ImmExtensionType::SignExtend)

VX_OP(vmsgt_vx, gt_int, SignType::Signed)
VI_OP(vmsgt_vi, gt_int, SignType::Signed, ImmExtensionType::SignExtend)

// 11.9. Vector Integer Min/Max Instructions
VV_OP(vminu_vv, minu_int, SignType::Unsigned)
VX_OP(vminu_vx, minu_int, SignType::Unsigned)

VV_OP(vmin_vv, min_int, SignType::Signed)
VX_OP(vmin_vx, min_int, SignType::Signed)

VV_OP(vmaxu_vv, maxu_int, SignType::Unsigned)
VX_OP(vmaxu_vx, maxu_int, SignType::Unsigned)

VV_OP(vmax_vv, max_int, SignType::Signed)
VX_OP(vmax_vx, max_int, SignType::Signed)

// 11.10. Vector Single-Width Integer Multiply Instructions
VV_OP(vmul_vv, mul_int, SignType::Signed)
VX_OP(vmul_vx, mul_int, SignType::Signed)

VV_OP(vmulh_vv, mulh_int, SignType::Signed)
VX_OP(vmulh_vx, mulh_int, SignType::Signed)

VV_OP(vmulhu_vv, mulhu_int, SignType::Unsigned)
VX_OP(vmulhu_vx, mulhu_int, SignType::Unsigned)

// Use signed instruction, mask off unsigned operand later in mulhsu_int
VV_OP(vmulhsu_vv, mulhsu_int, SignType::Signed)
VX_OP(vmulhsu_vx, mulhsu_int, SignType::Signed)

// 11.11. Vector Integer Divide Instructions
VV_OP(vdivu_vv, divu_int, SignType::Unsigned)
VX_OP(vdivu_vx, divu_int, SignType::Unsigned)

VV_OP(vdiv_vv, div_int, SignType::Signed)
VX_OP(vdiv_vx, div_int, SignType::Signed)

VV_OP(vremu_vv, remu_int, SignType::Unsigned)
VX_OP(vremu_vx, remu_int, SignType::Unsigned)

VV_OP(vrem_vv, rem_int, SignType::Signed)
VX_OP(vrem_vx, rem_int, SignType::Signed)

// 11.12. Vector Widening Integer Multiply Instructions
W_VV_OP(vwmul_vv, wmul_int, SignType::Signed)
W_VX_OP(vwmul_vx, wmul_int, SignType::Signed)

W_VV_OP(vwmulu_vv, wmul_int, SignType::Unsigned)
W_VX_OP(vwmulu_vx, wmul_int, SignType::Unsigned)

W_VV_OP(vwmulsu_vv, wmulsu_int, SignType::Signed)
W_VX_OP(vwmulsu_vx, wmulsu_int, SignType::Signed)

// 11.13. Vector Single-Width Integer Multiply-Add Instructions
VV_OP(vmacc_vv, macc, SignType::Signed)
VX_OP(vmacc_vx, macc, SignType::Signed)

VV_OP(vnmsac_vv, nmsac, SignType::Signed)
VX_OP(vnmsac_vx, nmsac, SignType::Signed)

VV_OP(vmadd_vv, madd, SignType::Signed)
VX_OP(vmadd_vx, madd, SignType::Signed)

VV_OP(vnmsub_vv, nmsub, SignType::Signed)
VX_OP(vnmsub_vx, nmsub, SignType::Signed)

// 11.14. Vector Widening Integer Multiply-Add Instructions
W_VV_OP(vwmaccu_vv, wmacc, SignType::Unsigned)
W_VX_OP(vwmaccu_vx, wmacc, SignType::Unsigned)

W_VV_OP(vwmacc_vv, wmacc, SignType::Signed)
W_VX_OP(vwmacc_vx, wmacc, SignType::Signed)

W_VV_OP(vwmaccsu_vv, wmaccsu, SignType::Signed)
W_VX_OP(vwmaccsu_vx, wmaccsu, SignType::Signed)

W_VX_OP(vwmaccus_vx, wmaccus, SignType::Signed)

// 11.15. Vector Integer Merge Instructions
VV_OP_MASKED_ONLY(vmerge_vv, merge, SignType::Unsigned)
VX_OP_MASKED_ONLY(vmerge_vx, merge, SignType::Unsigned)
VI_OP_MASKED_ONLY(vmerge_vi, merge, SignType::Unsigned, ImmExtensionType::SignExtend)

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
