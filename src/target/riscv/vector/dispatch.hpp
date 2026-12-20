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
/// \file dispatch.hpp
/// \brief Internal: dispatch from the runtime SEW and mask bit to the iterators, and the macros that define the entry
/// points
//////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <cstdint>
#include <type_traits>

#include "operations.hpp"

#include "common.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

/* --- Dispatchers: from the runtime SEW and mask bit to the iterator instance --- */

// Calls body(std::type_identity<T>{}) with the element type T of `sew`; nothing for a SEW not in the list
template <SignType Sign, unsigned... Bits, typename Body>
inline auto dispatch_sew(SewList<Bits...> /*sews*/, unsigned const sew, Body &&body) -> bool
{
    bool result = false;
    static_cast<void>(((sew == Bits && (result = body(std::type_identity<element_t<Bits, Sign>>{}), true)) || ...));
    return result;
}

template <auto Op, auto... Ops>
inline constexpr bool is_one_of =
    (std::is_same_v<std::remove_cvref_t<decltype(Op)>, std::remove_cvref_t<decltype(Ops)>> || ...);

// vm = 0 makes these use v0 as data (carry or borrow in, merge selector) instead of as the mask
template <auto Op>
inline constexpr bool reads_v0_as_data = is_one_of<Op, adc_int, sbc_int, merge, madc, msbc>;

template <auto Op, typename Body>
inline auto dispatch_mask(uint8_t const instruction_mask_bit, Body &&body) -> bool
{
    if (!is_masked_instruction(static_cast<bool>(instruction_mask_bit)))
    {
        return body(std::integral_constant<MaskType, MaskType::Unmasked>{});
    }
    if constexpr (reads_v0_as_data<Op>)
    {
        return body(std::integral_constant<MaskType, MaskType::Carry>{});
    }
    else
    {
        return body(std::integral_constant<MaskType, MaskType::Masked>{});
    }
}

template <Widths W, SignType Sign, typename Sews, auto Op, typename Source>
inline auto elementwise_dispatch(VectorInstruction const &instruction, Source const source) -> bool
{
    return dispatch_sew<Sign>(Sews{}, decode_sew(instruction.vtype),
                              [&]<typename T>(std::type_identity<T>)
                              {
                                  return dispatch_mask<Op>(
                                      instruction.instruction_mask_bit,
                                      [&]<MaskType Mask>(std::integral_constant<MaskType, Mask>)
                                      { return elementwise<W, Mask, Op, T>(instruction, source); });
                              });
}

template <Widths W, SignType Sign, typename Sews, auto Op>
inline auto reduce_dispatch(VectorInstruction const &instruction, uint8_t const vs1) -> bool
{
    return dispatch_sew<Sign>(Sews{}, decode_sew(instruction.vtype),
                              [&]<typename T>(std::type_identity<T>)
                              {
                                  return dispatch_mask<Op>(instruction.instruction_mask_bit,
                                                           [&]<MaskType Mask>(std::integral_constant<MaskType, Mask>)
                                                           { return reduce<W, Mask, Op, T>(instruction, vs1); });
                              });
}

template <auto Op>
inline auto mask_logical_dispatch(VectorInstruction const &instruction, uint8_t const vs1) -> bool
{
    return dispatch_mask<Op>(instruction.instruction_mask_bit,
                             [&]<MaskType Mask>(std::integral_constant<MaskType, Mask>)
                             { return mask_logical<Mask, Op>(instruction, vs1); });
}

// The parameters of the entry points, by the kind of the second source operand
#define VV_PARAMS                                                                                         \
    void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
        uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl
#define VI_PARAMS                                                                                         \
    void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
        uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen, uint32_t const vl
#define VX_PARAMS                                                                                                 \
    void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const instruction_mask_bit, \
        uint8_t const vd, uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, uint32_t const vlen,       \
        uint32_t const vl, uint8_t const xlen
#define VF_PARAMS                                                                                   \
    void *const vector_field, void *const float_scalar_field, uint16_t const vtype,                 \
        uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1, \
        uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen
#define V_PARAMS                                                                                          \
    void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
        uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl

#define INSTRUCTION(mask_bit, rounding_mode)                                                                    \
    VectorInstruction                                                                                           \
    {                                                                                                           \
        .vector_field = vector_field, .vtype = vtype, .instruction_mask_bit = (mask_bit), .vd = vd, .vs2 = vs2, \
        .vstart = vstart, .vlen = vlen, .vl = vl, .vxrm = static_cast<FPRoundingMode>(rounding_mode)            \
    }

// Integer instructions return vxsat: whether an element saturated (never for most of them)
#define INT_OP(name, params, widths, op, sign, source)                       \
    uint8_t name(params)                                                     \
    {                                                                        \
        return elementwise_dispatch<widths, sign, IntSewsFor<widths>, op>(   \
            INSTRUCTION(instruction_mask_bit, FPRoundingMode::rnu), source); \
    }
#define ROUNDING_INT_OP(name, params, widths, op, sign, source)            \
    uint8_t name(params, uint8_t const rounding_mode)                      \
    {                                                                      \
        return elementwise_dispatch<widths, sign, IntSewsFor<widths>, op>( \
            INSTRUCTION(instruction_mask_bit, rounding_mode), source);     \
    }

#define VV_OP(name, op, sign) INT_OP(name, VV_PARAMS, Widths::Single, op, sign, VectorSource{ vs1 })
#define W_VV_OP(name, op, sign) INT_OP(name, VV_PARAMS, Widths::Widening, op, sign, VectorSource{ vs1 })
#define W_WV_OP(name, op, sign) INT_OP(name, VV_PARAMS, Widths::WideVs2, op, sign, VectorSource{ vs1 })
#define N_WV_OP(name, op, sign) INT_OP(name, VV_PARAMS, Widths::Narrowing, op, sign, VectorSource{ vs1 })
#define VX_OP(name, op, sign) \
    INT_OP(name, VX_PARAMS, Widths::Single, op, sign, ScalarSource{ read_x(scalar_field, xlen, rs1) })
#define W_VX_OP(name, op, sign) \
    INT_OP(name, VX_PARAMS, Widths::Widening, op, sign, ScalarSource{ read_x(scalar_field, xlen, rs1) })
#define W_WX_OP(name, op, sign) \
    INT_OP(name, VX_PARAMS, Widths::WideVs2, op, sign, ScalarSource{ read_x(scalar_field, xlen, rs1) })
#define N_WX_OP(name, op, sign) \
    INT_OP(name, VX_PARAMS, Widths::Narrowing, op, sign, ScalarSource{ read_x(scalar_field, xlen, rs1) })
#define VI_OP(name, op, sign, extension) \
    INT_OP(name, VI_PARAMS, Widths::Single, op, sign, ScalarSource{ extend_immediate<extension>(imm) })
#define N_WI_OP(name, op, sign, extension) \
    INT_OP(name, VI_PARAMS, Widths::Narrowing, op, sign, ScalarSource{ extend_immediate<extension>(imm) })

// Fixed-point instructions with the rounding mode vxrm
#define ROUND_VV_OP(name, op, sign) ROUNDING_INT_OP(name, VV_PARAMS, Widths::Single, op, sign, VectorSource{ vs1 })
#define ROUND_VX_OP(name, op, sign) \
    ROUNDING_INT_OP(name, VX_PARAMS, Widths::Single, op, sign, ScalarSource{ read_x(scalar_field, xlen, rs1) })
#define ROUND_VI_OP(name, op, sign, extension) \
    ROUNDING_INT_OP(name, VI_PARAMS, Widths::Single, op, sign, ScalarSource{ extend_immediate<extension>(imm) })
#define ROUND_N_WV_OP(name, op, sign) ROUNDING_INT_OP(name, VV_PARAMS, Widths::Narrowing, op, sign, VectorSource{ vs1 })
#define ROUND_N_WX_OP(name, op, sign) \
    ROUNDING_INT_OP(name, VX_PARAMS, Widths::Narrowing, op, sign, ScalarSource{ read_x(scalar_field, xlen, rs1) })
#define ROUND_N_WI_OP(name, op, sign, extension) \
    ROUNDING_INT_OP(name, VI_PARAMS, Widths::Narrowing, op, sign, ScalarSource{ extend_immediate<extension>(imm) })

// vadc, vsbc and vmerge, which have no vm bit: v0 is always the carry, borrow or selector
#define VV_OP_MASKED_ONLY(name, op, sign)                                                                   \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs1,       \
                 uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)          \
    {                                                                                                       \
        return elementwise_dispatch<Widths::Single, sign, IntSews, op>(INSTRUCTION(0, FPRoundingMode::rnu), \
                                                                       VectorSource{ vs1 });                \
    }
#define VX_OP_MASKED_ONLY(name, op, sign)                                                                             \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const vd,          \
                 uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl, \
                 uint8_t const xlen)                                                                                  \
    {                                                                                                                 \
        return elementwise_dispatch<Widths::Single, sign, IntSews, op>(                                               \
            INSTRUCTION(0, FPRoundingMode::rnu), ScalarSource{ read_x(scalar_field, xlen, rs1) });                    \
    }
#define VI_OP_MASKED_ONLY(name, op, sign, extension)                                                  \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs2, \
                 uint8_t const imm, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)    \
    {                                                                                                 \
        return elementwise_dispatch<Widths::Single, sign, IntSews, op>(                               \
            INSTRUCTION(0, FPRoundingMode::rnu), ScalarSource{ extend_immediate<extension>(imm) });   \
    }

#define VRED_OP_WIDTHS(name, widths, op, sign)                            \
    uint8_t name(VV_PARAMS)                                               \
    {                                                                     \
        return reduce_dispatch<widths, sign, IntSewsFor<widths>, op>(     \
            INSTRUCTION(instruction_mask_bit, FPRoundingMode::rnu), vs1); \
    }
#define VRED_OP(name, op, sign) VRED_OP_WIDTHS(name, Widths::Single, op, sign)
#define W_VRED_OP(name, op, sign) VRED_OP_WIDTHS(name, Widths::Widening, op, sign)

#define MM_OP(name, op)                                                                                \
    uint8_t name(VV_PARAMS)                                                                            \
    {                                                                                                  \
        return mask_logical_dispatch<op>(INSTRUCTION(instruction_mask_bit, FPRoundingMode::rnu), vs1); \
    }

// Floating-point instructions: illegal for a SEW without a floating-point format (of 2 * SEW for the widening and
// narrowing ones). They clear the exception flags and use the rounding mode given.
template <Widths W>
inline auto begin_fp(uint16_t const vtype, uint8_t const rounding_mode) -> bool
{
    auto const sew = decode_sew(vtype);
    if (W == Widths::Single ? !is_fp_sew(sew) : !is_widening_fp_sew(sew))
    {
        return false;
    }
    softfloat_exceptionFlags = 0;
    softfloat_roundingMode = rounding_mode;
    return true;
}

#define FP_OP(name, params, widths, op, source)                                  \
    uint8_t name(params, uint8_t const rounding_mode)                            \
    {                                                                            \
        if (!begin_fp<widths>(vtype, rounding_mode))                             \
        {                                                                        \
            return illegal_instruction;                                          \
        }                                                                        \
        elementwise_dispatch<widths, SignType::Unsigned, FpSewsFor<widths>, op>( \
            INSTRUCTION(instruction_mask_bit, FPRoundingMode::rnu), source);     \
        return 0;                                                                \
    }

#define FP_SCALAR                                                          \
    ScalarSource                                                           \
    {                                                                      \
        get_float_scalar(float_scalar_field, decode_sew(vtype), flen, rs1) \
    }

#define F_VV_OP(name, op) FP_OP(name, VV_PARAMS, Widths::Single, op, VectorSource{ vs1 })
#define W_F_VV_OP(name, op) FP_OP(name, VV_PARAMS, Widths::Widening, op, VectorSource{ vs1 })
#define W_F_WV_OP(name, op) FP_OP(name, VV_PARAMS, Widths::WideVs2, op, VectorSource{ vs1 })
#define F_VF_OP(name, op) FP_OP(name, VF_PARAMS, Widths::Single, op, FP_SCALAR)
#define W_F_VF_OP(name, op) FP_OP(name, VF_PARAMS, Widths::Widening, op, FP_SCALAR)
#define W_F_WF_OP(name, op) FP_OP(name, VF_PARAMS, Widths::WideVs2, op, FP_SCALAR)
#define F_V_UNARY_OP(name, op) FP_OP(name, V_PARAMS, Widths::Single, op, NoSource{})
#define W_F_V_UNARY_OP(name, op) FP_OP(name, V_PARAMS, Widths::Widening, op, NoSource{})
#define N_F_V_UNARY_OP(name, op) FP_OP(name, V_PARAMS, Widths::Narrowing, op, NoSource{})

#define VFRED_OP_WIDTHS(name, widths, op)                                   \
    uint8_t name(VV_PARAMS, uint8_t const rounding_mode)                    \
    {                                                                       \
        if (!begin_fp<widths>(vtype, rounding_mode))                        \
        {                                                                   \
            return illegal_instruction;                                     \
        }                                                                   \
        reduce_dispatch<widths, SignType::Unsigned, FpSewsFor<widths>, op>( \
            INSTRUCTION(instruction_mask_bit, FPRoundingMode::rnu), vs1);   \
        return 0;                                                           \
    }
#define VFRED_OP(name, op) VFRED_OP_WIDTHS(name, Widths::Single, op)
#define W_VFRED_OP(name, op) VFRED_OP_WIDTHS(name, Widths::Widening, op)

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
