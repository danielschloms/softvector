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

/* --- Dispatch: from the runtime SEW and mask bit to the instance of an iterator --- */

// Calls body.template operator()<T>() with the element type T of `sew`; nothing for a SEW not in the list
template <SignType Sign, unsigned... Bits, typename Body>
[[gnu::always_inline]] inline auto dispatch_sew(SewList<Bits...> /*sews*/, unsigned const sew, Body &&body) -> bool
{
    bool result = false;
    static_cast<void>(((sew == Bits && (result = body.template operator()<element_t<Bits, Sign>>(), true)) || ...));
    return result;
}

// Calls body.template operator()<Mask>() with the mask mode of the instruction. With V0IsData, vm = 0 makes v0 data
// (the carry or borrow in, or the merge selector) instead of the mask. A mask that is all ones over [vstart, vl) runs
// the unmasked body, which has the same effect and vectorizes.
template <bool V0IsData, typename Body>
[[gnu::always_inline]] inline auto dispatch_mask(VectorInstruction const &instruction, Body &&body) -> bool
{
    // One call of the unmasked body, so it is inlined once
    bool const unmasked =
        !is_masked_instruction(static_cast<bool>(instruction.instruction_mask_bit)) ||
        (!V0IsData && all_set(instruction.reg<uint64_t const>(0), instruction.vstart, instruction.vl));
    if (unmasked)
    {
        return body.template operator()<MaskType::Unmasked>();
    }
    return body.template operator()<V0IsData ? MaskType::Carry : MaskType::Masked>();
}

// Calls body.template operator()<T, Mask>() with the element type and the mask mode of the instruction. The three
// dispatchers are always inlined, so each entry point is one function with its loops, and no call per SEW.
template <SignType Sign, typename Sews, bool V0IsData = false, typename Body>
[[gnu::always_inline]] inline auto dispatch(VectorInstruction const &instruction, Body &&body) -> bool
{
    return dispatch_sew<Sign>(Sews{}, decode_sew(instruction.vtype),
                              [&]<typename T>()
                              {
                                  return dispatch_mask<V0IsData>(instruction, [&]<MaskType Mask>()
                                                                 { return body.template operator()<T, Mask>(); });
                              });
}

// vd[i] = value (truncated to SEW) for vstart <= i < vl: the splats vmv.v.x, vmv.v.i and vfmv.v.f, which are unmasked
template <typename Sews>
inline void splat(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint32_t const vstart,
                  uint32_t const vlen, uint32_t const vl, uint64_t const value)
{
    VectorInstruction const instruction{ .vector_field = vector_field,
                                         .vtype = vtype,
                                         .instruction_mask_bit = 1,
                                         .vd = vd,
                                         .vs2 = 0,
                                         .vstart = vstart,
                                         .vlen = vlen,
                                         .vl = vl,
                                         .rounding_mode = 0 };
    dispatch_sew<SignType::Unsigned>(Sews{}, decode_sew(vtype),
                                     [&]<typename T>()
                                     {
                                         fill_elements<MaskType::Unmasked, T>(instruction, vstart, vl,
                                                                              static_cast<T>(value));
                                         return false;
                                     });
}

/* --- Execution of an entry point --- */

enum class Kind
{
    Integer,                // elementwise
    FloatingPoint,          // elementwise, illegal for a SEW without a floating-point format
    Reduction,              // integer reduction
    FloatingPointReduction, //
    MaskLogical,            // on mask bits, for no SEW in particular
};

template <auto Op, auto... Ops>
inline constexpr bool is_one_of =
    (std::is_same_v<std::remove_cvref_t<decltype(Op)>, std::remove_cvref_t<decltype(Ops)>> || ...);

// vm = 0 makes these use v0 as data instead of as the mask
template <auto Op>
inline constexpr bool reads_v0_as_data = is_one_of<Op, adc_int, sbc_int, merge, madc, msbc>;

// Floating-point instructions are illegal for a SEW without a floating-point format (of 2 * SEW for the widening and
// narrowing ones). They clear the exception flags and use the rounding mode of the instruction.
template <Widths W>
inline auto begin_fp(VectorInstruction const &instruction) -> bool
{
    auto const sew = decode_sew(instruction.vtype);
    if (W == Widths::Single ? !is_fp_sew(sew) : !is_widening_fp_sew(sew))
    {
        return false;
    }
    softfloat_exceptionFlags = 0;
    softfloat_roundingMode = instruction.rounding_mode;
    return true;
}

// Runs Op for the instruction. Returns vxsat (whether an element saturated, so 0 except for some fixed-point
// instructions), or illegal_instruction.
template <Kind K, Widths W, SignType Sign, auto Op, typename Source>
inline auto execute(VectorInstruction const &instruction, Source const source) -> uint8_t
{
    if constexpr (K == Kind::MaskLogical)
    {
        return static_cast<uint8_t>(dispatch_mask<false>(instruction, [&]<MaskType Mask>()
                                                         { return mask_logical<Mask, Op>(instruction, source); }));
    }
    else
    {
        constexpr bool floating_point = K == Kind::FloatingPoint || K == Kind::FloatingPointReduction;
        if constexpr (floating_point)
        {
            if (!begin_fp<W>(instruction))
            {
                return illegal_instruction;
            }
        }
        using Sews = std::conditional_t<floating_point, FpSewsFor<W>, IntSewsFor<W>>;
        return static_cast<uint8_t>(dispatch<Sign, Sews, reads_v0_as_data<Op>>(
            instruction,
            [&]<typename T, MaskType Mask>()
            {
                if constexpr (K == Kind::Reduction || K == Kind::FloatingPointReduction)
                {
                    return reduce<W, Mask, Op, T>(instruction, source);
                }
                else
                {
                    return elementwise<W, Mask, Op, T>(instruction, source);
                }
            }));
    }
}

/* --- Entry-point macros --- */

// The parameter lists of the entry points (see softvector.h), by their operands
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

// The VectorInstruction of an entry point, from its parameters
#define INSTRUCTION(mask_bit, rounding)                                                                         \
    VectorInstruction                                                                                           \
    {                                                                                                           \
        .vector_field = vector_field, .vtype = vtype, .instruction_mask_bit = (mask_bit), .vd = vd, .vs2 = vs2, \
        .vstart = vstart, .vlen = vlen, .vl = vl, .rounding_mode = (rounding)                                   \
    }

// The second source operand
#define VS1      \
    VectorSource \
    {            \
        vs1      \
    }
#define X_RS1                           \
    ScalarSource                        \
    {                                   \
        read_x(scalar_field, xlen, rs1) \
    }
#define IMM(extension)                                     \
    ScalarSource                                           \
    {                                                      \
        extend_immediate<ImmExtensionType::extension>(imm) \
    }
#define F_RS1                                                              \
    ScalarSource                                                           \
    {                                                                      \
        get_float_scalar(float_scalar_field, decode_sew(vtype), flen, rs1) \
    }

// An entry point with the parameters `...`, which executes `op`
#define ENTRY(name, kind, widths, op, sign, mask_bit, rounding, source, ...)                                     \
    uint8_t name(__VA_ARGS__)                                                                                    \
    {                                                                                                            \
        return execute<Kind::kind, Widths::widths, SignType::sign, op>(INSTRUCTION(mask_bit, rounding), source); \
    }

// Integer instructions: (name, widths, op, sign[, immediate extension]). The _RM forms (fixed point) take vxrm.
#define VV_OP(name, widths, op, sign) ENTRY(name, Integer, widths, op, sign, instruction_mask_bit, 0, VS1, VV_PARAMS)
#define VX_OP(name, widths, op, sign) ENTRY(name, Integer, widths, op, sign, instruction_mask_bit, 0, X_RS1, VX_PARAMS)
#define VI_OP(name, widths, op, sign, extension) \
    ENTRY(name, Integer, widths, op, sign, instruction_mask_bit, 0, IMM(extension), VI_PARAMS)
#define VV_RM_OP(name, widths, op, sign)                                                        \
    ENTRY(name, Integer, widths, op, sign, instruction_mask_bit, rounding_mode, VS1, VV_PARAMS, \
          uint8_t const rounding_mode)
#define VX_RM_OP(name, widths, op, sign)                                                          \
    ENTRY(name, Integer, widths, op, sign, instruction_mask_bit, rounding_mode, X_RS1, VX_PARAMS, \
          uint8_t const rounding_mode)
#define VI_RM_OP(name, widths, op, sign, extension)                                                        \
    ENTRY(name, Integer, widths, op, sign, instruction_mask_bit, rounding_mode, IMM(extension), VI_PARAMS, \
          uint8_t const rounding_mode)

// vadc, vsbc and vmerge have no vm parameter: v0 is always the carry, borrow or selector
#define VVM_OP(name, op, sign)                                                                                \
    ENTRY(name, Integer, Single, op, sign, 0, 0, VS1, void *const vector_field, uint16_t const vtype,         \
          uint8_t const vd, uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, \
          uint32_t const vl)
#define VXM_OP(name, op, sign)                                                                                 \
    ENTRY(name, Integer, Single, op, sign, 0, 0, X_RS1, void *const vector_field, void *const scalar_field,    \
          uint16_t const vtype, uint8_t const vd, uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, \
          uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
#define VIM_OP(name, op, sign, extension)                                                                        \
    ENTRY(name, Integer, Single, op, sign, 0, 0, IMM(extension), void *const vector_field, uint16_t const vtype, \
          uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen,    \
          uint32_t const vl)

#define VRED_OP(name, widths, op, sign) \
    ENTRY(name, Reduction, widths, op, sign, instruction_mask_bit, 0, VS1, VV_PARAMS)
#define MM_OP(name, op) ENTRY(name, MaskLogical, Single, op, Unsigned, instruction_mask_bit, 0, VS1, VV_PARAMS)

// Floating-point instructions: (name, widths, op). They take frm.
#define F_VV_OP(name, widths, op)                                                                         \
    ENTRY(name, FloatingPoint, widths, op, Unsigned, instruction_mask_bit, rounding_mode, VS1, VV_PARAMS, \
          uint8_t const rounding_mode)
#define F_VF_OP(name, widths, op)                                                                           \
    ENTRY(name, FloatingPoint, widths, op, Unsigned, instruction_mask_bit, rounding_mode, F_RS1, VF_PARAMS, \
          uint8_t const rounding_mode)
#define F_V_OP(name, widths, op)                                                                                \
    ENTRY(name, FloatingPoint, widths, op, Unsigned, instruction_mask_bit, rounding_mode, NoSource{}, V_PARAMS, \
          uint8_t const rounding_mode)
#define F_VRED_OP(name, widths, op)                                                                                \
    ENTRY(name, FloatingPointReduction, widths, op, Unsigned, instruction_mask_bit, rounding_mode, VS1, VV_PARAMS, \
          uint8_t const rounding_mode)

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
