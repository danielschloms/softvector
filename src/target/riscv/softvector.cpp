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
/// \file softvector.cpp
/// \brief C++ Source for ETISS JIT libary or independent C application.
/// Implements a C interface when compiled to library beforehand
/// \date 06/23/2020
//////////////////////////////////////////////////////////////////////////////////////

/*
 * TODOs:
 * - Iterators should handle correct element size / truncating, but inner operations do it as well (SEW mask)
 *      -> Check if this is necessary
 *      -> E.g. Saturating add / sub
 * - Split up cpp/header logically again (e.g. Integer, Float, ...)
 * - Look over type punning again (vector field pointer)
 *      -> GCC allows union type punning
 *      -> Field pointer will likely switch to uint8_t * instead of void *
 * - Adapt header: Save space with macros
 * - Replace Load/Store instructions
 */

#include <bit>
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "softvector.h"
#include "arithmetic/softfloat-extension.hpp"
#include "operations.hpp"

#include "base/base.hpp"
#include "lsu/lsu.hpp"

#include "arithmetic/softfloat-include.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

/* --- Private structs & enums --- */

enum class SignType
{
    Signed,
    Unsigned
};

enum class MaskType
{
    Masked,
    Unmasked
};

enum class ImmExtensionType
{
    SignExtend,
    ZeroExtend
};

enum class SxfType
{
    Sbf,
    Sif,
    Sof
};

/* --- Questionable Template Stuff --- */

template <typename BaseType>
struct TypeWidener;

template <>
struct TypeWidener<uint8_t>
{
    using wide_type = uint16_t;
};
template <>
struct TypeWidener<uint16_t>
{
    using wide_type = uint32_t;
};
template <>
struct TypeWidener<uint32_t>
{
    using wide_type = uint64_t;
};
template <>
struct TypeWidener<int8_t>
{
    using wide_type = int16_t;
};
template <>
struct TypeWidener<int16_t>
{
    using wide_type = int32_t;
};
template <>
struct TypeWidener<int32_t>
{
    using wide_type = int64_t;
};

template <uint8_t Sew, SignType Sign>
struct ElementTypeMap;

template <>
struct ElementTypeMap<8, SignType::Signed>
{
    using element_type = int8_t;
};
template <>
struct ElementTypeMap<16, SignType::Signed>
{
    using element_type = int16_t;
};
template <>
struct ElementTypeMap<32, SignType::Signed>
{
    using element_type = int32_t;
};
template <>
struct ElementTypeMap<64, SignType::Signed>
{
    using element_type = int64_t;
};
template <>
struct ElementTypeMap<8, SignType::Unsigned>
{
    using element_type = uint8_t;
};
template <>
struct ElementTypeMap<16, SignType::Unsigned>
{
    using element_type = uint16_t;
};
template <>
struct ElementTypeMap<32, SignType::Unsigned>
{
    using element_type = uint32_t;
};
template <>
struct ElementTypeMap<64, SignType::Unsigned>
{
    using element_type = uint64_t;
};

template <uint8_t Sew, SignType Sign, uint8_t Factor>
struct ExtTypes;

template <>
struct ExtTypes<16, SignType::Signed, 2>
{
    using source_type = int8_t;
    using dest_type = int16_t;
};

template <>
struct ExtTypes<16, SignType::Unsigned, 2>
{
    using source_type = uint8_t;
    using dest_type = uint16_t;
};

template <>
struct ExtTypes<32, SignType::Signed, 2>
{
    using source_type = int16_t;
    using dest_type = int32_t;
};

template <>
struct ExtTypes<32, SignType::Unsigned, 2>
{
    using source_type = uint16_t;
    using dest_type = uint32_t;
};

template <>
struct ExtTypes<32, SignType::Signed, 4>
{
    using source_type = int8_t;
    using dest_type = int32_t;
};

template <>
struct ExtTypes<32, SignType::Unsigned, 4>
{
    using source_type = uint8_t;
    using dest_type = uint32_t;
};

template <>
struct ExtTypes<64, SignType::Signed, 2>
{
    using source_type = int32_t;
    using dest_type = int64_t;
};

template <>
struct ExtTypes<64, SignType::Unsigned, 2>
{
    using source_type = uint32_t;
    using dest_type = uint64_t;
};

template <>
struct ExtTypes<64, SignType::Signed, 4>
{
    using source_type = int16_t;
    using dest_type = int64_t;
};

template <>
struct ExtTypes<64, SignType::Unsigned, 4>
{
    using source_type = uint16_t;
    using dest_type = uint64_t;
};

template <>
struct ExtTypes<64, SignType::Signed, 8>
{
    using source_type = int8_t;
    using dest_type = int64_t;
};

template <>
struct ExtTypes<64, SignType::Unsigned, 8>
{
    using source_type = uint8_t;
    using dest_type = uint64_t;
};

/* --- Private globals --- */

constexpr auto sew_8 = 8;
constexpr auto sew_16 = 16;
constexpr auto sew_32 = 32;
constexpr auto sew_64 = 64;

auto g_fp_rounding_mode = FPRoundingMode::rnu;

/* --- Sew/mask dispatch helpers --------------------------------------------------
 * Replace the old ITERATOR_SWITCH / WIDE_ITERATOR_SWITCH / SAT_ITERATOR_SWITCH /
 * WIDE_SAT_ITERATOR_SWITCH macros. Given a runtime SEW and the "instruction is
 * masked" bit, they pick the element type (via ElementTypeMap) and MaskType at
 * compile time, then invoke the supplied generic lambda body. Because the
 * element type, mask, and the *operation* (an `auto` NTTP) are all resolved at
 * compile time, the per-element operation becomes a direct inlined call instead
 * of an indirect function-pointer call, letting GCC auto-vectorise the loops.
 */
template <SignType Sign, typename Body>
inline constexpr void dispatch_sew_mask(unsigned const sew, bool const masked, Body &&body)
{
    switch (sew)
    {
    case 8:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<8, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<8, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    case 16:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<16, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<16, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    case 32:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<32, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<32, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    case 64:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<64, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<64, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    default:
        break;
    }
}

// Widening/narrowing operations never target SEW=64 (there is nothing wider to
// double into), so this variant only handles SEW 8/16/32.
template <SignType Sign, typename Body>
inline constexpr void dispatch_sew_mask_wide(unsigned const sew, bool const masked, Body &&body)
{
    switch (sew)
    {
    case 8:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<8, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<8, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    case 16:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<16, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<16, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    case 32:
        if (masked)
            body(std::type_identity<typename ElementTypeMap<32, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Masked>{});
        else
            body(std::type_identity<typename ElementTypeMap<32, Sign>::element_type>{},
                 std::integral_constant<MaskType, MaskType::Unmasked>{});
        break;
    default:
        break;
    }
}

/* --- Private function declarations --- */

// Helper declarations

inline constexpr auto decode_sew(uint32_t vtype) -> unsigned;

inline constexpr auto is_masked_instruction(bool const instruction_mask_bit) -> bool;

inline constexpr auto is_masked_element(bool const element_mask_bit) -> bool;

template <SignType Sign>
inline constexpr auto get_scalar(void *const scalar_field, unsigned const sew, unsigned const xlen, unsigned const rs1)
    -> uint64_t;

inline constexpr uint64_t get_raw_scalar(void *const scalar_field, unsigned const xlen, unsigned const rs1);

inline constexpr uint64_t get_float_scalar(void *const float_scalar_field, unsigned const sew, unsigned const flen,
                                           unsigned const rs1);

// Dispatcher declarations

#define VV_DISPATCHER_DECL(iterator)                                                                          \
    template <SignType Sign, auto Op, typename OpType = decltype(Op)>                                         \
    inline constexpr void iterator##_dispatch(                                                                \
        void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
        uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

#define VX_DISPATCHER_DECL(iterator)                                                                                  \
    template <SignType Sign, auto Op, typename OpType = decltype(Op)>                                                 \
    inline constexpr void iterator##_dispatch(                                                                        \
        void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const instruction_mask_bit, \
        uint8_t const vd, uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, uint32_t const vlen,           \
        uint16_t xlen, uint32_t const vl);

VV_DISPATCHER_DECL(vv)
VV_DISPATCHER_DECL(widening_vv)
VV_DISPATCHER_DECL(widening_wv)
VV_DISPATCHER_DECL(narrowing_wv)
VV_DISPATCHER_DECL(reduce)
VV_DISPATCHER_DECL(widening_reduce)

VX_DISPATCHER_DECL(vx)
VX_DISPATCHER_DECL(widening_vx)
VX_DISPATCHER_DECL(widening_wx)
VX_DISPATCHER_DECL(narrowing_wx)

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType = decltype(Op)>
inline constexpr void vi_dispatch(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                                  uint8_t const vd, uint8_t const vs2, uint8_t immediate, uint16_t const vstart,
                                  uint32_t const vlen, uint32_t const vl);

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType = decltype(Op)>
inline constexpr void narrowing_wi_dispatch(void *const vector_field, uint16_t const vtype,
                                            uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                            uint8_t const immediate, uint16_t const vstart, uint32_t const vlen,
                                            uint32_t const vl);

template <unsigned Sew, unsigned Factor>
inline constexpr void dispatch_iterate_vext(void *const vector_field, bool const is_masked, uint8_t const vd,
                                            uint8_t const vs2, bool const is_signed, uint16_t const vstart,
                                            uint32_t const vlen, uint32_t const vl);

template <SignType Sign, auto Op, typename OpType = decltype(Op)>
inline constexpr void dispatch_iterate_v_unary(void *const vector_field, uint16_t const vtype,
                                               uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                               uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

template <auto Op, typename OpType = decltype(Op)>
inline constexpr void widening_unary_dispatch(void *const vector_field, uint16_t const vtype,
                                              uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                              uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

template <auto Op, typename OpType = decltype(Op)>
inline constexpr void narrowing_unary_dispatch(void *const vector_field, uint16_t const vtype,
                                               uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                               uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

template <auto Op, typename OpType = decltype(Op), SignType Sign = SignType::Unsigned>
inline constexpr void vf_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                  uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                  uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t flen,
                                  uint32_t const vl);

template <auto Op, typename OpType = decltype(Op), SignType Sign = SignType::Unsigned>
inline constexpr void dispatch_iterate_widening_vf(void *const vector_field, void *const scalar_field,
                                                   uint16_t const vtype, uint8_t const instruction_mask_bit,
                                                   uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                                                   uint16_t const vstart, uint32_t const vlen, uint16_t flen,
                                                   uint32_t const vl);

template <auto Op, typename OpType = decltype(Op), SignType Sign = SignType::Unsigned>
inline constexpr void dispatch_iterate_widening_wf(void *const vector_field, void *const scalar_field,
                                                   uint16_t const vtype, uint8_t const instruction_mask_bit,
                                                   uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                                                   uint16_t const vstart, uint32_t const vlen, uint16_t flen,
                                                   uint32_t const vl);

template <SignType Sign, auto Op, typename OpType = decltype(Op)>
inline constexpr bool sat_vv_dispatch(void *const vector_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                      uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType = decltype(Op)>
inline constexpr bool sat_vi_dispatch(void *const vector_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                      uint8_t immediate, uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

template <SignType Sign, auto Op, typename OpType = decltype(Op)>
inline constexpr bool sat_vx_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                      uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                      uint32_t const vl);

template <SignType Sign, auto Op, typename OpType = decltype(Op)>
inline constexpr bool narrowing_sat_wv_dispatch(void *const vector_field, uint16_t const vtype,
                                                uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                                uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                                                uint32_t const vl);

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType = decltype(Op)>
inline constexpr bool narrowing_sat_wi_dispatch(void *const vector_field, uint16_t const vtype,
                                                uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                                uint8_t immediate, uint16_t const vstart, uint32_t const vlen,
                                                uint32_t const vl);

template <SignType Sign, auto Op, typename OpType = decltype(Op)>
inline constexpr bool narrowing_sat_wx_dispatch(void *const vector_field, void *const scalar_field,
                                                uint16_t const vtype, uint8_t const instruction_mask_bit,
                                                uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                                                uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                                uint32_t const vl);

// Iterator declarations
#define VV_ITERATOR_DECL(name)                                                                               \
    template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>            \
        requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>                        \
    inline constexpr void name##_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl, \
                                         unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base);

#define VXI_ITERATOR_DECL(name)                                                                              \
    template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>            \
        requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>                        \
    inline constexpr void name##_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl, \
                                         unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base);

VV_ITERATOR_DECL(vv)
VV_ITERATOR_DECL(reduce)
VV_ITERATOR_DECL(widening_reduce)
VV_ITERATOR_DECL(widening_vv)
VV_ITERATOR_DECL(widening_wv)
VV_ITERATOR_DECL(narrowing_wv)

VXI_ITERATOR_DECL(vxi)
VXI_ITERATOR_DECL(widening_vx)
VXI_ITERATOR_DECL(widening_wx)
VXI_ITERATOR_DECL(narrowing_wxi)

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void unary_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                    unsigned const vd_base, unsigned const vs2_base);

template <typename SourceType, typename DestType, MaskType Masked>
    requires ValidVectorElementType<SourceType> and ValidVectorElementType<DestType>
inline constexpr void vext_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                   unsigned const vd_base, unsigned const vs2_base);

// vfwcvt: SEW wide source elements, 2 * SEW wide destination elements
template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and std::is_same_v<OpType, UnaryOpSewData>
inline constexpr void widening_unary_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                             unsigned const vd_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked);
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i) { wide_elements[vd_base + i] = Op(vector_elements[vs2_base + i], static_cast<SewType>(sew)); });
}

// vfncvt: 2 * SEW wide source elements, SEW wide destination elements
template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and std::is_same_v<OpType, UnaryOpSewData>
inline constexpr void narrowing_unary_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                              unsigned const vd_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked);
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i) { vector_elements[vd_base + i] = Op(wide_elements[vs2_base + i], static_cast<SewType>(sew)); });
}

template <SxfType Sxf, MaskType Mask>
inline constexpr void sxf_iterate(void *const vector_field, unsigned const vd, unsigned const vs2,
                                  uint16_t const vstart, uint32_t const vlen, uint32_t const vl);

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool sat_vv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                     unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base);

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool narrowing_sat_wv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                               unsigned const vd_base, unsigned const vs1_base,
                                               unsigned const vs2_base);

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool sat_vxi_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                      unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base);

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType = decltype(Op)>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool narrowing_sat_wxi_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                                unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base);

/* --- Public function definitions --- */

// Returned (instead of 0) by the floating-point instructions if they are illegal for the current SEW: nothing is
// written then, see softvector.h
constexpr uint8_t illegal_instruction = 1;

// SEWs of the floating-point formats (half, single and double precision)
inline constexpr auto is_fp_sew(unsigned const sew) -> bool
{
    return sew == 16 || sew == 32 || sew == 64;
}

// SEWs of widening and narrowing floating-point instructions, whose wide format has 2 * SEW bits
inline constexpr auto is_widening_fp_sew(unsigned const sew) -> bool
{
    return sew == 16 || sew == 32;
}

#define VRED_OP(name, inner_op, sign)                                                                                  \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        reduce_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen, vl);    \
        return 0;                                                                                                      \
    }

#define W_VRED_OP(name, inner_op, sign)                                                                                \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        widening_reduce_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart,      \
                                                 vlen, vl);                                                            \
        return 0;                                                                                                      \
    }

#define VFRED_OP(name, inner_op)                                                                                       \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_fp_sew(decode_sew(vtype)))                                                                             \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        reduce_dispatch<SignType::Unsigned, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, \
                                                      vlen, vl);                                                       \
        return 0;                                                                                                      \
    }

#define W_VFRED_OP(name, inner_op)                                                                                     \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        widening_reduce_dispatch<SignType::Unsigned, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1,     \
                                                               vs2, vstart, vlen, vl);                                 \
        return 0;                                                                                                      \
    }

#define VV_OP(name, inner_op, sign)                                                                                    \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        vv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen, vl);        \
        return 0;                                                                                                      \
    }

#define W_VV_OP(name, inner_op, sign)                                                                                  \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        widening_vv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen,    \
                                             vl);                                                                      \
        return 0;                                                                                                      \
    }

#define W_WV_OP(name, inner_op, sign)                                                                                  \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        widening_wv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen,    \
                                             vl);                                                                      \
        return 0;                                                                                                      \
    }

#define N_WV_OP(name, inner_op, sign)                                                                                  \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        narrowing_wv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen,   \
                                              vl);                                                                     \
        return 0;                                                                                                      \
    }

#define VI_OP(name, inner_op, sign, imm_extension)                                                                     \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint8_t imm, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)        \
    {                                                                                                                  \
        vi_dispatch<sign, imm_extension, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2, imm, vstart,    \
                                                   vlen, vl);                                                          \
        return 0;                                                                                                      \
    }

#define N_WI_OP(name, inner_op, sign, imm_extension)                                                                   \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        narrowing_wi_dispatch<sign, imm_extension, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2, imm,  \
                                                             vstart, vlen, vl);                                        \
        return 0;                                                                                                      \
    }

#define VX_OP(name, inner_op, sign)                                                                                \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                         \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,       \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)                \
    {                                                                                                              \
        vx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, vstart, \
                                    vlen, xlen, vl);                                                               \
        return 0;                                                                                                  \
    }

#define W_VX_OP(name, inner_op, sign)                                                                               \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                          \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,        \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)                 \
    {                                                                                                               \
        widening_vx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, \
                                             vstart, vlen, xlen, vl);                                               \
        return 0;                                                                                                   \
    }

#define W_WX_OP(name, inner_op, sign)                                                                               \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                          \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,        \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)                 \
    {                                                                                                               \
        widening_wx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, \
                                             vstart, vlen, xlen, vl);                                               \
        return 0;                                                                                                   \
    }

#define N_WX_OP(name, inner_op, sign)                                                                                \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                           \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,         \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)                  \
    {                                                                                                                \
        narrowing_wx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, \
                                              vstart, vlen, xlen, vl);                                               \
        return 0;                                                                                                    \
    }

#define F_VV_OP(name, inner_op)                                                                                        \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_fp_sew(decode_sew(vtype)))                                                                             \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        vv_dispatch<SignType::Unsigned, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart,     \
                                                  vlen, vl);                                                           \
        return 0;                                                                                                      \
    }

#define W_F_VV_OP(name, inner_op)                                                                                      \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        widening_vv_dispatch<SignType::Unsigned, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2,    \
                                                           vstart, vlen, vl);                                          \
        return 0;                                                                                                      \
    }

#define W_F_WV_OP(name, inner_op)                                                                                      \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        widening_wv_dispatch<SignType::Unsigned, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2,    \
                                                           vstart, vlen, vl);                                          \
        return 0;                                                                                                      \
    }

#define F_VF_OP(name, inner_op)                                                                                      \
    uint8_t name(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,                     \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,         \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t flen, uint8_t rounding_mode) \
    {                                                                                                                \
        if (!is_fp_sew(decode_sew(vtype)))                                                                           \
        {                                                                                                            \
            return illegal_instruction;                                                                              \
        }                                                                                                            \
        softfloat_exceptionFlags = 0;                                                                                \
        softfloat_roundingMode = rounding_mode;                                                                      \
        vf_dispatch<inner_op>(vector_field, float_scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, vstart,   \
                              vlen, flen, vl);                                                                       \
        return 0;                                                                                                    \
    }

#define W_F_VF_OP(name, inner_op)                                                                                      \
    uint8_t name(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,                       \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,           \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t flen, uint8_t rounding_mode)   \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        dispatch_iterate_widening_vf<inner_op>(vector_field, float_scalar_field, vtype, instruction_mask_bit, vd, vs2, \
                                               rs1, vstart, vlen, flen, vl);                                           \
        return 0;                                                                                                      \
    }

#define W_F_WF_OP(name, inner_op)                                                                                      \
    uint8_t name(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,                       \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,           \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t flen, uint8_t rounding_mode)   \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        dispatch_iterate_widening_wf<inner_op>(vector_field, float_scalar_field, vtype, instruction_mask_bit, vd, vs2, \
                                               rs1, vstart, vlen, flen, vl);                                           \
        return 0;                                                                                                      \
    }

#define F_V_UNARY_OP(name, inner_op)                                                                                   \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,                     \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_fp_sew(decode_sew(vtype)))                                                                             \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        dispatch_iterate_v_unary<SignType::Unsigned, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2,     \
                                                               vstart, vlen, vl);                                      \
        return 0;                                                                                                      \
    }

#define W_F_V_UNARY_OP(name, inner_op)                                                                                 \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,                     \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        widening_unary_dispatch<inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2, vstart, vlen, vl);       \
        return 0;                                                                                                      \
    }

#define N_F_V_UNARY_OP(name, inner_op)                                                                                 \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,                     \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        if (!is_widening_fp_sew(decode_sew(vtype)))                                                                    \
        {                                                                                                              \
            return illegal_instruction;                                                                                \
        }                                                                                                              \
        softfloat_exceptionFlags = 0;                                                                                  \
        softfloat_roundingMode = rounding_mode;                                                                        \
        narrowing_unary_dispatch<inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2, vstart, vlen, vl);      \
        return 0;                                                                                                      \
    }

#define VV_OP_MASKED_ONLY(name, inner_op, sign)                                                       \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs1, \
                 uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)    \
    {                                                                                                 \
        vv_dispatch<sign, inner_op>(vector_field, vtype, 0, vd, vs1, vs2, vstart, vlen, vl);          \
        return 0;                                                                                     \
    }

#define VX_OP_MASKED_ONLY(name, inner_op, sign)                                                                       \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const vd,          \
                 uint8_t const vs2, uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl, \
                 uint8_t const xlen)                                                                                  \
    {                                                                                                                 \
        vx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, 0, vd, vs2, rs1, vstart, vlen, xlen, vl);      \
        return 0;                                                                                                     \
    }

#define VI_OP_MASKED_ONLY(name, inner_op, sign, imm_extension)                                              \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs2,       \
                 uint8_t const imm, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)          \
    {                                                                                                       \
        vi_dispatch<sign, imm_extension, inner_op>(vector_field, vtype, 0, vd, vs2, imm, vstart, vlen, vl); \
        return 0;                                                                                           \
    }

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
W_VV_OP(vwaddu_vv, add_int, SignType::Unsigned)
W_VX_OP(vwaddu_vx, add_int, SignType::Unsigned)
W_VV_OP(vwsubu_vv, sub_int, SignType::Unsigned)
W_VX_OP(vwsubu_vx, sub_int, SignType::Unsigned)
W_VV_OP(vwadd_vv, add_int, SignType::Signed)
W_VX_OP(vwadd_vx, add_int, SignType::Signed)
W_VV_OP(vwsub_vv, sub_int, SignType::Signed)
W_VX_OP(vwsub_vx, sub_int, SignType::Signed)
W_WV_OP(vwaddu_w_vv, add_int, SignType::Unsigned)
W_WX_OP(vwaddu_w_vx, add_int, SignType::Unsigned)
W_WV_OP(vwsubu_w_vv, sub_int, SignType::Unsigned)
W_WX_OP(vwsubu_w_vx, sub_int, SignType::Unsigned)
W_WV_OP(vwadd_w_vv, add_int, SignType::Signed)
W_WX_OP(vwadd_w_vx, add_int, SignType::Signed)
W_WV_OP(vwsub_w_vv, sub_int, SignType::Signed)
W_WX_OP(vwsub_w_vx, sub_int, SignType::Signed)

// 11.3. Vector Integer Extension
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
N_WV_OP(vnsrl_wv, srl_int, SignType::Unsigned)
N_WI_OP(vnsrl_wi, srl_int, SignType::Unsigned, ImmExtensionType::ZeroExtend)
N_WX_OP(vnsrl_wx, srl_int, SignType::Unsigned)

N_WV_OP(vnsra_wv, sra_int, SignType::Signed)
N_WI_OP(vnsra_wi, sra_int, SignType::Signed, ImmExtensionType::ZeroExtend)
N_WX_OP(vnsra_wx, sra_int, SignType::Signed)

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
W_VV_OP(vwmul_vv, mul_int, SignType::Signed)
W_VX_OP(vwmul_vx, mul_int, SignType::Signed)

W_VV_OP(vwmulu_vv, mulu_int, SignType::Unsigned)
W_VX_OP(vwmulu_vx, mulu_int, SignType::Unsigned)

W_VV_OP(vwmulsu_vv, mulsu_int, SignType::Signed)
W_VX_OP(vwmulsu_vx, mulsu_int, SignType::Signed)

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
W_VV_OP(vwmaccu_vv, macc, SignType::Unsigned)
W_VX_OP(vwmaccu_vx, macc, SignType::Unsigned)

W_VV_OP(vwmacc_vv, macc, SignType::Signed)
W_VX_OP(vwmacc_vx, macc, SignType::Signed)

W_VV_OP(vwmaccsu_vv, maccsu, SignType::Signed)
W_VX_OP(vwmaccsu_vx, maccsu, SignType::Signed)

W_VX_OP(vwmaccus_vx, maccus, SignType::Signed)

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

// 12. Vector Fixed-Point Arithmetic Instructions
#define SAT_FP_VV_OP(name, inner_op, sign)                                                                             \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)  \
    {                                                                                                                  \
        return sat_vv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen,  \
                                               vl);                                                                    \
    }

#define SAT_FP_VI_OP(name, inner_op, sign, imm_extension)                                                              \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint8_t const immediate, uint16_t const vstart, uint32_t const vlen,               \
                 uint32_t const vl)                                                                                    \
    {                                                                                                                  \
        return sat_vi_dispatch<sign, imm_extension, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2,      \
                                                              immediate, vstart, vlen, vl);                            \
    }

#define SAT_FP_VX_OP(name, inner_op, sign)                                                                            \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                            \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,          \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)                   \
    {                                                                                                                 \
        return sat_vx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, \
                                               vstart, vlen, xlen, vl);                                               \
    }

#define ROUND_FP_VV_OP(name, inner_op, sign)                                                                           \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);                                               \
        vv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart, vlen, vl);        \
        return 0;                                                                                                      \
    }

#define ROUND_FP_VI_OP(name, inner_op, sign, imm_extension)                                                            \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint8_t const immediate, uint16_t const vstart, uint32_t const vlen,               \
                 uint32_t const vl, uint8_t const rounding_mode)                                                       \
    {                                                                                                                  \
        g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);                                               \
        vi_dispatch<sign, imm_extension, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs2, immediate,      \
                                                   vstart, vlen, vl);                                                  \
        return 0;                                                                                                      \
    }

#define ROUND_FP_VX_OP(name, inner_op, sign)                                                                       \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                         \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,       \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen,                \
                 uint8_t const rounding_mode)                                                                      \
    {                                                                                                              \
        g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);                                           \
        vx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2, rs1, vstart, \
                                    vlen, xlen, vl);                                                               \
        return 0;                                                                                                  \
    }

#define NARROWING_SAT_ROUND_FP_WV_OP(name, inner_op, sign)                                                             \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,  \
                 uint8_t const rounding_mode)                                                                          \
    {                                                                                                                  \
        g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);                                               \
        return narrowing_sat_wv_dispatch<sign, inner_op>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2,      \
                                                         vstart, vlen, vl);                                            \
    }

#define NARROWING_SAT_ROUND_FP_WI_OP(name, inner_op, sign, imm_extension)                                              \
    uint8_t name(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd, \
                 uint8_t const vs2, uint8_t const immediate, uint16_t const vstart, uint32_t const vlen,               \
                 uint32_t const vl, uint8_t const rounding_mode)                                                       \
    {                                                                                                                  \
        g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);                                               \
        return narrowing_sat_wi_dispatch<sign, imm_extension, inner_op>(vector_field, vtype, instruction_mask_bit, vd, \
                                                                        vs2, immediate, vstart, vlen, vl);             \
    }

#define NARROWING_SAT_ROUND_FP_WX_OP(name, inner_op, sign)                                                            \
    uint8_t name(void *const vector_field, void *const scalar_field, uint16_t const vtype,                            \
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,          \
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen,                   \
                 uint8_t const rounding_mode)                                                                         \
    {                                                                                                                 \
        g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);                                              \
        return narrowing_sat_wx_dispatch<sign, inner_op>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, \
                                                         vs2, rs1, vstart, vlen, xlen, vl);                           \
    }

// 12.1. Vector Single-Width Saturating Add and Subtract
SAT_FP_VV_OP(vsaddu_vv, saddu, SignType::Unsigned)
SAT_FP_VI_OP(vsaddu_vi, saddu, SignType::Unsigned, ImmExtensionType::SignExtend)
SAT_FP_VX_OP(vsaddu_vx, saddu, SignType::Unsigned)

SAT_FP_VV_OP(vsadd_vv, sadd, SignType::Signed)
SAT_FP_VI_OP(vsadd_vi, sadd, SignType::Signed, ImmExtensionType::SignExtend)
SAT_FP_VX_OP(vsadd_vx, sadd, SignType::Signed)

SAT_FP_VV_OP(vssubu_vv, ssubu, SignType::Unsigned)
SAT_FP_VX_OP(vssubu_vx, ssubu, SignType::Unsigned)

SAT_FP_VV_OP(vssub_vv, ssub, SignType::Signed)
SAT_FP_VX_OP(vssub_vx, ssub, SignType::Signed)

// 12.2. Vector Single-Width Averaging Add and Subtract
ROUND_FP_VV_OP(vaaddu_vv, aaddu, SignType::Unsigned)
ROUND_FP_VX_OP(vaaddu_vx, aaddu, SignType::Unsigned)

ROUND_FP_VV_OP(vaadd_vv, aadd, SignType::Signed)
ROUND_FP_VX_OP(vaadd_vx, aadd, SignType::Signed)

ROUND_FP_VV_OP(vasubu_vv, asubu, SignType::Unsigned)
ROUND_FP_VX_OP(vasubu_vx, asubu, SignType::Unsigned)

ROUND_FP_VV_OP(vasub_vv, asub, SignType::Signed)
ROUND_FP_VX_OP(vasub_vx, asub, SignType::Signed)

// 12.3. Vector Single-Width Fractional Multiply with Rounding and Saturation
uint8_t vsmul_vv(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd,
                 uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl,
                 uint8_t const rounding_mode)
{
    g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);
    return sat_vv_dispatch<SignType::Signed, smul>(vector_field, vtype, instruction_mask_bit, vd, vs1, vs2, vstart,
                                                   vlen, vl);
}

uint8_t vsmul_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                 uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                 uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen,
                 uint8_t const rounding_mode)
{
    g_fp_rounding_mode = static_cast<FPRoundingMode>(rounding_mode);
    return sat_vx_dispatch<SignType::Signed, smul>(vector_field, scalar_field, vtype, instruction_mask_bit, vd, vs2,
                                                   rs1, vstart, vlen, xlen, vl);
}

// 12.4. Vector Single-Width Scaling Shift Instructions
ROUND_FP_VV_OP(vssrl_vv, ssrl, SignType::Unsigned)
ROUND_FP_VX_OP(vssrl_vx, ssrl, SignType::Unsigned)
ROUND_FP_VI_OP(vssrl_vi, ssrl, SignType::Unsigned, ImmExtensionType::ZeroExtend)

ROUND_FP_VV_OP(vssra_vv, ssra, SignType::Signed)
ROUND_FP_VX_OP(vssra_vx, ssra, SignType::Signed)
ROUND_FP_VI_OP(vssra_vi, ssra, SignType::Signed, ImmExtensionType::ZeroExtend)

// 12.5. Vector Narrowing Fixed-Point Clip Instructions
NARROWING_SAT_ROUND_FP_WV_OP(vnclipu_wv, clipu, SignType::Unsigned)
NARROWING_SAT_ROUND_FP_WX_OP(vnclipu_wx, clipu, SignType::Unsigned)
NARROWING_SAT_ROUND_FP_WI_OP(vnclipu_wi, clipu, SignType::Unsigned, ImmExtensionType::ZeroExtend)

NARROWING_SAT_ROUND_FP_WV_OP(vnclip_wv, clip, SignType::Signed)
NARROWING_SAT_ROUND_FP_WX_OP(vnclip_wx, clip, SignType::Signed)
NARROWING_SAT_ROUND_FP_WI_OP(vnclip_wi, clip, SignType::Signed, ImmExtensionType::ZeroExtend)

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
    vf_dispatch<merge>(vector_field, float_scalar_field, vtype, 0, vd, vs2, rs1, vstart, vlen, flen, vl);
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
    narrowing_unary_dispatch<convert_narrowing_f_f>(vector_field, vtype, instruction_mask_bit, vd, vs2, vstart, vlen,
                                                    vl);
    return 0;
}

// 14. Vector Reduction Operations
// 14.1. Vector Single-Width Integer Reduction Instructions
VRED_OP(vredsum_vs, add_int, SignType::Signed)
VRED_OP(vredmaxu_vs, maxu_int, SignType::Unsigned)
VRED_OP(vredmax_vs, max_int, SignType::Signed)
VRED_OP(vredminu_vs, minu_int, SignType::Unsigned)
VRED_OP(vredmin_vs, min_int, SignType::Signed)
VRED_OP(vredand_vs, and_int, SignType::Signed)
VRED_OP(vredor_vs, or_int, SignType::Signed)
VRED_OP(vredxor_vs, xor_int, SignType::Signed)

// 14.2. Vector Widening Integer Reduction Instructions
W_VRED_OP(vwredsumu_vs, add_int, SignType::Unsigned)
W_VRED_OP(vwredsum_vs, add_int, SignType::Signed)

// 14.3. Vector Single-Width Floating-Point Reduction Instructions
VFRED_OP(vfredosum_vs, add_float)
VFRED_OP(vfredusum_vs, add_float)
VFRED_OP(vfredmax_vs, max_float)
VFRED_OP(vfredmin_vs, min_float)

// 14.4. Vector Widening Floating-Point Reduction Instructions
W_VFRED_OP(vfwredosum_vs, wadd_w_float)
W_VFRED_OP(vfwredusum_vs, wadd_w_float)

// 15. Vector Mask Instructions
// 15.1. Vector Mask-Register Logical Instructions
VV_OP(vmand_mm, and_mask, SignType::Unsigned)
VV_OP(vmnand_mm, nand_mask, SignType::Unsigned)
VV_OP(vmandn_mm, andn_mask, SignType::Unsigned)
VV_OP(vmxor_mm, xor_mask, SignType::Unsigned)
VV_OP(vmor_mm, or_mask, SignType::Unsigned)
VV_OP(vmnor_mm, nor_mask, SignType::Unsigned)
VV_OP(vmorn_mm, orn_mask, SignType::Unsigned)
VV_OP(vmxnor_mm, xnor_mask, SignType::Unsigned)

// 15.2. Vector count population in mask vcpop.m
uint8_t vcpop_m(void *const vector_field, void *const scalar_field, [[maybe_unused]] uint16_t const vtype,
                uint8_t const instruction_mask_bit, uint8_t const rd, uint8_t const vs2,
                [[maybe_unused]] uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    // vstart must be 0
    uint64_t const n_mask_bytes = vl >> 3;
    auto const n_trailing_elements = vl & 0b111;
    auto const vs2_base = vs2 * (vlen >> 3);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    uint64_t sum = 0;
    // Bytewise computation
    for (size_t i = 0; i < n_mask_bytes; ++i)
    {
        uint8_t mask = (-instruction_mask_bit) | vector_elements[i];
        sum += std::popcount(static_cast<uint8_t>(vector_elements[vs2_base + i] & mask));
    }

    // Trailing elements
    if (n_trailing_elements != 0)
    {
        uint8_t mask = ((-instruction_mask_bit) | vector_elements[n_mask_bytes]) & ((1 << n_trailing_elements) - 1);
        sum += std::popcount(static_cast<uint8_t>(vector_elements[vs2_base + n_mask_bytes] & mask));
    }

    switch (xlen)
    {
    case 32:
        static_cast<uint32_t *>(scalar_field)[rd] = sum;
        break;
    case 64:
        static_cast<uint64_t *>(scalar_field)[rd] = sum;
        break;
    default:
        // Illegal
        break;
    }

    return 0;
}

// 15.3. vfirst find-first-set mask bit
uint8_t vfirst_m(void *const vector_field, void *const scalar_field, [[maybe_unused]] uint16_t const vtype,
                 uint8_t const instruction_mask_bit, uint8_t const rd, uint8_t const vs2,
                 [[maybe_unused]] uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    // vstart must be 0
    uint64_t const n_mask_bytes = vl >> 3;
    auto const n_trailing_elements = vl & 0b111;
    auto const vs2_base = vs2 * (vlen >> 3);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    size_t i = 0;
    uint64_t running_index = 0;
    auto found = false;

    // Bytewise computation
    for (; i < n_mask_bytes && !found; ++i)
    {
        uint8_t mask = (-instruction_mask_bit) | vector_elements[i];
        auto const idx = std::countr_zero(static_cast<uint8_t>(vector_elements[vs2_base + i] & mask));
        running_index += idx;
        found = idx < 8;
    }

    // Trailing elements
    if ((n_trailing_elements != 0) && !found)
    {
        uint8_t mask = ((-instruction_mask_bit) | vector_elements[n_mask_bytes]) & ((1 << n_trailing_elements) - 1);
        auto const idx = std::countr_zero(static_cast<uint8_t>(vector_elements[vs2_base + n_mask_bytes] & mask));
        running_index += idx;
        found = idx < 8;
    }

    auto const final_index = (!found * -1_i64) | running_index;

    switch (xlen)
    {
    case 32:
        static_cast<uint32_t *>(scalar_field)[rd] = final_index;
        break;
    case 64:
        static_cast<uint64_t *>(scalar_field)[rd] = final_index;
        break;
    default:
        // Illegal
        break;
    }

    return 0;
}

// 15.4. vmsbf.m set-before-first mask bit
uint8_t vmsbf_m(void *const vector_field, [[maybe_unused]] uint16_t const vtype, uint8_t const instruction_mask_bit,
                uint8_t const vd, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    if (is_masked_instruction(instruction_mask_bit))
    {
        sxf_iterate<SxfType::Sbf, MaskType::Masked>(vector_field, vd, vs2, vstart, vlen, vl);
    }
    else
    {
        sxf_iterate<SxfType::Sbf, MaskType::Unmasked>(vector_field, vd, vs2, vstart, vlen, vl);
    }
    return 0;
}

// 15.5. vmsif.m set-including-first mask bit
uint8_t vmsif_m(void *const vector_field, [[maybe_unused]] uint16_t const vtype, uint8_t const instruction_mask_bit,
                uint8_t const vd, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    if (is_masked_instruction(instruction_mask_bit))
    {
        sxf_iterate<SxfType::Sif, MaskType::Masked>(vector_field, vd, vs2, vstart, vlen, vl);
    }
    else
    {
        sxf_iterate<SxfType::Sif, MaskType::Unmasked>(vector_field, vd, vs2, vstart, vlen, vl);
    }
    return 0;
}

// 15.6. vmsof.m set-only-first mask bit
uint8_t vmsof_m(void *const vector_field, [[maybe_unused]] uint16_t const vtype, uint8_t const instruction_mask_bit,
                uint8_t const vd, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    if (is_masked_instruction(instruction_mask_bit))
    {
        sxf_iterate<SxfType::Sof, MaskType::Masked>(vector_field, vd, vs2, vstart, vlen, vl);
    }
    else
    {
        sxf_iterate<SxfType::Sof, MaskType::Unmasked>(vector_field, vd, vs2, vstart, vlen, vl);
    }
    return 0;
}

// 15.7. does not refer to an instruction

// 15.8. Vector Iota Instruction
uint8_t viota_m(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd,
                uint8_t const vs2, [[maybe_unused]] uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const vd_base = vd * (vlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    uint64_t accumulator = 0;

    // vstart must be 0
    for (size_t i = 0; i < vl; ++i)
    {
        auto const element_mask_bit = (vector_elements[i >> 3] >> (i & 0b111)) & 1;
        if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
        {
            std::memcpy(vector_elements + vd_base + (i * sew_bytes), &accumulator, sew_bytes);
            auto const vs2_bit = (vector_elements[vs2_base + (i >> 3)] >> (i & 0b111)) & 1;
            accumulator += vs2_bit;
        }
    }

    return 0;
}

// 15.9. Vector Element Index Instruction
uint8_t vid_v(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit, uint8_t const vd,
              uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const vd_base = vd * (vlen >> 3);
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    for (size_t i = vstart; i < vl; ++i)
    {
        auto const element_mask_bit = (vector_elements[i >> 3] >> (i & 0b111)) & 1;
        if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
        {
            std::memcpy(vector_elements + vd_base + (i * sew_bytes), &i, sew_bytes);
        }
    }
    return 0;
}

// 16. Vector Permutation Instructions
// 16.1. Integer Scalar Move Instructions
uint8_t vmv_xs(void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const rd,
               uint8_t const vs2, uint32_t const vlen, [[maybe_unused]] uint32_t const vl, uint8_t const xlen)
{
    // TODO: does not need vl
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const xlen_bytes = xlen >> 3;
    auto const rd_base = rd * (xlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    uint64_t val = 0;
    std::memcpy(&val, static_cast<uint8_t *>(vector_field) + vs2_base, sew_bytes);
    val = sign_extend(val, sew);
    std::memcpy(static_cast<uint8_t *>(scalar_field) + rd_base, &val, xlen_bytes);
    return 0;
}

uint8_t vmv_sx(void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const vd,
               uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    if (vstart >= vl)
    {
        return 0;
    }
    auto const sew = decode_sew(vtype);
    auto const scalar = get_scalar<SignType::Signed>(scalar_field, sew, xlen, rs1);
    auto const sew_bytes = sew >> 3;
    auto const vd_base = vd * (vlen >> 3);
    std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base, &scalar, sew_bytes);
    return 0;
}

// 16.2. Floating-Point Scalar Move Instructions
// NaN-boxing (spec 13.2): a value narrower than FLEN is stored in an f register with the upper FLEN - SEW bits set to
// ones; a register whose upper bits are not all ones reads as the canonical NaN of SEW
inline constexpr auto nan_box(uint64_t const value, unsigned const sew, unsigned const flen) -> uint64_t
{
    return (value & get_n_bit_mask(sew)) | (get_n_bit_mask(flen) & ~get_n_bit_mask(sew));
}

inline constexpr auto nan_unbox(uint64_t const register_value, unsigned const sew, unsigned const flen) -> uint64_t
{
    auto const box = get_n_bit_mask(flen) & ~get_n_bit_mask(sew);
    if ((register_value & box) == box)
    {
        return register_value & get_n_bit_mask(sew);
    }
    return sew == 16 ? f16_defaultNaN.v : f32_defaultNaN.v;
}

uint8_t vfmv_f_s(void *const vector_field, void *const float_scalar_field, uint16_t const vtype, uint8_t const rd,
                 uint8_t const vs2, [[maybe_unused]] uint16_t const vstart, uint32_t const vlen,
                 [[maybe_unused]] uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    // TODO: does not need vstart or vl
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto const rd_base = rd * (flen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    uint64_t raw_value = 0;
    std::memcpy(&raw_value, static_cast<uint8_t *>(vector_field) + vs2_base, sew_bytes);
    auto const boxed_value = nan_box(raw_value, sew, flen);
    std::memcpy(static_cast<uint8_t *>(float_scalar_field) + rd_base, &boxed_value, flen >> 3);
    return 0;
}

uint8_t vfmv_s_f(void *vector_field, void *float_scalar_field, uint16_t const vtype, uint8_t const vd,
                 uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    if (vstart >= vl)
    {
        return 0;
    }

    auto const sew = decode_sew(vtype);
    auto const vd_base = vd * (vlen >> 3);
    auto const value = get_float_scalar(float_scalar_field, sew, flen, rs1);
    std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base, &value, sew >> 3);
    return 0;
}

// 16.3. Vector Slide Instruction
// 16.3.1. Vector Slideup Instructions
template <typename VectorElementType>
    requires std::is_same_v<VectorElementType, uint8_t> or std::is_same_v<VectorElementType, uint16_t> or
             std::is_same_v<VectorElementType, uint32_t> or std::is_same_v<VectorElementType, uint64_t>
constexpr void slideup_masked_iterate(void *const vector_field, unsigned const vd_base, unsigned const vs2_base,
                                      unsigned const offset, unsigned const start, unsigned const vl)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *const>(vector_field);
    for (size_t i = start; i < vl; ++i)
    {
        auto const element_mask_bit = static_cast<bool>((vector_elements[i / sew] >> (i % sew)) & 1);
        if (is_masked_element(element_mask_bit))
        {
            continue;
        }

        // vs2 element calculation OK because offset is <= i
        vector_elements[vd_base + i] = vector_elements[vs2_base + i - offset];
    }
}

constexpr void slideup(void *const vector_field, unsigned const vd, unsigned const vs2, unsigned const vlen,
                       unsigned const sew, bool const instruction_mask_bit, unsigned const vstart,
                       unsigned const offset, unsigned const vl)
{
    auto const start = std::max(vstart, offset);
    if (start >= vl)
    {
        return;
    }

    if (is_masked_instruction(instruction_mask_bit))
    {
        auto const vd_base = vd * (vlen / sew);
        auto const vs2_base = vs2 * (vlen / sew);
        switch (sew)
        {
        case sew_8:
            slideup_masked_iterate<uint8_t>(vector_field, vd_base, vs2_base, offset, start, vl);
            break;
        case sew_16:
            slideup_masked_iterate<uint16_t>(vector_field, vd_base, vs2_base, offset, start, vl);
            break;
        case sew_32:
            slideup_masked_iterate<uint32_t>(vector_field, vd_base, vs2_base, offset, start, vl);
            break;
        case sew_64:
            slideup_masked_iterate<uint64_t>(vector_field, vd_base, vs2_base, offset, start, vl);
            break;
        default:
            // Illegal
            break;
        }

        return;
    }

    // If not masked, basically a continous copy
    // Memcpy OK because vd and vs2 register groups do not overlap
    auto const vd_base = vd * (vlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    auto const sew_bytes = sew >> 3;
    auto const n_bytes = (vl - start) * sew_bytes;
    auto const offset_bytes = offset * sew_bytes;
    auto const start_bytes = start * sew_bytes;
    std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base + start_bytes,
                static_cast<uint8_t *>(vector_field) + vs2_base + start_bytes - offset_bytes, n_bytes);
}

uint8_t vslideup_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                    uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                    uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    auto const sew = decode_sew(vtype);
    auto const offset = get_raw_scalar(scalar_field, xlen, rs1);
    if (offset >= vl)
    {
        return 0;
    }
    slideup(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, offset, vl);
    return 0;
}

uint8_t vslideup_vi(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                    uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const offset = static_cast<uint64_t>(imm);
    if (offset >= vl)
    {
        return 0;
    }
    slideup(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, offset, vl);
    return 0;
}

// 16.3.2. Vector Slidedown Instructions
template <typename VectorElementType, MaskType Mask>
    requires std::is_same_v<VectorElementType, uint8_t> or std::is_same_v<VectorElementType, uint16_t> or
             std::is_same_v<VectorElementType, uint32_t> or std::is_same_v<VectorElementType, uint64_t>
constexpr void slidedown_masked_iterate(void *const vector_field, unsigned const vd_base, unsigned const vs2_base,
                                        unsigned const offset, unsigned const start, unsigned const vl,
                                        unsigned const vlmax)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *const>(vector_field);
    size_t i = start;
    for (; i < vl && (i + offset) < vlmax; ++i)
    {
        if constexpr (Mask == MaskType::Masked)
        {
            auto const element_mask_bit = static_cast<bool>((vector_elements[i / sew] >> (i % sew)) & 1);
            if (is_masked_element(element_mask_bit))
            {
                continue;
            }
        }

        // vs2 element calculation OK because offset is <= i
        vector_elements[vd_base + i] = vector_elements[vs2_base + i + offset];
    }

    // Source elements that go over VLMAX
    for (; i < vl; ++i)
    {
        if constexpr (Mask == MaskType::Masked)
        {
            auto const element_mask_bit = static_cast<bool>((vector_elements[i / sew] >> (i % sew)) & 1);
            if (is_masked_element(element_mask_bit))
            {
                continue;
            }
        }
        vector_elements[vd_base + i] = 0;
    }
}

constexpr void slidedown(void *const vector_field, unsigned const vd, unsigned const vs2, unsigned const vlen,
                         unsigned const sew, bool const instruction_mask_bit, unsigned const vstart,
                         unsigned const offset, unsigned const vl, unsigned const vlmax)
{
    auto const vd_base = vd * (vlen / sew);
    auto const vs2_base = vs2 * (vlen / sew);

    if (is_masked_instruction(instruction_mask_bit))
    {
        switch (sew)
        {
        case sew_8:
            slidedown_masked_iterate<uint8_t, MaskType::Masked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                vlmax);
            break;
        case sew_16:
            slidedown_masked_iterate<uint16_t, MaskType::Masked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                 vlmax);
            break;
        case sew_32:
            slidedown_masked_iterate<uint32_t, MaskType::Masked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                 vlmax);
            break;
        case sew_64:
            slidedown_masked_iterate<uint64_t, MaskType::Masked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                 vlmax);
            break;
        default:
            // Illegal
            break;
        }
    }
    else
    {
        switch (sew)
        {
        case sew_8:
            slidedown_masked_iterate<uint8_t, MaskType::Unmasked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                  vlmax);
            break;
        case sew_16:
            slidedown_masked_iterate<uint16_t, MaskType::Unmasked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                   vlmax);
            break;
        case sew_32:
            slidedown_masked_iterate<uint32_t, MaskType::Unmasked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                   vlmax);
            break;
        case sew_64:
            slidedown_masked_iterate<uint64_t, MaskType::Unmasked>(vector_field, vd_base, vs2_base, offset, vstart, vl,
                                                                   vlmax);
            break;
        default:
            // Illegal
            break;
        }
    }
}

uint8_t vslidedown_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                      uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    if (vl == 0)
    {
        return 0;
    }
    VTYPE::VTYPE const vt(vtype);
    auto const sew = decode_sew(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);
    // x[rs1] is an unsigned XLEN bit offset. Source elements at or past VLMAX read as 0, so every offset >= VLMAX
    // gives the same result: clamp it before narrowing to unsigned (on RV64, 2^32 + 1 would become 1)
    auto const offset = std::min<uint64_t>(get_raw_scalar(scalar_field, xlen, rs1), vlmax);

    slidedown(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, static_cast<unsigned>(offset), vl, vlmax);
    return 0;
}

uint8_t vslidedown_vi(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                      uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart,
                      uint32_t const vlen, uint32_t const vl)
{
    if (vl == 0)
    {
        return 0;
    }
    VTYPE::VTYPE const vt(vtype);
    auto const sew = decode_sew(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);

    slidedown(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, imm, vl, vlmax);
    return 0;
}

// 16.3.3. Vector Slide1up
uint8_t vslide1up_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                     uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                     uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    // No element is written if vstart >= vl
    if (vstart >= vl)
    {
        return 0;
    }
    auto const sew = decode_sew(vtype);

    if ((vstart == 0) && (!is_masked_instruction(instruction_mask_bit) ||
                          !is_masked_element(static_cast<uint8_t *>(vector_field)[0] & 1)))
    {
        // If first element is active (and not before vstart), copy scalar to it
        auto const vd_base = vd * (vlen >> 3);
        auto const scalar = get_scalar<SignType::Unsigned>(scalar_field, sew, xlen, rs1);
        std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base, &scalar, sew >> 3);
    }

    // Regular slide up with offset 1
    slideup(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, 1, vl);
    return 0;
}

// 16.3.4. Vector Floating-Point Slide1up Instruction
uint8_t vfslide1up_vf(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,
                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                      uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    // No element is written if vstart >= vl
    if (vstart >= vl)
    {
        return 0;
    }
    auto const sew = decode_sew(vtype);

    if ((vstart == 0) && (!is_masked_instruction(instruction_mask_bit) ||
                          !is_masked_element(static_cast<uint8_t *>(vector_field)[0] & 1)))
    {
        // If first element is active (and not before vstart), copy float scalar to it
        auto const vd_base = vd * (vlen >> 3);
        auto const scalar = get_float_scalar(float_scalar_field, sew, flen, rs1);
        std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base, &scalar, sew >> 3);
    }

    // Regular slide up with offset 1
    slideup(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, 1, vl);
    return 0;
}

// 16.3.5. Vector Slide1down Instruction
uint8_t vslide1down_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                       uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                       uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    // No element is written if vstart >= vl
    if (vstart >= vl)
    {
        return 0;
    }
    VTYPE::VTYPE const vt(vtype);
    auto const sew = decode_sew(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);

    // Regular slide down with offset 1, before the last element is written:
    // vd may be vs2 (allowed for slide-down), and the slide reads vs2[vl - 1]
    slidedown(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, 1, vl - 1, vlmax);

    if (!is_masked_instruction(instruction_mask_bit) ||
        !is_masked_element((static_cast<uint8_t *>(vector_field)[(vl - 1) >> 3] >> ((vl - 1) & 0b111)) & 1))
    {
        // If last element is active, copy scalar to it
        auto const vd_base = vd * (vlen >> 3);
        auto const sew_bytes = sew >> 3;
        auto const scalar = get_scalar<SignType::Unsigned>(scalar_field, sew, xlen, rs1);
        std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base + ((vl - 1) * sew_bytes), &scalar, sew_bytes);
    }
    return 0;
}

// 16.3.6. Vector Floating-Point Slide1down Instruction
uint8_t vfslide1down_vf(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,
                        uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                        uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    // No element is written if vstart >= vl
    if (vstart >= vl)
    {
        return 0;
    }
    VTYPE::VTYPE const vt(vtype);
    auto const sew = decode_sew(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);

    // Regular slide down with offset 1, before the last element is written:
    // vd may be vs2 (allowed for slide-down), and the slide reads vs2[vl - 1]
    slidedown(vector_field, vd, vs2, vlen, sew, instruction_mask_bit, vstart, 1, vl - 1, vlmax);

    if (!is_masked_instruction(instruction_mask_bit) ||
        !is_masked_element((static_cast<uint8_t *>(vector_field)[(vl - 1) >> 3] >> ((vl - 1) & 0b111)) & 1))
    {
        // If last element is active, copy float scalar to it
        auto const vd_base = vd * (vlen >> 3);
        auto const sew_bytes = sew >> 3;
        auto const scalar = get_float_scalar(float_scalar_field, sew, flen, rs1);
        std::memcpy(static_cast<uint8_t *>(vector_field) + vd_base + ((vl - 1) * sew_bytes), &scalar, sew_bytes);
    }
    return 0;
}

// 16.4. Vector Register Gather Instructions
uint8_t vrgather_vv(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                    uint8_t const vd, uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto const vs1_base = vs1 * (vlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    auto const vd_base = vd * (vlen >> 3);
    VTYPE::VTYPE const vt(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);

    for (size_t i = vstart; i < vl; ++i)
    {
        auto const element_mask_bit = static_cast<bool>((vector_elements[i >> 3] >> (i & 0b111)) & 1);
        if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
        {
            uint64_t vs1_index = 0;
            std::memcpy(&vs1_index, vector_elements + vs1_base + (i * sew_bytes), sew_bytes);

            if (vs1_index < vlmax)
            {
                // If index stored in vs1[i] < vlmax: write vs2[vs1[i]] to vd[i]
                std::memcpy(vector_elements + vd_base + (i * sew_bytes),
                            vector_elements + vs2_base + (vs1_index * sew_bytes), sew_bytes);
            }
            else
            {
                // Otherwise write 0 to vd[i]
                std::memset(vector_elements + vd_base + (i * sew_bytes), 0, sew_bytes);
            }
        }
    }
    return 0;
}

uint8_t vrgatherei16_vv(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                        uint8_t const vd, uint8_t const vs1, uint8_t const vs2, uint16_t const vstart,
                        uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto const vs1_base = vs1 * (vlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    auto const vd_base = vd * (vlen >> 3);
    VTYPE::VTYPE const vt(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);

    constexpr auto vs1_sew = 16;
    constexpr auto vs1_sew_bytes = vs1_sew >> 3;

    for (size_t i = vstart; i < vl; ++i)
    {
        auto const element_mask_bit = static_cast<bool>((vector_elements[i >> 3] >> (i & 0b111)) & 1);
        if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
        {
            uint16_t vs1_index = 0;
            std::memcpy(&vs1_index, vector_elements + vs1_base + (i * vs1_sew_bytes), vs1_sew_bytes);

            if (vs1_index < vlmax)
            {
                // If index stored in vs1[i] < vlmax: write vs2[vs1[i]] to vd[i]
                std::memcpy(vector_elements + vd_base + (i * sew_bytes),
                            vector_elements + vs2_base + (vs1_index * sew_bytes), sew_bytes);
            }
            else
            {
                // Otherwise write 0 to vd[i]
                std::memset(vector_elements + vd_base + (i * sew_bytes), 0, sew_bytes);
            }
        }
    }
    return 0;
}

uint8_t vrgather_vi(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                    uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    auto const vs2_base = vs2 * (vlen >> 3);
    auto const vd_base = vd * (vlen >> 3);
    VTYPE::VTYPE const vt(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);

    // Check once in the beginning to not compare every iteration
    if (imm < vlmax)
    {
        for (size_t i = vstart; i < vl; ++i)
        {
            auto const element_mask_bit = static_cast<bool>((vector_elements[i >> 3] >> (i & 0b111)) & 1);
            if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
            {
                std::memcpy(vector_elements + vd_base + (i * sew_bytes), vector_elements + vs2_base + (imm * sew_bytes),
                            sew_bytes);
            }
        }
    }
    else
    {
        for (size_t i = vstart; i < vl; ++i)
        {
            auto const element_mask_bit = static_cast<bool>((vector_elements[i >> 3] >> (i & 0b111)) & 1);
            if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
            {
                std::memset(vector_elements + vd_base + (i * sew_bytes), 0, sew_bytes);
            }
        }
    }
    return 0;
}

uint8_t vrgather_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                    uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                    uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);

    auto const vs2_base = vs2 * (vlen >> 3);
    auto const vd_base = vd * (vlen >> 3);
    VTYPE::VTYPE const vt(vtype);
    auto const vlmax = (vt._z_lmul * vlen) / (vt._n_lmul * sew);
    auto const scalar = get_raw_scalar(scalar_field, xlen, rs1);

    // Check once in the beginning to not compare every iteration
    if (scalar < vlmax)
    {
        for (size_t i = vstart; i < vl; ++i)
        {
            auto const element_mask_bit = static_cast<bool>((vector_elements[i >> 3] >> (i & 0b111)) & 1);
            if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
            {
                std::memcpy(vector_elements + vd_base + (i * sew_bytes),
                            vector_elements + vs2_base + (scalar * sew_bytes), sew_bytes);
            }
        }
    }
    else
    {
        for (size_t i = vstart; i < vl; ++i)
        {
            auto const element_mask_bit = static_cast<bool>((vector_elements[i >> 3] >> (i & 0b111)) & 1);
            if (!is_masked_instruction(instruction_mask_bit) || !is_masked_element(element_mask_bit))
            {
                std::memset(vector_elements + vd_base + (i * sew_bytes), 0, sew_bytes);
            }
        }
    }
    return 0;
}

// 16.5. Vector Compress Instruction
uint8_t vcompress_vm(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs1,
                     uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const sew_bytes = sew >> 3;
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto const vs1_base = vs1 * (vlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    auto const vd_base = vd * (vlen >> 3);

    size_t dest_i = 0;
    for (size_t i = vstart; i < vl; ++i)
    {
        auto const active_element = static_cast<bool>((vector_elements[vs1_base + (i >> 3)] >> (i & 0b111)) & 1);
        if (active_element)
        {
            std::memcpy(vector_elements + vd_base + (dest_i * sew_bytes), vector_elements + vs2_base + (i * sew_bytes),
                        sew_bytes);
            dest_i++;
        }
    }
    return 0;
}

// 16.6. Whole Vector Register Move */
uint8_t vmvr_v(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs2, uint8_t const imm,
               uint16_t const vstart, uint32_t const vlen, [[maybe_unused]] uint32_t const vl)
{
    // The element count is evl = NREG * VLEN / SEW, not vl (spec 16.6). Elements before vstart are kept.
    auto *const vector_elements = static_cast<uint8_t *>(vector_field);
    auto const n_bytes = (imm + 1U) * (vlen >> 3);
    auto const start_bytes = static_cast<size_t>(vstart) * (decode_sew(vtype) >> 3);
    if (start_bytes >= n_bytes)
    {
        return 0;
    }
    auto const vd_base = vd * (vlen >> 3);
    auto const vs2_base = vs2 * (vlen >> 3);
    // memmove: vd may be vs2
    std::memmove(vector_elements + vd_base + start_bytes, vector_elements + vs2_base + start_bytes,
                 n_bytes - start_bytes);
    return 0;
}

// Zvvmm
struct MatrixVtype
{
    unsigned lmul = 0;
    unsigned sew = 0;
    unsigned lambda = 0;
    bool altfmt_A = false;
    bool altfmt_B = false;
    bool bs = false;
};

MatrixVtype decode_matrix_vtype(uint32_t vtype)
{
    return {
        .lmul = 1U << (vtype & 0b11),
        .sew = 8U << ((vtype >> 3) & 0b11),
        .lambda = 1U << (((vtype >> 28) & 0b111) - 1),
        .altfmt_A = static_cast<bool>((vtype >> 27) & 1),
        .altfmt_B = static_cast<bool>((vtype >> 26) & 1),
        .bs = static_cast<bool>((vtype >> 25) & 1),
    };
}

template <SignType Sign>
inline constexpr uint64_t get_scalar(void *const scalar_field, unsigned const sew, unsigned const xlen,
                                     unsigned const rs1)
{
    // x[rs1] is sign extended to SEW if XLEN < SEW, and truncated to SEW if XLEN > SEW (spec 10.1). The result
    // is then extended to 64 bit as the operation expects (zero for unsigned, sign for signed operations).
    uint64_t scalar = 0;
    switch (xlen)
    {
    case 32:
        scalar = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t *>(scalar_field)[rs1]));
        break;
    case 64:
        scalar = static_cast<uint64_t *>(scalar_field)[rs1];
        break;
    default:
        // Invalid XLEN!
        break;
    }

    return mask_and_sign_extend_scalar(scalar, sew, Sign == SignType::Signed);
}

inline constexpr uint64_t get_raw_scalar(void *const scalar_field, unsigned const xlen, unsigned const rs1)
{
    switch (xlen)
    {
    case 32:
        return static_cast<uint64_t>((static_cast<uint32_t *>(scalar_field))[rs1]);
        break;
    case 64:
        return (static_cast<uint64_t *>(scalar_field))[rs1];
        break;
    default:
        // Invalid XLEN!
        break;
    }

    return -1;
}

inline constexpr uint64_t get_float_scalar(void *const float_scalar_field, unsigned const sew, unsigned const flen,
                                           unsigned const rs1)
{
    uint64_t scalar = 0;
    switch (flen)
    {
    case 32:
        scalar = static_cast<uint64_t>((static_cast<uint32_t *>(float_scalar_field))[rs1]);
        break;
    case 64:
        scalar = (static_cast<uint64_t *>(float_scalar_field))[rs1];
        break;
    default:
        // Invalid XLEN!
        break;
    }

    return nan_unbox(scalar, sew, flen);
}

inline constexpr auto decode_sew(uint32_t const vtype) -> unsigned
{
    constexpr auto sew_offset = 3;
    constexpr auto sew_bitmask = 0b11;

    auto const vsew = (vtype >> sew_offset) & sew_bitmask;
    return 8 << vsew;
}

inline constexpr auto is_masked_element(bool const element_mask_bit) -> bool
{
    return !element_mask_bit;
}

inline constexpr auto is_masked_instruction(bool const instruction_mask_bit) -> bool
{
    return !instruction_mask_bit;
}

// Merge `bit` into the SEW-wide mask word `dest[word_index]` at bit-position
// `bit_pos`, leaving every other bit of that word untouched. `bit` is shifted into
// place first, so a zero clears the target bit and a one sets it. Used by the
// mask-producing ("bit result") instructions to store a per-lane 0/1 result into
// the destination mask register.
template <typename Elm>
inline constexpr void store_element_bit(Elm *const dest, unsigned const word_index, unsigned const bit_pos,
                                        unsigned const bit)
{
    using U = std::make_unsigned_t<Elm>;
    U const clear = static_cast<U>(U{ 1 } << bit_pos);
    dest[word_index] = static_cast<Elm>((static_cast<U>(dest[word_index]) & static_cast<U>(~clear)) |
                                        (static_cast<U>(bit) << bit_pos));
}

// ---------------------------------------------------------------------------
// Word-level masked iteration
//
// RVV masks are stored as a flat bit array over the vector register file: the
// mask bit for element `i` lives at `vector_elements[i / sew]` bit `i % sew`.
// Because the element type width equals `Sew`, a whole mask word of `Sew` lanes
// is exactly one element `vector_elements[g]`. We exploit this to process a
// group of `Sew` lanes at once:
//   * word == 0        -> every lane is inactive, skip the whole group (free),
//   * word == all ones -> every lane is active, run the body in a straight-line
//                         (branch-free, auto-vectorisable) inner loop,
//   * otherwise        -> per-lane fallback (identical to the old behaviour).
//
// `Grouped` is true only for masked (non-"mask-as-data") instructions, where an
// inactive lane must be left untouched. Mask-as-data and unmasked instructions
// use `Grouped == false` and simply run the body once per lane.
template <typename Elm, unsigned Sew, bool Grouped, typename Cb>
inline constexpr void mask_foreach(Elm const *const vf, std::size_t const lo, std::size_t const hi, Cb &&cb)
{
    if constexpr (!Grouped)
    {
        for (std::size_t i = lo; i < hi; ++i)
            cb(i);
        return;
    }

    if (hi <= lo)
        return;
    using U = std::make_unsigned_t<Elm>;
    constexpr U full = static_cast<U>(~static_cast<U>(0));
    std::size_t const g_first = lo / Sew;
    std::size_t const g_last = (hi - 1) / Sew;

    // Tier 1: a fully-active mask (the ideal dense case) degrades cleanly to the
    // flat unmasked loop, so the compiler auto-vectorises it exactly as well.
    {
        bool all = true;
        for (std::size_t g = g_first; g <= g_last; ++g)
            if (static_cast<U>(vf[g]) != full)
            {
                all = false;
                break;
            }
        if (all)
        {
            for (std::size_t i = lo; i < hi; ++i)
                cb(i);
            return;
        }
    }

    // Tier 2: skip all-zero words wholesale; otherwise run the body for every
    // active lane. Mixed words fall back to the per-lane behaviour.
    for (std::size_t g = g_first; g <= g_last; ++g)
    {
        U const w = static_cast<U>(vf[g]);
        if (w == 0)
        {
            continue;
        }
        std::size_t const g0 = g * Sew;
        std::size_t const b0 = g0 < lo ? lo : g0;
        std::size_t const b1 = (g0 + Sew) < hi ? (g0 + Sew) : hi;
        for (std::size_t i = b0; i < b1; ++i)
            if (static_cast<bool>((w >> (i - g0)) & 1))
                cb(i);
    }
}

// Iterator definitions

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void reduce_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                     unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    uint64_t reduction_accumulator = vector_elements[vs1_base];
    if (vl == 0)
    {
        return;
    }

    constexpr bool grouped = (Mask == MaskType::Masked);
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                reduction_accumulator = Op(reduction_accumulator, vector_elements[vs2_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                reduction_accumulator =
                    Op(reduction_accumulator, vector_elements[vs2_base + i], static_cast<SewType>(sew));
            }
            else
            {
                static_assert(false, "Invalid operation for reduce");
            }
        });
    vector_elements[vd_base] = reduction_accumulator;
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void widening_reduce_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                              unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    using WideType = TypeWidener<VectorElementType>::wide_type;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    auto *const wide_elements = static_cast<WideType *>(vector_field);
    uint64_t reduction_accumulator = wide_elements[vs1_base];
    if (vl == 0)
    {
        return;
    }

    constexpr bool grouped = (Mask == MaskType::Masked);
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                reduction_accumulator = Op(reduction_accumulator, vector_elements[vs2_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                reduction_accumulator =
                    Op(reduction_accumulator, vector_elements[vs2_base + i], static_cast<SewType>(sew));
            }
            else
            {
                static_assert(false, "Invalid operation for widening reduce");
            }
        });
    wide_elements[vd_base] = reduction_accumulator;
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void vv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                 unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;

    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                // Casting signed to larger unsigned will sign extend.
                // As vector elements can be interpreted as int or uint, this should already take care of
                // signed/unsigned instructions
                vector_elements[vd_base + i] = Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                vector_elements[vd_base + i] =
                    Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i], static_cast<SewType>(sew));
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpMaskData>)
            {
                if constexpr (Mask == MaskType::Unmasked)
                {
                    // Instantiated, but not reachable: the entry points of these instructions (vmerge, vadc,
                    // vsbc) always pass masked. Write nothing.
                    return;
                }
                auto const mask_data_bit = static_cast<Bit>((vector_elements[i / sew] >> (i % sew)) & 1);
                vector_elements[vd_base + i] =
                    Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i], mask_data_bit);
            }
            else if constexpr (std::is_same_v<OpType, BitResultOp>)
            {
                store_element_bit(vector_elements, vd_base + (i / sew), i % sew,
                                  Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i]));
            }
            else if constexpr (std::is_same_v<OpType, BitResultOpSewData>)
            {
                store_element_bit(
                    vector_elements, vd_base + (i / sew), i % sew,
                    Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i], static_cast<SewType>(sew)));
            }
            else if constexpr (std::is_same_v<OpType, BitResultOpSewMaskData>)
            {
                // vmadc & vmsbc: If instruction is masked, use mask bit as carry/borrow, otherwise don't use mask data.
                auto const mask_data_bit =
                    (Mask == MaskType::Masked) && static_cast<bool>((vector_elements[i / sew] >> (i % sew)) & 1);

                store_element_bit(vector_elements, vd_base + (i / sew), i % sew,
                                  Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i],
                                     static_cast<SewType>(sew), mask_data_bit));
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOp>)
            {
                // Accumulator instructions have vs2 and vs1 elements switched compared to e.g. vadd.vv
                // I.e. here vs2 is rhs and vs1 lhs
                vector_elements[vd_base + i] =
                    Op(vector_elements[vs1_base + i], vector_elements[vs2_base + i], vector_elements[vd_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOpSewData>)
            {
                // Accumulator instructions have vs2 and vs1 elements switched compared to e.g. vadd.vv
                // I.e. here vs2 is rhs and vs1 lhs
                vector_elements[vd_base + i] = Op(vector_elements[vs1_base + i], vector_elements[vs2_base + i],
                                                  vector_elements[vd_base + i], static_cast<SewType>(sew));
            }
            else if constexpr (std::is_same_v<OpType, MaskOp>)
            {
                Bit const lhs = static_cast<Bit>((vector_elements[vs2_base + (i / sew)] >> (i % sew)) & 1);
                Bit const rhs = static_cast<Bit>((vector_elements[vs1_base + (i / sew)] >> (i % sew)) & 1);
                store_element_bit(vector_elements, vd_base + (i / sew), i % sew, Op(lhs, rhs));
            }
            else if constexpr (std::is_same_v<OpType, AveragingOpSewData>)
            {
                vector_elements[vd_base + i] = Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i],
                                                  static_cast<SewType>(sew), g_fp_rounding_mode);
            }
            else
            {
                static_assert(false, "Invalid operation for vv");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void widening_vv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                          unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                wide_elements[vd_base + i] = Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                wide_elements[vd_base + i] =
                    Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i], static_cast<SewType>(sew));
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOp>)
            {
                // Accumulator instructions have vs2 and vs1 elements switched compared to e.g. vadd.vv
                // I.e. here vs2 is rhs and vs1 lhs
                wide_elements[vd_base + i] =
                    Op(vector_elements[vs1_base + i], vector_elements[vs2_base + i], wide_elements[vd_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOpSewData>)
            {
                // Accumulator instructions have vs2 and vs1 elements switched compared to e.g. vadd.vv
                // I.e. here vs2 is rhs and vs1 lhs
                wide_elements[vd_base + i] = Op(vector_elements[vs1_base + i], vector_elements[vs2_base + i],
                                                wide_elements[vd_base + i], static_cast<SewType>(sew));
            }
            else
            {
                static_assert(false, "Invalid operation for widening vv");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void widening_wv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                          unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                wide_elements[vd_base + i] = Op(wide_elements[vs2_base + i], vector_elements[vs1_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                wide_elements[vd_base + i] =
                    Op(wide_elements[vs2_base + i], vector_elements[vs1_base + i], static_cast<SewType>(sew));
            }
            else
            {
                static_assert(false, "Invalid operation for widening wx (or not implemented)");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void narrowing_wv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                           unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                // Narrowing Shifts need 2*SEW (to mask of log2(2*SEW) bits of the shift amount)
                vector_elements[vd_base + i] =
                    Op(wide_elements[vs2_base + i], vector_elements[vs1_base + i], static_cast<SewType>(sew * 2));
            }
            else
            {
                static_assert(false, "Invalid operation for narrowing wv (or not implemented)");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void narrowing_wxi_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                            unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                // Narrowing Shifts need 2*SEW (to mask of log2(2*SEW) bits of the shift amount)
                vector_elements[vd_base + i] = Op(wide_elements[vs2_base + i], scalar, static_cast<SewType>(sew * 2));
            }
            else
            {
                static_assert(false, "Invalid operation for narrowing wxi (or not implemented)");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void vxi_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                  unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;

    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                vector_elements[vd_base + i] = Op(vector_elements[vs2_base + i], scalar);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                vector_elements[vd_base + i] = Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew));
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpMaskData>)
            {
                if constexpr (Mask == MaskType::Unmasked)
                {
                    // Instantiated, but not reachable: the entry points of these instructions (vmerge, vadc,
                    // vsbc) always pass masked. Write nothing.
                    return;
                }
                auto const mask_data_bit = static_cast<Bit>((vector_elements[i / sew] >> (i % sew)) & 1);
                vector_elements[vd_base + i] = Op(vector_elements[vs2_base + i], scalar, mask_data_bit);
            }
            else if constexpr (std::is_same_v<OpType, BitResultOp>)
            {
                store_element_bit(vector_elements, vd_base + (i / sew), i % sew,
                                  Op(vector_elements[vs2_base + i], scalar));
            }
            else if constexpr (std::is_same_v<OpType, BitResultOpSewData>)
            {
                store_element_bit(vector_elements, vd_base + (i / sew), i % sew,
                                  Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew)));
            }
            else if constexpr (std::is_same_v<OpType, BitResultOpMaskData>)
            {
                // vmadc & vmsbc: If instruction is masked, use mask bit as carry/borrow, otherwise don't use mask data.
                auto const mask_data_bit =
                    (Mask == MaskType::Masked) && static_cast<bool>((vector_elements[i / sew] >> (i % sew)) & 1);

                store_element_bit(vector_elements, vd_base + (i / sew), i % sew,
                                  Op(vector_elements[vs2_base + i], scalar, mask_data_bit));
            }
            else if constexpr (std::is_same_v<OpType, BitResultOpSewMaskData>)
            {
                // vmadc & vmsbc: If instruction is masked, use mask bit as carry/borrow, otherwise don't use mask data.
                auto const mask_data_bit =
                    (Mask == MaskType::Masked) && static_cast<bool>((vector_elements[i / sew] >> (i % sew)) & 1);

                store_element_bit(vector_elements, vd_base + (i / sew), i % sew,
                                  Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew), mask_data_bit));
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOp>)
            {
                // Accumulator instructions have vs2 and vs1 elements switched compared to e.g. vadd.vv
                // I.e. here vs2 is rhs and the scalar is lhs
                vector_elements[vd_base + i] = Op(scalar, vector_elements[vs2_base + i], vector_elements[vd_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOpSewData>)
            {
                // Accumulator instructions have vs2 and vs1 elements switched compared to e.g. vadd.vv
                // I.e. here vs2 is rhs and vs1 lhs
                vector_elements[vd_base + i] =
                    Op(scalar, vector_elements[vs2_base + i], vector_elements[vd_base + i], static_cast<SewType>(sew));
            }
            else if constexpr (std::is_same_v<OpType, AveragingOpSewData>)
            {
                vector_elements[vd_base + i] =
                    Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew), g_fp_rounding_mode);
            }
            else
            {
                static_assert(false, "Invalid operation for vxi (or not implemented)");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void widening_vx_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                          unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                wide_elements[vd_base + i] = Op(vector_elements[vs2_base + i], scalar);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                wide_elements[vd_base + i] = Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew));
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOp>)
            {
                wide_elements[vd_base + i] = Op(scalar, vector_elements[vs2_base + i], wide_elements[vd_base + i]);
            }
            else if constexpr (std::is_same_v<OpType, AccumulatorOpSewData>)
            {
                wide_elements[vd_base + i] =
                    Op(scalar, vector_elements[vs2_base + i], wide_elements[vd_base + i], static_cast<SewType>(sew));
            }
            else
            {
                static_assert(false, "Invalid operation for widening vx");
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void widening_wx_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                          unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base)
{
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);
    constexpr auto wide_sew = sizeof(WideElementType) * 8;

    constexpr bool grouped = (Mask == MaskType::Masked);
    mask_foreach<WideElementType, wide_sew, grouped>(
        wide_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, ValueResultOp>)
            {
                wide_elements[vd_base + i] = Op(wide_elements[vs2_base + i], scalar);
            }
            else if constexpr (std::is_same_v<OpType, ValueResultOpSewData>)
            {
                constexpr auto sew = static_cast<SewType>(sizeof(VectorElementType) * 8);
                wide_elements[vd_base + i] = Op(wide_elements[vs2_base + i], scalar, sew);
            }
            else
            {
                static_assert(false, "Invalid operation for widening wx");
            }
        });
}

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

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr void unary_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                    unsigned const vd_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(vector_elements, vstart, vl,
                                                  [&](size_t i)
                                                  {
                                                      if constexpr (std::is_same_v<OpType, UnaryOpSewData>)
                                                      {
                                                          vector_elements[vd_base + i] = Op(
                                                              vector_elements[vs2_base + i], static_cast<SewType>(sew));
                                                      }
                                                      else
                                                      {
                                                          static_assert(false, "Invalid operation for unary");
                                                      }
                                                  });
}

template <SxfType Sxf, MaskType Mask>
inline constexpr void sxf_iterate(void *const vector_field, unsigned const vd, unsigned const vs2,
                                  uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto vector_elements = static_cast<uint8_t *>(vector_field);
    constexpr auto element_width = 8;
    auto const vs2_base = vs2 * (vlen / element_width);
    auto const vd_base = vd * (vlen / element_width);

    // SOF: Initialize to 0, otherwise 1
    Bit write_bit = !(Sxf == SxfType::Sof);
    [[maybe_unused]] Bit first_found = false;

    constexpr bool grouped = (Mask == MaskType::Masked);
    mask_foreach<uint8_t, element_width, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            auto const read_bit =
                static_cast<Bit>((vector_elements[vs2_base + (i / element_width)] >> (i % element_width)) & 1);

            if constexpr (Sxf == SxfType::Sbf)
            {
                write_bit &= !read_bit;
            }
            else if constexpr (Sxf == SxfType::Sof)
            {
                write_bit = (read_bit && !first_found);
            }

            // Write the (possibly carried) bit for this lane into the destination word.
            store_element_bit(vector_elements, vd_base + (i / element_width), i % element_width, write_bit);

            if constexpr (Sxf == SxfType::Sif)
            {
                write_bit &= !read_bit;
            }
            else if constexpr (Sxf == SxfType::Sof)
            {
                first_found |= read_bit;
            }
        });
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool sat_vv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                     unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    auto sat = false;

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, SatResultOp>)
            {
                // Casting signed to larger unsigned will sign extend.
                // As vector elements can be interpreted as int or uint, this should already take care of
                // signed/unsigned instructions
                auto const sat_result =
                    Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i], static_cast<SewType>(sew));

                vector_elements[vd_base + i] = sat_result.result;
                sat |= sat_result.sat;
            }
            else if constexpr (std::is_same_v<OpType, AveragingSatResultOp>)
            {
                auto const sat_result = Op(vector_elements[vs2_base + i], vector_elements[vs1_base + i],
                                           static_cast<SewType>(sew), g_fp_rounding_mode);

                vector_elements[vd_base + i] = sat_result.result;
                sat |= sat_result.sat;
            }
            else
            {
                static_assert(false, "Invalid operation for sat vv (or not implemented)");
            }
        });
    return sat;
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool narrowing_sat_wv_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                               unsigned const vd_base, unsigned const vs1_base, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);
    auto sat = false;

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, AveragingSatResultOp>)
            {
                auto const sat_result = Op(wide_elements[vs2_base + i], vector_elements[vs1_base + i],
                                           static_cast<SewType>(2 * sew), g_fp_rounding_mode);

                vector_elements[vd_base + i] = sat_result.result;
                sat |= sat_result.sat;
            }
            else
            {
                static_assert(false, "Invalid operation for narrowing sat vv (or not implemented)");
            }
        });
    return sat;
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool sat_vxi_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                      unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    auto sat = false;

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, SatResultOp>)
            {
                // Casting signed to larger unsigned will sign extend.
                // As vector elements can be interpreted as int or uint, this should already take care of
                // signed/unsigned instructions
                auto const sat_result = Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew));

                vector_elements[vd_base + i] = sat_result.result;
                sat |= sat_result.sat;
            }
            else if constexpr (std::is_same_v<OpType, AveragingSatResultOp>)
            {
                auto const sat_result =
                    Op(vector_elements[vs2_base + i], scalar, static_cast<SewType>(sew), g_fp_rounding_mode);

                vector_elements[vd_base + i] = sat_result.result;
                sat |= sat_result.sat;
            }
            else
            {
                static_assert(false, "Invalid operation for sat vv (or not implemented)");
            }
        });
    return sat;
}

template <typename VectorElementType, MaskType Mask, auto Op, typename OpType>
    requires ValidVectorElementType<VectorElementType> and ValidOperation<OpType>
inline constexpr bool narrowing_sat_wxi_iterate(void *const vector_field, uint16_t const vstart, uint32_t const vl,
                                                unsigned const vd_base, uint64_t const scalar, unsigned const vs2_base)
{
    constexpr auto sew = sizeof(VectorElementType) * 8;
    auto *const vector_elements = static_cast<VectorElementType *>(vector_field);
    using WideElementType = TypeWidener<VectorElementType>::wide_type;
    auto *const wide_elements = static_cast<WideElementType *>(vector_field);
    auto sat = false;

    constexpr bool grouped = (Mask == MaskType::Masked) && !MaskDataOp<OpType>;
    mask_foreach<VectorElementType, sew, grouped>(
        vector_elements, vstart, vl,
        [&](size_t i)
        {
            if constexpr (std::is_same_v<OpType, AveragingSatResultOp>)
            {
                auto const sat_result =
                    Op(wide_elements[vs2_base + i], scalar, static_cast<SewType>(2 * sew), g_fp_rounding_mode);

                vector_elements[vd_base + i] = sat_result.result;
                sat |= sat_result.sat;
            }
            else
            {
                static_assert(false, "Invalid operation for narrowing sat vxi (or not implemented)");
            }
        });
    return sat;
}

// Dispatcher definitions

template <SignType Sign, auto Op, typename OpType>
inline constexpr void vv_dispatch(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                                  uint8_t const vd, uint8_t const vs1, uint8_t const vs2, uint16_t const vstart,
                                  uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                vv_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base, vs1_base_or_scalar,
                                                          vs2_base);
                            });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void reduce_dispatch(void *const vector_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                      uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                reduce_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base, vs1_base_or_scalar,
                                                              vs2_base);
                            });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr bool sat_vv_dispatch(void *const vector_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                      uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    bool sat_flag = false;
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                sat_flag = sat_vv_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                         vs1_base_or_scalar, vs2_base);
                            });
    return sat_flag;
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr bool narrowing_sat_wv_dispatch(void *const vector_field, uint16_t const vtype,
                                                uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                                uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                                                uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    bool sat_flag = false;
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     sat_flag = narrowing_sat_wv_iterate<Elm, Mask, Op>(
                                         vector_field, vstart, vl, vd_base, vs1_base_or_scalar, vs2_base);
                                 });
    return sat_flag;
}

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType>
inline constexpr bool sat_vi_dispatch(void *const vector_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                      uint8_t immediate, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    uint64_t vs1_base_or_scalar = immediate;
    if constexpr (ImmExtension == ImmExtensionType::SignExtend)
    {
        vs1_base_or_scalar = sign_extend_immediate(vs1_base_or_scalar);
    }

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    bool sat_flag = false;
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                sat_flag = sat_vxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                          vs1_base_or_scalar, vs2_base);
                            });
    return sat_flag;
}

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType>
inline constexpr bool narrowing_sat_wi_dispatch(void *const vector_field, uint16_t const vtype,
                                                uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                                uint8_t immediate, uint16_t const vstart, uint32_t const vlen,
                                                uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    uint64_t vs1_base_or_scalar = immediate;
    if constexpr (ImmExtension == ImmExtensionType::SignExtend)
    {
        vs1_base_or_scalar = sign_extend_immediate(vs1_base_or_scalar);
    }

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    bool sat_flag = false;
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     sat_flag = narrowing_sat_wxi_iterate<Elm, Mask, Op>(
                                         vector_field, vstart, vl, vd_base, vs1_base_or_scalar, vs2_base);
                                 });
    return sat_flag;
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr bool sat_vx_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                      uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                      uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    auto const vs1_base_or_scalar = get_scalar<Sign>(scalar_field, sew, xlen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    bool sat_flag = false;
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                sat_flag = sat_vxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                          vs1_base_or_scalar, vs2_base);
                            });
    return sat_flag;
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr bool narrowing_sat_wx_dispatch(void *const vector_field, void *const scalar_field,
                                                uint16_t const vtype, uint8_t const instruction_mask_bit,
                                                uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                                                uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                                uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    auto const vs1_base_or_scalar = get_scalar<Sign>(scalar_field, sew, xlen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    bool sat_flag = false;
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     sat_flag = narrowing_sat_wxi_iterate<Elm, Mask, Op>(
                                         vector_field, vstart, vl, vd_base, vs1_base_or_scalar, vs2_base);
                                 });
    return sat_flag;
}
template <SignType Sign, auto Op, typename OpType>
inline constexpr void widening_vv_dispatch(void *const vector_field, uint16_t const vtype,
                                           uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                           uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                                           uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_vv_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                        vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void widening_reduce_dispatch(void *const vector_field, uint16_t const vtype,
                                               uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                               uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                                               uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs1_base_or_scalar = vs1 * (elements_per_register >> 1);
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_reduce_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                            vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void widening_wv_dispatch(void *const vector_field, uint16_t const vtype,
                                           uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                           uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                                           uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_wv_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                        vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void narrowing_wv_dispatch(void *const vector_field, uint16_t const vtype,
                                            uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs1,
                                            uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                                            uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs1_base_or_scalar = vs1 * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     narrowing_wv_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                         vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType>
inline constexpr void vi_dispatch(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                                  uint8_t const vd, uint8_t const vs2, uint8_t immediate, uint16_t const vstart,
                                  uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    uint64_t vs1_base_or_scalar = immediate;
    if constexpr (ImmExtension == ImmExtensionType::SignExtend)
    {
        vs1_base_or_scalar = sign_extend_immediate(vs1_base_or_scalar);
    }

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                vxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base, vs1_base_or_scalar,
                                                           vs2_base);
                            });
}

template <SignType Sign, ImmExtensionType ImmExtension, auto Op, typename OpType>
inline constexpr void narrowing_wi_dispatch(void *const vector_field, uint16_t const vtype,
                                            uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                            uint8_t immediate, uint16_t const vstart, uint32_t const vlen,
                                            uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    uint64_t vs1_base_or_scalar = immediate;
    if constexpr (ImmExtension == ImmExtensionType::SignExtend)
    {
        vs1_base_or_scalar = sign_extend_immediate(vs1_base_or_scalar);
    }

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     narrowing_wxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                          vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void vx_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                  uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                  uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                  uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    auto const vs1_base_or_scalar = get_scalar<Sign>(scalar_field, sew, xlen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                vxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base, vs1_base_or_scalar,
                                                           vs2_base);
                            });
}

template <auto Op, typename OpType, SignType Sign>
inline constexpr void vf_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                  uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                  uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t flen,
                                  uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    auto const vs1_base_or_scalar = get_float_scalar(scalar_field, sew, flen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                vxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base, vs1_base_or_scalar,
                                                           vs2_base);
                            });
}

template <auto Op, typename OpType, SignType Sign>
inline constexpr void dispatch_iterate_widening_vf(void *const vector_field, void *const scalar_field,
                                                   uint16_t const vtype, uint8_t const instruction_mask_bit,
                                                   uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                                                   uint16_t const vstart, uint32_t const vlen, uint16_t flen,
                                                   uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs2_base = vs2 * elements_per_register;

    auto const vs1_base_or_scalar = get_float_scalar(scalar_field, sew, flen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_vx_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                        vs1_base_or_scalar, vs2_base);
                                 });
}

template <auto Op, typename OpType, SignType Sign>
inline constexpr void dispatch_iterate_widening_wf(void *const vector_field, void *const scalar_field,
                                                   uint16_t const vtype, uint8_t const instruction_mask_bit,
                                                   uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                                                   uint16_t const vstart, uint32_t const vlen, uint16_t flen,
                                                   uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    auto const vs1_base_or_scalar = get_float_scalar(scalar_field, sew, flen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_wx_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                        vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void widening_vx_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                           uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                           uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                           uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs2_base = vs2 * elements_per_register;

    auto const vs1_base_or_scalar = get_scalar<Sign>(scalar_field, sew, xlen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_vx_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                        vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void widening_wx_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                           uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                           uint8_t const rs1, uint16_t const vstart, uint32_t const vlen, uint16_t xlen,
                                           uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    auto const vs1_base_or_scalar = get_scalar<Sign>(scalar_field, sew, xlen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     widening_wx_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                        vs1_base_or_scalar, vs2_base);
                                 });
}

template <SignType Sign, auto Op, typename OpType>
inline constexpr void narrowing_wx_dispatch(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                                            uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                            uint8_t const rs1, uint16_t const vstart, uint32_t const vlen,
                                            uint16_t xlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    auto const vs1_base_or_scalar = get_scalar<Sign>(scalar_field, sew, xlen, rs1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<Sign>(sew, masked,
                                 [&](auto elm_t, auto mask_t)
                                 {
                                     using Elm = typename decltype(elm_t)::type;
                                     constexpr auto Mask = decltype(mask_t)::value;
                                     narrowing_wxi_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base,
                                                                          vs1_base_or_scalar, vs2_base);
                                 });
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

    using SourceTypeSigned = ExtTypes<Sew, SignType::Signed, Factor>::source_type;
    using DestTypeSigned = ExtTypes<Sew, SignType::Signed, Factor>::dest_type;
    using SourceTypeUnsigned = ExtTypes<Sew, SignType::Unsigned, Factor>::source_type;
    using DestTypeUnsigned = ExtTypes<Sew, SignType::Unsigned, Factor>::dest_type;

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

template <SignType Sign, auto Op, typename OpType>
inline constexpr void dispatch_iterate_v_unary(void *const vector_field, uint16_t const vtype,
                                               uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                               uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask<Sign>(sew, masked,
                            [&](auto elm_t, auto mask_t)
                            {
                                using Elm = typename decltype(elm_t)::type;
                                constexpr auto Mask = decltype(mask_t)::value;
                                unary_iterate<Elm, Mask, Op>(vector_field, vstart, vl, vd_base, vs2_base);
                            });
}

template <auto Op, typename OpType>
inline constexpr void widening_unary_dispatch(void *const vector_field, uint16_t const vtype,
                                              uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                              uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * (elements_per_register >> 1);
    auto const vs2_base = vs2 * elements_per_register;

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<SignType::Unsigned>(sew, masked,
                                               [&](auto elm_t, auto mask_t)
                                               {
                                                   using Elm = typename decltype(elm_t)::type;
                                                   constexpr auto Mask = decltype(mask_t)::value;
                                                   widening_unary_iterate<Elm, Mask, Op>(vector_field, vstart, vl,
                                                                                         vd_base, vs2_base);
                                               });
}

template <auto Op, typename OpType>
inline constexpr void narrowing_unary_dispatch(void *const vector_field, uint16_t const vtype,
                                               uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2,
                                               uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const sew = decode_sew(vtype);
    auto const elements_per_register = vlen / sew;
    auto const vd_base = vd * elements_per_register;
    auto const vs2_base = vs2 * (elements_per_register >> 1);

    bool const masked = is_masked_instruction(static_cast<bool>(instruction_mask_bit));
    dispatch_sew_mask_wide<SignType::Unsigned>(sew, masked,
                                               [&](auto elm_t, auto mask_t)
                                               {
                                                   using Elm = typename decltype(elm_t)::type;
                                                   constexpr auto Mask = decltype(mask_t)::value;
                                                   narrowing_unary_iterate<Elm, Mask, Op>(vector_field, vstart, vl,
                                                                                          vd_base, vs2_base);
                                               });
}

int8_t vtype_decode(uint16_t const vtype, uint8_t *ta, uint8_t *ma, uint32_t *sew, uint8_t *z_lmul, uint8_t *n_lmul)
{
    return (VTYPE::decode(vtype, ta, ma, sew, z_lmul, n_lmul));
}

uint16_t vtype_encode(uint16_t sew, uint8_t z_lmul, uint8_t n_lmul, uint8_t ta, uint8_t ma)
{
    return VTYPE::encode(sew, z_lmul, n_lmul, ta, ma);
}

uint8_t vtype_extractSEW(uint16_t const vtype)
{
    return VTYPE::extractSEW(vtype);
}

uint8_t vtype_extractLMUL(uint16_t const vtype)
{
    return VTYPE::extractLMUL(vtype);
}

uint8_t vtype_extractTA(uint16_t const vtype)
{
    return VTYPE::extractTA(vtype);
}

uint8_t vtype_extractMA(uint16_t const vtype)
{
    return VTYPE::extractMA(vtype);
}

uint16_t vcfg_concatEEW(uint8_t const mew, uint8_t const width)
{
    return (VTYPE::concatEEW(mew, width));
}

namespace
{

// Registers per field of an access with the given EEW, or 0 if EMUL is not in [1/8, 8]
uint8_t emul_field_registers(uint16_t const vtype, uint16_t const eew)
{
    VTYPE::VTYPE const vt(vtype);
    uint64_t const z_emul = eew * vt._z_lmul;
    uint64_t const n_emul = vt._sew * vt._n_lmul;
    if ((n_emul > z_emul * 8) || (z_emul > n_emul * 8))
    {
        return 0;
    }
    return VLSU::field_registers(eew, vt._sew, vt._z_lmul, vt._n_lmul);
}

template <VLSU::Direction Dir>
uint8_t strided_raw(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t const vm,
                    uint16_t const eew, uint8_t const nf, uint8_t const vd, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl, uint64_t const mem_offset, int64_t const stride)
{
    auto const field_registers = emul_field_registers(vtype, eew);
    if (field_registers == 0)
    {
        return 1;
    }
    VLSU::RawMemory raw{ .memory = memory };
    VLSU::Access const access{
        .vector_field = static_cast<uint8_t *>(vector_field),
        .vlen_bytes = vlen / 8,
        .vl = vl,
        .vstart = vstart,
        .masked = vm == 0,
        .vd = vd,
        .nf = nf,
        .field_registers = field_registers,
    };
    VLSU::strided<Dir>(raw, access, eew / 8, mem_offset, stride);
    return 0;
}

} // namespace

uint8_t vload_encoded_unitstride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                                 uint16_t const eew, uint8_t const vd, uint16_t const vstart, uint32_t const vlen,
                                 uint32_t const vl, uint64_t const mem_offset)
{
    return strided_raw<VLSU::Direction::Load>(vector_field, memory, vtype, pVm, eew, 1, vd, vstart, vlen, vl,
                                              mem_offset, eew / 8);
}

uint8_t vload_encoded_stride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                             uint16_t const eew, uint8_t const vd, uint16_t const vstart, uint32_t const vlen,
                             uint32_t const vl, uint64_t const mem_offset, int16_t const stride)
{
    return strided_raw<VLSU::Direction::Load>(vector_field, memory, vtype, pVm, eew, 1, vd, vstart, vlen, vl,
                                              mem_offset, stride);
}

uint8_t vload_segment_unitstride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                                 uint16_t const eew, uint8_t pNF, uint8_t const vd, uint16_t const vstart,
                                 uint32_t const vlen, uint32_t const vl, uint64_t const mem_offset)
{
    return strided_raw<VLSU::Direction::Load>(vector_field, memory, vtype, pVm, eew, pNF, vd, vstart, vlen, vl,
                                              mem_offset, pNF * (eew / 8));
}

uint8_t vload_segment_stride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                             uint16_t const eew, uint8_t pNF, uint8_t const vd, uint16_t const vstart,
                             uint32_t const vlen, uint32_t const vl, uint64_t const mem_offset, int16_t const stride)
{
    return strided_raw<VLSU::Direction::Load>(vector_field, memory, vtype, pVm, eew, pNF, vd, vstart, vlen, vl,
                                              mem_offset, stride);
}

uint8_t vstore_encoded_unitstride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                                  uint16_t const eew, uint8_t const vd, uint16_t const vstart, uint32_t const vlen,
                                  uint32_t const vl, uint64_t const mem_offset)
{
    return strided_raw<VLSU::Direction::Store>(vector_field, memory, vtype, pVm, eew, 1, vd, vstart, vlen, vl,
                                               mem_offset, eew / 8);
}

uint8_t vstore_encoded_stride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                              uint16_t const eew, uint8_t const vd, uint16_t const vstart, uint32_t const vlen,
                              uint32_t const vl, uint64_t const mem_offset, int16_t const stride)
{
    return strided_raw<VLSU::Direction::Store>(vector_field, memory, vtype, pVm, eew, 1, vd, vstart, vlen, vl,
                                               mem_offset, stride);
}

uint8_t vstore_segment_unitstride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                                  uint16_t const eew, uint8_t pNF, uint8_t const vd, uint16_t const vstart,
                                  uint32_t const vlen, uint32_t const vl, uint64_t const mem_offset)
{
    return strided_raw<VLSU::Direction::Store>(vector_field, memory, vtype, pVm, eew, pNF, vd, vstart, vlen, vl,
                                               mem_offset, pNF * (eew / 8));
}

uint8_t vstore_segment_stride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                              uint16_t const eew, uint8_t pNF, uint8_t const vd, uint16_t const vstart,
                              uint32_t const vlen, uint32_t const vl, uint64_t const mem_offset, int16_t const stride)
{
    return strided_raw<VLSU::Direction::Store>(vector_field, memory, vtype, pVm, eew, pNF, vd, vstart, vlen, vl,
                                               mem_offset, stride);
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
