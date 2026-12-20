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
/// \file common.hpp
/// \brief Internal: enums and helpers shared by the vector instruction sources
//////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "arithmetic/softfloat-extension.hpp"
#include "base/base.hpp"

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
    Unmasked,
    Carry, // all elements, v0 is data: the carry or borrow in, or the merge selector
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

/* --- Helpers --- */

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

// SEW of an instruction, from vtype[4:3]: 8 to 64 (the codes with vtype[5] set are reserved and set vill)
inline constexpr auto decode_sew(uint32_t const vtype) -> unsigned
{
    constexpr auto sew_offset = 3;
    constexpr auto sew_bitmask = 0b11;

    auto const vsew = (vtype >> sew_offset) & sew_bitmask;
    return 8 << vsew;
}

// SEW of the full vsew field vtype[5:3], with the reserved codes as 128 to 1024: the vtype helpers and the raw loads
// and stores of the C interface accept them
inline constexpr auto decode_raw_sew(uint32_t const vtype) -> unsigned
{
    constexpr auto sew_offset = 3;
    constexpr auto sew_bitmask = 0b111;

    auto const vsew = (vtype >> sew_offset) & sew_bitmask;
    return 8U << vsew;
}

// LMUL as the fraction numerator / denominator (vtype[2:0]; the reserved 0b100 decodes to 1)
struct Lmul
{
    unsigned numerator;
    unsigned denominator;
};

inline constexpr auto decode_lmul(uint32_t const vtype) -> Lmul
{
    constexpr auto lmul_bitmask = 0b111U;
    constexpr auto fractional = 0b100U;
    constexpr auto reserved = 0b100U;

    auto const vlmul = vtype & lmul_bitmask;
    if (vlmul == reserved)
    {
        return { .numerator = 1, .denominator = 1 };
    }
    if ((vlmul & fractional) != 0)
    {
        // 0b101 = 1/8, 0b110 = 1/4, 0b111 = 1/2
        return { .numerator = 1, .denominator = 1U << (8 - vlmul) };
    }
    return { .numerator = 1U << vlmul, .denominator = 1 };
}

// VLMAX = LMUL * VLEN / SEW
inline constexpr auto decode_vlmax(uint32_t const vtype, uint32_t const vlen) -> uint64_t
{
    auto const lmul = decode_lmul(vtype);
    return (static_cast<uint64_t>(lmul.numerator) * vlen) / (lmul.denominator * decode_sew(vtype));
}

inline constexpr auto is_masked_element(bool const element_mask_bit) -> bool
{
    return !element_mask_bit;
}

inline constexpr auto is_masked_instruction(bool const instruction_mask_bit) -> bool
{
    return !instruction_mask_bit;
}

// Returned (instead of 0) by the floating-point instructions if they are illegal for the current SEW: nothing is
// written then, see softvector.h
inline constexpr uint8_t illegal_instruction = 1;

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

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
