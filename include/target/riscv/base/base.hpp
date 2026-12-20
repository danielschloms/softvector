/*
 * Copyright [2020] [Technical University of Munich]
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
//////////////////////////////////////////////////////////////////////////////////////
/// \file base.hpp
/// \brief Scalar and immediate helpers shared by the vector operations
/// \date 06/23/2020
//////////////////////////////////////////////////////////////////////////////////////

#ifndef __RVVHL_BASE_H__
#define __RVVHL_BASE_H__

#include <cstdint>
#include <cstddef>

// General helper constants, functions, and structs, etc.

inline constexpr auto operator""_u64(unsigned long long value) -> uint64_t
{
    return static_cast<uint64_t>(value);
}

inline constexpr auto operator""_i64(unsigned long long value) -> int64_t
{
    return static_cast<int64_t>(value);
}

// Masks for 5 bit immediate
constexpr uint64_t imm_msb_mask = 0x10_u64;
constexpr uint64_t imm_width_mask = 0x1F_u64;
constexpr uint64_t imm_ext_mask = ~imm_width_mask;

inline constexpr auto sign_extend_immediate(uint8_t imm5) -> uint64_t
{
    return (imm5 & imm_msb_mask) ? (imm5 | imm_ext_mask) : (imm5 & imm_width_mask);
}

inline constexpr auto zero_extend_immediate(uint8_t imm5) -> uint64_t
{
    return imm5 & imm_width_mask;
}

inline constexpr auto get_n_bit_mask(size_t const n_bits) -> uint64_t
{
    // A shift by 64 is undefined, so 64 bits is a special case
    return n_bits >= 64 ? ~0_u64 : (1_u64 << n_bits) - 1;
}

inline constexpr auto get_min_signed(size_t const sew) -> uint64_t
{
    return -1_i64 & (~get_n_bit_mask(sew - 1));
}

inline constexpr auto msb_is_set(uint64_t const value, size_t const sew) -> bool
{
    return value & (1_u64 << (sew - 1));
}

inline constexpr auto sign_extend(uint64_t const value, size_t const sew) -> uint64_t
{
    uint64_t const sew_mask = get_n_bit_mask(sew);
    uint64_t const ext_mask = msb_is_set(value, sew) * (~sew_mask);
    return value | ext_mask;
}

inline constexpr auto mask_and_sign_extend_scalar(uint64_t value, size_t const sew, bool const signed_scalar)
    -> uint64_t
{
    if (sew == 64)
    {
        return value;
    }

    // Use least significant SEW bits
    uint64_t const sew_mask = (1_u64 << sew) - 1;
    value &= sew_mask;

    bool const sign_extend = signed_scalar && msb_is_set(value, sew);
    return value | (sign_extend * (~sew_mask));
}

#endif /* __RVVHL_BASE_H__ */
