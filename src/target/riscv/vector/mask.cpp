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
/// \file mask.cpp
/// \brief Chapter 15: vector mask instructions
//////////////////////////////////////////////////////////////////////////////////////

#include <bit>
#include <cstdint>
#include <cstring>

#include "softvector.h"

#include "common.hpp"
#include "dispatch.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// 15. Vector Mask Instructions
// 15.1. Vector Mask-Register Logical Instructions
MM_OP(vmand_mm, and_mask)
MM_OP(vmnand_mm, nand_mask)
MM_OP(vmandn_mm, andn_mask)
MM_OP(vmxor_mm, xor_mask)
MM_OP(vmor_mm, or_mask)
MM_OP(vmnor_mm, nor_mask)
MM_OP(vmorn_mm, orn_mask)
MM_OP(vmxnor_mm, xnor_mask)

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

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
