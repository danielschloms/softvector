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
/// \file permutation.cpp
/// \brief Chapter 16: vector permutation instructions
//////////////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "softvector.h"

#include "common.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

inline constexpr auto sew_8 = 8;
inline constexpr auto sew_16 = 16;
inline constexpr auto sew_32 = 32;
inline constexpr auto sew_64 = 64;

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

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
