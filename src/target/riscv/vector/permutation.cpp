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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "softvector.h"

#include "common.hpp"
#include "dispatch.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// 16. Vector Permutation Instructions
// 16.1. Integer Scalar Move Instructions
uint8_t vmv_xs(void *const vector_field, void *const scalar_field, uint16_t const vtype, uint8_t const rd,
               uint8_t const vs2, uint32_t const vlen, [[maybe_unused]] uint32_t const vl, uint8_t const xlen)
{
    // Element 0, whatever vl is (spec 16.1)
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
    // Element 0, whatever vstart and vl are (spec 16.2)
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

// 16.3. Vector Slide Instructions
// The active elements i in [begin, end) of vd get vs2[i + shift]: one memmove if the instruction is unmasked
template <MaskType Mask, typename T>
inline void move_elements(VectorInstruction const &instruction, size_t const begin, size_t const end,
                          ptrdiff_t const shift)
{
    if (begin >= end)
    {
        return;
    }
    auto *const vd = instruction.reg<T>(instruction.vd);
    auto const *const vs2 = instruction.reg<T const>(instruction.vs2);
    if constexpr (Mask == MaskType::Unmasked)
    {
        // memmove: vd may be vs2 for the slides down
        std::memmove(vd + begin, vs2 + (static_cast<ptrdiff_t>(begin) + shift), (end - begin) * sizeof(T));
    }
    else
    {
        // In increasing order, so the slides down are right if vd is vs2
        mask_foreach<uint64_t, 64, true>(instruction.reg<uint64_t const>(0), begin, end,
                                         [&](size_t const i) { vd[i] = vs2[static_cast<ptrdiff_t>(i) + shift]; });
    }
}

// 16.3.1. Vector Slideup Instructions
// vd[i] = vs2[i - offset] for offset <= i < vl (vd and vs2 do not overlap)
inline void slideup(VectorInstruction const &instruction, uint64_t const offset)
{
    if (offset >= instruction.vl)
    {
        return;
    }
    dispatch<SignType::Unsigned, IntSews>(instruction,
                                          [&]<typename T, MaskType Mask>()
                                          {
                                              move_elements<Mask, T>(instruction,
                                                                     std::max<size_t>(instruction.vstart, offset),
                                                                     instruction.vl, -static_cast<ptrdiff_t>(offset));
                                              return false;
                                          });
}

uint8_t vslideup_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                    uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                    uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    slideup(INSTRUCTION(instruction_mask_bit, 0), get_raw_scalar(scalar_field, xlen, rs1));
    return 0;
}

uint8_t vslideup_vi(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                    uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl)
{
    slideup(INSTRUCTION(instruction_mask_bit, 0), imm);
    return 0;
}

// 16.3.2. Vector Slidedown Instructions
// vd[i] = vs2[i + offset] for i < vl, where source elements at or past VLMAX read as 0 (vd may be vs2)
inline void slidedown(VectorInstruction const &instruction, uint64_t const offset)
{
    if (instruction.vstart >= instruction.vl)
    {
        return;
    }
    auto const vlmax = decode_vlmax(instruction.vtype, instruction.vlen);
    // x[rs1] is an unsigned XLEN bit offset: every offset >= VLMAX gives the same result
    auto const clamped_offset = std::min(offset, vlmax);
    // The first element whose source is past VLMAX
    auto const zeros = std::clamp<size_t>(vlmax - clamped_offset, instruction.vstart, instruction.vl);
    dispatch<SignType::Unsigned, IntSews>(instruction,
                                          [&]<typename T, MaskType Mask>()
                                          {
                                              move_elements<Mask, T>(instruction, instruction.vstart, zeros,
                                                                     static_cast<ptrdiff_t>(clamped_offset));
                                              fill_elements<Mask, T>(instruction, zeros, instruction.vl, T{ 0 });
                                              return false;
                                          });
}

uint8_t vslidedown_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                      uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    slidedown(INSTRUCTION(instruction_mask_bit, 0), get_raw_scalar(scalar_field, xlen, rs1));
    return 0;
}

uint8_t vslidedown_vi(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                      uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart,
                      uint32_t const vlen, uint32_t const vl)
{
    slidedown(INSTRUCTION(instruction_mask_bit, 0), imm);
    return 0;
}

// 16.3.3. Vector Slide1up and 16.3.4. Floating-Point Slide1up
// vd[0] = scalar, vd[i] = vs2[i - 1] (vd and vs2 do not overlap)
inline void slide1up(VectorInstruction const &instruction, uint64_t const scalar)
{
    if (instruction.vstart >= instruction.vl)
    {
        return;
    }
    dispatch<SignType::Unsigned, IntSews>(
        instruction,
        [&]<typename T, MaskType Mask>()
        {
            if (instruction.vstart == 0)
            {
                fill_elements<Mask, T>(instruction, 0, 1, static_cast<T>(scalar));
            }
            move_elements<Mask, T>(instruction, std::max<size_t>(instruction.vstart, 1), instruction.vl, -1);
            return false;
        });
}

uint8_t vslide1up_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                     uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                     uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    slide1up(INSTRUCTION(instruction_mask_bit, 0), read_x(scalar_field, xlen, rs1));
    return 0;
}

uint8_t vfslide1up_vf(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,
                      uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                      uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    slide1up(INSTRUCTION(instruction_mask_bit, 0), get_float_scalar(float_scalar_field, decode_sew(vtype), flen, rs1));
    return 0;
}

// 16.3.5. Vector Slide1down and 16.3.6. Floating-Point Slide1down
// vd[i] = vs2[i + 1], vd[vl - 1] = scalar (vd may be vs2)
inline void slide1down(VectorInstruction const &instruction, uint64_t const scalar)
{
    if (instruction.vstart >= instruction.vl)
    {
        return;
    }
    // The move first: it reads vs2[vl - 1], and vd may be vs2
    size_t const last = instruction.vl - 1;
    dispatch<SignType::Unsigned, IntSews>(instruction,
                                          [&]<typename T, MaskType Mask>()
                                          {
                                              move_elements<Mask, T>(instruction, instruction.vstart, last, 1);
                                              fill_elements<Mask, T>(instruction, last, last + 1,
                                                                     static_cast<T>(scalar));
                                              return false;
                                          });
}

uint8_t vslide1down_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                       uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                       uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    slide1down(INSTRUCTION(instruction_mask_bit, 0), read_x(scalar_field, xlen, rs1));
    return 0;
}

uint8_t vfslide1down_vf(void *const vector_field, void *const float_scalar_field, uint16_t const vtype,
                        uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                        uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const flen)
{
    if (!is_fp_sew(decode_sew(vtype)))
    {
        return illegal_instruction;
    }
    slide1down(INSTRUCTION(instruction_mask_bit, 0),
               get_float_scalar(float_scalar_field, decode_sew(vtype), flen, rs1));
    return 0;
}

// 16.4. Vector Register Gather Instructions
// vd[i] = vs2[index(i)] if index(i) < VLMAX, else 0, with Index the element type of vs1 (SEW, or 16 for vrgatherei16)
template <typename Index>
inline void gather(VectorInstruction const &instruction, uint8_t const vs1)
{
    auto const vlmax = decode_vlmax(instruction.vtype, instruction.vlen);
    dispatch<SignType::Unsigned, IntSews>(instruction,
                                          [&]<typename T, MaskType Mask>()
                                          {
                                              using I = std::conditional_t<std::is_void_v<Index>, T, Index>;
                                              auto *const vd = instruction.reg<T>(instruction.vd);
                                              auto const *const vs2 = instruction.reg<T const>(instruction.vs2);
                                              auto const *const indices = instruction.reg<I const>(vs1);
                                              for_each_element<Mask>(instruction, instruction.vstart, instruction.vl,
                                                                     [&](size_t const i)
                                                                     {
                                                                         auto const index = indices[i];
                                                                         vd[i] = index < vlmax ? vs2[index] : T{ 0 };
                                                                     });
                                              return false;
                                          });
}

// vd[i] = vs2[index] if index < VLMAX, else 0, for all active i (vd does not overlap vs2)
inline void gather_scalar(VectorInstruction const &instruction, uint64_t const index)
{
    auto const vlmax = decode_vlmax(instruction.vtype, instruction.vlen);
    dispatch<SignType::Unsigned, IntSews>(
        instruction,
        [&]<typename T, MaskType Mask>()
        {
            auto const value = index < vlmax ? instruction.reg<T const>(instruction.vs2)[index] : T{ 0 };
            fill_elements<Mask, T>(instruction, instruction.vstart, instruction.vl, value);
            return false;
        });
}

uint8_t vrgather_vv(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                    uint8_t const vd, uint8_t const vs1, uint8_t const vs2, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl)
{
    gather<void>(INSTRUCTION(instruction_mask_bit, 0), vs1);
    return 0;
}

uint8_t vrgatherei16_vv(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                        uint8_t const vd, uint8_t const vs1, uint8_t const vs2, uint16_t const vstart,
                        uint32_t const vlen, uint32_t const vl)
{
    gather<uint16_t>(INSTRUCTION(instruction_mask_bit, 0), vs1);
    return 0;
}

uint8_t vrgather_vi(void *const vector_field, uint16_t const vtype, uint8_t const instruction_mask_bit,
                    uint8_t const vd, uint8_t const vs2, uint8_t const imm, uint16_t const vstart, uint32_t const vlen,
                    uint32_t const vl)
{
    gather_scalar(INSTRUCTION(instruction_mask_bit, 0), imm);
    return 0;
}

uint8_t vrgather_vx(void *const vector_field, void *const scalar_field, uint16_t const vtype,
                    uint8_t const instruction_mask_bit, uint8_t const vd, uint8_t const vs2, uint8_t const rs1,
                    uint16_t const vstart, uint32_t const vlen, uint32_t const vl, uint8_t const xlen)
{
    gather_scalar(INSTRUCTION(instruction_mask_bit, 0), get_raw_scalar(scalar_field, xlen, rs1));
    return 0;
}

// 16.5. Vector Compress Instruction
// The elements of vs2 whose vs1 bit is set, packed into vd from element 0 (always unmasked, vstart is 0)
uint8_t vcompress_vm(void *const vector_field, uint16_t const vtype, uint8_t const vd, uint8_t const vs1,
                     uint8_t const vs2, uint16_t const vstart, uint32_t const vlen, uint32_t const vl)
{
    auto const instruction = INSTRUCTION(1, 0);
    dispatch_sew<SignType::Unsigned>(IntSews{}, decode_sew(vtype),
                                     [&]<typename T>()
                                     {
                                         auto *const vd_elements = instruction.reg<T>(instruction.vd);
                                         auto const *const vs2_elements = instruction.reg<T const>(instruction.vs2);
                                         size_t packed = 0;
                                         mask_foreach<uint64_t, 64, true>(
                                             instruction.reg<uint64_t const>(vs1), instruction.vstart, instruction.vl,
                                             [&](size_t const i) { vd_elements[packed++] = vs2_elements[i]; });
                                         return false;
                                     });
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
