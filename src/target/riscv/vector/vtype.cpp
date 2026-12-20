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
/// \file vtype.cpp
/// \brief The vtype helpers of the C interface
//////////////////////////////////////////////////////////////////////////////////////

#include <array>
#include <bit>
#include <cstdint>

#include "softvector.h"

#include "common.hpp"

namespace
{

constexpr unsigned vsew_offset = 3;
constexpr unsigned vsew_mask = 0b111U << vsew_offset;
constexpr unsigned vlmul_mask = 0b111U;
constexpr unsigned vta_bit = 1U << 6U;
constexpr unsigned vma_bit = 1U << 7U;
constexpr unsigned vlmul_reserved = 0b100U;

} // namespace

int8_t vtype_decode(uint16_t const vtype, uint8_t *ta, uint8_t *ma, uint32_t *sew, uint8_t *z_lmul, uint8_t *n_lmul)
{
    auto const lmul = decode_lmul(vtype);
    *ta = vtype_extractTA(vtype);
    *ma = vtype_extractMA(vtype);
    *sew = decode_raw_sew(vtype);
    *z_lmul = static_cast<uint8_t>(lmul.numerator);
    *n_lmul = static_cast<uint8_t>(lmul.denominator);
    return vtype_extractLMUL(vtype) == vlmul_reserved ? -1 : 1;
}

uint16_t vtype_encode(uint16_t const sew, uint8_t const z_lmul, uint8_t const n_lmul, uint8_t const ta,
                      uint8_t const ma)
{
    // vsew = log2(SEW / 8); vlmul = log2(LMUL) for LMUL >= 1, 0b111, 0b110, 0b101 for 1/2, 1/4, 1/8, else reserved
    unsigned const vsew = std::bit_width(static_cast<unsigned>(sew >> 3U)) - 1;
    unsigned vlmul = vlmul_reserved;
    if (z_lmul >= n_lmul)
    {
        vlmul = std::bit_width(static_cast<unsigned>(z_lmul / n_lmul)) - 1;
    }
    else if (unsigned const ratio = n_lmul / z_lmul; ratio == 2 || ratio == 4 || ratio == 8)
    {
        vlmul = 8 - std::countr_zero(ratio);
    }
    return static_cast<uint16_t>((ma != 0 ? vma_bit : 0U) | (ta != 0 ? vta_bit : 0U) | (vsew << vsew_offset) |
                                 (vlmul & vlmul_mask));
}

uint8_t vtype_extractSEW(uint16_t const vtype)
{
    return (vtype & vsew_mask) >> vsew_offset;
}

uint8_t vtype_extractLMUL(uint16_t const vtype)
{
    return vtype & vlmul_mask;
}

uint8_t vtype_extractTA(uint16_t const vtype)
{
    return (vtype & vta_bit) != 0 ? 1 : 0;
}

uint8_t vtype_extractMA(uint16_t const vtype)
{
    return (vtype & vma_bit) != 0 ? 1 : 0;
}

uint16_t vcfg_concatEEW(uint8_t const mew, uint8_t const width)
{
    // EEW of the load/store width field {mew, width[2:0]}, 0 for the codes that are no vector access
    constexpr std::array<uint16_t, 16> eew{ 8, 0, 0, 0, 0, 16, 32, 64, 128, 0, 0, 0, 0, 256, 512, 1024 };
    // NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-*): the index has 4 bits
    return eew[((mew & 0x1U) << 3U) | (width & 0x7U)];
}
