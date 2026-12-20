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
/// \file load_store.cpp
/// \brief Loads and stores on a raw memory array (the unit tests use them)
//////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>

#include "softvector.h"
#include "lsu/lsu.hpp"

#include "common.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

namespace
{

constexpr unsigned n_vector_registers = 32;

// Registers per field of an access with the given EEW, or 0 if EMUL is not in [1/8, 8] or the nf fields from vd have
// more than 8 registers or go past v31 (spec 7.3 and 7.8)
auto emul_field_registers(uint16_t const vtype, uint16_t const eew, uint8_t const nf, uint8_t const vd) -> uint8_t
{
    auto const sew = decode_raw_sew(vtype);
    auto const lmul = decode_lmul(vtype);
    uint64_t const z_emul = static_cast<uint64_t>(eew) * lmul.numerator;
    uint64_t const n_emul = static_cast<uint64_t>(sew) * lmul.denominator;
    if ((n_emul > z_emul * 8) || (z_emul > n_emul * 8))
    {
        return 0;
    }
    auto const registers = VLSU::field_registers(eew, sew, lmul.numerator, lmul.denominator);
    unsigned const group_registers = nf * registers;
    if ((group_registers > 8) || (vd + group_registers > n_vector_registers))
    {
        return 0;
    }
    return registers;
}

template <VLSU::Direction Dir>
auto strided_raw(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t const vm,
                 uint16_t const eew, uint8_t const nf, uint8_t const vd, uint16_t const vstart, uint32_t const vlen,
                 uint32_t const vl, uint64_t const mem_offset, int64_t const stride) -> uint8_t
{
    auto const field_registers = emul_field_registers(vtype, eew, nf, vd);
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
                                              mem_offset, static_cast<int64_t>(pNF) * (eew / 8));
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
                                               mem_offset, static_cast<int64_t>(pNF) * (eew / 8));
}

uint8_t vstore_segment_stride(void *const vector_field, uint8_t *const memory, uint16_t const vtype, uint8_t pVm,
                              uint16_t const eew, uint8_t pNF, uint8_t const vd, uint16_t const vstart,
                              uint32_t const vlen, uint32_t const vl, uint64_t const mem_offset, int16_t const stride)
{
    return strided_raw<VLSU::Direction::Store>(vector_field, memory, vtype, pVm, eew, pNF, vd, vstart, vlen, vl,
                                               mem_offset, stride);
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
