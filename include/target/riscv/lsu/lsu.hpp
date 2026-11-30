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
/// \file lsu.hpp
/// \brief Vector loads and stores, after the RISC-V V specification 1.0, chapter 7
/// (https://github.com/riscv/riscv-v-spec/blob/v1.0/v-spec.adoc#vector-loads-and-stores).
///
/// All functions are templates on a memory accessor, see MemoryAccessor, so that the
/// simulator can provide its own memory model (bus, MMU, MMIO, access faults) without
/// the overhead of a type erased function call per element.
///
/// The functions only implement the data movement. Checking the legality of the
/// instruction (EMUL, register group alignment and overlap, vill) and updating vl
/// (fault-only-first) or vstart (on a fault) is left to the caller.
//////////////////////////////////////////////////////////////////////////////////////

#ifndef __RVVHL_VLSU_H__
#define __RVVHL_VLSU_H__

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace VLSU
{

//////////////////////////////////////////////////////////////////////////////////////
/// \brief Memory accessor used by all loads and stores.
///
/// read/write access n_bytes at address and return false on an access fault, in which
/// case the access must not have had a (visible) effect. Accesses are at most one
/// element (1, 2, 4 or 8 bytes), except for contiguous accesses (unit-stride,
/// unmasked, no segments), which are attempted as one access first. If such a
/// contiguous access fails, it is repeated element by element to find the faulting
/// element.
template <typename T>
concept MemoryAccessor = requires(T &memory, uint64_t address, uint8_t *dest, uint8_t const *src, size_t n_bytes) {
    { memory.read(address, dest, n_bytes) } -> std::convertible_to<bool>;
    { memory.write(address, src, n_bytes) } -> std::convertible_to<bool>;
};

/// \brief Memory accessor for a plain host memory array, without access checks.
struct RawMemory
{
    uint8_t *memory;

    bool read(uint64_t const address, uint8_t *const dest, size_t const n_bytes) const
    {
        std::memcpy(dest, memory + address, n_bytes);
        return true;
    }

    bool write(uint64_t const address, uint8_t const *const src, size_t const n_bytes) const
    {
        std::memcpy(memory + address, src, n_bytes);
        return true;
    }
};

enum class Direction
{
    Load,
    Store
};

/// \brief Result of a load or store.
struct Result
{
    /// False if an access fault occurred
    bool ok = true;
    /// Element index of the faulting access. For a fault-only-first load this is the new vl
    /// (if > 0), otherwise the vstart of the trap.
    uint32_t element = 0;
};

/// \brief Common parameters of all loads and stores.
struct Access
{
    uint8_t *vector_field;     //!< Vector register file. One dimensional [0..32*VLEN/8-1] byte array
    uint32_t vlen_bytes;       //!< VLEN [bytes]
    uint32_t vl;               //!< Vector length [elements], i.e. evl for mask and whole register accesses
    uint32_t vstart;           //!< Starting element [index]
    bool masked;               //!< Masked by v0, i.e. vm == 0
    uint8_t vd;                //!< Destination (load) or source (store, vs3) register [index]
    uint8_t nf;                //!< Number of fields (segments), 1 for non-segment accesses
    uint8_t field_registers;   //!< Registers per field, max(1, EMUL) (max(1, LMUL) for indexed accesses)
};

namespace detail
{

inline bool is_active(Access const &access, uint32_t const element)
{
    return !access.masked || ((access.vector_field[element >> 3] >> (element & 0b111)) & 1);
}

inline uint8_t *element_pointer(Access const &access, uint32_t const field, uint32_t const element,
                                uint32_t const element_bytes)
{
    auto const reg = access.vd + field * access.field_registers;
    return access.vector_field + reg * access.vlen_bytes + element * element_bytes;
}

template <Direction Dir, MemoryAccessor Memory>
bool transfer(Memory &memory, uint64_t const address, uint8_t *const reg, size_t const n_bytes)
{
    if constexpr (Dir == Direction::Load)
    {
        return memory.read(address, reg, n_bytes);
    }
    else
    {
        return memory.write(address, reg, n_bytes);
    }
}

} // namespace detail

//////////////////////////////////////////////////////////////////////////////////////
/// \brief Unit-stride and strided accesses, including segments, mask (vlm/vsm: eew 1,
/// evl = ceil(vl / 8)) and whole register accesses (vl<nf>r/vs<nf>r: evl = nf * VLEN /
/// EEW, unmasked, nf = 1, field_registers = 1).
///
/// Field f of element i is at base + i * stride + f * eew_bytes in memory, for a
/// unit-stride access the stride is nf * eew_bytes.
template <Direction Dir, MemoryAccessor Memory>
Result strided(Memory &memory, Access const &access, uint32_t const eew_bytes, uint64_t const base,
               int64_t const stride)
{
    if (access.vstart >= access.vl)
    {
        return {};
    }

    // Fast path for the common case: one contiguous access
    if (!access.masked && access.nf == 1 && stride == static_cast<int64_t>(eew_bytes))
    {
        auto const n_bytes = (access.vl - access.vstart) * eew_bytes;
        if (detail::transfer<Dir>(memory, base + access.vstart * eew_bytes,
                                  detail::element_pointer(access, 0, access.vstart, eew_bytes), n_bytes))
        {
            return {};
        }
        // Repeat element by element to find the faulting element
    }

    for (uint32_t i = access.vstart; i < access.vl; ++i)
    {
        if (!detail::is_active(access, i))
        {
            continue;
        }
        auto address = base + static_cast<uint64_t>(static_cast<int64_t>(i) * stride);
        for (uint32_t field = 0; field < access.nf; ++field)
        {
            if (!detail::transfer<Dir>(memory, address, detail::element_pointer(access, field, i, eew_bytes),
                                       eew_bytes))
            {
                return { .ok = false, .element = i };
            }
            address += eew_bytes;
        }
    }
    return {};
}

//////////////////////////////////////////////////////////////////////////////////////
/// \brief Indexed (ordered and unordered) accesses, including segments.
///
/// The index vector (vs2) has EEW index_eew_bytes and EMUL = (EEW / SEW) * LMUL, the
/// data has SEW sew_bytes and LMUL. Indices are zero extended (and truncated to 64 bit).
/// Field f of element i is at base + index[i] + f * sew_bytes in memory.
template <Direction Dir, MemoryAccessor Memory>
Result indexed(Memory &memory, Access const &access, uint32_t const sew_bytes, uint8_t const vs2,
               uint32_t const index_eew_bytes, uint64_t const base)
{
    auto const *const indices = access.vector_field + vs2 * access.vlen_bytes;
    for (uint32_t i = access.vstart; i < access.vl; ++i)
    {
        if (!detail::is_active(access, i))
        {
            continue;
        }
        uint64_t offset = 0;
        // Little endian host: the low bytes of offset are the index
        std::memcpy(&offset, indices + i * index_eew_bytes, index_eew_bytes);
        auto address = base + offset;
        for (uint32_t field = 0; field < access.nf; ++field)
        {
            if (!detail::transfer<Dir>(memory, address, detail::element_pointer(access, field, i, sew_bytes),
                                       sew_bytes))
            {
                return { .ok = false, .element = i };
            }
            address += sew_bytes;
        }
    }
    return {};
}

//////////////////////////////////////////////////////////////////////////////////////
/// \brief Registers per field of a (segment) access, max(1, EMUL) with EMUL = (EEW / SEW)
/// * LMUL = (eew * lmul_num) / (sew * lmul_denom).
constexpr uint8_t field_registers(uint32_t const eew, uint32_t const sew, uint32_t const lmul_num,
                                  uint32_t const lmul_denom)
{
    auto const num = eew * lmul_num;
    auto const denom = sew * lmul_denom;
    return num <= denom ? 1 : static_cast<uint8_t>(num / denom);
}

} // namespace VLSU

#endif /* __RVVHL_VLSU_H__ */
