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
/// \brief The raw loads and stores of the C interface (spec 7.4, 7.5, 7.8 on a host memory array): unit-stride,
/// strided and segment accesses, also with EEW and SEW above 64 bits, and the illegal register groups
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"

#include <bit>
#include <cstdio>

using namespace svtest;

namespace
{

constexpr size_t memory_size = size_t{ 1 } << 17U;
constexpr u64 memory_middle = memory_size / 2;

enum class Access
{
    UnitStride,
    Strided,
    SegmentUnitStride,
    SegmentStrided,
};

auto call(bool const load, Access const access, Call const &c, uint8_t *memory, uint16_t const eew, uint8_t const nf,
          u64 const offset, int16_t const stride) -> uint8_t
{
    switch (access)
    {
    case Access::UnitStride:
        return load ? vload_encoded_unitstride(c.vf, memory, c.vtype, c.mbit, eew, c.vd, c.vstart, c.vlen, c.vl, offset)
                    : vstore_encoded_unitstride(c.vf, memory, c.vtype, c.mbit, eew, c.vd, c.vstart, c.vlen, c.vl,
                                                offset);
    case Access::Strided:
        return load ? vload_encoded_stride(c.vf, memory, c.vtype, c.mbit, eew, c.vd, c.vstart, c.vlen, c.vl, offset,
                                           stride)
                    : vstore_encoded_stride(c.vf, memory, c.vtype, c.mbit, eew, c.vd, c.vstart, c.vlen, c.vl, offset,
                                            stride);
    case Access::SegmentUnitStride:
        return load ? vload_segment_unitstride(c.vf, memory, c.vtype, c.mbit, eew, nf, c.vd, c.vstart, c.vlen, c.vl,
                                               offset)
                    : vstore_segment_unitstride(c.vf, memory, c.vtype, c.mbit, eew, nf, c.vd, c.vstart, c.vlen, c.vl,
                                                offset);
    case Access::SegmentStrided:
        return load ? vload_segment_stride(c.vf, memory, c.vtype, c.mbit, eew, nf, c.vd, c.vstart, c.vlen, c.vl, offset,
                                           stride)
                    : vstore_segment_stride(c.vf, memory, c.vtype, c.mbit, eew, nf, c.vd, c.vstart, c.vlen, c.vl,
                                            offset, stride);
    }
    return 0;
}

void run_one(bool const load, Access const access, char const *name)
{
    constexpr std::array<unsigned, 8> sews{ 8, 16, 32, 64, 8, 16, 32, 128 };
    constexpr std::array<unsigned, 8> eews{ 8, 16, 32, 64, 8, 16, 32, 128 };
    bool const segment = access == Access::SegmentUnitStride || access == Access::SegmentStrided;
    bool const strided = access == Access::Strided || access == Access::SegmentStrided;

    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        auto config = random_config({ rng.pick(sews) }, {});
        unsigned const eew = rng.pick(eews);
        unsigned const eew_bytes = eew / 8;
        unsigned const nf = segment ? 1 + static_cast<unsigned>(rng.below(8)) : 1;

        // EMUL = EEW / SEW * LMUL must be in [1/8, 8], the nf fields from vd at most 8 registers up to v31
        int const emul_log2 = config.lmul_log2 + std::countr_zero(eew) - std::countr_zero(config.sew);
        unsigned const field_registers = emul_log2 <= 0 ? 1 : 1U << static_cast<unsigned>(emul_log2);
        unsigned const group = nf * field_registers;
        unsigned vd = static_cast<unsigned>(rng.below(n_registers));
        if (group <= n_registers && rng.chance(85))
        {
            vd = field_registers * static_cast<unsigned>(rng.below((n_registers - group) / field_registers + 1));
        }
        bool const legal = emul_log2 >= -3 && emul_log2 <= 3 && group <= 8 && vd + group <= n_registers;
        if (vd == 0)
        {
            config.masked = false; // v0 would be the destination and the mask
        }

        auto const limit = static_cast<int>(std::min<u64>(3 * nf * eew_bytes, 30000 / (config.vl + 1)));
        auto const stride = static_cast<int16_t>(strided ? static_cast<int>(rng.below(2 * limit + 1)) - limit
                                                         : static_cast<int>(nf * eew_bytes));
        u64 const offset = memory_middle + rng.below(64);

        Machine machine(config.vlen);
        machine.randomize();
        machine.random_mask();
        std::vector<uint8_t> memory(memory_size);
        for (size_t i = 0; i < memory_size; i += 8)
        {
            u64 const value = rng.next();
            std::memcpy(&memory[i], &value, 8);
        }

        Machine expected = machine;
        std::vector<uint8_t> expected_memory = memory;
        if (!legal)
        {
            expected.ret = 1;
        }
        else
        {
            for (size_t i = config.vstart; i < config.vl; ++i)
            {
                if (config.masked && !machine.bit(0, i))
                {
                    continue;
                }
                for (unsigned f = 0; f < nf; ++f)
                {
                    auto const address = static_cast<size_t>(static_cast<i64>(offset) + (static_cast<i64>(i) * stride) +
                                                             (f * eew_bytes));
                    size_t const reg_byte = ((vd + (f * field_registers)) * machine.vlenb()) + (i * eew_bytes);
                    if (load)
                    {
                        std::memcpy(&expected.v.at(reg_byte), &memory.at(address), eew_bytes);
                    }
                    else
                    {
                        std::memcpy(&expected_memory.at(address), &machine.v.at(reg_byte), eew_bytes);
                    }
                }
            }
        }

        std::vector<uint8_t> actual_memory = memory;
        auto const actual = execute(machine, config,
                                    [&](Call &c)
                                    {
                                        c.vd = static_cast<uint8_t>(vd);
                                        return call(load, access, c, actual_memory.data(), static_cast<uint16_t>(eew),
                                                    static_cast<uint8_t>(nf), offset, stride);
                                    });
        char detail[96];
        std::snprintf(detail, sizeof detail, "eew=%u nf=%u vd=v%u stride=%d offset=0x%llx", eew, nf, vd, stride,
                      static_cast<unsigned long long>(offset));
        if (compare(name, config, detail, actual, expected, false))
        {
            --result.checks; // the memory check below counts the case
            check(name, actual_memory == expected_memory, config.describe() + " [" + detail + "]: memory differs");
        }
    }
}

} // namespace

void test_load_store()
{
    run_one(true, Access::UnitStride, "vload_encoded_unitstride");
    run_one(true, Access::Strided, "vload_encoded_stride");
    run_one(true, Access::SegmentUnitStride, "vload_segment_unitstride");
    run_one(true, Access::SegmentStrided, "vload_segment_stride");
    run_one(false, Access::UnitStride, "vstore_encoded_unitstride");
    run_one(false, Access::Strided, "vstore_encoded_stride");
    run_one(false, Access::SegmentUnitStride, "vstore_segment_unitstride");
    run_one(false, Access::SegmentStrided, "vstore_segment_stride");
}
