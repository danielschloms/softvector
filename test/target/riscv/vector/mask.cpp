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
/// \brief 15. Vector Mask Instructions
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

#include <cstdio>

using namespace svtest;

namespace
{

auto active(Machine const &machine, Config const &config, size_t const i) -> bool
{
    return !config.masked || machine.bit(0, i);
}

// A random register other than v0
auto random_register() -> unsigned
{
    return 1 + static_cast<unsigned>(rng.below(n_registers - 1));
}

// 15.1. Mask-register logical instructions: vd.mask[i] = op(vs2.mask[i], vs1.mask[i]) for vstart <= i < vl
void test_logical()
{
    struct Logical
    {
        char const *name;
        uint8_t (*call)(void *, uint16_t, uint8_t, uint8_t, uint8_t, uint8_t, uint16_t, uint32_t, uint32_t);
        bool (*op)(bool, bool);
    };
    std::array<Logical, 8> const instructions{ {
        { "vmand_mm", vmand_mm, [](bool a, bool b) { return a && b; } },
        { "vmnand_mm", vmnand_mm, [](bool a, bool b) { return !(a && b); } },
        { "vmandn_mm", vmandn_mm, [](bool a, bool b) { return a && !b; } },
        { "vmxor_mm", vmxor_mm, [](bool a, bool b) { return a != b; } },
        { "vmor_mm", vmor_mm, [](bool a, bool b) { return a || b; } },
        { "vmnor_mm", vmnor_mm, [](bool a, bool b) { return !(a || b); } },
        { "vmorn_mm", vmorn_mm, [](bool a, bool b) { return a || !b; } },
        { "vmxnor_mm", vmxnor_mm, [](bool a, bool b) { return a == b; } },
    } };
    for (auto const &instruction : instructions)
    {
        for (unsigned iteration = 0; iteration < iterations; ++iteration)
        {
            auto config = random_config({ 8, 16, 32, 64 }, { W::Sew });
            config.masked = false;
            // Any registers, also the same ones
            unsigned const vd = random_register();
            unsigned const vs1 = random_register();
            unsigned const vs2 = rng.chance(20) ? vs1 : random_register();
            Machine machine(config.vlen);
            machine.randomize();
            Machine expected = machine;
            for (size_t i = config.vstart; i < config.vl; ++i)
            {
                expected.set_bit(vd, i, instruction.op(machine.bit(vs2, i), machine.bit(vs1, i)));
            }
            auto const actual = execute(machine, config,
                                        [&](Call &c)
                                        {
                                            return instruction.call(c.vf, c.vtype, c.mbit, static_cast<uint8_t>(vd),
                                                                    static_cast<uint8_t>(vs1),
                                                                    static_cast<uint8_t>(vs2), c.vstart, c.vlen, c.vl);
                                        });
            char detail[48];
            std::snprintf(detail, sizeof detail, "vd=v%u vs1=v%u vs2=v%u", vd, vs1, vs2);
            compare(instruction.name, config, detail, actual, expected, false);
        }
    }
}

// 15.2. vcpop.m, 15.3. vfirst.m: x[rd] = the number of active set bits of vs2 below vl, or the index of the first
// (-1 if none)
void test_count()
{
    for (bool const first : { false, true })
    {
        for (unsigned iteration = 0; iteration < iterations; ++iteration)
        {
            auto const config = random_config({ 8, 16, 32, 64 }, { W::Sew }, true);
            unsigned const vs2 = random_register();
            unsigned const rd = random_register();
            Machine machine(config.vlen);
            machine.randomize();
            machine.random_mask();
            if (rng.chance(30))
            {
                // Few set bits, so that vfirst also finds none or a late one
                for (size_t i = 0; i < config.vlen; ++i)
                {
                    machine.set_bit(vs2, i, rng.chance(2));
                }
            }
            u64 count = 0;
            i64 index = -1;
            for (size_t i = 0; i < config.vl; ++i)
            {
                if (active(machine, config, i) && machine.bit(vs2, i))
                {
                    ++count;
                    index = index < 0 ? static_cast<i64>(i) : index;
                }
            }
            Machine expected = machine;
            expected.set_xreg(config.xlen, rd, first ? static_cast<u64>(index) : count);
            auto const actual = execute(machine, config,
                                        [&](Call &c)
                                        {
                                            auto const f = first ? vfirst_m : vcpop_m;
                                            return f(c.vf, c.xs, c.vtype, c.mbit, static_cast<uint8_t>(rd),
                                                     static_cast<uint8_t>(vs2), c.vstart, c.vlen, c.vl, c.xlen);
                                        });
            char detail[32];
            std::snprintf(detail, sizeof detail, "rd=x%u vs2=v%u", rd, vs2);
            compare(first ? "vfirst_m" : "vcpop_m", config, detail, actual, expected, false);
        }
    }
}

// 15.4. vmsbf.m, 15.5. vmsif.m, 15.6. vmsof.m: over the active elements below vl, set before (including, only) the
// first active set bit of vs2
void test_set_first()
{
    struct SetFirst
    {
        char const *name;
        uint8_t (*call)(void *, uint16_t, uint8_t, uint8_t, uint8_t, uint16_t, uint32_t, uint32_t);
        bool before, at, after;
    };
    std::array<SetFirst, 3> const instructions{ {
        { "vmsbf_m", vmsbf_m, true, false, false },
        { "vmsif_m", vmsif_m, true, true, false },
        { "vmsof_m", vmsof_m, false, true, false },
    } };
    for (auto const &instruction : instructions)
    {
        for (unsigned iteration = 0; iteration < iterations; ++iteration)
        {
            auto const config = random_config({ 8, 16, 32, 64 }, { W::Sew }, true);
            auto const groups = allocate_groups({ 1, 1 });
            Machine machine(config.vlen);
            machine.randomize();
            machine.random_mask();
            if (rng.chance(50))
            {
                for (size_t i = 0; i < config.vlen; ++i)
                {
                    machine.set_bit(groups[1], i, rng.chance(3));
                }
            }
            Machine expected = machine;
            bool found = false;
            for (size_t i = 0; i < config.vl; ++i)
            {
                if (!active(machine, config, i))
                {
                    continue;
                }
                bool const set = machine.bit(groups[1], i);
                bool const value = found ? instruction.after : set ? instruction.at : instruction.before;
                found = found || set;
                expected.set_bit(groups[0], i, value);
            }
            auto const actual =
                execute(machine, config,
                        [&](Call &c)
                        {
                            return instruction.call(c.vf, c.vtype, c.mbit, static_cast<uint8_t>(groups[0]),
                                                    static_cast<uint8_t>(groups[1]), c.vstart, c.vlen, c.vl);
                        });
            char detail[32];
            std::snprintf(detail, sizeof detail, "vd=v%u vs2=v%u", groups[0], groups[1]);
            compare(instruction.name, config, detail, actual, expected, false);
        }
    }
}

// 15.8. viota.m: vd[i] = the number of active set bits of vs2 below i; 15.9. vid.v: vd[i] = i
void test_iota_id()
{
    for (bool const iota : { true, false })
    {
        for (unsigned iteration = 0; iteration < iterations; ++iteration)
        {
            auto const config = random_config({ 8, 16, 32, 64 }, { W::Sew }, iota);
            auto const groups = allocate_groups({ config.group(config.sew), 1 });
            unsigned const vd = groups[0];
            unsigned const vs2 = groups[1];
            Machine machine(config.vlen);
            machine.randomize();
            machine.random_mask();
            Machine expected = machine;
            u64 count = 0;
            for (size_t i = 0; i < config.vl; ++i)
            {
                if (active(machine, config, i))
                {
                    if (i >= config.vstart)
                    {
                        expected.set(vd, config.sew, i, low_bits(iota ? count : i, config.sew));
                    }
                    count += static_cast<u64>(machine.bit(vs2, i));
                }
            }
            auto const actual =
                execute(machine, config,
                        [&](Call &c)
                        {
                            if (iota)
                            {
                                return viota_m(c.vf, c.vtype, c.mbit, static_cast<uint8_t>(vd),
                                               static_cast<uint8_t>(vs2), c.vstart, c.vlen, c.vl);
                            }
                            return vid_v(c.vf, c.vtype, c.mbit, static_cast<uint8_t>(vd), c.vstart, c.vlen, c.vl);
                        });
            char detail[32];
            std::snprintf(detail, sizeof detail, "vd=v%u vs2=v%u", vd, vs2);
            compare(iota ? "viota_m" : "vid_v", config, detail, actual, expected, false);
        }
    }
}

} // namespace

void test_mask()
{
    test_logical();
    test_count();
    test_set_first();
    test_iota_id();
}
