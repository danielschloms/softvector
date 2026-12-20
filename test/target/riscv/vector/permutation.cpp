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
/// \brief 16. Vector Permutation Instructions
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

#include <cstdio>
#include <optional>

using namespace svtest;

namespace
{

auto random_register() -> unsigned
{
    return 1 + static_cast<unsigned>(rng.below(n_registers - 1));
}

// A scalar for the x register: XLEN random bits, or a SEW value sign extended
auto random_x(Config const &config) -> u64
{
    return rng.chance(50) ? rng.integer(config.xlen)
                          : static_cast<u64>(sign_extend(rng.integer(config.sew), config.sew));
}

// An offset or index for x[rs1]: mostly small, sometimes huge
auto random_offset(Config const &config) -> u64
{
    return rng.chance(70) ? rng.below(config.vlmax() + 3) : rng.integer(config.xlen);
}

// x[rs1] as an operand of SEW bits (spec 10.1)
auto x_operand(Machine const &machine, Config const &config, unsigned const rs1) -> u64
{
    return low_bits(static_cast<u64>(sign_extend(machine.xreg(config.xlen, rs1), config.xlen)), config.sew);
}

auto fp_sews(bool const illegal) -> std::vector<unsigned>
{
    return illegal ? std::vector<unsigned>{ 8 } : std::vector<unsigned>{ 16, 32, 64 };
}

// 16.1. vmv.x.s, vmv.s.x; 16.2. vfmv.f.s, vfmv.s.f
void test_scalar_moves()
{
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        // vmv.x.s: x[rd] = vs2[0], sign extended or truncated to XLEN; whatever vl and vstart are
        auto const config = random_config({ 8, 16, 32, 64 }, { W::Sew });
        unsigned const rd = random_register();
        unsigned const vs2 = random_register();
        Machine machine(config.vlen);
        machine.randomize();
        machine.fill(vs2, config.sew, 1, false);
        Machine expected = machine;
        expected.set_xreg(config.xlen, rd, static_cast<u64>(sign_extend(machine.get(vs2, config.sew, 0), config.sew)));
        auto const actual = execute(machine, config,
                                    [&](Call &c)
                                    {
                                        return vmv_xs(c.vf, c.xs, c.vtype, static_cast<uint8_t>(rd),
                                                      static_cast<uint8_t>(vs2), c.vlen, c.vl, c.xlen);
                                    });
        compare("vmv_xs", config, "rd=x" + std::to_string(rd) + " vs2=v" + std::to_string(vs2), actual, expected,
                false);
    }
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        // vmv.s.x: vd[0] = x[rs1] if vstart < vl
        auto const config = random_config({ 8, 16, 32, 64 }, { W::Sew });
        unsigned const vd = random_register();
        unsigned const rs1 = random_register();
        Machine machine(config.vlen);
        machine.randomize();
        machine.set_xreg(config.xlen, rs1, random_x(config));
        Machine expected = machine;
        if (config.vstart < config.vl)
        {
            expected.set(vd, config.sew, 0, x_operand(machine, config, rs1));
        }
        auto const actual = execute(machine, config,
                                    [&](Call &c)
                                    {
                                        return vmv_sx(c.vf, c.xs, c.vtype, static_cast<uint8_t>(vd),
                                                      static_cast<uint8_t>(rs1), c.vstart, c.vlen, c.vl, c.xlen);
                                    });
        compare("vmv_sx", config, "vd=v" + std::to_string(vd) + " rs1=x" + std::to_string(rs1), actual, expected,
                false);
    }
    for (bool const to_f : { true, false })
    {
        for (unsigned iteration = 0; iteration < iterations; ++iteration)
        {
            // vfmv.f.s: f[rd] = vs2[0], NaN-boxed; vfmv.s.f: vd[0] = f[rs1], unboxed, if vstart < vl
            bool const illegal = rng.chance(10);
            auto config = random_config(fp_sews(illegal), { W::Sew });
            config.flen = config.sew > 32 ? 64 : config.flen;
            unsigned const vreg = random_register();
            unsigned const freg = random_register();
            Machine machine(config.vlen);
            machine.randomize();
            if (!illegal)
            {
                machine.fill(vreg, config.sew, 1, true);
                if (rng.chance(80))
                {
                    machine.set_freg(config.flen, freg, nan_box(rng.floating(config.sew), config.sew, config.flen));
                }
            }
            Machine expected = machine;
            if (illegal)
            {
                expected.ret = 1;
            }
            else if (to_f)
            {
                expected.set_freg(config.flen, freg,
                                  nan_box(machine.get(vreg, config.sew, 0), config.sew, config.flen));
            }
            else if (config.vstart < config.vl)
            {
                expected.set(vreg, config.sew, 0, nan_unbox(machine.freg(config.flen, freg), config.sew, config.flen));
            }
            auto const actual =
                execute(machine, config,
                        [&](Call &c)
                        {
                            auto const v = static_cast<uint8_t>(vreg);
                            auto const f = static_cast<uint8_t>(freg);
                            return to_f ? vfmv_f_s(c.vf, c.fs, c.vtype, f, v, c.vstart, c.vlen, c.vl, c.flen)
                                        : vfmv_s_f(c.vf, c.fs, c.vtype, v, f, c.vstart, c.vlen, c.vl, c.flen);
                        });
            compare(to_f ? "vfmv_f_s" : "vfmv_s_f", config, "v" + std::to_string(vreg) + " f" + std::to_string(freg),
                    actual, expected, false);
        }
    }
}

// What a slide or gather reference sees
struct Operands
{
    Machine const &machine;
    Config const &config;
    unsigned vs2, vs1;
    u64 scalar; // the offset, index or value of x[rs1], f[rs1] or the immediate

    [[nodiscard]] auto element(u128 const j) const -> u64
    {
        return j < config.vlmax() ? machine.get(vs2, config.sew, static_cast<size_t>(j)) : 0;
    }
};

enum class Source
{
    Offset, // x[rs1] as an unsigned XLEN offset or index
    UImm,   // uimm
    Value,  // x[rs1] as a SEW operand
    Float,  // f[rs1], unboxed
    Vs1,    // vs1 indices of SEW bits
    Vs1E16, // vs1 indices of 16 bits
};

struct Permute
{
    char const *name;
    Source source;
    bool vd_may_be_vs2; // the slides down
    std::function<uint8_t(Call const &)> call;
    // vd[i] for an active element i in [vstart, vl), or nothing to keep it
    std::function<std::optional<u64>(Operands const &, size_t i)> ref;
};

void run_one(Permute const &instruction)
{
    bool const fp = instruction.source == Source::Float;
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        bool const illegal = fp && rng.chance(10);
        std::vector<W> widths{ W::Sew };
        if (instruction.source == Source::Vs1E16)
        {
            widths.push_back(W::E16);
        }
        auto config = random_config(fp ? fp_sews(illegal) : std::vector<unsigned>{ 8, 16, 32, 64 }, widths);
        config.flen = fp && config.sew > 32 ? 64 : config.flen;
        auto const sew = config.sew;
        unsigned const index_bits = instruction.source == Source::Vs1E16 ? 16 : sew;
        auto const groups =
            allocate_groups({ config.group(sew), config.group(sew), illegal ? 1 : config.group(index_bits) });
        unsigned const vd = instruction.vd_may_be_vs2 && rng.chance(20) ? groups[1] : groups[0];
        unsigned const vs2 = groups[1];
        unsigned const vs1 = groups[2];
        unsigned const rs1 = random_register();
        auto const imm = static_cast<uint8_t>(rng.below(32));

        Machine machine(config.vlen);
        machine.randomize();
        machine.random_mask();
        if (!illegal)
        {
            machine.fill(vs2, sew, config.vlmax(), fp);
            for (size_t i = 0; i < config.vlmax(); ++i)
            {
                // Indices: mostly in range
                machine.set(vs1, index_bits, i, rng.chance(80) ? rng.below(config.vlmax()) : rng.integer(index_bits));
            }
        }
        u64 scalar = 0;
        switch (instruction.source)
        {
        case Source::Offset:
            machine.set_xreg(config.xlen, rs1, random_offset(config));
            scalar = machine.xreg(config.xlen, rs1);
            break;
        case Source::UImm:
            scalar = imm;
            break;
        case Source::Value:
            machine.set_xreg(config.xlen, rs1, random_x(config));
            scalar = x_operand(machine, config, rs1);
            break;
        case Source::Float:
            if (!illegal)
            {
                if (rng.chance(85))
                {
                    machine.set_freg(config.flen, rs1, nan_box(rng.floating(sew), sew, config.flen));
                }
                scalar = nan_unbox(machine.freg(config.flen, rs1), sew, config.flen);
            }
            break;
        default:
            break;
        }

        Machine expected = machine;
        if (illegal)
        {
            expected.ret = 1;
        }
        else
        {
            Operands const operands{ machine, config, vs2, vs1, scalar };
            for (size_t i = config.vstart; i < config.vl; ++i)
            {
                if (config.masked && !machine.bit(0, i))
                {
                    continue;
                }
                if (auto const value = instruction.ref(operands, i))
                {
                    expected.set(vd, sew, i, low_bits(*value, sew));
                }
            }
        }

        auto const actual = execute(machine, config,
                                    [&](Call &c)
                                    {
                                        c.vd = static_cast<uint8_t>(vd);
                                        c.vs2 = static_cast<uint8_t>(vs2);
                                        c.vs1 = static_cast<uint8_t>(vs1);
                                        c.rs1 = static_cast<uint8_t>(rs1);
                                        c.imm = imm;
                                        return instruction.call(c);
                                    });
        char detail[64];
        std::snprintf(detail, sizeof detail, "vd=v%u vs2=v%u vs1=v%u rs1=%u imm=%u scalar=0x%llx", vd, vs2, vs1, rs1,
                      imm, static_cast<unsigned long long>(scalar));
        compare(instruction.name, config, detail, actual, expected, false);
    }
}

// 16.3. Slides, 16.4. register gather
void test_slides_gathers()
{
    auto const up = [](Operands const &o, size_t const i) -> std::optional<u64>
    {
        if (i < o.scalar)
        {
            return std::nullopt;
        }
        return o.element(i - o.scalar);
    };
    auto const down = [](Operands const &o, size_t const i) -> std::optional<u64>
    { return o.element(u128{ i } + o.scalar); };
    auto const up1 = [](Operands const &o, size_t const i) -> std::optional<u64>
    { return i == 0 ? o.scalar : o.element(i - 1); };
    auto const down1 = [](Operands const &o, size_t const i) -> std::optional<u64>
    { return i + 1 == o.config.vl ? o.scalar : o.element(i + 1); };
    auto const gather_scalar = [](Operands const &o, size_t) -> std::optional<u64> { return o.element(o.scalar); };
    auto const gather = [](Operands const &o, size_t const i) -> std::optional<u64>
    { return o.element(o.machine.get(o.vs1, o.config.sew, i)); };
    auto const gather16 = [](Operands const &o, size_t const i) -> std::optional<u64>
    { return o.element(o.machine.get(o.vs1, 16, i)); };

    // clang-format off
    std::vector<Permute> const instructions{
        { "vslideup_vx", Source::Offset, false,
          SV_CALL(vslideup_vx(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen)), up },
        { "vslideup_vi", Source::UImm, false,
          SV_CALL(vslideup_vi(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl)), up },
        { "vslidedown_vx", Source::Offset, true,
          SV_CALL(vslidedown_vx(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen)), down },
        { "vslidedown_vi", Source::UImm, true,
          SV_CALL(vslidedown_vi(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl)), down },
        { "vslide1up_vx", Source::Value, false,
          SV_CALL(vslide1up_vx(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen)), up1 },
        { "vslide1down_vx", Source::Value, true,
          SV_CALL(vslide1down_vx(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen)), down1 },
        { "vfslide1up_vf", Source::Float, false,
          SV_CALL(vfslide1up_vf(c.vf, c.fs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.flen)), up1 },
        { "vfslide1down_vf", Source::Float, true,
          SV_CALL(vfslide1down_vf(c.vf, c.fs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.flen)), down1 },
        { "vrgather_vv", Source::Vs1, false,
          SV_CALL(vrgather_vv(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl)), gather },
        { "vrgatherei16_vv", Source::Vs1E16, false,
          SV_CALL(vrgatherei16_vv(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl)), gather16 },
        { "vrgather_vx", Source::Offset, false,
          SV_CALL(vrgather_vx(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen)), gather_scalar },
        { "vrgather_vi", Source::UImm, false,
          SV_CALL(vrgather_vi(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl)), gather_scalar },
    };
    // clang-format on
    for (auto const &instruction : instructions)
    {
        run_one(instruction);
    }
}

// 16.5. vcompress.vm: the elements of vs2 whose vs1 bit is set (below vl), packed to the start of vd
void test_compress()
{
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        auto const config = random_config({ 8, 16, 32, 64 }, { W::Sew }, true);
        auto const groups = allocate_groups({ config.group(config.sew), config.group(config.sew), 1 });
        unsigned const vd = groups[0];
        unsigned const vs2 = groups[1];
        unsigned const vs1 = groups[2];
        Machine machine(config.vlen);
        machine.randomize();
        Machine expected = machine;
        size_t k = 0;
        for (size_t i = 0; i < config.vl; ++i)
        {
            if (machine.bit(vs1, i))
            {
                expected.set(vd, config.sew, k++, machine.get(vs2, config.sew, i));
            }
        }
        auto const actual =
            execute(machine, config,
                    [&](Call &c)
                    {
                        return vcompress_vm(c.vf, c.vtype, static_cast<uint8_t>(vd), static_cast<uint8_t>(vs1),
                                            static_cast<uint8_t>(vs2), c.vstart, c.vlen, c.vl);
                    });
        char detail[48];
        std::snprintf(detail, sizeof detail, "vd=v%u vs2=v%u vs1=v%u", vd, vs2, vs1);
        compare("vcompress_vm", config, detail, actual, expected, false);
    }
}

// 16.6. vmv<nr>r.v: NREG registers, elements vstart to NREG * VLEN / SEW, vd may be vs2
void test_whole_register_move()
{
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        auto config = random_config({ 8, 16, 32, 64 }, { W::Sew });
        unsigned const nreg = 1U << rng.below(4);
        unsigned const evl = nreg * config.vlen / config.sew;
        config.vstart = rng.chance(70) ? 0 : static_cast<uint32_t>(rng.below(evl + 2));
        auto const groups = allocate_groups({ nreg, nreg });
        unsigned const vd = groups[0];
        unsigned const vs2 = rng.chance(20) ? vd : groups[1];
        Machine machine(config.vlen);
        machine.randomize();
        Machine expected = machine;
        for (size_t i = config.vstart; i < evl; ++i)
        {
            expected.set(vd, config.sew, i, machine.get(vs2, config.sew, i));
        }
        auto const actual =
            execute(machine, config,
                    [&](Call &c)
                    {
                        return vmvr_v(c.vf, c.vtype, static_cast<uint8_t>(vd), static_cast<uint8_t>(vs2),
                                      static_cast<uint8_t>(nreg - 1), c.vstart, c.vlen, c.vl);
                    });
        char detail[48];
        std::snprintf(detail, sizeof detail, "vmv%ur vd=v%u vs2=v%u", nreg, vd, vs2);
        compare("vmvr_v", config, detail, actual, expected, false);
    }
}

} // namespace

void test_permutation()
{
    test_scalar_moves();
    test_slides_gathers();
    test_compress();
    test_whole_register_move();
}
