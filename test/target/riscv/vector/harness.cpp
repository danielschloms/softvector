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
/// \file harness.cpp
/// \brief The test harness and the test driver: softvector-test [--seed N] [--iterations N] [suite ...]
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string_view>

namespace svtest
{

Random rng;
Result result;
unsigned iterations = 1000;

auto Random::integer(unsigned const n) -> u64
{
    u64 const ones = low_bits(~u64{ 0 }, n);
    u64 const signed_max = ones >> 1U;
    switch (below(13))
    {
    case 0:
        return 0;
    case 1:
        return 1;
    case 2:
        return ones;
    case 3:
        return ones - 1;
    case 4:
        return signed_max;
    case 5:
        return signed_max - 1;
    case 6:
        return signed_max + 1; // the signed minimum
    case 7:
        return signed_max + 2;
    case 8:
        return u64{ 1 } << below(n);
    case 9:
        return low_bits(~below(4), n); // -1 to -4
    case 10:
        return below(16);
    default:
        return low_bits(next(), n);
    }
}

auto Random::floating(unsigned const n) -> u64
{
    unsigned const exponent_bits = n == 16 ? 5 : n == 32 ? 8 : 11;
    unsigned const mantissa_bits = n - 1 - exponent_bits;
    u64 const exponent_ones = low_bits(~u64{ 0 }, exponent_bits);
    u64 const bias = exponent_ones >> 1U;
    u64 const mantissa_msb = u64{ 1 } << (mantissa_bits - 1);
    auto const number = [&](u64 const exponent, u64 const mantissa)
    { return (exponent << mantissa_bits) | low_bits(mantissa, mantissa_bits); };
    u64 const sign = static_cast<u64>(chance(50)) << (n - 1);
    switch (below(15))
    {
    case 0:
        return sign;
    case 1:
        return sign | number(exponent_ones, 0); // infinity
    case 2:
        return sign | number(exponent_ones, mantissa_msb | below(4)); // quiet NaN
    case 3:
        return sign | number(exponent_ones, 1 + below(mantissa_msb - 1)); // signaling NaN
    case 4:
        return sign | 1; // smallest subnormal
    case 5:
        return sign | number(0, next()); // subnormal
    case 6:
        return sign | number(exponent_ones - 1, ~u64{ 0 }); // largest normal
    case 7:
        return sign | number(1, chance(50) ? 0 : next()); // smallest normals
    case 8:
        return sign | number(bias, 0); // 1
    case 9:
    case 10:
    {
        // An integer value near 2^k (also a half), for the conversions to integers
        u64 const k = below(std::min<u64>(70, exponent_ones - bias));
        u64 const mantissa =
            chance(50) ? next() << (mantissa_bits - std::min<u64>(k + 1, mantissa_bits)) : (chance(50) ? 0 : ~u64{ 0 });
        return sign | number(bias + k, mantissa);
    }
    case 11:
        return sign | number(bias - 5 + below(10), next()); // near 1
    default:
        return low_bits(next(), n);
    }
}

auto Machine::get(unsigned const reg, unsigned const width, size_t const i) const -> u64
{
    size_t const offset = (reg * vlenb()) + (i * width / 8);
    if (offset + (width / 8) > v.size())
    {
        std::fprintf(stderr, "test bug: element %zu of v%u (%u bits) is outside of the register field\n", i, reg,
                     width);
        std::abort();
    }
    u64 value = 0;
    std::memcpy(&value, &v[offset], width / 8);
    return value;
}

void Machine::set(unsigned const reg, unsigned const width, size_t const i, u64 const value)
{
    size_t const offset = (reg * vlenb()) + (i * width / 8);
    if (offset + (width / 8) > v.size())
    {
        std::fprintf(stderr, "test bug: element %zu of v%u (%u bits) is outside of the register field\n", i, reg,
                     width);
        std::abort();
    }
    std::memcpy(&v[offset], &value, width / 8);
}

auto Machine::bit(unsigned const reg, size_t const i) const -> bool
{
    return ((v.at((reg * vlenb()) + (i / 8)) >> (i % 8)) & 1U) != 0;
}

void Machine::set_bit(unsigned const reg, size_t const i, bool const value)
{
    auto &byte = v.at((reg * vlenb()) + (i / 8));
    byte = static_cast<uint8_t>((byte & ~(1U << (i % 8))) | (static_cast<unsigned>(value) << (i % 8)));
}

auto Machine::xreg(unsigned const xlen, unsigned const r) const -> u64
{
    u64 value = 0;
    std::memcpy(&value, &x.at(r * xlen / 8), xlen / 8);
    return value;
}

void Machine::set_xreg(unsigned const xlen, unsigned const r, u64 const value)
{
    std::memcpy(&x.at(r * xlen / 8), &value, xlen / 8);
}

auto Machine::freg(unsigned const flen, unsigned const r) const -> u64
{
    u64 value = 0;
    std::memcpy(&value, &f.at(r * flen / 8), flen / 8);
    return value;
}

void Machine::set_freg(unsigned const flen, unsigned const r, u64 const value)
{
    std::memcpy(&f.at(r * flen / 8), &value, flen / 8);
}

void Machine::randomize()
{
    for (auto &byte : v)
    {
        byte = static_cast<uint8_t>(rng.next());
    }
    for (auto &byte : x)
    {
        byte = static_cast<uint8_t>(rng.next());
    }
    for (auto &byte : f)
    {
        byte = static_cast<uint8_t>(rng.next());
    }
    ret = 0;
    flags = 0;
}

void Machine::fill(unsigned const reg, unsigned const width, size_t const count, bool const fp)
{
    for (size_t i = 0; i < count; ++i)
    {
        set(reg, width, i, fp && rng.chance(70) ? rng.floating(width) : rng.integer(width));
    }
}

void Machine::random_mask()
{
    auto const pattern = rng.below(100);
    for (unsigned i = 0; i < vlenb(); ++i)
    {
        uint8_t byte = 0;
        if (pattern < 25)
        {
            byte = 0xff;
        }
        else if (pattern < 35)
        {
            byte = 0;
        }
        else if (pattern < 45)
        {
            byte = 0x55;
        }
        else
        {
            byte = static_cast<uint8_t>(rng.next());
        }
        v.at(i) = byte;
    }
}

auto Config::vtype() const -> uint16_t
{
    auto const vsew = static_cast<unsigned>(std::countr_zero(sew / 8));
    auto const vlmul = static_cast<unsigned>(lmul_log2 >= 0 ? lmul_log2 : 8 + lmul_log2);
    return static_cast<uint16_t>((vsew << 3U) | vlmul);
}

auto Config::vlmax() const -> uint32_t
{
    return lmul_log2 >= 0 ? (vlen << lmul_log2) / sew : (vlen >> -lmul_log2) / sew;
}

auto Config::group(unsigned const width) const -> unsigned
{
    if (width == 1)
    {
        return 1;
    }
    int const emul_log2 = lmul_log2 + std::countr_zero(width) - std::countr_zero(sew);
    if (emul_log2 < -3 || emul_log2 > 3)
    {
        return 0;
    }
    return emul_log2 <= 0 ? 1 : 1U << static_cast<unsigned>(emul_log2);
}

auto Config::describe() const -> std::string
{
    char text[160];
    std::snprintf(text, sizeof text, "e%u %s%u VLEN=%u vl=%u vstart=%u%s xlen=%u flen=%u rm=%u", sew,
                  lmul_log2 >= 0 ? "m" : "mf", lmul_log2 >= 0 ? 1U << lmul_log2 : 1U << -lmul_log2, vlen, vl, vstart,
                  masked ? " masked" : "", xlen, flen, rm);
    return text;
}

auto width_bits(W const w, unsigned const sew) -> unsigned
{
    switch (w)
    {
    case W::Sew:
        return sew;
    case W::Wide:
        return 2 * sew;
    case W::Half:
        return sew / 2;
    case W::Quarter:
        return sew / 4;
    case W::Eighth:
        return sew / 8;
    case W::E16:
        return 16;
    case W::Mask:
        return 1;
    case W::None:
        break;
    }
    return 0;
}

auto random_config(std::vector<unsigned> const &sews, std::vector<W> const &widths, bool const zero_vstart) -> Config
{
    constexpr std::array<unsigned, 8> vlens{ 64, 128, 128, 128, 256, 256, 512, 1024 };
    Config config;
    for (;;)
    {
        config.sew = sews.at(rng.below(sews.size()));
        config.vlen = rng.pick(vlens);
        config.lmul_log2 = static_cast<int>(rng.below(7)) - 3;
        bool valid = config.vlmax() >= 1;
        for (auto const w : widths)
        {
            auto const bits = width_bits(w, config.sew);
            valid = valid && (w == W::None || w == W::Mask || (bits >= 8 && config.group(bits) != 0));
        }
        if (valid)
        {
            break;
        }
    }
    auto const vlmax = config.vlmax();
    auto const vl_choice = rng.below(100);
    config.vl = vl_choice < 5 ? 0 : vl_choice < 35 ? vlmax : 1 + static_cast<uint32_t>(rng.below(vlmax));
    auto const vstart_choice = rng.below(100);
    if (zero_vstart || vstart_choice < 70)
    {
        config.vstart = 0;
    }
    else if (vstart_choice < 90)
    {
        config.vstart = static_cast<uint32_t>(rng.below(config.vl + 1));
    }
    else
    {
        config.vstart = config.vl + static_cast<uint32_t>(rng.below(vlmax - config.vl + 1));
    }
    config.masked = rng.chance(50);
    config.xlen = rng.chance(50) ? 32 : 64;
    config.flen = config.sew <= 32 && rng.chance(30) ? 32 : 64;
    config.rm = static_cast<uint8_t>(rng.below(5));
    return config;
}

auto make_call(Machine &machine, Config const &config) -> Call
{
    return Call{
        .vf = machine.v.data(),
        .xs = machine.x.data(),
        .fs = machine.f.data(),
        .vtype = config.vtype(),
        .mbit = static_cast<uint8_t>(config.masked ? 0 : 1),
        .vd = 0,
        .vs1 = 0,
        .vs2 = 0,
        .rs1 = 0,
        .imm = 0,
        .vstart = static_cast<uint16_t>(config.vstart),
        .vlen = config.vlen,
        .vl = config.vl,
        .xlen = static_cast<uint8_t>(config.xlen),
        .flen = static_cast<uint8_t>(config.flen),
        .rm = config.rm,
    };
}

auto allocate_groups(std::vector<unsigned> const &sizes) -> std::vector<unsigned>
{
    std::vector<unsigned> starts;
    std::array<bool, n_registers> used{};
    used[0] = true;
    for (auto const size : sizes)
    {
        std::vector<unsigned> free;
        for (unsigned start = 0; start + size <= n_registers; start += size)
        {
            if (std::none_of(used.begin() + start, used.begin() + start + size, [](bool u) { return u; }))
            {
                free.push_back(start);
            }
        }
        if (free.empty())
        {
            std::fprintf(stderr, "test bug: no free register group\n");
            std::abort();
        }
        auto const start = free.at(rng.below(free.size()));
        std::fill(used.begin() + start, used.begin() + start + size, true);
        starts.push_back(start);
    }
    return starts;
}

namespace
{

std::map<std::string, unsigned> printed;

} // namespace

auto check(std::string const &name, bool const ok, std::string const &detail) -> bool
{
    ++result.checks;
    if (!ok)
    {
        ++result.failures;
        if (++printed[name] <= 3)
        {
            std::printf("FAIL %s: %s\n", name.c_str(), detail.c_str());
        }
    }
    return ok;
}

auto compare(std::string const &name, Config const &config, std::string const &detail, Machine const &actual,
             Machine const &expected, bool const check_flags) -> bool
{
    ++result.checks;

    char difference[200] = "";
    if (actual.ret != expected.ret)
    {
        std::snprintf(difference, sizeof difference, "returned %u, expected %u", actual.ret, expected.ret);
    }
    else if (check_flags && actual.flags != expected.flags)
    {
        std::snprintf(difference, sizeof difference, "exception flags 0x%02x, expected 0x%02x", actual.flags,
                      expected.flags);
    }
    else if (actual.v != expected.v)
    {
        size_t byte = 0;
        while (actual.v[byte] == expected.v[byte])
        {
            ++byte;
        }
        unsigned const element_bytes = std::min(config.sew / 8, 8U);
        unsigned const reg = byte / actual.vlenb();
        size_t const element = (byte % actual.vlenb()) / element_bytes;
        std::snprintf(difference, sizeof difference, "v%u element %zu (e%u): 0x%llx, expected 0x%llx", reg, element,
                      element_bytes * 8, static_cast<unsigned long long>(actual.get(reg, element_bytes * 8, element)),
                      static_cast<unsigned long long>(expected.get(reg, element_bytes * 8, element)));
    }
    else if (actual.x != expected.x)
    {
        size_t byte = 0;
        while (actual.x.at(byte) == expected.x.at(byte))
        {
            ++byte;
        }
        unsigned const reg = byte / (config.xlen / 8);
        std::snprintf(difference, sizeof difference, "x%u: 0x%llx, expected 0x%llx", reg,
                      static_cast<unsigned long long>(actual.xreg(config.xlen, reg)),
                      static_cast<unsigned long long>(expected.xreg(config.xlen, reg)));
    }
    else if (actual.f != expected.f)
    {
        size_t byte = 0;
        while (actual.f.at(byte) == expected.f.at(byte))
        {
            ++byte;
        }
        unsigned const reg = byte / (config.flen / 8);
        std::snprintf(difference, sizeof difference, "f%u: 0x%llx, expected 0x%llx", reg,
                      static_cast<unsigned long long>(actual.freg(config.flen, reg)),
                      static_cast<unsigned long long>(expected.freg(config.flen, reg)));
    }
    else
    {
        return true;
    }

    ++result.failures;
    if (++printed[name] <= 3)
    {
        std::printf("FAIL %s: %s [%s]: %s\n", name.c_str(), config.describe().c_str(), detail.c_str(), difference);
    }
    return false;
}

namespace
{

// The floating-point instructions need SEWs with a format for all their operands (16, 32, 64), the others widths of
// 8 to 64 bits
auto legal(Elementwise const &instruction, unsigned const sew) -> bool
{
    bool legal = true;
    for (auto const w : { instruction.vd, instruction.vs2, instruction.vs1 })
    {
        if (w == W::None || w == W::Mask)
        {
            continue;
        }
        auto const bits = width_bits(w, sew);
        legal = legal && (instruction.kind == Kind::FloatingPoint ? (bits == 16 || bits == 32 || bits == 64)
                                                                  : (bits >= 8 && bits <= 64));
    }
    return legal;
}

void run_one(Elementwise const &instruction)
{
    bool const fp = instruction.kind == Kind::FloatingPoint;
    std::vector<unsigned> legal_sews;
    std::vector<unsigned> illegal_sews;
    for (unsigned const sew : { 8U, 16U, 32U, 64U })
    {
        (legal(instruction, sew) ? legal_sews : illegal_sews).push_back(sew);
    }
    bool const vector_source = instruction.src == Src::Vector;

    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        // A floating-point instruction at a SEW without a format must return 1 and change nothing
        bool const illegal = fp && !illegal_sews.empty() && rng.chance(10);
        std::vector<W> widths{ instruction.vd, instruction.vs2 };
        if (vector_source)
        {
            widths.push_back(instruction.vs1);
        }
        auto config = random_config(illegal ? illegal_sews : legal_sews, illegal ? std::vector<W>{} : widths);
        if (instruction.kind == Kind::FixedPoint)
        {
            config.rm %= 4;
        }
        if (instruction.v0 == V0::Always || instruction.v0 == V0::Unmasked)
        {
            config.masked = false;
        }
        auto const sew = config.sew;
        auto const vd_bits = width_bits(instruction.vd, sew);
        auto const vs2_bits = width_bits(instruction.vs2, sew);
        auto const vs1_bits = width_bits(instruction.vs1, sew);

        // Registers: distinct groups, sometimes vd = vs2 or vd = vs1 if they have the same width
        std::vector<unsigned> sizes{ illegal ? 1 : config.group(vd_bits) };
        sizes.push_back(instruction.vs2 == W::None || illegal ? 1 : config.group(vs2_bits));
        sizes.push_back(!vector_source || illegal ? 1 : config.group(vs1_bits));
        auto const groups = allocate_groups(sizes);
        unsigned vd = groups[0];
        unsigned const vs2 = groups[1];
        unsigned vs1 = groups[2];
        if (!illegal && instruction.vd != W::Mask)
        {
            if (instruction.vs2 == instruction.vd && rng.chance(15))
            {
                vd = vs2;
            }
            else if (vector_source && instruction.vs1 == instruction.vd && rng.chance(15))
            {
                vd = vs1;
            }
        }
        if (vector_source && instruction.vs1 == instruction.vs2 && rng.chance(10))
        {
            vs1 = vs2;
        }

        Machine machine(config.vlen);
        machine.randomize();
        auto const vlmax = config.vlmax();
        if (!illegal)
        {
            if (instruction.vd != W::Mask)
            {
                machine.fill(vd, vd_bits, vlmax, fp);
            }
            if (instruction.vs2 != W::None)
            {
                machine.fill(vs2, vs2_bits, vlmax, fp);
            }
            if (vector_source)
            {
                machine.fill(vs1, vs1_bits, vlmax, fp);
            }
        }
        if (instruction.v0 != V0::Unmasked)
        {
            machine.random_mask();
        }
        unsigned const rs1 = 1 + rng.below(n_registers - 1);
        auto const imm = static_cast<uint8_t>(rng.below(32));
        if (instruction.src == Src::Scalar)
        {
            machine.set_xreg(config.xlen, rs1,
                             rng.chance(50) ? rng.integer(config.xlen)
                                            : static_cast<u64>(sign_extend(rng.integer(sew), sew)));
        }
        if (instruction.src == Src::Float && !illegal)
        {
            u64 const value = rng.chance(85) ? nan_box(rng.floating(sew), sew, config.flen) : rng.next();
            machine.set_freg(config.flen, rs1, value);
        }

        // Expected state
        Machine expected = machine;
        if (illegal)
        {
            expected.ret = 1;
            expected.flags = 0x5a;
        }
        else
        {
            u64 scalar = 0;
            switch (instruction.src)
            {
            case Src::Scalar:
                scalar = low_bits(static_cast<u64>(sign_extend(machine.xreg(config.xlen, rs1), config.xlen)), vs1_bits);
                break;
            case Src::Imm:
                scalar = low_bits(static_cast<u64>(sign_extend(imm, 5)), vs1_bits);
                break;
            case Src::UImm:
                scalar = imm;
                break;
            case Src::Float:
                scalar = nan_unbox(machine.freg(config.flen, rs1), sew, config.flen);
                break;
            default:
                break;
            }
            softfloat_exceptionFlags = 0;
            softfloat_roundingMode = config.rm;
            Ctx ctx{ .sew = sew, .rm = config.rm, .carry = false, .vxsat = false };
            for (size_t i = config.vstart; i < config.vl; ++i)
            {
                bool const v0_bit = machine.bit(0, i);
                if (instruction.v0 == V0::Mask && config.masked && !v0_bit)
                {
                    continue;
                }
                ctx.carry =
                    (instruction.v0 == V0::Data && config.masked) || instruction.v0 == V0::Always ? v0_bit : false;
                u64 const a = instruction.vs2 == W::None ? 0 : machine.get(vs2, vs2_bits, i);
                u64 const b = vector_source ? machine.get(vs1, vs1_bits, i) : scalar;
                if (instruction.vd == W::Mask)
                {
                    expected.set_bit(vd, i, (instruction.ref(ctx, a, b, 0) & 1U) != 0);
                }
                else
                {
                    u64 const old = machine.get(vd, vd_bits, i);
                    expected.set(vd, vd_bits, i, low_bits(instruction.ref(ctx, a, b, old), vd_bits));
                }
            }
            expected.ret = instruction.kind == Kind::FixedPoint ? static_cast<uint8_t>(ctx.vxsat) : 0;
            expected.flags = fp ? static_cast<uint8_t>(softfloat_exceptionFlags) : 0;
        }

        // Actual state
        Machine actual = machine;
        auto call = make_call(actual, config);
        call.vd = static_cast<uint8_t>(vd);
        call.vs2 = static_cast<uint8_t>(vs2);
        call.vs1 = static_cast<uint8_t>(vs1);
        call.rs1 = static_cast<uint8_t>(rs1);
        call.imm = imm;
        softfloat_exceptionFlags = illegal ? 0x5a : 0;
        softfloat_roundingMode = 0;
        actual.ret = instruction.call(call);
        actual.flags = fp ? static_cast<uint8_t>(softfloat_exceptionFlags) : 0;

        char detail[80];
        std::snprintf(detail, sizeof detail, "vd=v%u vs2=v%u %s%u", vd, vs2,
                      vector_source                    ? "vs1=v"
                      : instruction.src == Src::Float  ? "rs1=f"
                      : instruction.src == Src::None   ? "-"
                      : instruction.src == Src::Scalar ? "rs1=x"
                                                       : "imm=",
                      vector_source                                                 ? vs1
                      : instruction.src == Src::Imm || instruction.src == Src::UImm ? imm
                                                                                    : rs1);
        compare(instruction.name, config, detail, actual, expected, fp);
    }
}

} // namespace

void run(std::vector<Elementwise> const &instructions)
{
    for (auto const &instruction : instructions)
    {
        run_one(instruction);
    }
}

} // namespace svtest

// --- Driver ---

void test_vtype();
void test_integer();
void test_fixed_point();
void test_floating_point();
void test_reduction();
void test_mask();
void test_permutation();
void test_load_store();

namespace
{

struct Suite
{
    char const *name;
    void (*run)();
};

constexpr std::array<Suite, 8> suites{ {
    { "vtype", test_vtype },
    { "integer", test_integer },
    { "fixed_point", test_fixed_point },
    { "floating_point", test_floating_point },
    { "reduction", test_reduction },
    { "mask", test_mask },
    { "permutation", test_permutation },
    { "load_store", test_load_store },
} };

} // namespace

auto main(int argc, char **argv) -> int
{
    // Line buffered, so a crash does not lose the failures reported before it
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    unsigned long long seed = 1;
    std::vector<std::string_view> selected;
    for (int i = 1; i < argc; ++i)
    {
        std::string_view const arg = argv[i];
        if ((arg == "--seed" || arg == "--iterations") && i + 1 < argc)
        {
            auto const value = std::strtoull(argv[++i], nullptr, 0);
            if (arg == "--seed")
            {
                seed = value;
            }
            else
            {
                svtest::iterations = static_cast<unsigned>(value);
            }
        }
        else
        {
            selected.push_back(arg);
        }
    }

    unsigned failures = 0;
    for (size_t i = 0; i < suites.size(); ++i)
    {
        auto const &suite = suites.at(i);
        if (!selected.empty() && std::find(selected.begin(), selected.end(), suite.name) == selected.end())
        {
            continue;
        }
        svtest::rng.seed(seed + i);
        svtest::result = {};
        suite.run();
        std::printf("%-15s %8u checks, %u failed\n", suite.name, svtest::result.checks, svtest::result.failures);
        failures += svtest::result.failures;
    }
    if (failures != 0)
    {
        std::printf("%u failed (seed %llu)\n", failures, seed);
    }
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
