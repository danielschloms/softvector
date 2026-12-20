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
/// \file reduction.cpp
/// \brief 14. Vector Reduction Operations: vd[0] = fold of vs1[0] and the active elements of vs2 in [0, vl). The
/// unordered floating-point sums are checked in element order, the order softvector uses.
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

#include <cstdio>

using namespace svtest;

namespace
{

// acc = fold(acc, element): acc has the width of the accumulator, element is SEW
using Fold = u64 (*)(Ctx &, u64 acc, u64 element);

struct Reduction
{
    char const *name;
    bool fp;
    bool widening;
    std::function<uint8_t(Call const &)> call;
    Fold fold;
};

#define FOLD(expr)                                                                       \
    []([[maybe_unused]] Ctx &c, [[maybe_unused]] u64 acc, [[maybe_unused]] u64 e) -> u64 \
    { return static_cast<u64>(expr); }

#define FP_FOLD(expr)                                            \
    []([[maybe_unused]] Ctx &c, u64 acc_bits, u64 e_bits) -> u64 \
    { return with_format(c.sew, [&]<typename F>(F) { return bits((expr)(as<F>(acc_bits), as<F>(e_bits))); }); }

#define FP_WIDENING_FOLD(expr)                                                                             \
    []([[maybe_unused]] Ctx &c, u64 acc_bits, u64 e_bits) -> u64                                           \
    {                                                                                                      \
        return with_narrow_format(c.sew, [&]<typename F>(F)                                                \
                                  { return bits((expr)(as<Wider<F>>(acc_bits), widen(as<F>(e_bits)))); }); \
    }

#define RED(f) SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl))
#define FRED(f) SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl, c.rm))

void run_one(Reduction const &reduction)
{
    std::vector<unsigned> legal;
    std::vector<unsigned> illegal;
    for (unsigned const sew : { 8U, 16U, 32U, 64U })
    {
        bool const ok = reduction.fp ? (sew >= 16 && (reduction.widening ? sew <= 32 : true))
                                     : (reduction.widening ? sew <= 32 : true);
        (ok ? legal : illegal).push_back(sew);
    }
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
    {
        bool const is_illegal = reduction.fp && rng.chance(10);
        auto config = random_config(is_illegal ? illegal : legal, { W::Sew }, true);
        auto const sew = config.sew;
        auto const acc_bits = reduction.widening ? 2 * sew : sew;
        auto const groups = allocate_groups({ config.group(sew), 1, 1 });
        auto const vs2 = groups[0];
        auto const vs1 = groups[1];
        auto const vd = rng.chance(20) ? vs1 : groups[2];

        Machine machine(config.vlen);
        machine.randomize();
        machine.random_mask();
        if (!is_illegal)
        {
            machine.fill(vs2, sew, config.vlmax(), reduction.fp);
            machine.fill(vs1, acc_bits, 1, reduction.fp);
        }

        Machine expected = machine;
        if (is_illegal)
        {
            expected.ret = 1;
        }
        else if (config.vl > 0)
        {
            softfloat_exceptionFlags = 0;
            softfloat_roundingMode = config.rm;
            Ctx ctx{ .sew = sew, .rm = config.rm, .carry = false, .vxsat = false };
            u64 acc = machine.get(vs1, acc_bits, 0);
            for (size_t i = 0; i < config.vl; ++i)
            {
                if (!config.masked || machine.bit(0, i))
                {
                    acc = low_bits(reduction.fold(ctx, acc, machine.get(vs2, sew, i)), acc_bits);
                }
            }
            expected.set(vd, acc_bits, 0, acc);
            expected.flags = reduction.fp ? static_cast<uint8_t>(softfloat_exceptionFlags) : 0;
        }

        auto const actual = execute(machine, config,
                                    [&](Call &call)
                                    {
                                        call.vd = static_cast<uint8_t>(vd);
                                        call.vs1 = static_cast<uint8_t>(vs1);
                                        call.vs2 = static_cast<uint8_t>(vs2);
                                        return reduction.call(call);
                                    });
        char detail[48];
        std::snprintf(detail, sizeof detail, "vd=v%u vs1=v%u vs2=v%u", vd, vs1, vs2);
        compare(reduction.name, config, detail, actual, expected, reduction.fp);
    }
}

} // namespace

void test_reduction()
{
    // clang-format off
    std::vector<Reduction> const reductions{
        // 14.1. Single-width integer
        { "vredsum_vs", false, false, RED(vredsum_vs), FOLD(acc + e) },
        { "vredmaxu_vs", false, false, RED(vredmaxu_vs), FOLD(acc > e ? acc : e) },
        { "vredmax_vs", false, false, RED(vredmax_vs), FOLD(sign_extend(acc, c.sew) > sign_extend(e, c.sew) ? acc : e) },
        { "vredminu_vs", false, false, RED(vredminu_vs), FOLD(acc < e ? acc : e) },
        { "vredmin_vs", false, false, RED(vredmin_vs), FOLD(sign_extend(acc, c.sew) < sign_extend(e, c.sew) ? acc : e) },
        { "vredand_vs", false, false, RED(vredand_vs), FOLD(acc & e) },
        { "vredor_vs", false, false, RED(vredor_vs), FOLD(acc | e) },
        { "vredxor_vs", false, false, RED(vredxor_vs), FOLD(acc ^ e) },
        // 14.2. Widening integer
        { "vwredsumu_vs", false, true, RED(vwredsumu_vs), FOLD(acc + e) },
        { "vwredsum_vs", false, true, RED(vwredsum_vs), FOLD(acc + static_cast<u64>(sign_extend(e, c.sew))) },
        // 14.3. Single-width floating point
        { "vfredosum_vs", true, false, FRED(vfredosum_vs), FP_FOLD([](auto a, auto b) { return add(a, b); }) },
        { "vfredusum_vs", true, false, FRED(vfredusum_vs), FP_FOLD([](auto a, auto b) { return add(a, b); }) },
        { "vfredmax_vs", true, false, FRED(vfredmax_vs), FP_FOLD([](auto a, auto b) { return max(a, b); }) },
        { "vfredmin_vs", true, false, FRED(vfredmin_vs), FP_FOLD([](auto a, auto b) { return min(a, b); }) },
        // 14.4. Widening floating point
        { "vfwredosum_vs", true, true, FRED(vfwredosum_vs), FP_WIDENING_FOLD([](auto a, auto b) { return add(a, b); }) },
        { "vfwredusum_vs", true, true, FRED(vfwredusum_vs), FP_WIDENING_FOLD([](auto a, auto b) { return add(a, b); }) },
    };
    // clang-format on
    for (auto const &reduction : reductions)
    {
        run_one(reduction);
    }
}
