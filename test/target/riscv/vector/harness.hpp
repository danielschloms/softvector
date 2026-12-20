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
/// \file harness.hpp
/// \brief Reference-model tests of the C interface: random configurations and operands, the state an entry point
/// changes, and the comparison of the state against the one a reference computes from the specification.
//////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "softvector.h"

#include "arithmetic/softfloat-include.hpp"

namespace svtest
{

using u64 = uint64_t;
using i64 = int64_t;
__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

constexpr unsigned n_registers = 32;

// The low n bits
inline constexpr auto low_bits(u64 const value, unsigned const n) -> u64
{
    return n >= 64 ? value : value & ((u64{ 1 } << n) - 1);
}

// The low n bits of value, sign extended
inline constexpr auto sign_extend(u64 const value, unsigned const n) -> i64
{
    if (n >= 64)
    {
        return static_cast<i64>(value);
    }
    auto const shift = 64 - n;
    return static_cast<i64>(value << shift) >> shift;
}

// Pseudo-random numbers, the same sequence for a seed
class Random
{
  public:
    void seed(u64 const value) { engine_.seed(value); }
    auto next() -> u64 { return engine_(); }
    // In [0, n), 0 if n is 0
    auto below(u64 const n) -> u64 { return n == 0 ? 0 : next() % n; }
    auto chance(unsigned const percent) -> bool { return below(100) < percent; }
    template <typename T, size_t N>
    auto pick(std::array<T, N> const &values) -> T
    {
        return values.at(below(N));
    }
    // An integer of n bits, often an edge case: 0, 1, the signed and unsigned maximum and minimum and their
    // neighbours, a power of two, a small negative number
    auto integer(unsigned n) -> u64;
    // The bits of a floating-point number of n bits (16, 32, 64), often a special value: zeros, infinities, NaNs,
    // subnormals, the largest and smallest normals, ones, or an integer value near a power of two
    auto floating(unsigned n) -> u64;

  private:
    std::mt19937_64 engine_;
};

extern Random rng;

// The state an entry point reads and writes: the vector register field, the x and f register fields (XLEN and FLEN
// bits per register), the return value and the softfloat exception flags
struct Machine
{
    explicit Machine(unsigned vlen) : vlen(vlen), v(n_registers * vlen / 8) {}

    [[nodiscard]] auto vlenb() const -> unsigned { return vlen / 8; }
    // Element i of width bits (8 to 64) in the register group from reg
    [[nodiscard]] auto get(unsigned reg, unsigned width, size_t i) const -> u64;
    void set(unsigned reg, unsigned width, size_t i, u64 value);
    // Bit i of the mask in reg
    [[nodiscard]] auto bit(unsigned reg, size_t i) const -> bool;
    void set_bit(unsigned reg, size_t i, bool value);
    [[nodiscard]] auto xreg(unsigned xlen, unsigned r) const -> u64;
    void set_xreg(unsigned xlen, unsigned r, u64 value);
    [[nodiscard]] auto freg(unsigned flen, unsigned r) const -> u64;
    void set_freg(unsigned flen, unsigned r, u64 value);

    // Random register contents, x and f registers
    void randomize();
    // Random values of width bits in the count elements from reg; floating-point values if fp
    void fill(unsigned reg, unsigned width, size_t count, bool fp);
    // A random mask in v0: all ones, all zeros, alternating or random bits
    void random_mask();

    unsigned vlen;
    std::vector<uint8_t> v;
    std::array<uint8_t, n_registers * 8> x{};
    std::array<uint8_t, n_registers * 8> f{};
    uint8_t ret = 0;
    uint8_t flags = 0;
};

// The configuration of an instruction
struct Config
{
    unsigned sew = 8;
    int lmul_log2 = 0;
    unsigned vlen = 128;
    uint32_t vl = 0;
    uint32_t vstart = 0;
    bool masked = false;
    unsigned xlen = 64;
    unsigned flen = 64;
    uint8_t rm = 0; // frm, or vxrm for fixed-point instructions

    [[nodiscard]] auto vtype() const -> uint16_t;
    [[nodiscard]] auto vlmax() const -> uint32_t;
    // Registers of a group of elements of width bits (1 for masks): max(1, EMUL), 0 if EMUL is not in [1/8, 8]
    [[nodiscard]] auto group(unsigned width) const -> unsigned;
    [[nodiscard]] auto describe() const -> std::string;
};

// Operand width as a multiple of SEW
enum class W
{
    None,
    Sew,
    Wide,    // 2 * SEW
    Half,    // SEW / 2
    Quarter, // SEW / 4
    Eighth,  // SEW / 8
    E16,     // 16 bits (the indices of vrgatherei16)
    Mask,    // one bit per element
};

auto width_bits(W w, unsigned sew) -> unsigned;

// A random configuration with a SEW of sews and an LMUL for which every operand width of widths has an EMUL in
// [1/8, 8]; random VLEN, vl, vstart (0 if zero_vstart), masking, XLEN, FLEN (>= SEW) and rounding mode (0 to 4)
auto random_config(std::vector<unsigned> const &sews, std::vector<W> const &widths, bool zero_vstart = false) -> Config;

// The arguments of an entry point
struct Call
{
    void *vf;
    void *xs;
    void *fs;
    uint16_t vtype;
    uint8_t mbit; // 1: unmasked
    uint8_t vd, vs1, vs2, rs1, imm;
    uint16_t vstart;
    uint32_t vlen, vl;
    uint8_t xlen, flen, rm;
};

auto make_call(Machine &machine, Config const &config) -> Call;

// Distinct register groups of the given sizes that do not contain v0, aligned to their size
auto allocate_groups(std::vector<unsigned> const &sizes) -> std::vector<unsigned>;

// Results
struct Result
{
    unsigned checks = 0;
    unsigned failures = 0;
};

// Compares the state after the entry point (actual) with the expected one. On a difference, prints the instruction,
// the configuration and the first difference, and counts a failure.
auto compare(std::string const &name, Config const &config, std::string const &detail, Machine const &actual,
             Machine const &expected, bool check_flags) -> bool;

// Counts a check; prints the instruction and detail (at most 3 times per instruction) and counts a failure if !ok
auto check(std::string const &name, bool ok, std::string const &detail) -> bool;

// The state after fn(call) on a copy of machine, with the arguments of config: fn sets the registers of the call and
// calls the entry point. The exception flags are cleared before.
template <typename Fn>
auto execute(Machine const &machine, Config const &config, Fn &&fn) -> Machine
{
    Machine actual = machine;
    auto call = make_call(actual, config);
    softfloat_exceptionFlags = 0;
    softfloat_roundingMode = 0;
    actual.ret = fn(call);
    actual.flags = static_cast<uint8_t>(softfloat_exceptionFlags);
    return actual;
}

// The current test's results
extern Result result;
extern unsigned iterations;

// --- Elementwise instructions ---

// The second source: a vector (vs1), x[rs1], a 5 bit immediate (sign or zero extended), f[rs1], or none
enum class Src
{
    None,
    Vector,
    Scalar,
    Imm,
    UImm,
    Float,
};

enum class Kind
{
    Integer,       // returns 0
    FixedPoint,    // returns vxsat; rm is vxrm
    FloatingPoint, // returns 1 for a SEW without a floating-point format; rm is frm; exception flags
};

// How v0 is used
enum class V0
{
    Mask,     // vm = 0: masked
    Data,     // vm = 0: v0 is the carry/borrow in (vmadc, vmsbc), all elements are active
    Always,   // no vm: v0 is the carry, borrow or merge selector (vadc, vsbc, vmerge)
    Unmasked, // no vm, unmasked (vmv.v.*)
};

// What the reference sees for an element
struct Ctx
{
    unsigned sew;
    uint8_t rm;
    bool carry; // the v0 bit, if v0 is data
    bool vxsat; // set by saturating fixed-point references
};

// vd[i] = ref(vs2[i], src[i], vd[i]): the operands are the raw bits of their width, src as the specification gives
// the scalar or immediate at its width; the result is truncated to the width of vd (one bit for a mask)
using Ref = std::function<u64(Ctx &, u64 vs2, u64 src, u64 vd)>;

struct Elementwise
{
    char const *name;
    Src src;
    V0 v0;
    Kind kind;
    std::function<uint8_t(Call const &)> call;
    W vd, vs2, vs1;
    Ref ref;
};

void run(std::vector<Elementwise> const &instructions);

// clang-format off
// The entry point, the kind of its second source, its use of v0 and its kind, by its parameter list (softvector.h)
#define SV_CALL(...) [](Call const &c) -> uint8_t { return __VA_ARGS__; }
#define SV_VV(f) #f, Src::Vector, V0::Mask, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl))
#define SV_VX(f) #f, Src::Scalar, V0::Mask, Kind::Integer, SV_CALL(f(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen))
#define SV_VI(f) #f, Src::Imm, V0::Mask, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl))
#define SV_VUI(f) #f, Src::UImm, V0::Mask, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl))
// vmadc, vmsbc: vm = 0 is the carry/borrow in
#define SV_VV_CARRY(f) #f, Src::Vector, V0::Data, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl))
#define SV_VX_CARRY(f) #f, Src::Scalar, V0::Data, Kind::Integer, SV_CALL(f(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen))
#define SV_VI_CARRY(f) #f, Src::Imm, V0::Data, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl))
// vadc, vsbc, vmerge: v0 is always data
#define SV_VVM(f) #f, Src::Vector, V0::Always, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl))
#define SV_VXM(f) #f, Src::Scalar, V0::Always, Kind::Integer, SV_CALL(f(c.vf, c.xs, c.vtype, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen))
#define SV_VIM(f) #f, Src::Imm, V0::Always, Kind::Integer, SV_CALL(f(c.vf, c.vtype, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl))
// Fixed point: with vxrm
#define SV_VV_RM(f) #f, Src::Vector, V0::Mask, Kind::FixedPoint, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl, c.rm))
#define SV_VX_RM(f) #f, Src::Scalar, V0::Mask, Kind::FixedPoint, SV_CALL(f(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen, c.rm))
#define SV_VUI_RM(f) #f, Src::UImm, V0::Mask, Kind::FixedPoint, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl, c.rm))
// Saturating add and subtract: no vxrm, but vxsat
#define SV_VV_SAT(f) #f, Src::Vector, V0::Mask, Kind::FixedPoint, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl))
#define SV_VX_SAT(f) #f, Src::Scalar, V0::Mask, Kind::FixedPoint, SV_CALL(f(c.vf, c.xs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.xlen))
#define SV_VI_SAT(f) #f, Src::Imm, V0::Mask, Kind::FixedPoint, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.imm, c.vstart, c.vlen, c.vl))
// Floating point: with frm
#define SV_FVV(f) #f, Src::Vector, V0::Mask, Kind::FloatingPoint, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs1, c.vs2, c.vstart, c.vlen, c.vl, c.rm))
#define SV_FVF(f) #f, Src::Float, V0::Mask, Kind::FloatingPoint, SV_CALL(f(c.vf, c.fs, c.vtype, c.mbit, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.flen, c.rm))
#define SV_FV(f) #f, Src::None, V0::Mask, Kind::FloatingPoint, SV_CALL(f(c.vf, c.vtype, c.mbit, c.vd, c.vs2, c.vstart, c.vlen, c.vl, c.rm))

// clang-format on

} // namespace svtest
