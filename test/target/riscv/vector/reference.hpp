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
/// \file reference.hpp
/// \brief Helpers of the reference implementations, written from the specification and independent of the library:
/// fixed-point rounding, NaN-boxing, and softfloat as one overload set over the formats
//////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include "harness.hpp"

namespace svtest
{

// v / 2^d rounded with vxrm rm (spec 12.1: rnu, rne, rdn, rod)
inline auto roundoff(i128 const v, unsigned const d, unsigned const rm) -> i128
{
    if (d == 0)
    {
        return v;
    }
    auto const bit = [&](unsigned const n) { return static_cast<int>((v >> n) & 1); };
    bool const low_d1 = (v & ((i128{ 1 } << (d - 1)) - 1)) != 0; // v[d-2:0] != 0
    bool const low_d = (v & ((i128{ 1 } << d) - 1)) != 0;        // v[d-1:0] != 0
    int increment = 0;
    switch (rm)
    {
    case 0:
        increment = bit(d - 1);
        break;
    case 1:
        increment = bit(d - 1) & (static_cast<int>(low_d1) | bit(d));
        break;
    case 2:
        break;
    default:
        increment = static_cast<int>(bit(d) == 0 && low_d);
        break;
    }
    return (v >> d) + increment;
}

// v clamped to the signed or unsigned range of n bits; sets saturated if it was outside
inline auto clamp_signed(i128 const v, unsigned const n, bool &saturated) -> u64
{
    i128 const max = (i128{ 1 } << (n - 1)) - 1;
    i128 const min = -(i128{ 1 } << (n - 1));
    if (v > max || v < min)
    {
        saturated = true;
        return static_cast<u64>(v > max ? max : min);
    }
    return static_cast<u64>(v);
}

inline auto clamp_unsigned(i128 const v, unsigned const n, bool &saturated) -> u64
{
    i128 const max = (i128{ 1 } << n) - 1;
    if (v > max || v < 0)
    {
        saturated = true;
        return static_cast<u64>(v > max ? max : 0);
    }
    return static_cast<u64>(v);
}

// A value of sew bits in an f register of flen bits, and back (spec 13.2): a register without a valid box holds the
// canonical NaN
inline auto nan_box(u64 const value, unsigned const sew, unsigned const flen) -> u64
{
    return low_bits(value, sew) | (low_bits(~u64{ 0 }, flen) & ~low_bits(~u64{ 0 }, sew));
}

inline auto canonical_nan(unsigned const sew) -> u64
{
    return sew == 16 ? 0x7e00 : sew == 32 ? 0x7fc00000 : 0x7ff8000000000000;
}

inline auto nan_unbox(u64 const value, unsigned const sew, unsigned const flen) -> u64
{
    u64 const box = low_bits(~u64{ 0 }, flen) & ~low_bits(~u64{ 0 }, sew);
    return (value & box) == box ? low_bits(value, sew) : canonical_nan(sew);
}

// A reference: a = vs2[i], b = vs1[i] or the scalar, d = vd[i]; S(x) and S2(x) are x sign extended from SEW and
// 2 * SEW bits, SH(x) is a shift amount of SEW, SH2(x) of 2 * SEW
#define REF(expr)                                                                                              \
    []([[maybe_unused]] Ctx &c, [[maybe_unused]] u64 a, [[maybe_unused]] u64 b, [[maybe_unused]] u64 d) -> u64 \
    {                                                                                                          \
        [[maybe_unused]] auto const S = [&](u64 x) { return sign_extend(x, c.sew); };                          \
        [[maybe_unused]] auto const S2 = [&](u64 x) { return sign_extend(x, 2 * c.sew); };                     \
        [[maybe_unused]] auto const SH = [&](u64 x) { return x & (c.sew - 1); };                               \
        [[maybe_unused]] auto const SH2 = [&](u64 x) { return x & (2 * c.sew - 1); };                          \
        return static_cast<u64>(expr);                                                                         \
    }

// Operand widths {vd, vs2, vs1} of the elementwise instructions
#define SINGLE W::Sew, W::Sew, W::Sew
#define WIDENING W::Wide, W::Sew, W::Sew
#define WIDE_VS2 W::Wide, W::Wide, W::Sew
#define NARROWING W::Sew, W::Wide, W::Sew
#define TO_MASK W::Mask, W::Sew, W::Sew

// --- softfloat over the formats ---

template <typename F>
inline auto as(u64 const bits) -> F
{
    F value{};
    value.v = static_cast<decltype(value.v)>(bits);
    return value;
}

// Calls body(F{}) with the format F of n bits
template <typename Body>
inline auto with_format(unsigned const n, Body &&body) -> u64
{
    switch (n)
    {
    case 16:
        return body(float16_t{});
    case 32:
        return body(float32_t{});
    default:
        return body(float64_t{});
    }
}

template <typename F>
inline auto neg(F const a) -> F
{
    F result = a;
    result.v ^= static_cast<decltype(a.v)>(decltype(a.v){ 1 } << (sizeof(a.v) * 8 - 1));
    return result;
}

#define SVTEST_FORMAT(N)                                                                \
    inline auto add(float##N##_t a, float##N##_t b) -> float##N##_t                     \
    {                                                                                   \
        return f##N##_add(a, b);                                                        \
    }                                                                                   \
    inline auto sub(float##N##_t a, float##N##_t b) -> float##N##_t                     \
    {                                                                                   \
        return f##N##_sub(a, b);                                                        \
    }                                                                                   \
    inline auto mul(float##N##_t a, float##N##_t b) -> float##N##_t                     \
    {                                                                                   \
        return f##N##_mul(a, b);                                                        \
    }                                                                                   \
    inline auto div(float##N##_t a, float##N##_t b) -> float##N##_t                     \
    {                                                                                   \
        return f##N##_div(a, b);                                                        \
    }                                                                                   \
    inline auto sqrt(float##N##_t a) -> float##N##_t                                    \
    {                                                                                   \
        return f##N##_sqrt(a);                                                          \
    }                                                                                   \
    inline auto mul_add(float##N##_t a, float##N##_t b, float##N##_t c) -> float##N##_t \
    {                                                                                   \
        return f##N##_mulAdd(a, b, c);                                                  \
    }                                                                                   \
    inline auto min(float##N##_t a, float##N##_t b) -> float##N##_t                     \
    {                                                                                   \
        return f##N##_min(a, b);                                                        \
    }                                                                                   \
    inline auto max(float##N##_t a, float##N##_t b) -> float##N##_t                     \
    {                                                                                   \
        return f##N##_max(a, b);                                                        \
    }                                                                                   \
    inline auto eq(float##N##_t a, float##N##_t b) -> bool                              \
    {                                                                                   \
        return f##N##_eq(a, b);                                                         \
    }                                                                                   \
    inline auto lt(float##N##_t a, float##N##_t b) -> bool                              \
    {                                                                                   \
        return f##N##_lt(a, b);                                                         \
    }                                                                                   \
    inline auto le(float##N##_t a, float##N##_t b) -> bool                              \
    {                                                                                   \
        return f##N##_le(a, b);                                                         \
    }                                                                                   \
    inline auto classify(float##N##_t a) -> u64                                         \
    {                                                                                   \
        return f##N##_classify(a);                                                      \
    }                                                                                   \
    inline auto recip7(float##N##_t a) -> float##N##_t                                  \
    {                                                                                   \
        return f##N##_recip7(a);                                                        \
    }                                                                                   \
    inline auto rsqrte7(float##N##_t a) -> float##N##_t                                 \
    {                                                                                   \
        return f##N##_rsqrte7(a);                                                       \
    }

SVTEST_FORMAT(16)
SVTEST_FORMAT(32)
SVTEST_FORMAT(64)
#undef SVTEST_FORMAT

inline auto widen(float16_t const a) -> float32_t
{
    return f16_to_f32(a);
}
inline auto widen(float32_t const a) -> float64_t
{
    return f32_to_f64(a);
}

// The format of twice the width
template <typename F>
using Wider = decltype(widen(F{}));

// Calls body(F{}) with the format F of n bits, which has a format of twice the width (16 or 32)
template <typename Body>
inline auto with_narrow_format(unsigned const n, Body &&body) -> u64
{
    return n == 16 ? body(float16_t{}) : body(float32_t{});
}

inline auto bits(float16_t const value) -> u64
{
    return value.v;
}
inline auto bits(float32_t const value) -> u64
{
    return value.v;
}
inline auto bits(float64_t const value) -> u64
{
    return value.v;
}
inline auto bits(u64 const value) -> u64
{
    return value;
}

} // namespace svtest
