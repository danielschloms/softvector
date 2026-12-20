#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "base/base.hpp"
#include "arithmetic/softfloat-extension.hpp"

#include "arithmetic/softfloat-include.hpp"

#if __cplusplus >= 202302L
using std::to_underlying;
#else
template <typename T>
inline constexpr auto to_underlying(T val) -> std::underlying_type_t<T>
{
    return static_cast<std::underlying_type_t<T>>(val);
}
#endif

// The operations of the vector instructions, one per element.
//
// An operation is a lambda over the element type T, which is signed or unsigned as the instruction reads its
// elements. SEW is the width of T, so an operation instantiated for T has no runtime SEW. The shapes are:
//   op(lhs, rhs, ctx)              vd[i] = op(vs2[i], vs1[i] or the scalar)
//   op(lhs, rhs, accumulator, ctx) multiply-add: vd[i] = op(vs1[i] or the scalar, vs2[i], vd[i])
//   op(lhs, ctx)                   unary: vd[i] = op(vs2[i])
// The result type says what is written: T (or the wider or narrower type of a widening or narrowing operation), or
// bool for a mask bit. The iterators (vector/iterate.hpp) only differ in where the operands are, not in these shapes.
//
// Integer arithmetic must not overflow a signed type (undefined behaviour) or be promoted to int: operations compute
// in wrapping_t (unsigned, at least as wide as unsigned int) or in wider_t, which holds every sum, difference and
// product of two operands.

// 128 bit integers (GCC/Clang extension) for the double width results of SEW = 64
__extension__ using int128_t = __int128;
__extension__ using uint128_t = unsigned __int128;

enum class FPRoundingMode : uint8_t
{
    rnu = 0,
    rne = 1,
    rdn = 2,
    rod = 3
};

using Bit = bool;

// What an operation may read or write besides its operands
struct OpContext
{
    FPRoundingMode vxrm = FPRoundingMode::rnu; // fixed-point rounding mode
    bool carry = false;     // v0 bit as carry-in, borrow-in or merge selector (vadc, vsbc, vmadc, vmsbc, vmerge)
    bool saturated = false; // set by saturating operations (vxsat)
};

// --- Element types ---

template <unsigned Bits>
struct IntTypes;
template <>
struct IntTypes<8>
{
    using u = uint8_t;
    using s = int8_t;
};
template <>
struct IntTypes<16>
{
    using u = uint16_t;
    using s = int16_t;
};
template <>
struct IntTypes<32>
{
    using u = uint32_t;
    using s = int32_t;
};
template <>
struct IntTypes<64>
{
    using u = uint64_t;
    using s = int64_t;
};
template <>
struct IntTypes<128>
{
    using u = uint128_t;
    using s = int128_t;
};

template <unsigned Bits>
using uint_t = typename IntTypes<Bits>::u;
template <unsigned Bits>
using int_t = typename IntTypes<Bits>::s;

template <typename T>
inline constexpr unsigned bits_of = sizeof(T) * 8;

// The element types of SEW 8 to 64
template <typename T>
concept ValidVectorElementType = std::is_integral_v<T> && sizeof(T) <= sizeof(uint64_t);

// (Also for the 128 bit types, which std::is_signed does not know in strict ISO mode)
template <typename T>
inline constexpr bool is_signed_int = static_cast<T>(-1) < static_cast<T>(0);

template <typename T>
using unsigned_t = uint_t<bits_of<T>>;
template <typename T>
using signed_t = int_t<bits_of<T>>;

// The integer type of twice (half) the width, with the same signedness
template <typename T>
using wider_t = std::conditional_t<is_signed_int<T>, int_t<2 * bits_of<T>>, uint_t<2 * bits_of<T>>>;
template <typename T>
using narrower_t = std::conditional_t<is_signed_int<T>, int_t<bits_of<T> / 2>, uint_t<bits_of<T> / 2>>;

template <typename T>
inline constexpr auto as_unsigned(T const value) -> unsigned_t<T>
{
    return static_cast<unsigned_t<T>>(value);
}

template <typename T>
inline constexpr auto as_signed(T const value) -> signed_t<T>
{
    return static_cast<signed_t<T>>(value);
}

// Unsigned, and at least as wide as unsigned int: arithmetic modulo 2^n without promotion to (signed) int
template <typename T>
using wrapping_t = std::common_type_t<unsigned_t<T>, unsigned>;

template <typename T>
inline constexpr auto wrapping(T const value) -> wrapping_t<T>
{
    return static_cast<wrapping_t<T>>(value);
}

// Widens to the signed type of twice the width, which holds every sum, difference and product of two T
template <typename T>
inline constexpr auto widen_signed(T const value) -> int_t<2 * bits_of<T>>
{
    return static_cast<int_t<2 * bits_of<T>>>(value);
}

// --- 11. Vector Integer Arithmetic Instructions ---

inline constexpr auto add_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(wrapping(lhs) + wrapping(rhs)); };

inline constexpr auto sub_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(wrapping(lhs) - wrapping(rhs)); };

inline constexpr auto rsub_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(wrapping(rhs) - wrapping(lhs)); };

// 11.2. Widening add/subtract: vw*.vv/vx (both operands SEW wide), vw*.wv/wx (lhs 2 * SEW wide). The operands are
// sign or zero extended, as T is signed or unsigned.
inline constexpr auto wadd_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{ return static_cast<wider_t<T>>(wrapping(static_cast<wider_t<T>>(lhs)) + wrapping(static_cast<wider_t<T>>(rhs))); };

inline constexpr auto wsub_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{ return static_cast<wider_t<T>>(wrapping(static_cast<wider_t<T>>(lhs)) - wrapping(static_cast<wider_t<T>>(rhs))); };

inline constexpr auto wadd_w_int = []<typename T>(wider_t<T> const lhs, T const rhs, OpContext &) -> wider_t<T>
{ return static_cast<wider_t<T>>(wrapping(lhs) + wrapping(static_cast<wider_t<T>>(rhs))); };

inline constexpr auto wsub_w_int = []<typename T>(wider_t<T> const lhs, T const rhs, OpContext &) -> wider_t<T>
{ return static_cast<wider_t<T>>(wrapping(lhs) - wrapping(static_cast<wider_t<T>>(rhs))); };

// 11.4. Add-with-carry / subtract-with-borrow, and 11.15. merge: the carry, borrow or selector is the v0 bit
inline constexpr auto adc_int = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(wrapping(lhs) + wrapping(rhs) + static_cast<unsigned>(ctx.carry)); };

inline constexpr auto sbc_int = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(wrapping(lhs) - wrapping(rhs) - static_cast<unsigned>(ctx.carry)); };

inline constexpr auto merge = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return ctx.carry ? rhs : lhs; };

// Carry out of lhs + rhs + carry, borrow out of lhs - rhs - borrow: computed in twice the width
inline constexpr auto madc = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> bool
{
    using W = uint_t<2 * bits_of<T>>;
    auto const sum = static_cast<W>(as_unsigned(lhs)) + static_cast<W>(as_unsigned(rhs)) + static_cast<W>(ctx.carry);
    return (sum >> bits_of<T>) != 0;
};

inline constexpr auto msbc = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> bool
{
    using W = uint_t<2 * bits_of<T>>;
    return static_cast<W>(as_unsigned(lhs)) < static_cast<W>(as_unsigned(rhs)) + static_cast<W>(ctx.carry);
};

// 11.5. Bitwise logical
inline constexpr auto and_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(lhs & rhs); };

inline constexpr auto or_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(lhs | rhs); };

inline constexpr auto xor_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(lhs ^ rhs); };

// 11.6. Shifts: the shift amount is the low log2(SEW) bits of rhs
template <typename T>
inline constexpr auto shift_amount(T const rhs) -> unsigned
{
    return static_cast<unsigned>(as_unsigned(rhs) & (bits_of<T> - 1));
}

inline constexpr auto sll_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(wrapping(lhs) << shift_amount(rhs)); };

inline constexpr auto srl_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(as_unsigned(lhs) >> shift_amount(rhs)); };

inline constexpr auto sra_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(as_signed(lhs) >> shift_amount(rhs)); };

// 11.7. Narrowing shifts: lhs is 2 * SEW wide, the shift amount the low log2(2 * SEW) bits of rhs
inline constexpr auto nsrl_int = []<typename W>(W const lhs, narrower_t<W> const rhs, OpContext &) -> narrower_t<W>
{ return static_cast<narrower_t<W>>(as_unsigned(lhs) >> (as_unsigned(rhs) & (bits_of<W> - 1))); };

inline constexpr auto nsra_int = []<typename W>(W const lhs, narrower_t<W> const rhs, OpContext &) -> narrower_t<W>
{ return static_cast<narrower_t<W>>(as_signed(lhs) >> (as_unsigned(rhs) & (bits_of<W> - 1))); };

// 11.8. Compares
inline constexpr auto eq_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool { return lhs == rhs; };

inline constexpr auto ne_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool { return lhs != rhs; };

inline constexpr auto ltu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{ return as_unsigned(lhs) < as_unsigned(rhs); };

inline constexpr auto lt_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{ return as_signed(lhs) < as_signed(rhs); };

inline constexpr auto leu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{ return as_unsigned(lhs) <= as_unsigned(rhs); };

inline constexpr auto le_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{ return as_signed(lhs) <= as_signed(rhs); };

inline constexpr auto gtu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{ return as_unsigned(lhs) > as_unsigned(rhs); };

inline constexpr auto gt_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{ return as_signed(lhs) > as_signed(rhs); };

// 11.9. Min/max
inline constexpr auto minu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return as_unsigned(lhs) < as_unsigned(rhs) ? lhs : rhs; };

inline constexpr auto min_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return as_signed(lhs) < as_signed(rhs) ? lhs : rhs; };

inline constexpr auto maxu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return as_unsigned(lhs) > as_unsigned(rhs) ? lhs : rhs; };

inline constexpr auto max_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return as_signed(lhs) > as_signed(rhs) ? lhs : rhs; };

// 11.10. Single-width multiply: the low half of the product is the same for signed and unsigned operands, the high
// half comes from the product in twice the width
inline constexpr auto mul_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>(wrapping(lhs) * wrapping(rhs)); };

inline constexpr auto mulh_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>((widen_signed(as_signed(lhs)) * widen_signed(as_signed(rhs))) >> bits_of<T>); };

inline constexpr auto mulhu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    using W = uint_t<2 * bits_of<T>>;
    return static_cast<T>((static_cast<W>(as_unsigned(lhs)) * static_cast<W>(as_unsigned(rhs))) >> bits_of<T>);
};

inline constexpr auto mulhsu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return static_cast<T>((widen_signed(as_signed(lhs)) * widen_signed(as_unsigned(rhs))) >> bits_of<T>); };

// 11.11. Divide: division by zero and the signed overflow (min / -1) have defined results, and no trap
inline constexpr auto divu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return rhs == 0 ? static_cast<T>(~unsigned_t<T>{ 0 }) : static_cast<T>(as_unsigned(lhs) / as_unsigned(rhs)); };

inline constexpr auto div_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if (rhs == 0)
    {
        return static_cast<T>(~unsigned_t<T>{ 0 });
    }
    if (as_signed(lhs) == std::numeric_limits<signed_t<T>>::min() && as_signed(rhs) == -1)
    {
        return lhs;
    }
    return static_cast<T>(as_signed(lhs) / as_signed(rhs));
};

inline constexpr auto remu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{ return rhs == 0 ? lhs : static_cast<T>(as_unsigned(lhs) % as_unsigned(rhs)); };

inline constexpr auto rem_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if (rhs == 0)
    {
        return lhs;
    }
    if (as_signed(lhs) == std::numeric_limits<signed_t<T>>::min() && as_signed(rhs) == -1)
    {
        return 0;
    }
    return static_cast<T>(as_signed(lhs) % as_signed(rhs));
};

// 11.12. Widening multiply: the product of the extended operands. vwmulsu: lhs signed, rhs unsigned
inline constexpr auto wmul_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{ return static_cast<wider_t<T>>(wrapping(static_cast<wider_t<T>>(lhs)) * wrapping(static_cast<wider_t<T>>(rhs))); };

inline constexpr auto wmulsu_int = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{ return static_cast<wider_t<T>>(widen_signed(as_signed(lhs)) * widen_signed(as_unsigned(rhs))); };

// 11.13. Single-width multiply-add (lhs: vs1 or the scalar, rhs: vs2, accumulator: vd)
inline constexpr auto macc = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{ return static_cast<T>(wrapping(accumulator) + (wrapping(lhs) * wrapping(rhs))); };

inline constexpr auto nmsac = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{ return static_cast<T>(wrapping(accumulator) - (wrapping(lhs) * wrapping(rhs))); };

inline constexpr auto madd = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{ return static_cast<T>(wrapping(rhs) + (wrapping(lhs) * wrapping(accumulator))); };

inline constexpr auto nmsub = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{ return static_cast<T>(wrapping(rhs) - (wrapping(lhs) * wrapping(accumulator))); };

// 11.14. Widening multiply-add. vwmaccsu: lhs signed, rhs unsigned; vwmaccus: lhs unsigned, rhs signed
inline constexpr auto wmacc = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                             OpContext &ctx) -> wider_t<T>
{ return static_cast<wider_t<T>>(wrapping(accumulator) + wrapping(wmul_int(lhs, rhs, ctx))); };

inline constexpr auto wmaccsu = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                               OpContext &) -> wider_t<T>
{
    auto const product = widen_signed(as_signed(lhs)) * widen_signed(as_unsigned(rhs));
    return static_cast<wider_t<T>>(wrapping(accumulator) + wrapping(product));
};

inline constexpr auto wmaccus = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                               OpContext &) -> wider_t<T>
{
    auto const product = widen_signed(as_unsigned(lhs)) * widen_signed(as_signed(rhs));
    return static_cast<wider_t<T>>(wrapping(accumulator) + wrapping(product));
};

// --- 12. Vector Fixed-Point Arithmetic Instructions ---

// Clamps value (of a wider type) to the range of T, and records whether it had to
template <typename T, typename W>
inline constexpr auto saturate(W const value, OpContext &ctx) -> T
{
    constexpr auto min = static_cast<W>(std::numeric_limits<T>::min());
    constexpr auto max = static_cast<W>(std::numeric_limits<T>::max());
    // Without branches, so that the element loops still vectorize
    auto const clamped = std::clamp(value, min, max);
    ctx.saturated |= clamped != value;
    return static_cast<T>(clamped);
}

/**
 * @brief Shifts value right by d bits and rounds according to vxrm (spec 3.8, roundoff_unsigned/signed).
 *
 * The shift is arithmetic for a signed T. d must be smaller than the width of T.
 */
template <typename T>
inline constexpr auto roundoff(T const value, unsigned const d, FPRoundingMode const rounding_mode) -> T
{
    if (d == 0)
    {
        return value;
    }
    using U = unsigned_t<T>;
    auto const bits = static_cast<U>(value);
    U const one = 1;
    bool const guard = static_cast<bool>((bits >> (d - 1)) & one); // v[d-1]
    bool const lsb = static_cast<bool>((bits >> d) & one);         // v[d]
    bool const sticky = (bits & ((one << (d - 1)) - one)) != 0;    // v[d-2:0] != 0

    // (rdn truncates.) Without a switch, which would be a branch in every element of the loops
    bool const increment = (rounding_mode == FPRoundingMode::rnu && guard) ||
                           (rounding_mode == FPRoundingMode::rne && guard && (sticky || lsb)) ||
                           (rounding_mode == FPRoundingMode::rod && !lsb && (guard || sticky));
    return static_cast<T>((value >> d) + static_cast<T>(increment));
}

// 12.1. Saturating add/subtract, computed in twice the width
// The unsigned ones in SEW bits with the overflow test, which compilers map to saturating vector instructions
inline constexpr auto saddu = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{
    auto const sum = static_cast<unsigned_t<T>>(as_unsigned(lhs) + as_unsigned(rhs));
    bool const overflow = sum < as_unsigned(lhs);
    ctx.saturated |= overflow;
    return static_cast<T>(overflow ? std::numeric_limits<unsigned_t<T>>::max() : sum);
};

inline constexpr auto sadd = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(saturate<signed_t<T>>(widen_signed(as_signed(lhs)) + widen_signed(as_signed(rhs)), ctx)); };

inline constexpr auto ssubu = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{
    bool const underflow = as_unsigned(lhs) < as_unsigned(rhs);
    ctx.saturated |= underflow;
    return static_cast<T>(underflow ? 0 : as_unsigned(lhs) - as_unsigned(rhs));
};

inline constexpr auto ssub = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(saturate<signed_t<T>>(widen_signed(as_signed(lhs)) - widen_signed(as_signed(rhs)), ctx)); };

// 12.2. Averaging add/subtract: the sum or difference needs SEW + 1 bits, the result (>> 1) fits SEW bits again
inline constexpr auto aaddu = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(roundoff(widen_signed(as_unsigned(lhs)) + widen_signed(as_unsigned(rhs)), 1, ctx.vxrm)); };

inline constexpr auto aadd = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(roundoff(widen_signed(as_signed(lhs)) + widen_signed(as_signed(rhs)), 1, ctx.vxrm)); };

inline constexpr auto asubu = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(roundoff(widen_signed(as_unsigned(lhs)) - widen_signed(as_unsigned(rhs)), 1, ctx.vxrm)); };

inline constexpr auto asub = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(roundoff(widen_signed(as_signed(lhs)) - widen_signed(as_signed(rhs)), 1, ctx.vxrm)); };

// 12.3. Fractional multiply with rounding and saturation: (lhs * rhs) >> (SEW - 1), which only exceeds the range of
// T for min * min
inline constexpr auto smul = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{
    auto const product = widen_signed(as_signed(lhs)) * widen_signed(as_signed(rhs));
    return static_cast<T>(saturate<signed_t<T>>(roundoff(product, bits_of<T> - 1, ctx.vxrm), ctx));
};

// 12.4. Scaling shifts
inline constexpr auto ssrl = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(roundoff(as_unsigned(lhs), shift_amount(rhs), ctx.vxrm)); };

inline constexpr auto ssra = []<typename T>(T const lhs, T const rhs, OpContext &ctx) -> T
{ return static_cast<T>(roundoff(as_signed(lhs), shift_amount(rhs), ctx.vxrm)); };

// 12.5. Narrowing clips: lhs is 2 * SEW wide, the shift amount the low log2(2 * SEW) bits of rhs
inline constexpr auto clipu = []<typename W>(W const lhs, narrower_t<W> const rhs, OpContext &ctx) -> narrower_t<W>
{
    auto const shifted = roundoff(as_unsigned(lhs), as_unsigned(rhs) & (bits_of<W> - 1), ctx.vxrm);
    return static_cast<narrower_t<W>>(saturate<uint_t<bits_of<W> / 2>>(shifted, ctx));
};

inline constexpr auto clip = []<typename W>(W const lhs, narrower_t<W> const rhs, OpContext &ctx) -> narrower_t<W>
{
    auto const shifted = roundoff(as_signed(lhs), as_unsigned(rhs) & (bits_of<W> - 1), ctx.vxrm);
    return static_cast<narrower_t<W>>(saturate<int_t<bits_of<W> / 2>>(shifted, ctx));
};

// --- 15.1. Vector Mask-Register Logical Instructions (the operands are mask bits) ---

inline constexpr auto and_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return lhs && rhs; };
inline constexpr auto nand_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return !(lhs && rhs); };
inline constexpr auto andn_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return lhs && !rhs; };
inline constexpr auto xor_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return lhs != rhs; };
inline constexpr auto or_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return lhs || rhs; };
inline constexpr auto nor_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return !(lhs || rhs); };
inline constexpr auto orn_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return lhs || !rhs; };
inline constexpr auto xnor_mask = [](bool const lhs, bool const rhs, OpContext &) -> bool { return lhs == rhs; };

// --- 13. Vector Floating-Point Instructions ---
// T is the unsigned integer type of the SEW bits (uint16_t, uint32_t, uint64_t for f16, f32, f64).

/*
============================================================================================================
The following code is copied from or heavily inspired by https://github.com/ics-jku/riscv-vp-plusplus
Therefore, this marks the start of the following copyright notice:
Copyright (c) 2017-2018 Group of Computer Architecture, University of Bremen <riscv@systemc-verification.org>
Copyright (c) 2022-2023 Intitute for Complex Systems, Johannes Kepler University Linz <ics-office@jku.at>
============================================================================================================
*/
inline constexpr auto add_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_add(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_add(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_add(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto sub_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_sub(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_sub(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_sub(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto rsub_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_sub(f16(rhs), f16(lhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_sub(f32(rhs), f32(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_sub(f64(rhs), f64(lhs)).v);
    }
};

inline constexpr auto wadd_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f32_add(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f64_add(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs))).v);
    }
};

inline constexpr auto wsub_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f32_sub(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f64_sub(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs))).v);
    }
};

inline constexpr auto wadd_w_float = []<typename T>(wider_t<T> const lhs, T const rhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f32_add(f32(lhs), f16_to_f32(f16(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f64_add(f64(lhs), f32_to_f64(f32(rhs))).v);
    }
};

inline constexpr auto wsub_w_float = []<typename T>(wider_t<T> const lhs, T const rhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f32_sub(f32(lhs), f16_to_f32(f16(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f64_sub(f64(lhs), f32_to_f64(f32(rhs))).v);
    }
};

/* 13.4. Vector Single-Width Floating-Point Multiply/Divide Instructions */
inline constexpr auto mul_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mul(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mul(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mul(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto div_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_div(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_div(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_div(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto rdiv_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_div(f16(rhs), f16(lhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_div(f32(rhs), f32(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_div(f64(rhs), f64(lhs)).v);
    }
};

/* 13.5. Vector Widening Floating-Point Multiply */
inline constexpr auto wmul_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f32_mul(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f64_mul(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs))).v);
    }
};

/* 13.6. Vector Single-Width Floating-Point Fused Multiply-Add Instructions */
inline constexpr auto macc_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(lhs), f16(rhs), f16(accumulator)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(lhs), f32(rhs), f32(accumulator)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(lhs), f64(rhs), f64(accumulator)).v);
    }
};

inline constexpr auto nmacc_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(lhs), f16_neg(f16(rhs)), f16_neg(f16(accumulator))).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(lhs), f32_neg(f32(rhs)), f32_neg(f32(accumulator))).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(lhs), f64_neg(f64(rhs)), f64_neg(f64(accumulator))).v);
    }
};

inline constexpr auto msac_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(lhs), f16(rhs), f16_neg(f16(accumulator))).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(lhs), f32(rhs), f32_neg(f32(accumulator))).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(lhs), f64(rhs), f64_neg(f64(accumulator))).v);
    }
};

inline constexpr auto nmsac_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(lhs), f16_neg(f16(rhs)), f16(accumulator)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(lhs), f32_neg(f32(rhs)), f32(accumulator)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(lhs), f64_neg(f64(rhs)), f64(accumulator)).v);
    }
};

inline constexpr auto madd_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(accumulator), f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(accumulator), f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(accumulator), f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto nmadd_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(accumulator), f16_neg(f16(lhs)), f16_neg(f16(rhs))).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(accumulator), f32_neg(f32(lhs)), f32_neg(f32(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(accumulator), f64_neg(f64(lhs)), f64_neg(f64(rhs))).v);
    }
};

inline constexpr auto msub_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(accumulator), f16(lhs), f16_neg(f16(rhs))).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(accumulator), f32(lhs), f32_neg(f32(rhs))).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(accumulator), f64(lhs), f64_neg(f64(rhs))).v);
    }
};

inline constexpr auto nmsub_float = []<typename T>(T const lhs, T const rhs, T const accumulator, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_mulAdd(f16(accumulator), f16_neg(f16(lhs)), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_mulAdd(f32(accumulator), f32_neg(f32(lhs)), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_mulAdd(f64(accumulator), f64_neg(f64(lhs)), f64(rhs)).v);
    }
};

/* 13.7. Vector Widening Floating-Point Fused Multiply-Add Instructions */
inline constexpr auto wmacc_float = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                                   OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs)), f32(accumulator)).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs)), f64(accumulator)).v);
    }
};

inline constexpr auto wnmacc_float = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                                    OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(
            f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16_neg(f16(rhs))), f32_neg(f32(accumulator))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(
            f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32_neg(f32(rhs))), f64_neg(f64(accumulator))).v);
    }
};

inline constexpr auto wmsac_float = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                                   OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(
            f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs)), f32_neg(f32(accumulator))).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(
            f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs)), f64_neg(f64(accumulator))).v);
    }
};

inline constexpr auto wnmsac_float = []<typename T>(T const lhs, T const rhs, wider_t<T> const accumulator,
                                                    OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(
            f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16_neg(f16(rhs))), f32(accumulator)).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(
            f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32_neg(f32(rhs))), f64(accumulator)).v);
    }
};

/* 13.8. Vector Floating-Point Square-Root Instruction */
inline constexpr auto sqrt_float = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_sqrt(f16(lhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_sqrt(f32(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_sqrt(f64(lhs)).v);
    }
};

/* 13.9. Vector Floating-Point Reciprocal Square-Root Estimate Instruction */
inline constexpr auto rsqrt7_float = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_rsqrte7(f16(lhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_rsqrte7(f32(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_rsqrte7(f64(lhs)).v);
    }
};

/* 13.10. Vector Floating-Point Reciprocal Estimate Instruction */
inline constexpr auto rec7_float = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_recip7(f16(lhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_recip7(f32(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_recip7(f64(lhs)).v);
    }
};

/* 13.11. Vector Floating-Point MIN/MAX Instructions */
inline constexpr auto min_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_min(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_min(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_min(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto max_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_max(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_max(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_max(f64(lhs), f64(rhs)).v);
    }
};

/* End 13.11. */
/* 13.12. Vector Floating-Point Sign-Injection Instructions */
inline constexpr auto sgnj_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_sgnj(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_sgnj(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_sgnj(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto sgnjn_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_sgnjn(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_sgnjn(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_sgnjn(f64(lhs), f64(rhs)).v);
    }
};

inline constexpr auto sgnjx_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_sgnjx(f16(lhs), f16(rhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_sgnjx(f32(lhs), f32(rhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_sgnjx(f64(lhs), f64(rhs)).v);
    }
};

/* End 13.12. */
/* 13.13. Vector Floating-Point Compare Instructions */
inline constexpr auto eq_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<bool>(f16_eq(f16(lhs), f16(rhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<bool>(f32_eq(f32(lhs), f32(rhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<bool>(f64_eq(f64(lhs), f64(rhs)));
    }
};

inline constexpr auto ne_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<bool>(!f16_eq(f16(lhs), f16(rhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<bool>(!f32_eq(f32(lhs), f32(rhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<bool>(!f64_eq(f64(lhs), f64(rhs)));
    }
};

inline constexpr auto lt_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<bool>(f16_lt(f16(lhs), f16(rhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<bool>(f32_lt(f32(lhs), f32(rhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<bool>(f64_lt(f64(lhs), f64(rhs)));
    }
};

inline constexpr auto le_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<bool>(f16_le(f16(lhs), f16(rhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<bool>(f32_le(f32(lhs), f32(rhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<bool>(f64_le(f64(lhs), f64(rhs)));
    }
};

inline constexpr auto gt_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<bool>(f16_lt(f16(rhs), f16(lhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<bool>(f32_lt(f32(rhs), f32(lhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<bool>(f64_lt(f64(rhs), f64(lhs)));
    }
};

inline constexpr auto ge_float = []<typename T>(T const lhs, T const rhs, OpContext &) -> bool
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<bool>(f16_le(f16(rhs), f16(lhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<bool>(f32_le(f32(rhs), f32(lhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<bool>(f64_le(f64(rhs), f64(lhs)));
    }
};

/* End 13.13. */
/* 13.14. Vector Floating-Point Classify Instruction */
inline constexpr auto classify_float = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(0 | f16_classify(f16(lhs)));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(0 | f32_classify(f32(lhs)));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(0 | f64_classify(f64(lhs)));
    }
};

/* 13.17. Single-Width Floating-Point/Integer Type-Convert Instructions */
// Float to (un)signed int, same width
inline constexpr auto convert_xu_f = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_to_ui16(f16(lhs), softfloat_roundingMode, true));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_to_ui32(f32(lhs), softfloat_roundingMode, true));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_to_ui64(f64(lhs), softfloat_roundingMode, true));
    }
};

inline constexpr auto convert_x_f = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_to_i16(f16(lhs), softfloat_roundingMode, true));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_to_i32(f32(lhs), softfloat_roundingMode, true));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_to_i64(f64(lhs), softfloat_roundingMode, true));
    }
};

inline constexpr auto convert_rtz_xu_f = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_to_ui16(f16(lhs), softfloat_round_minMag, true));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_to_ui32(f32(lhs), softfloat_round_minMag, true));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_to_ui64(f64(lhs), softfloat_round_minMag, true));
    }
};

inline constexpr auto convert_rtz_x_f = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(f16_to_i16(f16(lhs), softfloat_round_minMag, true));
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(f32_to_i32(f32(lhs), softfloat_round_minMag, true));
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(f64_to_i64(f64(lhs), softfloat_round_minMag, true));
    }
};

// (Un)signed int to float, same width
inline constexpr auto convert_f_xu = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(ui32_to_f16(lhs).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(ui32_to_f32(lhs).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(ui64_to_f64(lhs).v);
    }
};

inline constexpr auto convert_f_x = []<typename T>(T const lhs, OpContext &) -> T
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<T>(i32_to_f16(static_cast<int16_t>(lhs)).v);
    }
    else if constexpr (bits_of<T> == 32)
    {
        return static_cast<T>(i32_to_f32(static_cast<int32_t>(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 64);
        return static_cast<T>(i64_to_f64(static_cast<int64_t>(lhs)).v);
    }
};

/* End 13.17. */
/* 13.18. Widening Floating-Point/Integer Type-Convert Instructions */
// Float to (un)signed int, widening
inline constexpr auto convert_widening_xu_f = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f16_to_ui32(f16(lhs), softfloat_roundingMode, true));
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f32_to_ui64(f32(lhs), softfloat_roundingMode, true));
    }
};

inline constexpr auto convert_widening_x_f = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f16_to_i32(f16(lhs), softfloat_roundingMode, true));
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f32_to_i64(f32(lhs), softfloat_roundingMode, true));
    }
};

inline constexpr auto convert_widening_rtz_xu_f = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f16_to_ui32(f16(lhs), softfloat_round_minMag, true));
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f32_to_ui64(f32(lhs), softfloat_round_minMag, true));
    }
};

inline constexpr auto convert_widening_rtz_x_f = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f16_to_i32(f16(lhs), softfloat_round_minMag, true));
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f32_to_i64(f32(lhs), softfloat_round_minMag, true));
    }
};

// (Un)signed int to float, widening
inline constexpr auto convert_widening_f_xu = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(ui32_to_f32(lhs).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(ui32_to_f64(lhs).v);
    }
};

inline constexpr auto convert_widening_f_x = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(i32_to_f32(static_cast<int16_t>(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(i32_to_f64(static_cast<int32_t>(lhs)).v);
    }
};

// Float to float, widening
inline constexpr auto convert_widening_f_f = []<typename T>(T const lhs, OpContext &) -> wider_t<T>
{
    if constexpr (bits_of<T> == 16)
    {
        return static_cast<wider_t<T>>(f16_to_f32(f16(lhs)).v);
    }
    else
    {
        static_assert(bits_of<T> == 32);
        return static_cast<wider_t<T>>(f32_to_f64(f32(lhs)).v);
    }
};

/* End 13.18. */
/* 13.19. Narrowing Floating-Point/Integer Type-Convert Instructions */
// Float to (un)signed int, narrowing
inline constexpr auto convert_narrowing_xu_f = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(f32_to_ui16(f32(lhs), softfloat_roundingMode, true));
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(f64_to_ui32(f64(lhs), softfloat_roundingMode, true));
    }
};

inline constexpr auto convert_narrowing_x_f = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(f32_to_i16(f32(lhs), softfloat_roundingMode, true));
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(f64_to_i32(f64(lhs), softfloat_roundingMode, true));
    }
};

inline constexpr auto convert_narrowing_rtz_xu_f = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(f32_to_ui16(f32(lhs), softfloat_round_minMag, true));
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(f64_to_ui32(f64(lhs), softfloat_round_minMag, true));
    }
};

inline constexpr auto convert_narrowing_rtz_x_f = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(f32_to_i16(f32(lhs), softfloat_round_minMag, true));
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(f64_to_i32(f64(lhs), softfloat_round_minMag, true));
    }
};

// (Un)signed int to float, narrowing
inline constexpr auto convert_narrowing_f_xu = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(ui32_to_f16(lhs).v);
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(ui64_to_f32(lhs).v);
    }
};

inline constexpr auto convert_narrowing_f_x = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(i32_to_f16(lhs).v);
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(i64_to_f32(lhs).v);
    }
};

// Float to float, narrowing
inline constexpr auto convert_narrowing_f_f = []<typename W>(W const lhs, OpContext &) -> narrower_t<W>
{
    if constexpr (bits_of<narrower_t<W>> == 16)
    {
        return static_cast<narrower_t<W>>(f32_to_f16(f32(lhs)).v);
    }
    else
    {
        static_assert(bits_of<narrower_t<W>> == 32);
        return static_cast<narrower_t<W>>(f64_to_f32(f64(lhs)).v);
    }
};

/* End 13.19. */
