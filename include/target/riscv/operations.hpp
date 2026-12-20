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

// 128 bit integers (GCC/Clang extension) for the double width results of SEW = 64
__extension__ using int128_t = __int128;
__extension__ using uint128_t = unsigned __int128;

enum class SewType : uint8_t
{
    sew_8 = 8,
    sew_16 = 16,
    sew_32 = 32,
    sew_64 = 64
};

enum class FPRoundingMode : uint8_t
{
    rnu = 0,
    rne = 1,
    rdn = 2,
    rod = 3
};

struct SatResult
{
    uint64_t result;
    bool sat;
};

template <unsigned Sew>
concept ValidSew = (Sew == 8) or (Sew == 16) or (Sew == 32) or (Sew == 64);

template <typename T>
concept ValidVectorElementType =
    std::is_same_v<T, uint8_t> or std::is_same_v<T, uint16_t> or std::is_same_v<T, uint32_t> or
    std::is_same_v<T, uint64_t> or std::is_same_v<T, int8_t> or std::is_same_v<T, int16_t> or
    std::is_same_v<T, int32_t> or std::is_same_v<T, int64_t>;

template <typename T>
concept ValidScalarType = std::is_same_v<T, uint32_t> or std::is_same_v<T, uint64_t> or std::is_same_v<T, int32_t> or
                          std::is_same_v<T, int64_t>;

using Bit = bool;

using ValueResultOp = uint64_t (*)(uint64_t const /* lhs */, uint64_t const /* rhs */);
using ValueResultOpMaskData = uint64_t (*)(uint64_t const /* lhs */, uint64_t const /* rhs */,
                                           Bit const /* mask data bit */);
using ValueResultOpSewData = uint64_t (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, SewType const /* sew */);

using UnaryOp = uint64_t (*)(uint64_t const val);
using UnaryOpSewData = uint64_t (*)(uint64_t const /* val */, SewType const /* sew */);

using BitResultOp = Bit (*)(uint64_t const /* lhs */, uint64_t const /* rhs */);
using BitResultOpSewData = Bit (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, SewType const);
using BitResultOpMaskData = Bit (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, Bit const);
using BitResultOpSewMaskData = Bit (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, SewType const, Bit const);

using AccumulatorOp = uint64_t (*)(uint64_t const /* lhs */, uint64_t const /* rhs */,
                                   uint64_t const /* accumulator */);
using AccumulatorOpSewData = uint64_t (*)(uint64_t const /* lhs */, uint64_t const /* rhs */,
                                          uint64_t const /* accumulator */, SewType const /* sew */);

using MaskOp = Bit (*)(Bit const /* lhs */, Bit const /* rhs */);

// Fixed Point Operations
using SatResultOp = SatResult (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, SewType const /* sew */);
using AveragingSatResultOp = SatResult (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, SewType const /* sew */,
                                           FPRoundingMode const /* rounding_mode */);
using AveragingOpSewData = uint64_t (*)(uint64_t const /* lhs */, uint64_t const /* rhs */, SewType const /* sew */,
                                        FPRoundingMode const /* rounding_mode */);

template <typename F>
concept FixedPointOp =
    std::is_same_v<F, SatResultOp> or std::is_same_v<F, AveragingSatResultOp> or std::is_same_v<F, AveragingOpSewData>;

template <typename F>
concept MaskDataOp = std::is_same_v<F, ValueResultOpMaskData> or std::is_same_v<F, BitResultOpSewMaskData>;

template <typename F>
concept ValidOperation =
    std::is_same_v<F, ValueResultOp> or std::is_same_v<F, ValueResultOpSewData> or std::is_same_v<F, BitResultOp> or
    std::is_same_v<F, BitResultOpSewData> or std::is_same_v<F, AccumulatorOp> or
    std::is_same_v<F, AccumulatorOpSewData> or std::is_same_v<F, MaskOp> or std::is_same_v<F, UnaryOp> or
    std::is_same_v<F, UnaryOpSewData> or FixedPointOp<F> or MaskDataOp<F>;

inline constexpr uint64_t add_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs + rhs;
}

inline constexpr uint64_t sub_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs - rhs;
}

inline constexpr uint64_t rsub_int(uint64_t const lhs, uint64_t const rhs)
{
    return rhs - lhs;
}

// ValueResultOpMaskData
// Regular operations that take in a mask bit (v0)
// e.g. vmerge, vadc, vsbc
inline constexpr uint64_t adc_int(uint64_t const lhs, uint64_t const rhs, Bit carry)
{
    return lhs + rhs + carry;
}

inline constexpr uint64_t sbc_int(uint64_t const lhs, uint64_t const rhs, Bit borrow)
{
    return lhs - rhs - borrow;
}

inline constexpr uint64_t merge(uint64_t const lhs, uint64_t const rhs, Bit choice)
{
    return choice ? rhs : lhs;
}

inline constexpr Bit madc(uint64_t const lhs, uint64_t const rhs, SewType const sew, Bit const carry)
{
    auto const result = lhs + rhs + carry;

    auto const msb_lhs = msb_is_set(lhs, to_underlying(sew));
    auto const msb_rhs = msb_is_set(rhs, to_underlying(sew));
    auto const msb_result = msb_is_set(result, to_underlying(sew));

    // Carry out if:
    // - MSB of both operands are set
    // - MSB of one operand is set, but result MSB is not set
    return (msb_lhs && msb_rhs) || (msb_lhs && !msb_rhs && !msb_result) || (!msb_lhs && msb_rhs && !msb_result);
}

inline constexpr Bit msbc(uint64_t const lhs, uint64_t const rhs, SewType const sew, Bit const borrow)
{
    auto const result = lhs - rhs - borrow;

    auto const msb_lhs = msb_is_set(lhs, to_underlying(sew));
    auto const msb_rhs = msb_is_set(rhs, to_underlying(sew));
    auto const msb_result = msb_is_set(result, to_underlying(sew));

    // Borrow out if:
    // - MSB of rhs is set and MSB of lhs is not set
    // - MSB of result is set and MSB of lhs = MSB of rhs
    return (!msb_lhs && msb_rhs) || (msb_lhs && msb_rhs && msb_result) || (!msb_lhs && !msb_rhs && msb_result);
}

inline constexpr uint64_t and_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs & rhs;
}

inline constexpr uint64_t or_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs | rhs;
}

inline constexpr uint64_t xor_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs ^ rhs;
}

inline constexpr uint64_t sll_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    return lhs << (rhs & (to_underlying(sew) - 1));
}

inline constexpr uint64_t srl_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    return lhs >> (rhs & (to_underlying(sew) - 1));
}

inline constexpr uint64_t sra_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    return static_cast<int64_t>(lhs) >> (rhs & (to_underlying(sew) - 1));
}

inline constexpr Bit eq_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs == rhs;
};

inline constexpr Bit ne_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs != rhs;
};

inline constexpr Bit ltu_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs < rhs;
};

inline constexpr Bit lt_int(uint64_t const lhs, uint64_t const rhs)
{
    return static_cast<int64_t>(lhs) < static_cast<int64_t>(rhs);
};

inline constexpr Bit leu_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs <= rhs;
};

inline constexpr Bit le_int(uint64_t const lhs, uint64_t const rhs)
{
    return static_cast<int64_t>(lhs) <= static_cast<int64_t>(rhs);
};

inline constexpr Bit gtu_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs > rhs;
};

inline constexpr Bit gt_int(uint64_t const lhs, uint64_t const rhs)
{
    return static_cast<int64_t>(lhs) > static_cast<int64_t>(rhs);
};

// 11.9. Vector Integer Min/Max Instructions

inline constexpr uint64_t minu_int(uint64_t const lhs, uint64_t const rhs)
{
    return std::min(lhs, rhs);
}

inline constexpr uint64_t min_int(uint64_t const lhs, uint64_t const rhs)
{
    return std::min(static_cast<int64_t>(lhs), static_cast<int64_t>(rhs));
}

inline constexpr uint64_t maxu_int(uint64_t const lhs, uint64_t const rhs)
{
    return std::max(lhs, rhs);
}

inline constexpr uint64_t max_int(uint64_t const lhs, uint64_t const rhs)
{
    return std::max(static_cast<int64_t>(lhs), static_cast<int64_t>(rhs));
}

// 11.10. Vector Single-Width Integer Multiply Instructions &
// 11.12. Vector Widening Integer Multiply Instructions
// The product of two sign extended (or zero extended) operands of up to 32 bits fits in 64 bits, so SEW < 64 is
// computed in 64 bits. SEW = 64 needs the 128 bit product. `sew` is a constant in every instantiation of the
// iterators, so the compiler only keeps one of the two paths.

inline constexpr uint64_t mul_int(uint64_t const lhs, uint64_t const rhs)
{
    // The low bits of the product are the same for signed and unsigned operands. Unsigned has no overflow.
    return lhs * rhs;
};

inline constexpr uint64_t mulu_int(uint64_t const lhs, uint64_t const rhs)
{
    return lhs * rhs;
};

inline constexpr uint64_t mulsu_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    // rhs is sign extended when read from the vector register, so mask it off again
    return lhs * (rhs & get_n_bit_mask(to_underlying(sew)));
};

inline constexpr uint64_t mulh_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    if (sew == SewType::sew_64)
    {
        auto const product = static_cast<int128_t>(static_cast<int64_t>(lhs)) * static_cast<int64_t>(rhs);
        return static_cast<uint64_t>(product >> 64);
    }
    return (static_cast<int64_t>(lhs) * static_cast<int64_t>(rhs)) >> to_underlying(sew);
};

inline constexpr uint64_t mulhu_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    if (sew == SewType::sew_64)
    {
        return static_cast<uint64_t>((static_cast<uint128_t>(lhs) * rhs) >> 64);
    }
    return (lhs * rhs) >> to_underlying(sew);
};

inline constexpr uint64_t mulhsu_int(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    if (sew == SewType::sew_64)
    {
        auto const product = static_cast<int128_t>(static_cast<int64_t>(lhs)) * static_cast<int128_t>(rhs);
        return static_cast<uint64_t>(product >> 64);
    }
    // rhs is sign extended when read from the vector register, so mask it off again
    return (lhs * (rhs & get_n_bit_mask(to_underlying(sew)))) >> to_underlying(sew);
};

/* 11.11. Vector Integer Divide Instructions */
inline constexpr uint64_t divu_int(uint64_t const lhs, uint64_t const rhs)
{
    // Divide by zero case
    if (rhs == 0)
    {
        return -1;
    }
    return lhs / rhs;
};

inline constexpr uint64_t div_int(uint64_t const lhs, uint64_t const rhs)
{
    // Divide by zero case
    if (rhs == 0)
    {
        return -1;
    }

    // Overflow case
    if ((static_cast<int64_t>(lhs) == std::numeric_limits<int64_t>::min()) && (static_cast<int64_t>(rhs) == -1))
    {
        return lhs;
    }
    return static_cast<int64_t>(lhs) / static_cast<int64_t>(rhs);
};

inline constexpr uint64_t remu_int(uint64_t const lhs, uint64_t const rhs)
{
    // Divide by zero case
    if (rhs == 0)
    {
        return lhs;
    }
    return lhs % rhs;
};

inline constexpr uint64_t rem_int(uint64_t const lhs, uint64_t const rhs)
{
    // Divide by zero case
    if (rhs == 0)
    {
        return lhs;
    }
    // Overflow case
    if ((static_cast<int64_t>(lhs) == std::numeric_limits<int64_t>::min()) && (static_cast<int64_t>(rhs) == -1))
    {
        return 0;
    }
    return static_cast<int64_t>(lhs) % static_cast<int64_t>(rhs);
};

inline constexpr uint64_t macc(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator)
{
    return accumulator + (lhs * rhs);
}

inline constexpr uint64_t maccsu(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator, SewType const sew)
{
    // rhs is sign extended when read from the vector register, so mask it off again
    return accumulator + (lhs * (rhs & get_n_bit_mask(to_underlying(sew))));
}

inline constexpr uint64_t maccus(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator, SewType const sew)
{
    // lhs is sign extended when read from the vector register, so mask it off again
    return accumulator + ((lhs & get_n_bit_mask(to_underlying(sew))) * rhs);
}

inline constexpr uint64_t nmsac(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator)
{
    return accumulator - (lhs * rhs);
}

inline constexpr uint64_t madd(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator)
{
    return rhs + (lhs * accumulator);
}

inline constexpr uint64_t nmsub(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator)
{
    return rhs - (lhs * accumulator);
}

// 12. Vector Fixed-Point Arithmetic Instructions

// Helpers

/**
 * @brief Saturates a value to the nearest sew bit boundary
 */
inline constexpr int64_t saturate_boundary_signed(int64_t value, uint8_t sew)
{
    // E.g. 8 bit:
    // Upper bound = 0111 1111
    // Lower bound = 1000 0000
    // Lower bound is extended to 64 bit, so just AND -1 with the inverted upper bound
    int64_t upper_bound = get_n_bit_mask(sew - 1);
    int64_t lower_bound = -1_i64 & (~upper_bound);
    return std::clamp(value, lower_bound, upper_bound);
}

/**
 * @brief Saturates a value to the unsigned sew bit boundary
 */
inline constexpr uint64_t saturate_boundary_unsigned(uint64_t value, uint8_t sew)
{
    auto upper_bound = get_n_bit_mask(sew);
    return (value <= upper_bound) ? value : upper_bound;
}

inline constexpr SatResult sadd(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{

    uint64_t const res = lhs + rhs;
    auto msb_lhs = msb_is_set(lhs, to_underlying(sew));
    auto msb_rhs = msb_is_set(rhs, to_underlying(sew));
    auto msb_res = msb_is_set(res, to_underlying(sew));

    if (msb_lhs && msb_rhs && !msb_res)
    {
        // Negative overflow
        return { get_min_signed(to_underlying(sew)), true };
    }

    if (!msb_lhs && !msb_rhs && msb_res)
    {
        // Positive overflow
        return { get_n_bit_mask(to_underlying(sew) - 1), true };
    }

    return { res, false };
};

inline constexpr SatResult saddu(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{

    auto const sew_mask = get_n_bit_mask(to_underlying(sew));
    uint64_t const res = (lhs + rhs) & sew_mask;
    auto const sat = res < lhs;
    // If saturating, OR result with sew mask, otherwise with 0
    return { res | (sat * sew_mask), sat };
};

inline constexpr SatResult ssub(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    // Unsigned, as the signed subtraction overflows at SEW = 64
    uint64_t const res = lhs - rhs;
    auto msb_lhs = msb_is_set(lhs, to_underlying(sew));
    auto msb_rhs = msb_is_set(rhs, to_underlying(sew));
    auto msb_res = msb_is_set(res, to_underlying(sew));

    if (msb_lhs && !msb_rhs && !msb_res)
    {
        // Negative overflow
        return { get_min_signed(to_underlying(sew)), true };
    }

    if (!msb_lhs && msb_rhs && msb_res)
    {
        // Positive overflow
        return { get_n_bit_mask(to_underlying(sew) - 1), true };
    }

    return { res, false };
};

inline constexpr SatResult ssubu(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    auto const sew_mask = get_n_bit_mask(to_underlying(sew));
    auto const res = (lhs - rhs) & sew_mask;
    auto const sat = res > lhs;
    // If saturating, sat - 1 is 0, so result is clamped to 0
    // If not saturating, sat - 1 is -1 (all ones), so result stays the same
    return { res & (sat - 1), sat };
};

/* 12.2. Vector Single-Width Averaging Add and Subtract */

/**
 * @brief Shifts value right by d bits and rounds according to vxrm (spec 3.8, roundoff_unsigned/signed).
 *
 * T is the type of the value (signed for an arithmetic shift), U the unsigned type of the same width, which the
 * bit tests use. d must be smaller than the width of T.
 */
template <typename T, typename U>
inline constexpr T roundoff(T const value, unsigned const d, FPRoundingMode const rounding_mode)
{
    if (d == 0)
    {
        return value;
    }
    auto const bits = static_cast<U>(value);
    U const one = 1;
    bool const guard = static_cast<bool>((bits >> (d - 1)) & one); // v[d-1]
    bool const lsb = static_cast<bool>((bits >> d) & one);         // v[d]
    bool const sticky = (bits & ((one << (d - 1)) - one)) != 0;    // v[d-2:0] != 0

    bool increment = false;
    switch (rounding_mode)
    {
    case FPRoundingMode::rnu:
        increment = guard;
        break;
    case FPRoundingMode::rne:
        increment = guard && (sticky || lsb);
        break;
    case FPRoundingMode::rdn:
        break;
    case FPRoundingMode::rod:
        increment = !lsb && (guard || sticky);
        break;
    }
    return static_cast<T>((value >> d) + static_cast<T>(increment));
}

inline constexpr uint64_t roundoff_unsigned(uint64_t const value, uint8_t const rounding_bits,
                                            FPRoundingMode const rounding_mode)
{
    return roundoff<uint64_t, uint64_t>(value, rounding_bits, rounding_mode);
}

inline constexpr int64_t roundoff_signed(int64_t const value, uint8_t const rounding_bits,
                                         FPRoundingMode const rounding_mode)
{
    return roundoff<int64_t, uint64_t>(value, rounding_bits, rounding_mode);
}

// The averaging operations need one bit more than SEW for the sum or difference. Operands of SEW < 64 are sign
// (or zero) extended to 64 bits, so 64 bits are enough, SEW = 64 needs 128 bits. The result is (sum >> 1), so it
// fits SEW bits again. `sew` is a constant in every instantiation of the iterators.

inline constexpr uint64_t aadd(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                               FPRoundingMode const rounding_mode)
{
    if (sew == SewType::sew_64)
    {
        auto const res = static_cast<int128_t>(static_cast<int64_t>(lhs)) + static_cast<int64_t>(rhs);
        return static_cast<uint64_t>(roundoff<int128_t, uint128_t>(res, 1, rounding_mode));
    }
    return roundoff_signed(static_cast<int64_t>(lhs + rhs), 1, rounding_mode);
};

inline constexpr uint64_t aaddu(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                                FPRoundingMode const rounding_mode)
{
    if (sew == SewType::sew_64)
    {
        auto const res = static_cast<uint128_t>(lhs) + rhs;
        return static_cast<uint64_t>(roundoff<uint128_t, uint128_t>(res, 1, rounding_mode));
    }
    return roundoff_unsigned(lhs + rhs, 1, rounding_mode);
};

inline constexpr uint64_t asub(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                               FPRoundingMode const rounding_mode)
{
    if (sew == SewType::sew_64)
    {
        auto const res = static_cast<int128_t>(static_cast<int64_t>(lhs)) - static_cast<int64_t>(rhs);
        return static_cast<uint64_t>(roundoff<int128_t, uint128_t>(res, 1, rounding_mode));
    }
    return roundoff_signed(static_cast<int64_t>(lhs - rhs), 1, rounding_mode);
};

inline constexpr uint64_t asubu(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                                FPRoundingMode const rounding_mode)
{
    if (sew == SewType::sew_64)
    {
        // The difference may be negative: compute it as a signed 65 bit value, the low SEW bits of the result
        // are the same for an arithmetic and a logical shift
        auto const res = static_cast<int128_t>(lhs) - static_cast<int128_t>(rhs);
        return static_cast<uint64_t>(roundoff<int128_t, uint128_t>(res, 1, rounding_mode));
    }
    return roundoff_unsigned(lhs - rhs, 1, rounding_mode);
};

/* 12.3. Vector Single-Width Fractional Multiply with Rounding and Saturation */
inline constexpr SatResult smul(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                                FPRoundingMode const rounding_mode)
{
    if (sew == SewType::sew_64)
    {
        // The 128 bit product, shifted right by 63, can only exceed the int64_t range for INT64_MIN * INT64_MIN
        auto const product = static_cast<int128_t>(static_cast<int64_t>(lhs)) * static_cast<int64_t>(rhs);
        auto const res = roundoff<int128_t, uint128_t>(product, 63, rounding_mode);
        auto constexpr max = static_cast<int128_t>(std::numeric_limits<int64_t>::max());
        auto constexpr min = static_cast<int128_t>(std::numeric_limits<int64_t>::min());
        auto const clamped_res = std::clamp(res, min, max);
        return { static_cast<uint64_t>(clamped_res), clamped_res != res };
    }
    auto res = (static_cast<int64_t>(lhs) * static_cast<int64_t>(rhs));
    res = roundoff_signed(res, to_underlying(sew) - 1, rounding_mode);
    auto const clamped_res = saturate_boundary_signed(res, to_underlying(sew));
    return { static_cast<uint64_t>(clamped_res), clamped_res != res };
};

/* 12.4. Vector Single-Width Scaling Shift Instructions */
inline constexpr uint64_t ssrl(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                               FPRoundingMode const rounding_mode)
{
    // Masking with sew - 1 will provide a bitmask that only uses the lower lg2(SEW) bits.
    auto shiftamount = rhs & (to_underlying(sew) - 1);
    return roundoff_unsigned(lhs, shiftamount, rounding_mode);
};

inline constexpr uint64_t ssra(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                               FPRoundingMode const rounding_mode)
{
    // Masking with sew - 1 will provide a bitmask that only uses the lower lg2(SEW) bits.
    auto shiftamount = rhs & (to_underlying(sew) - 1);
    return roundoff_signed(lhs, shiftamount, rounding_mode);
};

/* 12.5. Vector Narrowing Fixed-Point Clip Instructions */

inline constexpr SatResult clip(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                                FPRoundingMode const rounding_mode)
{
    // SEW is already doubled in the iterator (narrowing_sat_..._iterate())
    auto shiftamount = rhs & (to_underlying(sew) - 1);
    auto res = roundoff_signed(lhs, shiftamount, rounding_mode);
    auto clamped_res = saturate_boundary_signed(res, to_underlying(sew) >> 1);
    return { static_cast<uint64_t>(clamped_res), clamped_res != res };
};

inline constexpr SatResult clipu(uint64_t const lhs, uint64_t const rhs, SewType const sew,
                                 FPRoundingMode const rounding_mode)
{
    auto shiftamount = rhs & (to_underlying(sew) - 1);
    auto res = roundoff_unsigned(lhs, shiftamount, rounding_mode);
    auto clamped_res = saturate_boundary_unsigned(res, to_underlying(sew) >> 1);
    return { clamped_res, clamped_res != res };
};

// 15. Vector Mask Instructions
// 15.1. Vector Mask-Register Logical Instructions
inline constexpr Bit and_mask(Bit lhs, Bit rhs)
{
    return lhs && rhs;
}

inline constexpr Bit nand_mask(Bit lhs, Bit rhs)
{
    return !(lhs && rhs);
}

inline constexpr Bit andn_mask(Bit lhs, Bit rhs)
{
    return lhs && (!rhs);
}

inline constexpr Bit xor_mask(Bit lhs, Bit rhs)
{
    return lhs != rhs;
}

inline constexpr Bit or_mask(Bit lhs, Bit rhs)
{
    return lhs || rhs;
}

inline constexpr Bit nor_mask(Bit lhs, Bit rhs)
{
    return !(lhs || rhs);
}

inline constexpr Bit orn_mask(Bit lhs, Bit rhs)
{
    return lhs || (!rhs);
}

inline constexpr Bit xnor_mask(Bit lhs, Bit rhs)
{
    return lhs == rhs;
}

/*
============================================================================================================
The following code is copied from or heavily inspired by https://github.com/ics-jku/riscv-vp-plusplus
Therefore, this marks the start of the following copyright notice:
Copyright (c) 2017-2018 Group of Computer Architecture, University of Bremen <riscv@systemc-verification.org>
Copyright (c) 2022-2023 Intitute for Complex Systems, Johannes Kepler University Linz <ics-office@jku.at>
============================================================================================================
*/
inline constexpr uint64_t add_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_add(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_add(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_add(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t sub_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_sub(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_sub(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_sub(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t rsub_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_sub(f16(rhs), f16(lhs)).v;
        break;
    case 32:
        return f32_sub(f32(rhs), f32(lhs)).v;
        break;
    case 64:
        return f64_sub(f64(rhs), f64(lhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wadd_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_add(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs))).v;
        break;
    case 32:
        return f64_add(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wsub_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_sub(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs))).v;
        break;
    case 32:
        return f64_sub(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wadd_w_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_add(f32(lhs), f16_to_f32(f16(rhs))).v;
        break;
    case 32:
        return f64_add(f64(lhs), f32_to_f64(f32(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wsub_w_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_sub(f32(lhs), f16_to_f32(f16(rhs))).v;
        break;
    case 32:
        return f64_sub(f64(lhs), f32_to_f64(f32(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.4. Vector Single-Width Floating-Point Multiply/Divide Instructions */
inline constexpr uint64_t mul_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mul(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_mul(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_mul(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t div_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_div(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_div(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_div(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t rdiv_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_div(f16(rhs), f16(lhs)).v;
        break;
    case 32:
        return f32_div(f32(rhs), f32(lhs)).v;
        break;
    case 64:
        return f64_div(f64(rhs), f64(lhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.5. Vector Widening Floating-Point Multiply */
inline constexpr uint64_t wmul_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_mul(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs))).v;
        break;
    case 32:
        return f64_mul(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.6. Vector Single-Width Floating-Point Fused Multiply-Add Instructions */
inline constexpr uint64_t macc_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                     SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(lhs), f16(rhs), f16(accumulator)).v;
        break;
    case 32:
        return f32_mulAdd(f32(lhs), f32(rhs), f32(accumulator)).v;
        break;
    case 64:
        return f64_mulAdd(f64(lhs), f64(rhs), f64(accumulator)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t nmacc_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                      SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(lhs), f16_neg(f16(rhs)), f16_neg(f16(accumulator))).v;
        break;
    case 32:
        return f32_mulAdd(f32(lhs), f32_neg(f32(rhs)), f32_neg(f32(accumulator))).v;
        break;
    case 64:
        return f64_mulAdd(f64(lhs), f64_neg(f64(rhs)), f64_neg(f64(accumulator))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t msac_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                     SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(lhs), f16(rhs), f16_neg(f16(accumulator))).v;
        break;
    case 32:
        return f32_mulAdd(f32(lhs), f32(rhs), f32_neg(f32(accumulator))).v;
        break;
    case 64:
        return f64_mulAdd(f64(lhs), f64(rhs), f64_neg(f64(accumulator))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t nmsac_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                      SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(lhs), f16_neg(f16(rhs)), f16(accumulator)).v;
        break;
    case 32:
        return f32_mulAdd(f32(lhs), f32_neg(f32(rhs)), f32(accumulator)).v;
        break;
    case 64:
        return f64_mulAdd(f64(lhs), f64_neg(f64(rhs)), f64(accumulator)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t madd_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                     SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(accumulator), f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_mulAdd(f32(accumulator), f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_mulAdd(f64(accumulator), f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t nmadd_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                      SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(accumulator), f16_neg(f16(lhs)), f16_neg(f16(rhs))).v;
        break;
    case 32:
        return f32_mulAdd(f32(accumulator), f32_neg(f32(lhs)), f32_neg(f32(rhs))).v;
        break;
    case 64:
        return f64_mulAdd(f64(accumulator), f64_neg(f64(lhs)), f64_neg(f64(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t msub_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                     SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(accumulator), f16(lhs), f16_neg(f16(rhs))).v;
        break;
    case 32:
        return f32_mulAdd(f32(accumulator), f32(lhs), f32_neg(f32(rhs))).v;
        break;
    case 64:
        return f64_mulAdd(f64(accumulator), f64(lhs), f64_neg(f64(rhs))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t nmsub_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                      SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_mulAdd(f16(accumulator), f16_neg(f16(lhs)), f16(rhs)).v;
        break;
    case 32:
        return f32_mulAdd(f32(accumulator), f32_neg(f32(lhs)), f32(rhs)).v;
        break;
    case 64:
        return f64_mulAdd(f64(accumulator), f64_neg(f64(lhs)), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.7. Vector Widening Floating-Point Fused Multiply-Add Instructions */
inline constexpr uint64_t wmacc_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                      SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs)), f32(accumulator)).v;
        break;
    case 32:
        return f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs)), f64(accumulator)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wnmacc_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                       SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16_neg(f16(rhs))), f32_neg(f32(accumulator))).v;
        break;
    case 32:
        return f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32_neg(f32(rhs))), f64_neg(f64(accumulator))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wmsac_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                      SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16(rhs)), f32_neg(f32(accumulator))).v;
        break;
    case 32:
        return f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32(rhs)), f64_neg(f64(accumulator))).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t wnmsac_float(uint64_t const lhs, uint64_t const rhs, uint64_t const accumulator,
                                       SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_mulAdd(f16_to_f32(f16(lhs)), f16_to_f32(f16_neg(f16(rhs))), f32(accumulator)).v;
        break;
    case 32:
        return f64_mulAdd(f32_to_f64(f32(lhs)), f32_to_f64(f32_neg(f32(rhs))), f64(accumulator)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.8. Vector Floating-Point Square-Root Instruction */
inline constexpr uint64_t sqrt_float(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_sqrt(f16(lhs)).v;
        break;
    case 32:
        return f32_sqrt(f32(lhs)).v;
        break;
    case 64:
        return f64_sqrt(f64(lhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.9. Vector Floating-Point Reciprocal Square-Root Estimate Instruction */
inline constexpr uint64_t rsqrt7_float(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_rsqrte7(f16(lhs)).v;
        break;
    case 32:
        return f32_rsqrte7(f32(lhs)).v;
        break;
    case 64:
        return f64_rsqrte7(f64(lhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.10. Vector Floating-Point Reciprocal Estimate Instruction */
inline constexpr uint64_t rec7_float(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_recip7(f16(lhs)).v;
        break;
    case 32:
        return f32_recip7(f32(lhs)).v;
        break;
    case 64:
        return f64_recip7(f64(lhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.11. Vector Floating-Point MIN/MAX Instructions */
inline constexpr uint64_t min_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_min(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_min(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_min(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t max_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_max(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_max(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_max(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};
/* End 13.11. */

/* 13.12. Vector Floating-Point Sign-Injection Instructions */
inline constexpr uint64_t sgnj_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_sgnj(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_sgnj(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_sgnj(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t sgnjn_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_sgnjn(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_sgnjn(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_sgnjn(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

inline constexpr uint64_t sgnjx_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_sgnjx(f16(lhs), f16(rhs)).v;
        break;
    case 32:
        return f32_sgnjx(f32(lhs), f32(rhs)).v;
        break;
    case 64:
        return f64_sgnjx(f64(lhs), f64(rhs)).v;
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};
/* End 13.12. */

/* 13.13. Vector Floating-Point Compare Instructions */
inline constexpr Bit eq_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_eq(f16(lhs), f16(rhs));
    case 32:
        return f32_eq(f32(lhs), f32(rhs));
    case 64:
        return f64_eq(f64(lhs), f64(rhs));
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return false;
};

inline constexpr Bit ne_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return !f16_eq(f16(lhs), f16(rhs));
    case 32:
        return !f32_eq(f32(lhs), f32(rhs));
    case 64:
        return !f64_eq(f64(lhs), f64(rhs));
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return false;
};

inline constexpr Bit lt_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_lt(f16(lhs), f16(rhs));
    case 32:
        return f32_lt(f32(lhs), f32(rhs));
    case 64:
        return f64_lt(f64(lhs), f64(rhs));
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return false;
};

inline constexpr Bit le_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_le(f16(lhs), f16(rhs));
    case 32:
        return f32_le(f32(lhs), f32(rhs));
    case 64:
        return f64_le(f64(lhs), f64(rhs));
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return false;
};

inline constexpr Bit gt_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_lt(f16(rhs), f16(lhs));
    case 32:
        return f32_lt(f32(rhs), f32(lhs));
    case 64:
        return f64_lt(f64(rhs), f64(lhs));
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return false;
};

inline constexpr Bit ge_float(uint64_t const lhs, uint64_t const rhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_le(f16(rhs), f16(lhs));
    case 32:
        return f32_le(f32(rhs), f32(lhs));
    case 64:
        return f64_le(f64(rhs), f64(lhs));
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return false;
};
/* End 13.13. */

/* 13.14. Vector Floating-Point Classify Instruction */
inline constexpr uint64_t classify_float(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return 0 | f16_classify(f16(lhs));
        break;
    case 32:
        return 0 | f32_classify(f32(lhs));
        break;
    case 64:
        return 0 | f64_classify(f64(lhs));
        break;
    default:
        // Unreachable: the instructions check SEW first (is_fp_sew in softvector.cpp)
        break;
    }
    return 0;
};

/* 13.17. Single-Width Floating-Point/Integer Type-Convert Instructions */
// Float to (un)signed int, same width
inline constexpr uint64_t convert_xu_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_ui16(f16(lhs), softfloat_roundingMode, true);
    case 32:
        return f32_to_ui32(f32(lhs), softfloat_roundingMode, true);
    case 64:
        return f64_to_ui64(f64(lhs), softfloat_roundingMode, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_x_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_i16(f16(lhs), softfloat_roundingMode, true);
    case 32:
        return f32_to_i32(f32(lhs), softfloat_roundingMode, true);
    case 64:
        return f64_to_i64(f64(lhs), softfloat_roundingMode, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_rtz_xu_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_ui16(f16(lhs), softfloat_round_minMag, true);
    case 32:
        return f32_to_ui32(f32(lhs), softfloat_round_minMag, true);
    case 64:
        return f64_to_ui64(f64(lhs), softfloat_round_minMag, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_rtz_x_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_i16(f16(lhs), softfloat_round_minMag, true);
    case 32:
        return f32_to_i32(f32(lhs), softfloat_round_minMag, true);
    case 64:
        return f64_to_i64(f64(lhs), softfloat_round_minMag, true);
    default:
        break;
    }
    return 0;
};

// (Un)signed int to float, same width
inline constexpr uint64_t convert_f_xu(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return ui32_to_f16(lhs).v;
    case 32:
        return ui32_to_f32(lhs).v;
    case 64:
        return ui64_to_f64(lhs).v;
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_f_x(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return i32_to_f16(static_cast<int16_t>(lhs)).v;
    case 32:
        return i32_to_f32(static_cast<int32_t>(lhs)).v;
    case 64:
        return i64_to_f64(static_cast<int64_t>(lhs)).v;
    default:
        break;
    }
    return 0;
};
/* End 13.17. */

/* 13.18. Widening Floating-Point/Integer Type-Convert Instructions */
// Float to (un)signed int, widening
inline constexpr uint64_t convert_widening_xu_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_ui32(f16(lhs), softfloat_roundingMode, true);
    case 32:
        return f32_to_ui64(f32(lhs), softfloat_roundingMode, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_widening_x_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_i32(f16(lhs), softfloat_roundingMode, true);
    case 32:
        return f32_to_i64(f32(lhs), softfloat_roundingMode, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_widening_rtz_xu_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_ui32(f16(lhs), softfloat_round_minMag, true);
    case 32:
        return f32_to_ui64(f32(lhs), softfloat_round_minMag, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_widening_rtz_x_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_i32(f16(lhs), softfloat_round_minMag, true);
    case 32:
        return f32_to_i64(f32(lhs), softfloat_round_minMag, true);
    default:
        break;
    }
    return 0;
};

// (Un)signed int to float, widening
inline constexpr uint64_t convert_widening_f_xu(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return ui32_to_f32(lhs).v;
    case 32:
        return ui32_to_f64(lhs).v;
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_widening_f_x(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return i32_to_f32(static_cast<int16_t>(lhs)).v;
    case 32:
        return i32_to_f64(static_cast<int32_t>(lhs)).v;
    default:
        break;
    }
    return 0;
};

// Float to float, widening
inline constexpr uint64_t convert_widening_f_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f16_to_f32(f16(lhs)).v;
    case 32:
        return f32_to_f64(f32(lhs)).v;
    default:
        break;
    }
    return 0;
};
/* End 13.18. */

/* 13.19. Narrowing Floating-Point/Integer Type-Convert Instructions */
// Float to (un)signed int, narrowing
inline constexpr uint64_t convert_narrowing_xu_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_to_ui16(f32(lhs), softfloat_roundingMode, true);
    case 32:
        return f64_to_ui32(f64(lhs), softfloat_roundingMode, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_narrowing_x_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_to_i16(f32(lhs), softfloat_roundingMode, true);
    case 32:
        return f64_to_i32(f64(lhs), softfloat_roundingMode, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_narrowing_rtz_xu_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_to_ui16(f32(lhs), softfloat_round_minMag, true);
    case 32:
        return f64_to_ui32(f64(lhs), softfloat_round_minMag, true);
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_narrowing_rtz_x_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_to_i16(f32(lhs), softfloat_round_minMag, true);
    case 32:
        return f64_to_i32(f64(lhs), softfloat_round_minMag, true);
    default:
        break;
    }
    return 0;
};

// (Un)signed int to float, narrowing
inline constexpr uint64_t convert_narrowing_f_xu(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return ui32_to_f16(lhs).v;
    case 32:
        return ui64_to_f32(lhs).v;
    default:
        break;
    }
    return 0;
};

inline constexpr uint64_t convert_narrowing_f_x(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return i32_to_f16(lhs).v;
    case 32:
        return i64_to_f32(lhs).v;
    default:
        break;
    }
    return 0;
};

// Float to float, narrowing
inline constexpr uint64_t convert_narrowing_f_f(uint64_t const lhs, SewType const sew)
{
    switch (to_underlying(sew))
    {
    case 16:
        return f32_to_f16(f32(lhs)).v;
    case 32:
        return f64_to_f32(f64(lhs)).v;
    default:
        break;
    }
    return 0;
};
/* End 13.19. */
