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
/// \file iterate.hpp
/// \brief Internal: element types, operands, mask iteration and the iterators
//////////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "operations.hpp"

#include "common.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

/* --- Element types --- */

// The element type of SEW Bits: the signedness of the instruction picks the operation's interpretation of the bits
template <unsigned Bits, SignType Sign>
using element_t = std::conditional_t<Sign == SignType::Signed, int_t<Bits>, uint_t<Bits>>;

// The SEWs an instruction is defined for: widening and narrowing instructions have no 2 * SEW for SEW = 64, and the
// floating-point formats start at half precision
template <unsigned... Bits>
struct SewList
{
};
using IntSews = SewList<8, 16, 32, 64>;
using WideIntSews = SewList<8, 16, 32>;
using FpSews = SewList<16, 32, 64>;
using WideFpSews = SewList<16, 32>;

// The element widths of the operands
enum class Widths
{
    Single,    // vd, vs2 and the second source SEW
    Widening,  // vd 2 * SEW
    WideVs2,   // vd and vs2 2 * SEW (the .w forms of the widening instructions)
    Narrowing, // vs2 2 * SEW
};

template <Widths W, typename T>
struct Layout
{
    using Vd = std::conditional_t<W == Widths::Widening || W == Widths::WideVs2, wider_t<T>, T>;
    using Vs2 = std::conditional_t<W == Widths::WideVs2 || W == Widths::Narrowing, wider_t<T>, T>;
    using Src1 = T;
};

template <Widths W>
using IntSewsFor = std::conditional_t<W == Widths::Single, IntSews, WideIntSews>;
template <Widths W>
using FpSewsFor = std::conditional_t<W == Widths::Single, FpSews, WideFpSews>;

/* --- Operands --- */

// The operands every vector instruction has
struct VectorInstruction
{
    void *vector_field;
    uint16_t vtype;
    uint8_t instruction_mask_bit;
    uint8_t vd;
    uint8_t vs2;
    uint32_t vstart;
    uint32_t vlen;
    uint32_t vl;
    uint8_t rounding_mode; // vxrm for the fixed-point instructions, frm for the floating-point ones

    // The elements of vector register `index` (of its register group), as T
    template <typename T>
    [[nodiscard]] auto reg(unsigned const index) const -> T *
    {
        return static_cast<T *>(static_cast<void *>(static_cast<uint8_t *>(vector_field) + (index * (vlen / 8))));
    }
};

// The second source operand: the vector register vs1, a scalar for all elements (x[rs1], f[rs1] or the immediate,
// extended to 64 bits), or none (unary instructions)
struct VectorSource
{
    uint8_t vs1;
};
struct ScalarSource
{
    uint64_t value;
};
struct NoSource
{
};

template <typename T>
struct VectorOperand
{
    T const *elements;
    auto operator[](size_t const i) const -> T { return elements[i]; }
};
template <typename T>
struct ScalarOperand
{
    T value;
    auto operator[](size_t /*i*/) const -> T { return value; }
};

template <typename T>
inline auto operand(VectorInstruction const &instruction, VectorSource const source) -> VectorOperand<T>
{
    return { instruction.reg<T>(source.vs1) };
}
template <typename T>
inline auto operand(VectorInstruction const & /*instruction*/, ScalarSource const source) -> ScalarOperand<T>
{
    // Truncates to SEW: x[rs1] is sign-extended to SEW or truncated to it (spec 10.1), as is the immediate
    return { static_cast<T>(source.value) };
}
template <typename T>
inline auto operand(VectorInstruction const & /*instruction*/, NoSource const source) -> NoSource
{
    return source;
}

// x[rs1], sign-extended to 64 bits
inline auto read_x(void const *const scalar_field, unsigned const xlen, unsigned const rs1) -> uint64_t
{
    if (xlen == 32)
    {
        return static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t const *>(scalar_field)[rs1]));
    }
    return static_cast<uint64_t const *>(scalar_field)[rs1];
}

template <ImmExtensionType Extension>
inline constexpr auto extend_immediate(uint8_t const imm) -> uint64_t
{
    return Extension == ImmExtensionType::SignExtend ? sign_extend_immediate(imm) : imm;
}

/* --- Masks --- */

// Mask bit i of a mask register
inline auto mask_bit(uint8_t const *const mask, size_t const i) -> bool
{
    return static_cast<bool>((mask[i / 8] >> (i % 8)) & 1);
}

// Writes the result bits of a mask-producing instruction one 64-bit word at a time instead of one bit at a time (a
// read-modify-write of vd for every element). Each word is written after the elements it holds the bits of, so
// after their sources (which may overlap vd) are read. Call flush() at the end.
class MaskWriter
{
  public:
    explicit MaskWriter(uint8_t *const mask) : mask_(mask) {}

    void set(size_t const i, bool const bit)
    {
        if (i / 64 != word_)
        {
            flush();
            word_ = i / 64;
        }
        bits_ |= static_cast<uint64_t>(bit) << (i % 64);
        written_ |= uint64_t{ 1 } << (i % 64);
    }

    // Writes the bytes with written bits only: a mask register can be shorter than 64 bits (VLEN = 32)
    void flush()
    {
        for (size_t byte = 0; written_ != 0; ++byte, written_ >>= 8, bits_ >>= 8)
        {
            auto const written = static_cast<uint8_t>(written_);
            if (written != 0)
            {
                auto &target = mask_[(word_ * 8) + byte];
                target = static_cast<uint8_t>((target & ~written) | (static_cast<uint8_t>(bits_) & written));
            }
        }
        bits_ = 0;
    }

  private:
    uint8_t *mask_;
    size_t word_ = 0;
    uint64_t bits_ = 0;
    uint64_t written_ = 0;
};

// ---------------------------------------------------------------------------
// Word-level masked iteration
//
// RVV masks are stored as a flat bit array over the vector register file: the
// mask bit for element `i` lives at `vector_elements[i / sew]` bit `i % sew`.
// Because the element type width equals `Sew`, a whole mask word of `Sew` lanes
// is exactly one element `vector_elements[g]`. We exploit this to process a
// group of `Sew` lanes at once:
//   * word == 0        -> every lane is inactive, skip the whole group (free),
//   * word == all ones -> every lane is active, run the body in a straight-line
//                         (branch-free, auto-vectorisable) inner loop,
//   * otherwise        -> per-lane fallback (identical to the old behaviour).
//
// `Grouped` is true only for masked (non-"mask-as-data") instructions, where an
// inactive lane must be left untouched. Mask-as-data and unmasked instructions
// use `Grouped == false` and simply run the body once per lane.
template <typename Elm, unsigned Sew, bool Grouped, typename Cb>
inline constexpr void mask_foreach(Elm const *const vf, std::size_t const lo, std::size_t const hi, Cb &&cb)
{
    if constexpr (!Grouped)
    {
        for (std::size_t i = lo; i < hi; ++i)
        {
            cb(i);
        }
        return;
    }

    if (hi <= lo)
    {
        return;
    }
    using U = std::make_unsigned_t<Elm>;
    constexpr U full = static_cast<U>(~static_cast<U>(0));
    std::size_t const g_first = lo / Sew;
    std::size_t const g_last = (hi - 1) / Sew;

    // Tier 1: a fully-active mask (the ideal dense case) degrades cleanly to the
    // flat unmasked loop, so the compiler auto-vectorises it exactly as well.
    {
        bool all = true;
        for (std::size_t g = g_first; g <= g_last; ++g)
        {
            if (static_cast<U>(vf[g]) != full)
            {
                all = false;
                break;
            }
        }
        if (all)
        {
            for (std::size_t i = lo; i < hi; ++i)
            {
                cb(i);
            }
            return;
        }
    }

    // Tier 2: skip all-zero words wholesale; otherwise run the body for every
    // active lane. Mixed words fall back to the per-lane behaviour.
    for (std::size_t g = g_first; g <= g_last; ++g)
    {
        U const w = static_cast<U>(vf[g]);
        if (w == 0)
        {
            continue;
        }
        std::size_t const g0 = g * Sew;
        std::size_t const b0 = g0 < lo ? lo : g0;
        std::size_t const b1 = (g0 + Sew) < hi ? (g0 + Sew) : hi;
        for (std::size_t i = b0; i < b1; ++i)
        {
            if (static_cast<bool>((w >> (i - g0)) & 1))
            {
                cb(i);
            }
        }
    }
}

// Masked: the elements whose v0 bit is set. Unmasked: all elements. Carry: all elements, with the v0 bit of each in
// ctx.carry (the carry or borrow in, or the merge selector)
template <MaskType Mask, typename Body>
inline void for_each_active(VectorInstruction const &instruction, OpContext &ctx, Body &&body)
{
    if constexpr (Mask == MaskType::Masked)
    {
        mask_foreach<uint64_t, 64, true>(instruction.reg<uint64_t const>(0), instruction.vstart, instruction.vl, body);
    }
    else
    {
        // Bounds in locals: the element stores may alias `instruction` (uint8_t, or int32_t and uint32_t), and a bound
        // reloaded in every iteration prevents vectorization
        size_t const vstart = instruction.vstart;
        size_t const vl = instruction.vl;
        auto const *const v0 = instruction.reg<uint8_t const>(0);
        for (size_t i = vstart; i < vl; ++i)
        {
            if constexpr (Mask == MaskType::Carry)
            {
                ctx.carry = mask_bit(v0, i);
            }
            body(i);
        }
    }
}

// The elements i in [begin, end) whose v0 bit is set if Mask is Masked, otherwise all of them, in increasing order
template <MaskType Mask, typename Body>
inline void for_each_element(VectorInstruction const &instruction, size_t const begin, size_t const end, Body &&body)
{
    mask_foreach<uint64_t, 64, Mask == MaskType::Masked>(instruction.reg<uint64_t const>(0), begin, end, body);
}

// The active elements i in [begin, end) of vd get value
template <MaskType Mask, typename T>
inline void fill_elements(VectorInstruction const &instruction, size_t const begin, size_t const end, T const value)
{
    if (begin >= end)
    {
        return;
    }
    auto *const vd = instruction.reg<T>(instruction.vd);
    if constexpr (Mask == MaskType::Unmasked)
    {
        std::fill(vd + begin, vd + end, value);
    }
    else
    {
        for_each_element<Mask>(instruction, begin, end, [&](size_t const i) { vd[i] = value; });
    }
}

/* --- Iterators --- */

// vd[i] = Op(vs2[i], src1[i]), Op(vs2[i]) for unary instructions, and vd[i] = Op(src1[i], vs2[i], vd[i]) for the
// multiply-adds. An operation with a bool result writes mask bit i of vd. Returns whether an element saturated.
template <Widths W, MaskType Mask, auto Op, typename T, typename Source>
inline auto elementwise(VectorInstruction const &instruction, Source const source) -> bool
{
    using L = Layout<W, T>;
    using Vd = typename L::Vd;
    auto *const vd = instruction.reg<Vd>(instruction.vd);
    MaskWriter vd_mask{ instruction.reg<uint8_t>(instruction.vd) };
    auto const *const vs2 = instruction.reg<typename L::Vs2>(instruction.vs2);
    auto const src1 = operand<typename L::Src1>(instruction, source);
    OpContext ctx{ .vxrm = static_cast<FPRoundingMode>(instruction.rounding_mode) };

    for_each_active<Mask>(instruction, ctx,
                          [&](size_t const i)
                          {
                              auto const result = [&]
                              {
                                  if constexpr (std::is_same_v<Source, NoSource>)
                                  {
                                      return Op(vs2[i], ctx);
                                  }
                                  else if constexpr (std::is_invocable_v<decltype(Op), typename L::Src1,
                                                                         typename L::Vs2, Vd, OpContext &>)
                                  {
                                      return Op(src1[i], vs2[i], vd[i], ctx);
                                  }
                                  else
                                  {
                                      return Op(vs2[i], src1[i], ctx);
                                  }
                              }();
                              if constexpr (std::is_same_v<decltype(result), bool const>)
                              {
                                  vd_mask.set(i, result);
                              }
                              else
                              {
                                  static_assert(std::is_same_v<decltype(result), Vd const>);
                                  vd[i] = result;
                              }
                          });
    vd_mask.flush();
    return ctx.saturated;
}

// vd[0] = Op(...Op(Op(vs1[0], vs2[0]), vs2[1])...), with a 2 * SEW wide accumulator for the widening reductions
template <Widths W, MaskType Mask, auto Op, typename T>
inline auto reduce(VectorInstruction const &instruction, VectorSource const vs1) -> bool
{
    using Accumulator = typename Layout<W, T>::Vd;
    if (instruction.vl == 0)
    {
        return false;
    }
    auto const *const vs2 = instruction.reg<T>(instruction.vs2);
    OpContext ctx{};
    auto accumulator = instruction.reg<Accumulator>(vs1.vs1)[0];
    for_each_active<Mask>(instruction, ctx, [&](size_t const i) { accumulator = Op(accumulator, vs2[i], ctx); });
    instruction.reg<Accumulator>(instruction.vd)[0] = accumulator;
    return false;
}

// The mask-register logical instructions: vd.mask[i] = Op(vs2.mask[i], vs1.mask[i]). (They are always unmasked: vm = 0
// is reserved, and applies the mask here.)
template <MaskType Mask, auto Op>
inline auto mask_logical(VectorInstruction const &instruction, VectorSource const vs1) -> bool
{
    MaskWriter vd{ instruction.reg<uint8_t>(instruction.vd) };
    auto const *const lhs = instruction.reg<uint8_t const>(instruction.vs2);
    auto const *const rhs = instruction.reg<uint8_t const>(vs1.vs1);
    OpContext ctx{};
    for_each_active<Mask>(instruction, ctx,
                          [&](size_t const i) { vd.set(i, Op(mask_bit(lhs, i), mask_bit(rhs, i), ctx)); });
    vd.flush();
    return false;
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
