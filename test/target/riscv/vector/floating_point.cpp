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
/// \file floating_point.cpp
/// \brief 13. Vector Floating-Point Instructions: results, exception flags, all rounding modes, NaN-boxed scalars
/// and the illegal SEWs. The references are scalar softfloat operations, so these tests check the vector side.
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

using namespace svtest;

namespace
{

// A reference in the format F of SEW: x = vs2[i], y = vs1[i] or f[rs1], z = vd[i]
#define FREF(expr)                                                    \
    []([[maybe_unused]] Ctx &c, u64 a, u64 b, u64 d) -> u64           \
    {                                                                 \
        return with_format(c.sew,                                     \
                           [&]<typename F>(F)                         \
                           {                                          \
                               [[maybe_unused]] F const x = as<F>(a); \
                               [[maybe_unused]] F const y = as<F>(b); \
                               [[maybe_unused]] F const z = as<F>(d); \
                               return bits(expr);                     \
                           });                                        \
    }

// A widening reference: x, y are SEW, X, Y the same widened to 2 * SEW, XW = vs2[i] and Z = vd[i] of 2 * SEW
#define FWREF(expr)                                                           \
    []([[maybe_unused]] Ctx &c, u64 a, u64 b, u64 d) -> u64                   \
    {                                                                         \
        return with_narrow_format(c.sew,                                      \
                                  [&]<typename F>(F)                          \
                                  {                                           \
                                      using G = Wider<F>;                     \
                                      [[maybe_unused]] F const x = as<F>(a);  \
                                      [[maybe_unused]] F const y = as<F>(b);  \
                                      [[maybe_unused]] G const XW = as<G>(a); \
                                      [[maybe_unused]] G const Z = as<G>(d);  \
                                      return bits(expr);                      \
                                  });                                         \
    }

#define FP_SINGLE W::Sew, W::Sew, W::Sew
#define FP_UNARY W::Sew, W::Sew, W::None
#define FP_WIDENING_UNARY W::Wide, W::Sew, W::None
#define FP_NARROWING_UNARY W::Sew, W::Wide, W::None

auto sign_bit(Ctx const &c) -> u64
{
    return u64{ 1 } << (c.sew - 1);
}

// Float of from bits to an integer of to bits
auto float_to_int(unsigned const from, unsigned const to, bool const is_signed, u64 const a, uint_fast8_t const rm)
    -> u64
{
    if (from == 16)
    {
        auto const f = as<float16_t>(a);
        if (to == 16)
        {
            return is_signed ? static_cast<u64>(f16_to_i16(f, rm, true)) : f16_to_ui16(f, rm, true);
        }
        return is_signed ? static_cast<u64>(f16_to_i32(f, rm, true)) : f16_to_ui32(f, rm, true);
    }
    if (from == 32)
    {
        auto const f = as<float32_t>(a);
        if (to == 16)
        {
            return is_signed ? static_cast<u64>(f32_to_i16(f, rm, true)) : f32_to_ui16(f, rm, true);
        }
        if (to == 32)
        {
            return is_signed ? static_cast<u64>(f32_to_i32(f, rm, true)) : f32_to_ui32(f, rm, true);
        }
        return is_signed ? static_cast<u64>(f32_to_i64(f, rm, true)) : f32_to_ui64(f, rm, true);
    }
    auto const f = as<float64_t>(a);
    if (to == 32)
    {
        return is_signed ? static_cast<u64>(f64_to_i32(f, rm, true)) : f64_to_ui32(f, rm, true);
    }
    return is_signed ? static_cast<u64>(f64_to_i64(f, rm, true)) : f64_to_ui64(f, rm, true);
}

// Integer of from bits to a float of to bits (rounded with softfloat_roundingMode)
auto int_to_float(unsigned const from, unsigned const to, bool const is_signed, u64 const a) -> u64
{
    auto const i32 = static_cast<int32_t>(sign_extend(a, from));
    auto const u32 = static_cast<uint32_t>(a);
    if (to == 16)
    {
        return is_signed ? i32_to_f16(i32).v : ui32_to_f16(u32).v;
    }
    if (to == 32)
    {
        if (from == 64)
        {
            return is_signed ? i64_to_f32(static_cast<int64_t>(a)).v : ui64_to_f32(a).v;
        }
        return is_signed ? i32_to_f32(i32).v : ui32_to_f32(u32).v;
    }
    if (from == 64)
    {
        return is_signed ? i64_to_f64(static_cast<int64_t>(a)).v : ui64_to_f64(a).v;
    }
    return is_signed ? i32_to_f64(i32).v : ui32_to_f64(u32).v;
}

auto float_to_float(unsigned const from, unsigned const to, u64 const a) -> u64
{
    if (from == 16)
    {
        return f16_to_f32(as<float16_t>(a)).v;
    }
    if (from == 32)
    {
        return to == 64 ? f32_to_f64(as<float32_t>(a)).v : f32_to_f16(as<float32_t>(a)).v;
    }
    return f64_to_f32(as<float64_t>(a)).v;
}

auto round_to_odd(Ctx const &c, u64 const a) -> u64
{
    softfloat_roundingMode = softfloat_round_odd;
    auto const result = float_to_float(2 * c.sew, c.sew, a);
    softfloat_roundingMode = c.rm;
    return result;
}

constexpr uint_fast8_t rtz = softfloat_round_minMag;

} // namespace

void test_floating_point()
{
    // clang-format off
    std::vector<Elementwise> const instructions{
        // 13.2. Single-width add/subtract
        { SV_FVV(vfadd_vv), FP_SINGLE, FREF(add(x, y)) },
        { SV_FVF(vfadd_vf), FP_SINGLE, FREF(add(x, y)) },
        { SV_FVV(vfsub_vv), FP_SINGLE, FREF(sub(x, y)) },
        { SV_FVF(vfsub_vf), FP_SINGLE, FREF(sub(x, y)) },
        { SV_FVF(vfrsub_vf), FP_SINGLE, FREF(sub(y, x)) },
        // 13.3. Widening add/subtract
        { SV_FVV(vfwadd_vv), WIDENING, FWREF(add(widen(x), widen(y))) },
        { SV_FVF(vfwadd_vf), WIDENING, FWREF(add(widen(x), widen(y))) },
        { SV_FVV(vfwsub_vv), WIDENING, FWREF(sub(widen(x), widen(y))) },
        { SV_FVF(vfwsub_vf), WIDENING, FWREF(sub(widen(x), widen(y))) },
        { SV_FVV(vfwadd_wv), WIDE_VS2, FWREF(add(XW, widen(y))) },
        { SV_FVF(vfwadd_wf), WIDE_VS2, FWREF(add(XW, widen(y))) },
        { SV_FVV(vfwsub_wv), WIDE_VS2, FWREF(sub(XW, widen(y))) },
        { SV_FVF(vfwsub_wf), WIDE_VS2, FWREF(sub(XW, widen(y))) },
        // 13.4. Single-width multiply/divide
        { SV_FVV(vfmul_vv), FP_SINGLE, FREF(mul(x, y)) },
        { SV_FVF(vfmul_vf), FP_SINGLE, FREF(mul(x, y)) },
        { SV_FVV(vfdiv_vv), FP_SINGLE, FREF(div(x, y)) },
        { SV_FVF(vfdiv_vf), FP_SINGLE, FREF(div(x, y)) },
        { SV_FVF(vfrdiv_vf), FP_SINGLE, FREF(div(y, x)) },
        // 13.5. Widening multiply
        { SV_FVV(vfwmul_vv), WIDENING, FWREF(mul(widen(x), widen(y))) },
        { SV_FVF(vfwmul_vf), WIDENING, FWREF(mul(widen(x), widen(y))) },
        // 13.6. Single-width fused multiply-add: y = vs1 or f, x = vs2, z = vd
        { SV_FVV(vfmacc_vv), FP_SINGLE, FREF(mul_add(y, x, z)) },
        { SV_FVF(vfmacc_vf), FP_SINGLE, FREF(mul_add(y, x, z)) },
        { SV_FVV(vfnmacc_vv), FP_SINGLE, FREF(mul_add(neg(y), x, neg(z))) },
        { SV_FVF(vfnmacc_vf), FP_SINGLE, FREF(mul_add(neg(y), x, neg(z))) },
        { SV_FVV(vfmsac_vv), FP_SINGLE, FREF(mul_add(y, x, neg(z))) },
        { SV_FVF(vfmsac_vf), FP_SINGLE, FREF(mul_add(y, x, neg(z))) },
        { SV_FVV(vfnmsac_vv), FP_SINGLE, FREF(mul_add(neg(y), x, z)) },
        { SV_FVF(vfnmsac_vf), FP_SINGLE, FREF(mul_add(neg(y), x, z)) },
        { SV_FVV(vfmadd_vv), FP_SINGLE, FREF(mul_add(y, z, x)) },
        { SV_FVF(vfmadd_vf), FP_SINGLE, FREF(mul_add(y, z, x)) },
        { SV_FVV(vfnmadd_vv), FP_SINGLE, FREF(mul_add(neg(y), z, neg(x))) },
        { SV_FVF(vfnmadd_vf), FP_SINGLE, FREF(mul_add(neg(y), z, neg(x))) },
        { SV_FVV(vfmsub_vv), FP_SINGLE, FREF(mul_add(y, z, neg(x))) },
        { SV_FVF(vfmsub_vf), FP_SINGLE, FREF(mul_add(y, z, neg(x))) },
        { SV_FVV(vfnmsub_vv), FP_SINGLE, FREF(mul_add(neg(y), z, x)) },
        { SV_FVF(vfnmsub_vf), FP_SINGLE, FREF(mul_add(neg(y), z, x)) },
        // 13.7. Widening fused multiply-add
        { SV_FVV(vfwmacc_vv), WIDENING, FWREF(mul_add(widen(y), widen(x), Z)) },
        { SV_FVF(vfwmacc_vf), WIDENING, FWREF(mul_add(widen(y), widen(x), Z)) },
        { SV_FVV(vfwnmacc_vv), WIDENING, FWREF(mul_add(neg(widen(y)), widen(x), neg(Z))) },
        { SV_FVF(vfwnmacc_vf), WIDENING, FWREF(mul_add(neg(widen(y)), widen(x), neg(Z))) },
        { SV_FVV(vfwmsac_vv), WIDENING, FWREF(mul_add(widen(y), widen(x), neg(Z))) },
        { SV_FVF(vfwmsac_vf), WIDENING, FWREF(mul_add(widen(y), widen(x), neg(Z))) },
        { SV_FVV(vfwnmsac_vv), WIDENING, FWREF(mul_add(neg(widen(y)), widen(x), Z)) },
        { SV_FVF(vfwnmsac_vf), WIDENING, FWREF(mul_add(neg(widen(y)), widen(x), Z)) },
        // 13.8. Square root, 13.9. reciprocal square-root estimate, 13.10. reciprocal estimate
        { SV_FV(vfsqrt_v), FP_UNARY, FREF(sqrt(x)) },
        { SV_FV(vfrsqrt7_v), FP_UNARY, FREF(rsqrte7(x)) },
        { SV_FV(vfrec7_v), FP_UNARY, FREF(recip7(x)) },
        // 13.11. Min/max
        { SV_FVV(vfmin_vv), FP_SINGLE, FREF(min(x, y)) },
        { SV_FVF(vfmin_vf), FP_SINGLE, FREF(min(x, y)) },
        { SV_FVV(vfmax_vv), FP_SINGLE, FREF(max(x, y)) },
        { SV_FVF(vfmax_vf), FP_SINGLE, FREF(max(x, y)) },
        // 13.12. Sign injection
        { SV_FVV(vfsgnj_vv), FP_SINGLE, REF((a & ~sign_bit(c)) | (b & sign_bit(c))) },
        { SV_FVF(vfsgnj_vf), FP_SINGLE, REF((a & ~sign_bit(c)) | (b & sign_bit(c))) },
        { SV_FVV(vfsgnjn_vv), FP_SINGLE, REF((a & ~sign_bit(c)) | (~b & sign_bit(c))) },
        { SV_FVF(vfsgnjn_vf), FP_SINGLE, REF((a & ~sign_bit(c)) | (~b & sign_bit(c))) },
        { SV_FVV(vfsgnjx_vv), FP_SINGLE, REF(a ^ (b & sign_bit(c))) },
        { SV_FVF(vfsgnjx_vf), FP_SINGLE, REF(a ^ (b & sign_bit(c))) },
        // 13.13. Compare
        { SV_FVV(vmfeq_vv), TO_MASK, FREF(u64{ eq(x, y) }) },
        { SV_FVF(vmfeq_vf), TO_MASK, FREF(u64{ eq(x, y) }) },
        { SV_FVV(vmfne_vv), TO_MASK, FREF(u64{ !eq(x, y) }) },
        { SV_FVF(vmfne_vf), TO_MASK, FREF(u64{ !eq(x, y) }) },
        { SV_FVV(vmflt_vv), TO_MASK, FREF(u64{ lt(x, y) }) },
        { SV_FVF(vmflt_vf), TO_MASK, FREF(u64{ lt(x, y) }) },
        { SV_FVV(vmfle_vv), TO_MASK, FREF(u64{ le(x, y) }) },
        { SV_FVF(vmfle_vf), TO_MASK, FREF(u64{ le(x, y) }) },
        { SV_FVF(vmfgt_vf), TO_MASK, FREF(u64{ lt(y, x) }) },
        { SV_FVF(vmfge_vf), TO_MASK, FREF(u64{ le(y, x) }) },
        // 13.14. Classify
        { SV_FV(vfclass_v), FP_UNARY, FREF(classify(x)) },
        // 13.15. Merge, 13.16. move
        { "vfmerge_vfm", Src::Float, V0::Always, Kind::FloatingPoint,
          SV_CALL(vfmerge_vfm(c.vf, c.fs, c.vtype, c.vd, c.vs2, c.rs1, c.vstart, c.vlen, c.vl, c.flen)), FP_SINGLE,
          REF(c.carry ? b : a) },
        { "vfmv_v_f", Src::Float, V0::Unmasked, Kind::FloatingPoint,
          SV_CALL(vfmv_v_f(c.vf, c.fs, c.vtype, c.vd, c.rs1, c.vstart, c.vlen, c.vl, c.flen)), W::Sew, W::None, W::Sew,
          REF(b) },
        // 13.17. Single-width conversions
        { SV_FV(vfcvt_xu_f_v), FP_UNARY, REF(float_to_int(c.sew, c.sew, false, a, c.rm)) },
        { SV_FV(vfcvt_x_f_v), FP_UNARY, REF(float_to_int(c.sew, c.sew, true, a, c.rm)) },
        { SV_FV(vfcvt_rtz_xu_f_v), FP_UNARY, REF(float_to_int(c.sew, c.sew, false, a, rtz)) },
        { SV_FV(vfcvt_rtz_x_f_v), FP_UNARY, REF(float_to_int(c.sew, c.sew, true, a, rtz)) },
        { SV_FV(vfcvt_f_xu_v), FP_UNARY, REF(int_to_float(c.sew, c.sew, false, a)) },
        { SV_FV(vfcvt_f_x_v), FP_UNARY, REF(int_to_float(c.sew, c.sew, true, a)) },
        // 13.18. Widening conversions
        { SV_FV(vfwcvt_xu_f_v), FP_WIDENING_UNARY, REF(float_to_int(c.sew, 2 * c.sew, false, a, c.rm)) },
        { SV_FV(vfwcvt_x_f_v), FP_WIDENING_UNARY, REF(float_to_int(c.sew, 2 * c.sew, true, a, c.rm)) },
        { SV_FV(vfwcvt_rtz_xu_f_v), FP_WIDENING_UNARY, REF(float_to_int(c.sew, 2 * c.sew, false, a, rtz)) },
        { SV_FV(vfwcvt_rtz_x_f_v), FP_WIDENING_UNARY, REF(float_to_int(c.sew, 2 * c.sew, true, a, rtz)) },
        { SV_FV(vfwcvt_f_xu_v), FP_WIDENING_UNARY, REF(int_to_float(c.sew, 2 * c.sew, false, a)) },
        { SV_FV(vfwcvt_f_x_v), FP_WIDENING_UNARY, REF(int_to_float(c.sew, 2 * c.sew, true, a)) },
        { SV_FV(vfwcvt_f_f_v), FP_WIDENING_UNARY, REF(float_to_float(c.sew, 2 * c.sew, a)) },
        // 13.19. Narrowing conversions
        { SV_FV(vfncvt_xu_f_w), FP_NARROWING_UNARY, REF(float_to_int(2 * c.sew, c.sew, false, a, c.rm)) },
        { SV_FV(vfncvt_x_f_w), FP_NARROWING_UNARY, REF(float_to_int(2 * c.sew, c.sew, true, a, c.rm)) },
        { SV_FV(vfncvt_rtz_xu_f_w), FP_NARROWING_UNARY, REF(float_to_int(2 * c.sew, c.sew, false, a, rtz)) },
        { SV_FV(vfncvt_rtz_x_f_w), FP_NARROWING_UNARY, REF(float_to_int(2 * c.sew, c.sew, true, a, rtz)) },
        { SV_FV(vfncvt_f_xu_w), FP_NARROWING_UNARY, REF(int_to_float(2 * c.sew, c.sew, false, a)) },
        { SV_FV(vfncvt_f_x_w), FP_NARROWING_UNARY, REF(int_to_float(2 * c.sew, c.sew, true, a)) },
        { SV_FV(vfncvt_f_f_w), FP_NARROWING_UNARY, REF(float_to_float(2 * c.sew, c.sew, a)) },
        { SV_FV(vfncvt_rod_f_f_w), FP_NARROWING_UNARY, REF(round_to_odd(c, a)) },
    };
    // clang-format on
    run(instructions);
}
