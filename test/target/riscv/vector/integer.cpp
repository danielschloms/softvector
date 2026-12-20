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
/// \file integer.cpp
/// \brief 11. Vector Integer Arithmetic Instructions
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

using namespace svtest;

namespace
{

auto high_signed(Ctx const &c, i128 const product) -> u64
{
    return static_cast<u64>(product >> c.sew);
}

auto divide(Ctx const &c, u64 const a, u64 const b) -> u64
{
    i64 const x = sign_extend(a, c.sew);
    i64 const y = sign_extend(b, c.sew);
    if (y == 0)
    {
        return ~u64{ 0 };
    }
    if (y == -1 && x == sign_extend(u64{ 1 } << (c.sew - 1), c.sew))
    {
        return static_cast<u64>(x); // overflow: the dividend
    }
    return static_cast<u64>(x / y);
}

auto remainder(Ctx const &c, u64 const a, u64 const b) -> u64
{
    i64 const x = sign_extend(a, c.sew);
    i64 const y = sign_extend(b, c.sew);
    if (y == 0)
    {
        return a;
    }
    if (y == -1)
    {
        return 0;
    }
    return static_cast<u64>(x % y);
}

// The carry (borrow) out of a + b + carry (a - b - borrow) at SEW bits
auto carry_out(Ctx const &c, u64 const a, u64 const b) -> u64
{
    return static_cast<u64>(((u128{ a } + b + c.carry) >> c.sew) & 1U);
}

auto borrow_out(Ctx const &c, u64 const a, u64 const b) -> u64
{
    return static_cast<u64>(i128{ a } - i128{ b } - c.carry < 0);
}

// vext.vf<factor>: the vs1 field of the encoding
template <unsigned Encoding>
auto vext(Call const &c) -> uint8_t
{
    return vext_vf(c.vf, c.vtype, c.mbit, c.vd, c.vs2, Encoding, c.vstart, c.vlen, c.vl);
}

} // namespace

void test_integer()
{
    // clang-format off
    std::vector<Elementwise> const instructions{
        // 11.1. Single-width add and subtract
        { SV_VV(vadd_vv), SINGLE, REF(a + b) },
        { SV_VX(vadd_vx), SINGLE, REF(a + b) },
        { SV_VI(vadd_vi), SINGLE, REF(a + b) },
        { SV_VV(vsub_vv), SINGLE, REF(a - b) },
        { SV_VX(vsub_vx), SINGLE, REF(a - b) },
        { SV_VX(vrsub_vx), SINGLE, REF(b - a) },
        { SV_VI(vrsub_vi), SINGLE, REF(b - a) },
        // 11.2. Widening add and subtract
        { SV_VV(vwaddu_vv), WIDENING, REF(a + b) },
        { SV_VX(vwaddu_vx), WIDENING, REF(a + b) },
        { SV_VV(vwsubu_vv), WIDENING, REF(a - b) },
        { SV_VX(vwsubu_vx), WIDENING, REF(a - b) },
        { SV_VV(vwadd_vv), WIDENING, REF(S(a) + S(b)) },
        { SV_VX(vwadd_vx), WIDENING, REF(S(a) + S(b)) },
        { SV_VV(vwsub_vv), WIDENING, REF(S(a) - S(b)) },
        { SV_VX(vwsub_vx), WIDENING, REF(S(a) - S(b)) },
        { SV_VV(vwaddu_w_vv), WIDE_VS2, REF(a + b) },
        { SV_VX(vwaddu_w_vx), WIDE_VS2, REF(a + b) },
        { SV_VV(vwsubu_w_vv), WIDE_VS2, REF(a - b) },
        { SV_VX(vwsubu_w_vx), WIDE_VS2, REF(a - b) },
        { SV_VV(vwadd_w_vv), WIDE_VS2, REF(a + S(b)) },
        { SV_VX(vwadd_w_vx), WIDE_VS2, REF(a + S(b)) },
        { SV_VV(vwsub_w_vv), WIDE_VS2, REF(a - S(b)) },
        { SV_VX(vwsub_w_vx), WIDE_VS2, REF(a - S(b)) },
        // 11.3. Extension
        { "vzext_vf2", Src::None, V0::Mask, Kind::Integer, vext<0b00110>, W::Sew, W::Half, W::None, REF(a) },
        { "vsext_vf2", Src::None, V0::Mask, Kind::Integer, vext<0b00111>, W::Sew, W::Half, W::None, REF(sign_extend(a, c.sew / 2)) },
        { "vzext_vf4", Src::None, V0::Mask, Kind::Integer, vext<0b00100>, W::Sew, W::Quarter, W::None, REF(a) },
        { "vsext_vf4", Src::None, V0::Mask, Kind::Integer, vext<0b00101>, W::Sew, W::Quarter, W::None, REF(sign_extend(a, c.sew / 4)) },
        { "vzext_vf8", Src::None, V0::Mask, Kind::Integer, vext<0b00010>, W::Sew, W::Eighth, W::None, REF(a) },
        { "vsext_vf8", Src::None, V0::Mask, Kind::Integer, vext<0b00011>, W::Sew, W::Eighth, W::None, REF(sign_extend(a, c.sew / 8)) },
        // 11.4. Add-with-carry, subtract-with-borrow
        { SV_VVM(vadc_vvm), SINGLE, REF(a + b + c.carry) },
        { SV_VXM(vadc_vxm), SINGLE, REF(a + b + c.carry) },
        { SV_VIM(vadc_vim), SINGLE, REF(a + b + c.carry) },
        { SV_VVM(vsbc_vvm), SINGLE, REF(a - b - c.carry) },
        { SV_VXM(vsbc_vxm), SINGLE, REF(a - b - c.carry) },
        { SV_VV_CARRY(vmadc_vv), TO_MASK, REF(carry_out(c, a, b)) },
        { SV_VX_CARRY(vmadc_vx), TO_MASK, REF(carry_out(c, a, b)) },
        { SV_VI_CARRY(vmadc_vi), TO_MASK, REF(carry_out(c, a, b)) },
        { SV_VV_CARRY(vmsbc_vv), TO_MASK, REF(borrow_out(c, a, b)) },
        { SV_VX_CARRY(vmsbc_vx), TO_MASK, REF(borrow_out(c, a, b)) },
        // 11.5. Bitwise logical
        { SV_VV(vand_vv), SINGLE, REF(a & b) },
        { SV_VX(vand_vx), SINGLE, REF(a & b) },
        { SV_VI(vand_vi), SINGLE, REF(a & b) },
        { SV_VV(vor_vv), SINGLE, REF(a | b) },
        { SV_VX(vor_vx), SINGLE, REF(a | b) },
        { SV_VI(vor_vi), SINGLE, REF(a | b) },
        { SV_VV(vxor_vv), SINGLE, REF(a ^ b) },
        { SV_VX(vxor_vx), SINGLE, REF(a ^ b) },
        { SV_VI(vxor_vi), SINGLE, REF(a ^ b) },
        // 11.6. Single-width shift (.vi: uimm)
        { SV_VV(vsll_vv), SINGLE, REF(a << SH(b)) },
        { SV_VX(vsll_vx), SINGLE, REF(a << SH(b)) },
        { SV_VUI(vsll_vi), SINGLE, REF(a << SH(b)) },
        { SV_VV(vsrl_vv), SINGLE, REF(a >> SH(b)) },
        { SV_VX(vsrl_vx), SINGLE, REF(a >> SH(b)) },
        { SV_VUI(vsrl_vi), SINGLE, REF(a >> SH(b)) },
        { SV_VV(vsra_vv), SINGLE, REF(S(a) >> SH(b)) },
        { SV_VX(vsra_vx), SINGLE, REF(S(a) >> SH(b)) },
        { SV_VUI(vsra_vi), SINGLE, REF(S(a) >> SH(b)) },
        // 11.7. Narrowing shift
        { SV_VV(vnsrl_wv), NARROWING, REF(a >> SH2(b)) },
        { SV_VX(vnsrl_wx), NARROWING, REF(a >> SH2(b)) },
        { SV_VUI(vnsrl_wi), NARROWING, REF(a >> SH2(b)) },
        { SV_VV(vnsra_wv), NARROWING, REF(S2(a) >> SH2(b)) },
        { SV_VX(vnsra_wx), NARROWING, REF(S2(a) >> SH2(b)) },
        { SV_VUI(vnsra_wi), NARROWING, REF(S2(a) >> SH2(b)) },
        // 11.8. Compare (.vi: simm, also for the unsigned compares)
        { SV_VV(vmseq_vv), TO_MASK, REF(a == b) },
        { SV_VX(vmseq_vx), TO_MASK, REF(a == b) },
        { SV_VI(vmseq_vi), TO_MASK, REF(a == b) },
        { SV_VV(vmsne_vv), TO_MASK, REF(a != b) },
        { SV_VX(vmsne_vx), TO_MASK, REF(a != b) },
        { SV_VI(vmsne_vi), TO_MASK, REF(a != b) },
        { SV_VV(vmsltu_vv), TO_MASK, REF(a < b) },
        { SV_VX(vmsltu_vx), TO_MASK, REF(a < b) },
        { SV_VV(vmslt_vv), TO_MASK, REF(S(a) < S(b)) },
        { SV_VX(vmslt_vx), TO_MASK, REF(S(a) < S(b)) },
        { SV_VV(vmsleu_vv), TO_MASK, REF(a <= b) },
        { SV_VX(vmsleu_vx), TO_MASK, REF(a <= b) },
        { SV_VI(vmsleu_vi), TO_MASK, REF(a <= b) },
        { SV_VV(vmsle_vv), TO_MASK, REF(S(a) <= S(b)) },
        { SV_VX(vmsle_vx), TO_MASK, REF(S(a) <= S(b)) },
        { SV_VI(vmsle_vi), TO_MASK, REF(S(a) <= S(b)) },
        { SV_VX(vmsgtu_vx), TO_MASK, REF(a > b) },
        { SV_VI(vmsgtu_vi), TO_MASK, REF(a > b) },
        { SV_VX(vmsgt_vx), TO_MASK, REF(S(a) > S(b)) },
        { SV_VI(vmsgt_vi), TO_MASK, REF(S(a) > S(b)) },
        // 11.9. Min/max
        { SV_VV(vminu_vv), SINGLE, REF(a < b ? a : b) },
        { SV_VX(vminu_vx), SINGLE, REF(a < b ? a : b) },
        { SV_VV(vmin_vv), SINGLE, REF(S(a) < S(b) ? a : b) },
        { SV_VX(vmin_vx), SINGLE, REF(S(a) < S(b) ? a : b) },
        { SV_VV(vmaxu_vv), SINGLE, REF(a > b ? a : b) },
        { SV_VX(vmaxu_vx), SINGLE, REF(a > b ? a : b) },
        { SV_VV(vmax_vv), SINGLE, REF(S(a) > S(b) ? a : b) },
        { SV_VX(vmax_vx), SINGLE, REF(S(a) > S(b) ? a : b) },
        // 11.10. Single-width multiply (vmulhsu: signed vs2, unsigned vs1)
        { SV_VV(vmul_vv), SINGLE, REF(a * b) },
        { SV_VX(vmul_vx), SINGLE, REF(a * b) },
        { SV_VV(vmulh_vv), SINGLE, REF(high_signed(c, i128{ S(a) } * S(b))) },
        { SV_VX(vmulh_vx), SINGLE, REF(high_signed(c, i128{ S(a) } * S(b))) },
        { SV_VV(vmulhu_vv), SINGLE, REF((u128{ a } * b) >> c.sew) },
        { SV_VX(vmulhu_vx), SINGLE, REF((u128{ a } * b) >> c.sew) },
        { SV_VV(vmulhsu_vv), SINGLE, REF(high_signed(c, i128{ S(a) } * i128{ b })) },
        { SV_VX(vmulhsu_vx), SINGLE, REF(high_signed(c, i128{ S(a) } * i128{ b })) },
        // 11.11. Divide
        { SV_VV(vdivu_vv), SINGLE, REF(b == 0 ? ~u64{ 0 } : a / b) },
        { SV_VX(vdivu_vx), SINGLE, REF(b == 0 ? ~u64{ 0 } : a / b) },
        { SV_VV(vdiv_vv), SINGLE, REF(divide(c, a, b)) },
        { SV_VX(vdiv_vx), SINGLE, REF(divide(c, a, b)) },
        { SV_VV(vremu_vv), SINGLE, REF(b == 0 ? a : a % b) },
        { SV_VX(vremu_vx), SINGLE, REF(b == 0 ? a : a % b) },
        { SV_VV(vrem_vv), SINGLE, REF(remainder(c, a, b)) },
        { SV_VX(vrem_vx), SINGLE, REF(remainder(c, a, b)) },
        // 11.12. Widening multiply (vwmulsu: signed vs2, unsigned vs1)
        { SV_VV(vwmul_vv), WIDENING, REF(i128{ S(a) } * S(b)) },
        { SV_VX(vwmul_vx), WIDENING, REF(i128{ S(a) } * S(b)) },
        { SV_VV(vwmulu_vv), WIDENING, REF(a * b) },
        { SV_VX(vwmulu_vx), WIDENING, REF(a * b) },
        { SV_VV(vwmulsu_vv), WIDENING, REF(i128{ S(a) } * i128{ b }) },
        { SV_VX(vwmulsu_vx), WIDENING, REF(i128{ S(a) } * i128{ b }) },
        // 11.13. Single-width multiply-add
        { SV_VV(vmacc_vv), SINGLE, REF(b * a + d) },
        { SV_VX(vmacc_vx), SINGLE, REF(b * a + d) },
        { SV_VV(vnmsac_vv), SINGLE, REF(d - b * a) },
        { SV_VX(vnmsac_vx), SINGLE, REF(d - b * a) },
        { SV_VV(vmadd_vv), SINGLE, REF(b * d + a) },
        { SV_VX(vmadd_vx), SINGLE, REF(b * d + a) },
        { SV_VV(vnmsub_vv), SINGLE, REF(a - b * d) },
        { SV_VX(vnmsub_vx), SINGLE, REF(a - b * d) },
        // 11.14. Widening multiply-add (vwmaccsu: signed vs1, unsigned vs2; vwmaccus: unsigned x, signed vs2)
        { SV_VV(vwmaccu_vv), WIDENING, REF(b * a + d) },
        { SV_VX(vwmaccu_vx), WIDENING, REF(b * a + d) },
        { SV_VV(vwmacc_vv), WIDENING, REF(i128{ S(b) } * S(a) + i128{ d }) },
        { SV_VX(vwmacc_vx), WIDENING, REF(i128{ S(b) } * S(a) + i128{ d }) },
        { SV_VV(vwmaccsu_vv), WIDENING, REF(i128{ S(b) } * i128{ a } + i128{ d }) },
        { SV_VX(vwmaccsu_vx), WIDENING, REF(i128{ S(b) } * i128{ a } + i128{ d }) },
        { SV_VX(vwmaccus_vx), WIDENING, REF(i128{ b } * S(a) + i128{ d }) },
        // 11.15. Merge, 11.16. move
        { SV_VVM(vmerge_vv), SINGLE, REF(c.carry ? b : a) },
        { SV_VXM(vmerge_vx), SINGLE, REF(c.carry ? b : a) },
        { SV_VIM(vmerge_vi), SINGLE, REF(c.carry ? b : a) },
        { "vmv_vv", Src::Vector, V0::Unmasked, Kind::Integer,
          SV_CALL(vmv_vv(c.vf, c.vtype, c.vd, c.vs1, c.vstart, c.vlen, c.vl)), W::Sew, W::None, W::Sew, REF(b) },
        { "vmv_vx", Src::Scalar, V0::Unmasked, Kind::Integer,
          SV_CALL(vmv_vx(c.vf, c.xs, c.vtype, c.vd, c.rs1, c.vstart, c.vlen, c.vl, c.xlen)), W::Sew, W::None, W::Sew, REF(b) },
        { "vmv_vi", Src::Imm, V0::Unmasked, Kind::Integer,
          SV_CALL(vmv_vi(c.vf, c.vtype, c.vd, c.imm, c.vstart, c.vlen, c.vl)), W::Sew, W::None, W::Sew, REF(b) },
    };
    // clang-format on
    run(instructions);
}
