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
/// \file fixed_point.cpp
/// \brief 12. Vector Fixed-Point Arithmetic Instructions: results, vxsat (the return value) and all vxrm modes
//////////////////////////////////////////////////////////////////////////////////////

#include "harness.hpp"
#include "reference.hpp"

using namespace svtest;

void test_fixed_point()
{
    // clang-format off
    std::vector<Elementwise> const instructions{
        // 12.1. Saturating add and subtract (.vi: simm, also for vsaddu)
        { SV_VV_SAT(vsaddu_vv), SINGLE, REF(clamp_unsigned(i128{ a } + b, c.sew, c.vxsat)) },
        { SV_VX_SAT(vsaddu_vx), SINGLE, REF(clamp_unsigned(i128{ a } + b, c.sew, c.vxsat)) },
        { SV_VI_SAT(vsaddu_vi), SINGLE, REF(clamp_unsigned(i128{ a } + b, c.sew, c.vxsat)) },
        { SV_VV_SAT(vsadd_vv), SINGLE, REF(clamp_signed(i128{ S(a) } + S(b), c.sew, c.vxsat)) },
        { SV_VX_SAT(vsadd_vx), SINGLE, REF(clamp_signed(i128{ S(a) } + S(b), c.sew, c.vxsat)) },
        { SV_VI_SAT(vsadd_vi), SINGLE, REF(clamp_signed(i128{ S(a) } + S(b), c.sew, c.vxsat)) },
        { SV_VV_SAT(vssubu_vv), SINGLE, REF(clamp_unsigned(i128{ a } - i128{ b }, c.sew, c.vxsat)) },
        { SV_VX_SAT(vssubu_vx), SINGLE, REF(clamp_unsigned(i128{ a } - i128{ b }, c.sew, c.vxsat)) },
        { SV_VV_SAT(vssub_vv), SINGLE, REF(clamp_signed(i128{ S(a) } - S(b), c.sew, c.vxsat)) },
        { SV_VX_SAT(vssub_vx), SINGLE, REF(clamp_signed(i128{ S(a) } - S(b), c.sew, c.vxsat)) },
        // 12.2. Averaging add and subtract
        { SV_VV_RM(vaaddu_vv), SINGLE, REF(roundoff(i128{ a } + b, 1, c.rm)) },
        { SV_VX_RM(vaaddu_vx), SINGLE, REF(roundoff(i128{ a } + b, 1, c.rm)) },
        { SV_VV_RM(vaadd_vv), SINGLE, REF(roundoff(i128{ S(a) } + S(b), 1, c.rm)) },
        { SV_VX_RM(vaadd_vx), SINGLE, REF(roundoff(i128{ S(a) } + S(b), 1, c.rm)) },
        { SV_VV_RM(vasubu_vv), SINGLE, REF(roundoff(i128{ a } - i128{ b }, 1, c.rm)) },
        { SV_VX_RM(vasubu_vx), SINGLE, REF(roundoff(i128{ a } - i128{ b }, 1, c.rm)) },
        { SV_VV_RM(vasub_vv), SINGLE, REF(roundoff(i128{ S(a) } - S(b), 1, c.rm)) },
        { SV_VX_RM(vasub_vx), SINGLE, REF(roundoff(i128{ S(a) } - S(b), 1, c.rm)) },
        // 12.3. Fractional multiply with rounding and saturation
        { SV_VV_RM(vsmul_vv), SINGLE, REF(clamp_signed(roundoff(i128{ S(a) } * S(b), c.sew - 1, c.rm), c.sew, c.vxsat)) },
        { SV_VX_RM(vsmul_vx), SINGLE, REF(clamp_signed(roundoff(i128{ S(a) } * S(b), c.sew - 1, c.rm), c.sew, c.vxsat)) },
        // 12.4. Scaling shift (.vi: uimm)
        { SV_VV_RM(vssrl_vv), SINGLE, REF(roundoff(i128{ a }, SH(b), c.rm)) },
        { SV_VX_RM(vssrl_vx), SINGLE, REF(roundoff(i128{ a }, SH(b), c.rm)) },
        { SV_VUI_RM(vssrl_vi), SINGLE, REF(roundoff(i128{ a }, SH(b), c.rm)) },
        { SV_VV_RM(vssra_vv), SINGLE, REF(roundoff(S(a), SH(b), c.rm)) },
        { SV_VX_RM(vssra_vx), SINGLE, REF(roundoff(S(a), SH(b), c.rm)) },
        { SV_VUI_RM(vssra_vi), SINGLE, REF(roundoff(S(a), SH(b), c.rm)) },
        // 12.5. Narrowing clip
        { SV_VV_RM(vnclipu_wv), NARROWING, REF(clamp_unsigned(roundoff(i128{ a }, SH2(b), c.rm), c.sew, c.vxsat)) },
        { SV_VX_RM(vnclipu_wx), NARROWING, REF(clamp_unsigned(roundoff(i128{ a }, SH2(b), c.rm), c.sew, c.vxsat)) },
        { SV_VUI_RM(vnclipu_wi), NARROWING, REF(clamp_unsigned(roundoff(i128{ a }, SH2(b), c.rm), c.sew, c.vxsat)) },
        { SV_VV_RM(vnclip_wv), NARROWING, REF(clamp_signed(roundoff(S2(a), SH2(b), c.rm), c.sew, c.vxsat)) },
        { SV_VX_RM(vnclip_wx), NARROWING, REF(clamp_signed(roundoff(S2(a), SH2(b), c.rm), c.sew, c.vxsat)) },
        { SV_VUI_RM(vnclip_wi), NARROWING, REF(clamp_signed(roundoff(S2(a), SH2(b), c.rm), c.sew, c.vxsat)) },
    };
    // clang-format on
    run(instructions);
}
