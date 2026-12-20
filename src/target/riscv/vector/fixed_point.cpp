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
/// \brief Chapter 12: vector fixed-point arithmetic instructions
//////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>

#include "softvector.h"

#include "common.hpp"
#include "dispatch.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// 12. Vector Fixed-Point Arithmetic Instructions
VV_OP(vsaddu_vv, saddu, SignType::Unsigned)
VI_OP(vsaddu_vi, saddu, SignType::Unsigned, ImmExtensionType::SignExtend)
VX_OP(vsaddu_vx, saddu, SignType::Unsigned)

VV_OP(vsadd_vv, sadd, SignType::Signed)
VI_OP(vsadd_vi, sadd, SignType::Signed, ImmExtensionType::SignExtend)
VX_OP(vsadd_vx, sadd, SignType::Signed)

VV_OP(vssubu_vv, ssubu, SignType::Unsigned)
VX_OP(vssubu_vx, ssubu, SignType::Unsigned)

VV_OP(vssub_vv, ssub, SignType::Signed)
VX_OP(vssub_vx, ssub, SignType::Signed)

// 12.2. Vector Single-Width Averaging Add and Subtract
ROUND_VV_OP(vaaddu_vv, aaddu, SignType::Unsigned)
ROUND_VX_OP(vaaddu_vx, aaddu, SignType::Unsigned)

ROUND_VV_OP(vaadd_vv, aadd, SignType::Signed)
ROUND_VX_OP(vaadd_vx, aadd, SignType::Signed)

ROUND_VV_OP(vasubu_vv, asubu, SignType::Unsigned)
ROUND_VX_OP(vasubu_vx, asubu, SignType::Unsigned)

ROUND_VV_OP(vasub_vv, asub, SignType::Signed)
ROUND_VX_OP(vasub_vx, asub, SignType::Signed)

// 12.3. Vector Single-Width Fractional Multiply with Rounding and Saturation
ROUND_VV_OP(vsmul_vv, smul, SignType::Signed)
ROUND_VX_OP(vsmul_vx, smul, SignType::Signed)

// 12.4. Vector Single-Width Scaling Shift Instructions
ROUND_VV_OP(vssrl_vv, ssrl, SignType::Unsigned)
ROUND_VX_OP(vssrl_vx, ssrl, SignType::Unsigned)
ROUND_VI_OP(vssrl_vi, ssrl, SignType::Unsigned, ImmExtensionType::ZeroExtend)

ROUND_VV_OP(vssra_vv, ssra, SignType::Signed)
ROUND_VX_OP(vssra_vx, ssra, SignType::Signed)
ROUND_VI_OP(vssra_vi, ssra, SignType::Signed, ImmExtensionType::ZeroExtend)

// 12.5. Vector Narrowing Fixed-Point Clip Instructions
ROUND_N_WV_OP(vnclipu_wv, clipu, SignType::Unsigned)
ROUND_N_WX_OP(vnclipu_wx, clipu, SignType::Unsigned)
ROUND_N_WI_OP(vnclipu_wi, clipu, SignType::Unsigned, ImmExtensionType::ZeroExtend)

ROUND_N_WV_OP(vnclip_wv, clip, SignType::Signed)
ROUND_N_WX_OP(vnclip_wx, clip, SignType::Signed)
ROUND_N_WI_OP(vnclip_wi, clip, SignType::Signed, ImmExtensionType::ZeroExtend)

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
