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
VV_OP(vsaddu_vv, Single, saddu, Unsigned)
VI_OP(vsaddu_vi, Single, saddu, Unsigned, SignExtend)
VX_OP(vsaddu_vx, Single, saddu, Unsigned)

VV_OP(vsadd_vv, Single, sadd, Signed)
VI_OP(vsadd_vi, Single, sadd, Signed, SignExtend)
VX_OP(vsadd_vx, Single, sadd, Signed)

VV_OP(vssubu_vv, Single, ssubu, Unsigned)
VX_OP(vssubu_vx, Single, ssubu, Unsigned)

VV_OP(vssub_vv, Single, ssub, Signed)
VX_OP(vssub_vx, Single, ssub, Signed)

// 12.2. Vector Single-Width Averaging Add and Subtract
VV_RM_OP(vaaddu_vv, Single, aaddu, Unsigned)
VX_RM_OP(vaaddu_vx, Single, aaddu, Unsigned)

VV_RM_OP(vaadd_vv, Single, aadd, Signed)
VX_RM_OP(vaadd_vx, Single, aadd, Signed)

VV_RM_OP(vasubu_vv, Single, asubu, Unsigned)
VX_RM_OP(vasubu_vx, Single, asubu, Unsigned)

VV_RM_OP(vasub_vv, Single, asub, Signed)
VX_RM_OP(vasub_vx, Single, asub, Signed)

// 12.3. Vector Single-Width Fractional Multiply with Rounding and Saturation
VV_RM_OP(vsmul_vv, Single, smul, Signed)
VX_RM_OP(vsmul_vx, Single, smul, Signed)

// 12.4. Vector Single-Width Scaling Shift Instructions
VV_RM_OP(vssrl_vv, Single, ssrl, Unsigned)
VX_RM_OP(vssrl_vx, Single, ssrl, Unsigned)
VI_RM_OP(vssrl_vi, Single, ssrl, Unsigned, ZeroExtend)

VV_RM_OP(vssra_vv, Single, ssra, Signed)
VX_RM_OP(vssra_vx, Single, ssra, Signed)
VI_RM_OP(vssra_vi, Single, ssra, Signed, ZeroExtend)

// 12.5. Vector Narrowing Fixed-Point Clip Instructions
VV_RM_OP(vnclipu_wv, Narrowing, clipu, Unsigned)
VX_RM_OP(vnclipu_wx, Narrowing, clipu, Unsigned)
VI_RM_OP(vnclipu_wi, Narrowing, clipu, Unsigned, ZeroExtend)

VV_RM_OP(vnclip_wv, Narrowing, clip, Signed)
VX_RM_OP(vnclip_wx, Narrowing, clip, Signed)
VI_RM_OP(vnclip_wi, Narrowing, clip, Signed, ZeroExtend)

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
