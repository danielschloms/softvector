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
/// \file reduction.cpp
/// \brief Chapter 14: vector reduction instructions
//////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>

#include "softvector.h"

#include "common.hpp"
#include "dispatch.hpp"
#include "iterate.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

// 14. Vector Reduction Operations
// 14.1. Vector Single-Width Integer Reduction Instructions
VRED_OP(vredsum_vs, add_int, SignType::Signed)
VRED_OP(vredmaxu_vs, maxu_int, SignType::Unsigned)
VRED_OP(vredmax_vs, max_int, SignType::Signed)
VRED_OP(vredminu_vs, minu_int, SignType::Unsigned)
VRED_OP(vredmin_vs, min_int, SignType::Signed)
VRED_OP(vredand_vs, and_int, SignType::Signed)
VRED_OP(vredor_vs, or_int, SignType::Signed)
VRED_OP(vredxor_vs, xor_int, SignType::Signed)

// 14.2. Vector Widening Integer Reduction Instructions
W_VRED_OP(vwredsumu_vs, wadd_w_int, SignType::Unsigned)
W_VRED_OP(vwredsum_vs, wadd_w_int, SignType::Signed)

// 14.3. Vector Single-Width Floating-Point Reduction Instructions
VFRED_OP(vfredosum_vs, add_float)
VFRED_OP(vfredusum_vs, add_float)
VFRED_OP(vfredmax_vs, max_float)
VFRED_OP(vfredmin_vs, min_float)

// 14.4. Vector Widening Floating-Point Reduction Instructions
W_VFRED_OP(vfwredosum_vs, wadd_w_float)
W_VFRED_OP(vfwredusum_vs, wadd_w_float)

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
