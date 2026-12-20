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
VRED_OP(vredsum_vs, Single, add_int, Signed)
VRED_OP(vredmaxu_vs, Single, maxu_int, Unsigned)
VRED_OP(vredmax_vs, Single, max_int, Signed)
VRED_OP(vredminu_vs, Single, minu_int, Unsigned)
VRED_OP(vredmin_vs, Single, min_int, Signed)
VRED_OP(vredand_vs, Single, and_int, Signed)
VRED_OP(vredor_vs, Single, or_int, Signed)
VRED_OP(vredxor_vs, Single, xor_int, Signed)

// 14.2. Vector Widening Integer Reduction Instructions
VRED_OP(vwredsumu_vs, Widening, wadd_w_int, Unsigned)
VRED_OP(vwredsum_vs, Widening, wadd_w_int, Signed)

// 14.3. Vector Single-Width Floating-Point Reduction Instructions
F_VRED_OP(vfredosum_vs, Single, add_float)
F_VRED_OP(vfredusum_vs, Single, add_float)
F_VRED_OP(vfredmax_vs, Single, max_float)
F_VRED_OP(vfredmin_vs, Single, min_float)

// 14.4. Vector Widening Floating-Point Reduction Instructions
F_VRED_OP(vfwredosum_vs, Widening, wadd_w_float)
F_VRED_OP(vfwredusum_vs, Widening, wadd_w_float)

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
