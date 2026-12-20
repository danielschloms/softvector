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
/// \file vtype.cpp
/// \brief The vtype helpers of the C interface
//////////////////////////////////////////////////////////////////////////////////////

#include <cstdint>

#include "softvector.h"

#include "base/base.hpp"

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic)

int8_t vtype_decode(uint16_t const vtype, uint8_t *ta, uint8_t *ma, uint32_t *sew, uint8_t *z_lmul, uint8_t *n_lmul)
{
    return (VTYPE::decode(vtype, ta, ma, sew, z_lmul, n_lmul));
}

uint16_t vtype_encode(uint16_t sew, uint8_t z_lmul, uint8_t n_lmul, uint8_t ta, uint8_t ma)
{
    return VTYPE::encode(sew, z_lmul, n_lmul, ta, ma);
}

uint8_t vtype_extractSEW(uint16_t const vtype)
{
    return VTYPE::extractSEW(vtype);
}

uint8_t vtype_extractLMUL(uint16_t const vtype)
{
    return VTYPE::extractLMUL(vtype);
}

uint8_t vtype_extractTA(uint16_t const vtype)
{
    return VTYPE::extractTA(vtype);
}

uint8_t vtype_extractMA(uint16_t const vtype)
{
    return VTYPE::extractMA(vtype);
}

uint16_t vcfg_concatEEW(uint8_t const mew, uint8_t const width)
{
    return (VTYPE::concatEEW(mew, width));
}

// NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
