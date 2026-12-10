// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#pragma once

#include <list>
#include <span>
#include <vector>

namespace nvfuser {

class GpuLower;
class Val;
struct VarInfo;

// Each set uses the logical element count of one output tensor.
std::vector<std::vector<Val*>> getOutputShapeAssumptions(
    Val* original,
    Val* simplified,
    std::span<Val* const> assumptions = {});

// Use scoped shape and launch facts and record any checks the result requires.
Val* simplifyWithPredicateAssumptions(
    GpuLower& lowered,
    Val* value,
    const std::list<VarInfo>& variables,
    std::vector<Val*> assumptions);

} // namespace nvfuser
