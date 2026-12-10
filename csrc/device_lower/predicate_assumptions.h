// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#pragma once

#include <span>
#include <vector>

namespace nvfuser {

class GpuLower;
class Val;

// Each set uses the logical element count of one output tensor.
std::vector<std::vector<Val*>> getOutputShapeAssumptions(
    Val* original,
    Val* simplified,
    std::span<Val* const> assumptions = {});

struct LaunchRangeAssumptions {
  std::vector<Val*> assumptions;
  std::vector<Val*> launch_checks;
};

// Return one group of assumptions per matching raw grid expression. Lowering
// installs the corresponding checks only when it uses that group.
std::vector<LaunchRangeAssumptions> getLaunchRangeAssumptions(
    GpuLower& lower,
    Val* original,
    Val* simplified);

} // namespace nvfuser
