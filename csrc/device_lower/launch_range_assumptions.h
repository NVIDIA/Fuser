// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#pragma once

#include <vector>

namespace nvfuser {

class GpuLower;
class Val;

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
