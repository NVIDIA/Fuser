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
struct GuardedAssumptions;

namespace kir {
class Kernel;
} // namespace kir

// Bounds on the logical element count of each materialized output.
std::vector<Val*> getOutputShapeAssumptions(kir::Kernel* kernel);

// Bounds on raw grid products, activated by any proof that uses them.
std::vector<GuardedAssumptions> getLaunchRangeAssumptions(GpuLower& lower);

} // namespace nvfuser
