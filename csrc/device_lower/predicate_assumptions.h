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

class Val;

namespace kir {
class Kernel;
} // namespace kir

// Bounds on the logical element count of each materialized output.
std::vector<Val*> getOutputShapeAssumptions(kir::Kernel* kernel);

} // namespace nvfuser
