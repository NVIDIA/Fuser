// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace nvfuser {

class Fusion;
class GpuLower;
class Val;

// Equality of native-width input sizes bound to the same lowered extent.
// Available only to checked device lowering.
std::span<Val* const> getLogicalSizeEqualities(Fusion* fusion);

// Register the output shape validation only if these assumptions are used.
struct OutputShapeAssumptions {
  size_t output_index;
  std::vector<Val*> shape;
  std::vector<Val*> assumptions;
};

std::vector<OutputShapeAssumptions> getOutputShapeAssumptions(
    GpuLower& lowered,
    Val* original,
    Val* simplified,
    std::span<Val* const> assumptions = {});

} // namespace nvfuser
