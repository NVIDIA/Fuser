// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#pragma once

#include <span>
#include <vector>

namespace nvfuser {

class Fusion;
class Val;

// Equality of native-width input sizes bound to the same lowered extent.
// Available only to checked device lowering.
std::span<Val* const> getLogicalSizeEqualities(Fusion* fusion);

// Each set uses the logical element count of one output tensor.
std::vector<std::vector<Val*>> getOutputShapeAssumptions(
    Val* original,
    Val* simplified,
    std::span<Val* const> assumptions = {});

} // namespace nvfuser
