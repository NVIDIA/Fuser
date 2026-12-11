// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#include <device_lower/predicate_assumptions.h>
#include <ir/builder.h>
#include <ir/utils.h>
#include <kernel.h>

#include <algorithm>
#include <limits>
#include <span>

namespace nvfuser {

namespace {

std::vector<Val*> getMaterializedOutputShape(kir::Kernel* kernel, Val* output) {
  const auto has_plain_sizes = [](const TensorView* tv) {
    const auto is_sharded_id = [](IterDomain* id) {
      return id->isDeviceDim() || id->isStream();
    };
    return getLastDimAdjustment(tv->dtype()).isTrivial() &&
        std::ranges::none_of(tv->getLogicalDomain(), is_sharded_id) &&
        std::ranges::none_of(tv->getLoopDomain(), is_sharded_id) &&
        std::ranges::none_of(tv->getMaybeAllocationDomain(), is_sharded_id);
  };
  auto* tv = dynamic_cast<TensorView*>(output);
  if (tv == nullptr || tv->isFusionInput() ||
      kernel->getOutputAlias(tv).type != AllocationType::New ||
      !has_plain_sizes(tv)) {
    return {};
  }

  // replaceSymbolicSizes substitutes the same scalar for exact-mapped
  // extents. Keep each logical axis separately, including repeated extents.
  // The bound describes the logical shape for any allocation layout. Use
  // extents available from the kernel inputs.
  std::vector<Val*> shape;
  shape.reserve(tv->getLogicalDomain().size());
  for (auto* id : tv->getLogicalDomain()) {
    if (id->isReduction() || id->isStride()) {
      continue;
    }
    auto* extent = id->getMaybeExpandedExtent();
    if (extent->dtype() != DataType::Index &&
        extent->dtype() != DataType::Int) {
      return {};
    }
    if (!extent->isConst()) {
      if (!ir_utils::isTensorSize(extent)) {
        return {};
      }
      auto* item = extent->definition()->as<GetItem>();
      auto* attr = item->array()->definition()->as<GetAttr>();
      auto* metadata = attr->struct_()->definition()->as<GetMetaData>();
      auto* source = metadata->in()->as<TensorView>();
      if (attr->attr() != "logical_size" || !source->isFusionInput() ||
          !has_plain_sizes(source)) {
        return {};
      }
    }
    shape.push_back(extent);
  }
  return shape;
}

} // namespace

std::vector<Val*> getOutputShapeAssumptions(kir::Kernel* kernel) {
  if (kernel->indexType() != PrimDataType::Int) {
    return {};
  }

  FusionGuard guard(kernel);
  std::vector<Val*> assumptions;
  for (auto* output : kernel->outputs()) {
    auto shape = getMaterializedOutputShape(kernel, output);
    const auto first_symbolic = std::ranges::find_if(
        shape, [](Val* extent) { return !extent->isConst(); });
    if (first_symbolic == shape.end()) {
      continue;
    }
    // Start with a symbolic axis to avoid folding a literal prefix. That
    // prefix could overflow even when an empty output has zero volume.
    std::iter_swap(shape.begin(), first_symbolic);
    auto* volume = shape.front();
    for (auto* extent : std::span(shape).subspan(1)) {
      volume = IrBuilder::mulExpr(volume, extent);
    }
    auto* max = IrBuilder::create<Val>(std::numeric_limits<int64_t>::max());
    assumptions.push_back(IrBuilder::leExpr(kernel->zeroVal(), volume));
    assumptions.push_back(IrBuilder::leExpr(volume, max));
  }
  return assumptions;
}

} // namespace nvfuser
