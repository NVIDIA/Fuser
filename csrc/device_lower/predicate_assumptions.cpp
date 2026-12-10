// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#include <ATen/cuda/CUDAContext.h>
#include <device_lower/lower2device.h>
#include <device_lower/predicate_assumptions.h>
#include <expr_simplifier.h>
#include <ir/builder.h>
#include <ir/utils.h>
#include <multidevice/utils.h>
#include <options.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <span>
#include <utility>

namespace nvfuser {

namespace {

std::vector<Val*> getMaterializedOutputShape(kir::Kernel* kernel, Val* output) {
  const auto has_plain_sizes = [](const TensorView* tv) {
    const auto is_sharded_id = [](IterDomain* id) {
      return id->isDeviceDim() || id->isStream();
    };
    return getLastDimAdjustment(tv->dtype()).isTrivial() &&
        std::ranges::none_of(tv->getLogicalDomain(), is_sharded_id) &&
        std::ranges::none_of(tv->getLoopDomain(), is_sharded_id);
  };
  auto* tv = dynamic_cast<TensorView*>(output);
  if (tv == nullptr || tv->isFusionInput() || tv->hasAllocation() ||
      kernel->getOutputAlias(tv).type != AllocationType::New ||
      !has_plain_sizes(tv)) {
    return {};
  }

  // replaceSymbolicSizes substitutes the same scalar for exact-mapped
  // extents. Keep each logical axis separately, including repeated extents.
  // The allocator uses this same domain for outputs without an allocation
  // domain. Restrict the witness to extents available from the kernel inputs.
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

namespace {

BinaryOp* getBinary(Val* value, BinaryOpType op) {
  auto* binary = dynamic_cast<BinaryOp*>(value->definition());
  return binary != nullptr && binary->getBinaryOpType() == op ? binary
                                                              : nullptr;
}

bool isSignedScalar(Val* value) {
  return value != nullptr && value->isIntegralScalar() &&
      !isUnsignedIntegralType(value->dtype());
}

// The executor binds these values directly to the actual input sizes.
Val* boundLaunchOperand(Val* value) {
  if (!isSignedScalar(value)) {
    return nullptr;
  }
  if (value->isConst()) {
    return value->value().as<int64_t>() >= 0 ? value : nullptr;
  }
  if (value->dtype() != DataType::Index) {
    return nullptr;
  }
  auto* item = dynamic_cast<GetItem*>(value->definition());
  if (item == nullptr || !item->index()->isConstInt()) {
    return nullptr;
  }
  auto* attr = dynamic_cast<GetAttr*>(item->array()->definition());
  if (attr == nullptr || attr->attr() != "logical_size") {
    return nullptr;
  }
  auto* metadata = dynamic_cast<GetMetaData*>(attr->struct_()->definition());
  auto* tensor =
      metadata == nullptr ? nullptr : dynamic_cast<TensorView*>(metadata->in());
  if (tensor == nullptr || !tensor->isFusionInput() || tensor->isCpuScalar() ||
      isSharded(tensor) ||
      getShardedIterDomain(
          tensor, ParallelType::Stream, DomainType::kAllocation) != nullptr ||
      !getLastDimAdjustment(tensor->dtype()).isTrivial()) {
    return nullptr;
  }
  const auto axis = item->index()->evaluate().as<int64_t>();
  const auto axes = TensorDomain::noReductions(tensor->getLogicalDomain());
  if (axis < 0 || axis >= std::ssize(axes)) {
    return nullptr;
  }
  auto* id = axes[axis];
  if (id->isBroadcast() && !id->hasExpandedExtent()) {
    return nullptr;
  }
  auto* bound = id->getMaybeExpandedExtent();
  return bound->sameAs(value) ? bound : nullptr;
}

Val* launchProductFits(Val* lhs, Val* rhs, int64_t limit) {
  auto* fusion = lhs->container();
  auto* divisor = IrBuilder::maxExpr(rhs, fusion->oneVal());
  return IrBuilder::logicalOrExpr(
      IrBuilder::eqExpr(rhs, fusion->zeroVal()),
      IrBuilder::leExpr(
          lhs, IrBuilder::divExpr(IrBuilder::create<Val>(limit), divisor)));
}

// Check the operations in the order the raw expression evaluates them.
// Rebuild the host operands from bound input sizes rather than evaluating
// the metadata expressions that define those sizes for device code.
Val* checkLaunchExpression(
    Val* raw,
    std::vector<Val*>& checks,
    int64_t product_limit = std::numeric_limits<int64_t>::max()) {
  if (raw->dtype() != DataType::Int && raw->dtype() != DataType::Index) {
    return nullptr;
  }
  if (auto* bound = boundLaunchOperand(raw)) {
    return bound;
  }
  auto* binary = dynamic_cast<BinaryOp*>(raw->definition());
  if (binary == nullptr) {
    return nullptr;
  }
  const auto op = binary->getBinaryOpType();
  if (op != BinaryOpType::Min && op != BinaryOpType::Mul &&
      op != BinaryOpType::Add && op != BinaryOpType::CeilDiv) {
    return nullptr;
  }
  auto* lhs = checkLaunchExpression(binary->lhs(), checks);
  auto* rhs = checkLaunchExpression(binary->rhs(), checks);
  if (lhs == nullptr || rhs == nullptr) {
    return nullptr;
  }
  if (op == BinaryOpType::Min) {
    return IrBuilder::minExpr(lhs, rhs);
  }
  if (op == BinaryOpType::Mul) {
    checks.push_back(launchProductFits(lhs, rhs, product_limit));
    return IrBuilder::mulExpr(lhs, rhs);
  }
  if (!rhs->isConst()) {
    return nullptr;
  }
  const auto operand = rhs->value().as<int64_t>();
  if (op == BinaryOpType::Add) {
    const auto limit = std::numeric_limits<int64_t>::max() - operand;
    checks.push_back(IrBuilder::leExpr(lhs, IrBuilder::create<Val>(limit)));
    return IrBuilder::addExpr(lhs, rhs);
  }
  if (operand <= 0) {
    return nullptr;
  }
  // For a nonnegative shape and a positive tile, the ceiling is the
  // quotient plus one when the remainder is nonzero. Both terms and their
  // sum are representable, so the guard can use this mathematical value.
  auto* remainder = IrBuilder::modExpr(lhs, rhs);
  auto* zero = lhs->container()->zeroVal(remainder->dtype());
  auto* one = lhs->container()->oneVal(remainder->dtype());
  auto* round_up =
      IrBuilder::whereExpr(IrBuilder::neExpr(remainder, zero), one, zero);
  return IrBuilder::addExpr(IrBuilder::divExpr(lhs, rhs), round_up);
}

void collectGroupedProducts(Val* product, std::vector<Val*>& products) {
  auto* mul = getBinary(product, BinaryOpType::Mul);
  if (mul == nullptr ||
      (getBinary(mul->lhs(), BinaryOpType::Mul) == nullptr &&
       getBinary(mul->rhs(), BinaryOpType::Mul) == nullptr)) {
    return;
  }
  products.push_back(product);
  collectGroupedProducts(mul->lhs(), products);
  collectGroupedProducts(mul->rhs(), products);
}

// A legal launch uses positive thread dimensions bounded by the device's
// thread count limit. They may be unbound during preflight.
std::optional<int64_t> launchTileUpperBound(Val* tile) {
  if (!isSignedScalar(tile)) {
    return std::nullopt;
  }
  if (tile->isConst()) {
    const auto divisor = tile->value().as<int64_t>();
    return divisor > 0 ? std::optional<int64_t>(divisor) : std::nullopt;
  }
  auto* named = dynamic_cast<NamedScalar*>(tile);
  if (named == nullptr) {
    return std::nullopt;
  }
  const auto dimension = named->getParallelDim();
  if (dimension == ParallelType::TIDx || dimension == ParallelType::TIDy ||
      dimension == ParallelType::TIDz) {
    return at::cuda::getCurrentDeviceProperties()->maxThreadsPerMultiProcessor;
  }
  return std::nullopt;
}

void appendLaunchAssumptions(
    Val* extent,
    GpuLower& lower,
    std::vector<GuardedAssumptions>& assumptions) {
  if (!isSignedScalar(extent)) {
    return;
  }
  if (auto* maximum = getBinary(extent, BinaryOpType::Max);
      maximum != nullptr && isSignedScalar(maximum->lhs()) &&
      isSignedScalar(maximum->rhs())) {
    appendLaunchAssumptions(maximum->lhs(), lower, assumptions);
    appendLaunchAssumptions(maximum->rhs(), lower, assumptions);
    return;
  }
  constexpr auto max = std::numeric_limits<int64_t>::max();
  auto* product = extent;
  // The x-axis launch limit also bounds the smaller y and z grids.
  int64_t limit = LaunchParams::kMaxGridDimX;
  // ceil(x / d) <= n implies x <= n * d for positive d.
  while (auto* tile = getBinary(product, BinaryOpType::CeilDiv)) {
    const auto bound = launchTileUpperBound(tile->rhs());
    if (!isSignedScalar(tile->lhs()) || !bound || *bound <= 0 ||
        limit > max / *bound) {
      return;
    }
    limit *= *bound;
    product = tile->lhs();
  }
  auto* mul = getBinary(product, BinaryOpType::Mul);
  if (mul == nullptr) {
    return;
  }

  std::vector<Val*> launch_checks;
  std::vector<Val*> products;
  collectGroupedProducts(product, products);
  if (!products.empty()) {
    if (checkLaunchExpression(product, launch_checks, limit) == nullptr) {
      return;
    }
  } else {
    auto* lhs = boundLaunchOperand(mul->lhs());
    auto* rhs = boundLaunchOperand(mul->rhs());
    if (lhs == nullptr || rhs == nullptr ||
        (lhs->isConst() && rhs->isConst())) {
      return;
    }
    launch_checks.push_back(launchProductFits(lhs, rhs, limit));
    products = {product};
  }
  GuardedAssumptions result;
  for (auto* witness : products) {
    result.assumptions.push_back(
        IrBuilder::leExpr(IrBuilder::create<Val>(0L), witness));
    const auto upper = witness == product ? limit : max;
    result.assumptions.push_back(
        IrBuilder::leExpr(witness, IrBuilder::create<Val>(upper)));
  }
  result.on_use = [&lower, checks = std::move(launch_checks)]() mutable {
    for (auto* check : checks) {
      lower.requireLaunchExtent(check);
    }
    checks.clear();
  };
  assumptions.push_back(std::move(result));
}

} // namespace

std::vector<GuardedAssumptions> getLaunchRangeAssumptions(GpuLower& lower) {
  if (!lower.usesExecutorValidation() || lower.indexType() != DataType::Int ||
      isOptionEnabled(EnableOption::HostIrJit)) {
    return {};
  }
  const auto& dimensions = lower.info().parallelDimensionMap();
  std::vector<GuardedAssumptions> assumptions;
  for (auto axis :
       {ParallelType::BIDx, ParallelType::BIDy, ParallelType::BIDz}) {
    if (auto* extent = dimensions.getRaw(axis)) {
      appendLaunchAssumptions(extent, lower, assumptions);
    }
  }
  return assumptions;
}

} // namespace nvfuser
