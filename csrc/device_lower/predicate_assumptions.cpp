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

#include <limits>
#include <optional>
#include <span>
#include <unordered_set>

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

bool isNativeShapeInteger(Val* value) {
  return value->isIntegralScalar() &&
      (value->dtype() == DataType::Index || value->dtype() == DataType::Int);
}

void collectShapeProductFactors(Val* value, std::vector<Val*>& factors) {
  if (isNativeShapeInteger(value)) {
    if (auto* binary = dynamic_cast<BinaryOp*>(value->definition());
        binary != nullptr && binary->getBinaryOpType() == BinaryOpType::Mul) {
      collectShapeProductFactors(binary->lhs(), factors);
      collectShapeProductFactors(binary->rhs(), factors);
      return;
    }
  }
  factors.push_back(value);
}

// The matched operand does not exceed the output axis, and it is zero when
// the axis is zero. Keep only width-preserving operations on native sizes.
Val* shapeProductOperand(Val* value) {
  if (auto* cast = dynamic_cast<UnaryOp*>(value->definition());
      cast != nullptr && cast->getUnaryOpType() == UnaryOpType::Cast &&
      isNativeShapeInteger(cast->in())) {
    return cast->in();
  }
  auto* binary = dynamic_cast<BinaryOp*>(value->definition());
  if (binary != nullptr &&
      (binary->getBinaryOpType() == BinaryOpType::Div ||
       binary->getBinaryOpType() == BinaryOpType::CeilDiv) &&
      isNativeShapeInteger(binary->lhs()) &&
      isNativeShapeInteger(binary->rhs()) && binary->rhs()->isConst() &&
      binary->rhs()->value().as<int64_t>() > 0) {
    return binary->lhs();
  }
  return nullptr;
}

// Raw tensor metadata may describe zero-sized axes. Only use literal lower
// bounds that hold explicitly in this scope to exclude an empty output.
bool isPositiveOutputAxis(Val* extent, std::span<Val* const> assumptions) {
  if (extent->isConst()) {
    return extent->value().as<int64_t>() > 0;
  }
  return std::ranges::any_of(assumptions, [&](Val* assumption) {
    auto* comparison = dynamic_cast<BinaryOp*>(assumption->definition());
    if (comparison == nullptr) {
      return false;
    }
    const auto op = comparison->getBinaryOpType();
    const bool ascending = op == BinaryOpType::LT || op == BinaryOpType::LE;
    if (!ascending && op != BinaryOpType::GT && op != BinaryOpType::GE) {
      return false;
    }
    auto* subject = ascending ? comparison->rhs() : comparison->lhs();
    auto* lower = ascending ? comparison->lhs() : comparison->rhs();
    const bool strict = op == BinaryOpType::LT || op == BinaryOpType::GT;
    return subject->sameAs(extent) && lower->isConst() &&
        lower->isIntegralScalar() && !isUnsignedIntegralType(lower->dtype()) &&
        lower->value().as<int64_t>() >= (strict ? 0 : 1);
  });
}

bool isBoundedByOutputVolume(
    std::span<Val* const> factors,
    std::span<Val* const> shape,
    std::span<Val* const> assumptions) {
  if (factors.size() > shape.size()) {
    return false;
  }
  std::vector<bool> used(shape.size(), false);
  for (auto* factor : factors) {
    bool matched = false;
    for (auto* operand = factor;
         operand != nullptr && isNativeShapeInteger(operand) && !matched;
         operand = shapeProductOperand(operand)) {
      for (const auto& [axis, extent] : enumerate(shape)) {
        if (!used[axis] && operand->sameAs(extent)) {
          used[axis] = true;
          matched = true;
          break;
        }
      }
    }
    if (!matched) {
      return false;
    }
  }

  // A zero omitted axis cannot bound the product. For more than two factors,
  // any zero axis could hide overflow of an earlier multiplication.
  for (const auto& [axis, extent] : enumerate(shape)) {
    if ((factors.size() > 2 || !used[axis]) &&
        !isPositiveOutputAxis(extent, assumptions)) {
      return false;
    }
  }
  return true;
}

std::optional<std::pair<Val*, Val*>> getShapePredicateOperands(Val* value) {
  const auto* comparison = dynamic_cast<BinaryOp*>(value->definition());
  if (comparison == nullptr ||
      (comparison->getBinaryOpType() != BinaryOpType::LT &&
       comparison->getBinaryOpType() != BinaryOpType::GT)) {
    return std::nullopt;
  }
  const bool less_than = comparison->getBinaryOpType() == BinaryOpType::LT;
  auto* threshold = less_than ? comparison->rhs() : comparison->lhs();
  auto* quotient = less_than ? comparison->lhs() : comparison->rhs();
  const auto* div = dynamic_cast<BinaryOp*>(quotient->definition());
  if (div == nullptr || div->getBinaryOpType() != BinaryOpType::Div ||
      !isNativeShapeInteger(threshold) || !isNativeShapeInteger(div->rhs()) ||
      threshold->isOne() || div->rhs()->isOne() ||
      (threshold->isConstScalar() && div->rhs()->isConstScalar())) {
    return std::nullopt;
  }
  return std::pair{threshold, div->rhs()};
}

} // namespace

std::vector<std::vector<Val*>> getOutputShapeAssumptions(
    Val* original,
    Val* simplified,
    std::span<Val* const> assumptions) {
  auto* kernel = dynamic_cast<kir::Kernel*>(original->container());
  if (kernel == nullptr || kernel->indexType() != PrimDataType::Int) {
    return {};
  }
  std::vector<std::vector<Val*>> candidates;
  std::vector<Val*> pending{simplified, original};
  std::unordered_set<Val*> visited;
  std::vector<std::pair<Val*, Val*>> products;
  while (!pending.empty()) {
    auto* value = pending.back();
    pending.pop_back();
    if (!value->isScalar() || !visited.insert(value).second) {
      continue;
    }
    if (const auto operands = getShapePredicateOperands(value)) {
      products.push_back(*operands);
    }
    if (auto* def = value->definition()) {
      pending.insert(pending.end(), def->inputs().begin(), def->inputs().end());
    }
  }
  if (products.empty()) {
    return {};
  }
  for (auto* output : kernel->outputs()) {
    auto shape = getMaterializedOutputShape(kernel, output);
    if (shape.empty()) {
      continue;
    }
    std::vector<Val*> bounds;
    for (const auto& [threshold, divisor] : products) {
      std::vector<Val*> factors;
      collectShapeProductFactors(threshold, factors);
      collectShapeProductFactors(divisor, factors);
      if (!isBoundedByOutputVolume(factors, shape, assumptions)) {
        continue;
      }
      auto* product = IrBuilder::mulExpr(threshold, divisor);
      // A valid output tensor has a nonnegative logical element count
      // representable in int64_t.
      auto* zero = kernel->zeroVal();
      auto* max = IrBuilder::create<Val>(std::numeric_limits<int64_t>::max());
      bounds.push_back(IrBuilder::geExpr(product, zero));
      bounds.push_back(IrBuilder::leExpr(product, max));
    }
    if (!bounds.empty()) {
      candidates.push_back(std::move(bounds));
    }
  }
  return candidates;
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

// A comparison can expose its division only after algebraic simplification.
// Let the prover match the exact factors, including any known aliases.
bool hasDivisionComparison(Val* original, Val* simplified) {
  bool division = false;
  bool comparison = false;
  std::vector<Val*> pending{simplified, original};
  std::unordered_set<Val*> visited;
  while (!pending.empty()) {
    auto* value = pending.back();
    pending.pop_back();
    if (!value->isScalar() || !visited.insert(value).second) {
      continue;
    }
    auto* definition = value->definition();
    if (definition == nullptr) {
      continue;
    }
    if (auto* binary = dynamic_cast<BinaryOp*>(definition)) {
      const auto op = binary->getBinaryOpType();
      division |= op == BinaryOpType::Div && isSignedScalar(value);
      comparison |= op == BinaryOpType::LT || op == BinaryOpType::GT;
      if (division && comparison) {
        return true;
      }
    }
    pending.insert(
        pending.end(),
        definition->inputs().begin(),
        definition->inputs().end());
  }
  return false;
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

struct LaunchRangeAssumptions {
  std::vector<Val*> assumptions;
  std::vector<Val*> launch_checks;
};

void appendLaunchAssumptions(
    Val* extent,
    std::vector<LaunchRangeAssumptions>& assumptions) {
  if (!isSignedScalar(extent)) {
    return;
  }
  if (auto* maximum = getBinary(extent, BinaryOpType::Max);
      maximum != nullptr && isSignedScalar(maximum->lhs()) &&
      isSignedScalar(maximum->rhs())) {
    appendLaunchAssumptions(maximum->lhs(), assumptions);
    appendLaunchAssumptions(maximum->rhs(), assumptions);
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

  LaunchRangeAssumptions result;
  std::vector<Val*> products;
  collectGroupedProducts(product, products);
  if (!products.empty()) {
    if (checkLaunchExpression(product, result.launch_checks, limit) ==
        nullptr) {
      return;
    }
  } else {
    auto* lhs = boundLaunchOperand(mul->lhs());
    auto* rhs = boundLaunchOperand(mul->rhs());
    if (lhs == nullptr || rhs == nullptr ||
        (lhs->isConst() && rhs->isConst())) {
      return;
    }
    result.launch_checks.push_back(launchProductFits(lhs, rhs, limit));
    products = {product};
  }
  for (auto* witness : products) {
    result.assumptions.push_back(
        IrBuilder::leExpr(IrBuilder::create<Val>(0L), witness));
    const auto upper = witness == product ? limit : max;
    result.assumptions.push_back(
        IrBuilder::leExpr(witness, IrBuilder::create<Val>(upper)));
  }
  assumptions.push_back(std::move(result));
}

std::vector<LaunchRangeAssumptions> getLaunchRangeAssumptions(
    GpuLower& lower,
    Val* original,
    Val* simplified) {
  if (!lower.usesExecutorValidation() || lower.indexType() != DataType::Int ||
      isOptionEnabled(EnableOption::HostIrJit)) {
    return {};
  }
  if (!hasDivisionComparison(original, simplified)) {
    return {};
  }
  const auto& dimensions = lower.info().parallelDimensionMap();
  std::vector<LaunchRangeAssumptions> assumptions;
  for (auto axis :
       {ParallelType::BIDx, ParallelType::BIDy, ParallelType::BIDz}) {
    if (auto* extent = dimensions.getRaw(axis)) {
      appendLaunchAssumptions(extent, assumptions);
    }
  }
  return assumptions;
}

} // namespace

Val* simplifyWithPredicateAssumptions(
    GpuLower& lowered,
    Val* value,
    const std::list<VarInfo>& variables,
    std::vector<Val*> assumptions) {
  auto* simplified = simplifyExpr(value, variables, assumptions);
  const auto useAssumptions = [&](const std::vector<Val*>& facts) {
    const auto previous_size = assumptions.size();
    assumptions.insert(assumptions.end(), facts.begin(), facts.end());
    auto* candidate = simplifyExpr(value, variables, assumptions);
    if (candidate->sameAs(simplified)) {
      assumptions.resize(previous_size);
      return false;
    }
    simplified = candidate;
    return true;
  };
  for (const auto& facts :
       getOutputShapeAssumptions(value, simplified, assumptions)) {
    useAssumptions(facts);
  }
  // Register the launch checks only when the scoped facts change the result.
  // A proof can remove its own witness by folding a predicate.
  for (const auto& packet :
       getLaunchRangeAssumptions(lowered, value, simplified)) {
    if (useAssumptions(packet.assumptions)) {
      for (auto* check : packet.launch_checks) {
        lowered.requireLaunchExtent(check);
      }
    }
  }
  return simplified;
}

} // namespace nvfuser
