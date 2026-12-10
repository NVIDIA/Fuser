// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#include <device_lower/launch_range_assumptions.h>
#include <device_lower/lower2device.h>
#include <device_lower/output_shape_assumptions.h>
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
    if (auto* flat = dynamic_cast<assoc_comm::FlattenedAssocCommOp*>(
            value->definition());
        flat != nullptr && flat->getOpType() == BinaryOpType::Mul) {
      for (auto* input : flat->inputs()) {
        collectShapeProductFactors(input, factors);
      }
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

std::vector<OutputShapeAssumptions> getOutputShapeAssumptions(
    GpuLower& lowered,
    Val* original,
    Val* simplified,
    std::span<Val* const> assumptions) {
  if (lowered.indexType() != PrimDataType::Int ||
      isOptionEnabled(EnableOption::HostIrJit)) {
    return {};
  }
  std::vector<OutputShapeAssumptions> candidates;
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
  for (auto i : arange(lowered.kernel()->outputs().size())) {
    auto shape = lowered.getMaterializedOutputShape(i);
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
      auto* zero = lowered.kernel()->zeroVal();
      auto* max = IrBuilder::create<Val>(std::numeric_limits<int64_t>::max());
      bounds.push_back(IrBuilder::geExpr(product, zero));
      bounds.push_back(IrBuilder::leExpr(product, max));
    }
    if (!bounds.empty()) {
      candidates.push_back({i, std::move(shape), std::move(bounds)});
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
  if (op == BinaryOpType::CeilDiv && operand == 0) {
    return nullptr;
  }
  // The evaluator computes ceilDiv as (lhs + rhs - 1) / rhs.
  const auto limit = std::numeric_limits<int64_t>::max() - operand;
  checks.push_back(IrBuilder::leExpr(lhs, IrBuilder::create<Val>(limit)));
  return op == BinaryOpType::Add ? IrBuilder::addExpr(lhs, rhs)
                                 : IrBuilder::ceilDivExpr(lhs, rhs);
}

void collectMulFactors(Val* value, std::vector<Val*>& factors) {
  if (auto* mul = getBinary(value, BinaryOpType::Mul)) {
    collectMulFactors(mul->lhs(), factors);
    collectMulFactors(mul->rhs(), factors);
  } else {
    factors.push_back(value);
  }
}

void collectDivisionPredicates(
    Val* value,
    std::unordered_set<Val*>& visited,
    std::vector<std::vector<Val*>>& candidates) {
  if (value == nullptr || value->isOneOf<TensorView, kir::TensorIndex>() ||
      !visited.insert(value).second) {
    return;
  }
  auto* definition = value->definition();
  if (definition == nullptr) {
    return;
  }
  if (auto* comparison = getBinary(value, BinaryOpType::LT)) {
    if (auto* div = getBinary(comparison->lhs(), BinaryOpType::Div);
        div != nullptr && isSignedScalar(div->rhs()) &&
        isSignedScalar(comparison->rhs())) {
      std::vector<Val*> factors;
      collectMulFactors(comparison->rhs(), factors);
      collectMulFactors(div->rhs(), factors);
      candidates.push_back(std::move(factors));
    }
  }
  for (auto* operand : definition->inputs()) {
    collectDivisionPredicates(operand, visited, candidates);
  }
}

bool equivalentLaunchFactor(Val* lhs, Val* rhs) {
  if (lhs->sameAs(rhs)) {
    return true;
  }
  auto* binary = dynamic_cast<BinaryOp*>(lhs->definition());
  if (binary == nullptr) {
    return false;
  }
  const auto op = binary->getBinaryOpType();
  auto* other = getBinary(rhs, op);
  if (other == nullptr) {
    return false;
  }
  if (op == BinaryOpType::CeilDiv) {
    return binary->rhs()->sameAs(other->rhs()) &&
        equivalentLaunchFactor(binary->lhs(), other->lhs());
  }
  if (op != BinaryOpType::Min && op != BinaryOpType::Add) {
    return false;
  }
  return (binary->lhs()->sameAs(other->lhs()) &&
          binary->rhs()->sameAs(other->rhs())) ||
      (binary->lhs()->sameAs(other->rhs()) &&
       binary->rhs()->sameAs(other->lhs()));
}

bool matchesFactors(std::span<Val* const> lhs, std::vector<Val*> rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (auto* factor : lhs) {
    const auto match = std::ranges::find_if(
        rhs, [&](Val* other) { return equivalentLaunchFactor(factor, other); });
    if (match == rhs.end()) {
      return false;
    }
    rhs.erase(match);
  }
  return true;
}

void collectGroupedProducts(
    Val* product,
    std::span<const std::vector<Val*>> candidates,
    bool& has_match,
    std::vector<Val*>& products) {
  auto* mul = getBinary(product, BinaryOpType::Mul);
  if (mul == nullptr) {
    return;
  }
  std::vector<Val*> factors;
  collectMulFactors(product, factors);
  if (factors.size() > 2) {
    products.push_back(product);
    has_match |= std::ranges::any_of(candidates, [&](const auto& candidate) {
      return matchesFactors(factors, candidate);
    });
    collectGroupedProducts(mul->lhs(), candidates, has_match, products);
    collectGroupedProducts(mul->rhs(), candidates, has_match, products);
  }
}

std::optional<int64_t> getLaunchProductLimit(Val* tile) {
  if (!isSignedScalar(tile) || !tile->isConst()) {
    return std::nullopt;
  }
  const auto divisor = tile->value().as<int64_t>();
  constexpr auto max_grid = LaunchParams::kMaxGridDimX;
  if (divisor <= 0 ||
      divisor > (std::numeric_limits<int64_t>::max() - divisor) / max_grid) {
    return std::nullopt;
  }
  return max_grid * divisor;
}

void appendLaunchAssumptions(
    Val* extent,
    std::span<const std::vector<Val*>> candidates,
    bool allow_grouped,
    std::vector<LaunchRangeAssumptions>& assumptions) {
  if (!isSignedScalar(extent)) {
    return;
  }
  if (auto* maximum = getBinary(extent, BinaryOpType::Max);
      maximum != nullptr && isSignedScalar(maximum->lhs()) &&
      isSignedScalar(maximum->rhs())) {
    appendLaunchAssumptions(maximum->lhs(), candidates, false, assumptions);
    appendLaunchAssumptions(maximum->rhs(), candidates, false, assumptions);
    return;
  }
  auto* tile = getBinary(extent, BinaryOpType::CeilDiv);
  auto* product = tile == nullptr ? extent : tile->lhs();
  const auto limit = tile == nullptr
      ? std::optional<int64_t>(LaunchParams::kMaxGridDimX)
      : getLaunchProductLimit(tile->rhs());
  auto* mul = getBinary(product, BinaryOpType::Mul);
  if (!limit || mul == nullptr) {
    return;
  }

  LaunchRangeAssumptions result;
  std::vector<Val*> products;
  bool matched_grouped = false;
  if (tile != nullptr && allow_grouped) {
    collectGroupedProducts(product, candidates, matched_grouped, products);
  }
  if (matched_grouped) {
    if (checkLaunchExpression(product, result.launch_checks, *limit) ==
        nullptr) {
      return;
    }
  } else {
    const bool matched_pair =
        std::ranges::any_of(candidates, [&](const auto& factors) {
          if (factors.size() != 2) {
            return false;
          }
          return (mul->lhs()->sameAs(factors[0]) &&
                  mul->rhs()->sameAs(factors[1])) ||
              (mul->lhs()->sameAs(factors[1]) &&
               mul->rhs()->sameAs(factors[0]));
        });
    if (!matched_pair) {
      return;
    }
    auto* lhs = boundLaunchOperand(mul->lhs());
    auto* rhs = boundLaunchOperand(mul->rhs());
    if (lhs == nullptr || rhs == nullptr ||
        (lhs->isConst() && rhs->isConst())) {
      return;
    }
    result.launch_checks.push_back(launchProductFits(lhs, rhs, *limit));
    products = {product};
  }
  for (auto* witness : products) {
    result.assumptions.push_back(
        IrBuilder::leExpr(IrBuilder::create<Val>(0L), witness));
    const auto upper =
        witness == product ? *limit : std::numeric_limits<int64_t>::max();
    result.assumptions.push_back(
        IrBuilder::leExpr(witness, IrBuilder::create<Val>(upper)));
  }
  assumptions.push_back(std::move(result));
}

} // namespace

std::vector<LaunchRangeAssumptions> getLaunchRangeAssumptions(
    GpuLower& lower,
    Val* original,
    Val* simplified) {
  if (!lower.hasLaunchExtentValidations() ||
      lower.indexType() != DataType::Int ||
      isOptionEnabled(EnableOption::HostIrJit)) {
    return {};
  }
  auto* extent = lower.info().parallelDimensionMap().getRaw(ParallelType::BIDx);
  if (extent == nullptr) {
    return {};
  }
  std::vector<std::vector<Val*>> candidates;
  std::unordered_set<Val*> visited;
  collectDivisionPredicates(original, visited, candidates);
  collectDivisionPredicates(simplified, visited, candidates);
  std::vector<LaunchRangeAssumptions> assumptions;
  if (!candidates.empty()) {
    appendLaunchAssumptions(extent, candidates, true, assumptions);
  }
  return assumptions;
}

} // namespace nvfuser
