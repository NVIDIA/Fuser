// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#include <expr_simplifier.h>

#include <debug.h>
#include <device_lower/pass/magic_zero.h>
#include <disjoint_set.h>
#include <ir/all_nodes.h>
#include <ir/builder.h>
#include <ir/cloner.h>
#include <ir/iostream.h>
#include <ir/utils.h>
#include <kernel.h>
#include <options.h>
#include "base.h"

#include <c10/util/ScopeExit.h>

#include <cmath>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <numeric>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace std {
template <typename X, typename Y>
struct hash<std::pair<X, Y>> {
  std::size_t operator()(const std::pair<X, Y>& pair) const {
    std::size_t h1 = std::hash<X>()(pair.first);
    std::size_t h2 = std::hash<Y>()(pair.second);
    nvfuser::hashCombine(h1, h2);
    return h1;
  }
};
} // namespace std

namespace nvfuser {

namespace debug_print {

// In order to print transformations from expr simplifier, use:
//   NVFUSER_DUMP="expr_simplify"
// By default (i.e. no trigger specified), enabling the above debug dump option
// will trigger printing when the expression is transformed by at least one
// simplification pass (A simplification pass is a pass that is not a flatten
// or unflatten). If you want to print even if there is no simplification pass,
// applied, use the following:
//   NVFUSER_DUMP="expr_simplify(assoc_comm::flatten)"
// If you want to trigger printing only on a specified set of passes, put the
// pass names as arguments of `expr_simplify`, for example:
//   NVFUSER_DUMP="expr_simplify(eliminateTrivialComputation)"

constexpr const char* kFlattenName = "assoc_comm::flatten";
constexpr const char* kUnflattenName = "assoc_comm::unflatten";

struct Record {
  const char* name;
  Val* result;
};

class NoOpLogger {
 public:
  NoOpLogger(Val*) {}
  virtual ~NoOpLogger() = default;
  virtual void record(const char*, Val*) {}
};

class Logger : public NoOpLogger {
  bool shouldPrint() {
    if (current_val_->sameAs(init_val_)) {
      return false;
    }
    const auto& triggers_arg =
        getDebugDumpArguments(DebugDumpOption::ExprSimplification);
    std::vector<std::regex> triggers;
    triggers.reserve(triggers_arg.size());
    for (const auto& t : triggers_arg) {
      triggers.emplace_back(t);
    }
    if (triggers.empty()) {
      for (auto r : record_) {
        if (r.name != kFlattenName && r.name != kUnflattenName) {
          return true;
        }
      }
      return false;
    }
    for (auto r : record_) {
      auto match = [r](const std::regex& trigger) -> bool {
        return std::regex_match(r.name, trigger);
      };
      if (std::ranges::find_if(triggers, match) != triggers.end()) {
        return true;
      }
    }
    return false;
  }

 public:
  Logger(Val* value)
      : NoOpLogger(value), init_val_(value), current_val_(value) {}

  ~Logger() override {
    try {
      if (!shouldPrint()) {
        return;
      }

      auto str = [](Val* v) {
        std::stringstream ss;
        ss << ir_utils::varName(v) << " = " << v->toInlineString();
        return ss.str();
      };

      std::string header = "Simplifying expression:\n" + str(init_val_);
      debug() << header << '\n';
      for (auto r : record_) {
        debug() << r.name << ":\n" << str(r.result) << '\n';
      }
      debug() << std::string(std::min<size_t>(header.size(), 80), '=') << '\n';
    } catch (...) {
      // clang-tidy don't want this function to throw, but this is just a
      // debugging helper, I don't really care if it has throw or not.
      (void)0;
    }
  }

  void record(const char* name, Val* value) override {
    if (value->sameAs(current_val_)) {
      return;
    } else {
      record_.emplace_back(Record{.name = name, .result = value});
      current_val_ = value;
    }
  }

 private:
  std::vector<Record> record_;
  Val* init_val_;
  Val* current_val_;
};

std::unique_ptr<debug_print::NoOpLogger> createLogger(Val* value) {
  if (isDebugDumpEnabled(DebugDumpOption::ExprSimplification)) {
    return std::make_unique<Logger>(value);
  } else {
    return std::make_unique<NoOpLogger>(value);
  }
}

} // namespace debug_print

namespace assoc_comm {
Val* flatten(Val* value);
} // namespace assoc_comm

class Context;

enum class ProofOperandDomain { Emitted, Mathematical };

namespace prove {
Val* normalizeOperand(
    Val* value,
    const Context& context,
    ProofOperandDomain domain);
DataType resolveIndexDtype(DataType dtype, const Fusion* fusion);
bool isNarrowedInput(Val* value, const Context& context);
bool dependsOnNarrowedInput(Val* value, const Context& context);
bool emitsSignedInteger(Val* value, DataType expected);
} // namespace prove

// An ordered mapping of variable -> VarInfo
class Context {
 public:
  Context() = default;

  Context(
      const std::list<VarInfo>& variables,
      std::vector<Val*> assumptions,
      bool preserve_error)
      : preserve_error_(preserve_error) {
    var_order_.reserve(variables.size());
    var_set_.reserve(variables.size());
    less_than_.reserve(assumptions.size());
    less_equal_.reserve(assumptions.size());
    for (const auto& info : variables) {
      auto var = info.variable;
      if (info.is_unrolled_loop_index) {
        unrolled_loop_index_.insert(var);
      }
      var_order_.emplace_back(var);
      var_set_.emplace(var);
    }
    const auto& axioms = FusionGuard::getCurFusion()->axioms();
    for (auto* axiom : axioms) {
      recordInputConversion(axiom);
    }
    assumeAll(axioms, false);
    assumeAll(std::move(assumptions), true);
    validateConsistency();
  }

  void validateConsistency() {
    for (const auto& set : equalities_.disjointSets()) {
      Val* literal = nullptr;
      for (auto* member : *set) {
        if (!member->isConst()) {
          continue;
        }
        NVF_ERROR(
            literal == nullptr || literal->value() == member->value(),
            "Found conflicting scalar equality assumptions: ",
            literal == nullptr ? "" : literal->toString(),
            " and ",
            member->toString());
        literal = member;
      }
      if (literal != nullptr) {
        equality_literals_.emplace(set.get(), literal);
      }
    }
    // Inherited logical shape axioms and explicit device facts describe
    // different values after Index32 packing. Do not compare those bounds.
    const auto check = [&](const auto& less_than,
                           const auto& less_equal,
                           bool explicit_facts) {
      for (const auto& [a, b] : less_than) {
        if (!explicit_facts &&
            (prove::dependsOnNarrowedInput(a, *this) ||
             prove::dependsOnNarrowedInput(b, *this))) {
          continue;
        }
        const auto check_reverse = [&](const auto& comparisons) {
          for (const auto& [x, y] : comparisons) {
            NVF_ERROR(
                !(areEqual(x, b) && areEqual(y, a)),
                "Found contradicting scalar assumptions involving ",
                a->toString(),
                " and ",
                b->toString());
          }
        };
        check_reverse(less_than);
        check_reverse(less_equal);
      }
    };
    check(less_than_, less_equal_, false);
    if (std::ranges::any_of(explicit_less_than_, [&](const auto& ordering) {
          return prove::dependsOnNarrowedInput(ordering.first, *this) ||
              prove::dependsOnNarrowedInput(ordering.second, *this);
        })) {
      check(explicit_less_than_, explicit_less_equal_, true);
    }
  }

  const std::vector<Val*>& variableOrder() const {
    return var_order_;
  }

  const std::unordered_set<Val*>& variableSet() const {
    return var_set_;
  }

  bool preserveError() const {
    return preserve_error_;
  }

  bool isUnrolledLoopIndex(Val* x) const {
    return unrolled_loop_index_.count(x) > 0;
  }

  const std::vector<std::pair<Val*, Val*>>& getKnownLessThan() const {
    return less_than_;
  }

  const std::vector<std::pair<Val*, Val*>>& getKnownLessEqual() const {
    return less_equal_;
  }

  const std::vector<std::pair<Val*, Val*>>& getExplicitLessThan() const {
    return explicit_less_than_;
  }

  const std::vector<std::pair<Val*, Val*>>& getExplicitLessEqual() const {
    return explicit_less_equal_;
  }

  const std::vector<std::pair<Val*, Val*>>& getRawLessThan() const {
    return raw_less_than_;
  }

  const std::vector<std::pair<Val*, Val*>>& getRawLessEqual() const {
    return raw_less_equal_;
  }

  struct ProductUpperBound {
    Val* product;
    Val* upper;
    bool evaluated;
  };

  const std::vector<ProductUpperBound>& getProductUpperBounds() const {
    return product_upper_bounds_;
  }

  struct OrderedBound {
    Val* lower;
    Val* upper;
    bool strict;
  };

  const std::vector<OrderedBound>& getBoundAxioms() const {
    return bound_axioms_;
  }

  Val* normalizedOperand(
      Val* value,
      ProofOperandDomain domain = ProofOperandDomain::Emitted) const {
    if (value->definition() == nullptr || !value->isIntegralScalar() ||
        isUnsignedIntegralType(value->dtype())) {
      return value;
    }
    auto& cache = domain == ProofOperandDomain::Mathematical
        ? normalized_mathematical_operands_
        : normalized_operands_;
    if (const auto it = cache.find(value); it != cache.end()) {
      return it->second;
    }
    auto* normalized = prove::normalizeOperand(value, *this, domain);
    cache.emplace(value, normalized);
    if (normalized != value) {
      cache.emplace(normalized, normalized);
    }
    return normalized;
  }

  Val* logicalSource(Val* value) const {
    if (input_conversions_.empty() || value->isConst() ||
        prove::resolveIndexDtype(value->dtype(), value->container()) !=
            DataType::Int32) {
      return value;
    }
    if (const auto it = input_conversions_.find(value);
        it != input_conversions_.end()) {
      return it->second;
    }
    if (const auto it = logical_sources_.find(value);
        it != logical_sources_.end()) {
      return it->second;
    }
    for (const auto& [emitted, logical] : input_conversions_) {
      if (value->sameAs(emitted)) {
        logical_sources_.emplace(value, logical);
        return logical;
      }
    }
    logical_sources_.emplace(value, value);
    return value;
  }

  bool areEqual(Val* lhs, Val* rhs) const {
    if (lhs->sameAs(rhs) ||
        normalizedOperand(lhs)->sameAs(normalizedOperand(rhs))) {
      return true;
    }
    const auto* lhs_set = equivalentValues(lhs);
    return lhs_set != nullptr && lhs_set == equivalentValues(rhs);
  }

  const VectorOfUniqueEntries<Val*>* equivalentValues(Val* value) const {
    if (equalities_.size() == 0) {
      return nullptr;
    }
    const auto exact = equalities_.find(value);
    if (exact != equalities_.end()) {
      return exact->second.get();
    }
    const auto cached = equality_lookup_.find(value);
    if (cached != equality_lookup_.end()) {
      return cached->second;
    }
    auto* member = findEqualityOperand(value);
    const auto* set =
        member == nullptr ? nullptr : &equalities_.getDisjointSetOf(member);
    equality_lookup_.emplace(value, set);
    return set;
  }

  Val* equalConstant(Val* value) const {
    const auto* set = equivalentValues(value);
    if (set != nullptr) {
      const auto literal = equality_literals_.find(set);
      if (literal != equality_literals_.end()) {
        return literal->second;
      }
    }
    return value;
  }

  mutable std::unordered_map<std::pair<Val*, Val*>, bool> less_than_cache_;
  mutable std::unordered_map<std::pair<Val*, Val*>, bool> less_equal_cache_;
  mutable std::unordered_map<Val*, bool> narrowed_input_exactness_cache_;
  mutable std::unordered_map<std::pair<Val*, bool>, std::optional<int64_t>>
      declared_bound_cache_;
  mutable std::vector<std::pair<Val*, Val*>> active_less_than_;
  mutable std::vector<std::pair<Val*, Val*>> active_less_equal_;

 private:
  // An ABI boundary can be declared by an ordinary equality to a cast
  // of a logical scalar. Keep the source and the result in separate classes.
  void recordInputConversion(Val* axiom) {
    const auto* equality = dynamic_cast<const BinaryOp*>(axiom->definition());
    if (equality == nullptr ||
        equality->getBinaryOpType() != BinaryOpType::Eq) {
      return;
    }
    const auto record = [&](Val* value, Val* converted) {
      const auto* cast = dynamic_cast<const UnaryOp*>(converted->definition());
      if (cast == nullptr || cast->getUnaryOpType() != UnaryOpType::Cast ||
          cast->in()->dtype() != DataType::Int ||
          !compatibleEqualityOperands(value, converted) ||
          prove::resolveIndexDtype(value->dtype(), value->container()) !=
              DataType::Int32) {
        return;
      }
      input_conversions_.try_emplace(value, cast->in());
    };
    record(equality->lhs(), equality->rhs());
    record(equality->rhs(), equality->lhs());
  }

  static bool compatibleEqualityOperands(Val* lhs, Val* rhs) {
    if (lhs->container() != rhs->container() || !lhs->isIntegralScalar() ||
        !rhs->isIntegralScalar() || isUnsignedIntegralType(lhs->dtype()) ||
        isUnsignedIntegralType(rhs->dtype())) {
      return false;
    }
    const auto dtype = prove::resolveIndexDtype(lhs->dtype(), lhs->container());
    if (dtype != prove::resolveIndexDtype(rhs->dtype(), rhs->container())) {
      return false;
    }
    const auto fits = [&](Val* value) {
      if (!value->isConst() || dtype == DataType::Int) {
        return true;
      }
      // Unresolved Index can lower to 32 bits.
      const auto bits = dtype == DataType::Index ? 32 : dataTypeSizeBit(dtype);
      const auto max = (int64_t{1} << (bits - 1)) - 1;
      const auto literal = value->value().as<int64_t>();
      return literal >= -max - 1 && literal <= max;
    };
    return fits(lhs) && fits(rhs);
  }

  Val* findEqualityOperand(Val* value) const {
    value = normalizedOperand(value);
    const auto exact = equalities_.find(value);
    if (exact != equalities_.end()) {
      return value;
    }
    for (const auto& set : equalities_.disjointSets()) {
      for (auto* member : *set) {
        if (!compatibleEqualityOperands(value, member)) {
          continue;
        }
        if (member->sameAs(value)) {
          return member;
        }
      }
    }
    return nullptr;
  }

  void assumeEquality(Val* lhs, Val* rhs, bool explicit_fact) {
    if (!compatibleEqualityOperands(lhs, rhs)) {
      return;
    }
    const auto dtype = prove::resolveIndexDtype(lhs->dtype(), lhs->container());
    if ((lhs->container()->isA<kir::Kernel>() || dtype == DataType::Index) &&
        (!prove::emitsSignedInteger(lhs, dtype) ||
         !prove::emitsSignedInteger(rhs, dtype))) {
      return;
    }
    if (prove::dependsOnNarrowedInput(lhs, *this) ||
        prove::dependsOnNarrowedInput(rhs, *this)) {
      // Equal logical inputs narrow identically. Keep this class for
      // logical facts: equality of the packed values alone is insufficient.
      if (explicit_fact ||
          !((prove::isNarrowedInput(lhs, *this) &&
             (prove::isNarrowedInput(rhs, *this) || rhs->isConstInt())) ||
            (prove::isNarrowedInput(rhs, *this) && lhs->isConstInt()))) {
        return;
      }
    }
    const auto record = [&](Val* value) {
      if (auto* member = findEqualityOperand(value)) {
        return member;
      }
      return normalizedOperand(value);
    };
    auto* left_member = record(lhs);
    auto* right_member = record(rhs);
    equalities_.mapEntries(left_member, right_member);
  }

  void assumeAll(std::vector<Val*> assumptions, bool explicit_fact) {
    // Decompose a && b into the two assumptions.
    while (!assumptions.empty()) {
      auto* value = assumptions.back();
      assumptions.pop_back();
      auto* binary = dynamic_cast<BinaryOp*>(value->definition());
      if (binary != nullptr &&
          binary->getBinaryOpType() == BinaryOpType::LogicalAnd) {
        assumptions.push_back(binary->lhs());
        assumptions.push_back(binary->rhs());
      } else {
        assume(value, explicit_fact);
      }
    }
  }

  void assumeOrdered(Val* lhs, Val* rhs, bool strict, bool explicit_fact) {
    const auto is_product = [](Val* operand) {
      const auto* binary = dynamic_cast<BinaryOp*>(operand->definition());
      return binary != nullptr &&
          binary->getBinaryOpType() == BinaryOpType::Mul;
    };
    const auto domain = explicit_fact ? ProofOperandDomain::Emitted
                                      : ProofOperandDomain::Mathematical;
    auto* bound_lhs = normalizedOperand(lhs, domain);
    auto* bound_rhs = normalizedOperand(rhs, domain);
    if (!strict && is_product(lhs) && bound_rhs->isConst() &&
        bound_rhs->isIntegralScalar()) {
      product_upper_bounds_.push_back({bound_lhs, bound_rhs, explicit_fact});
      if (!explicit_fact) {
        // A mathematical product bound does not establish that its
        // multiplication tree has already been evaluated in range.
        return;
      }
    }
    if (!explicit_fact && lhs->isIntegralScalar() && rhs->isIntegralScalar() &&
        !isUnsignedIntegralType(lhs->dtype()) &&
        !isUnsignedIntegralType(rhs->dtype()) &&
        (bound_lhs->isConst() != bound_rhs->isConst())) {
      // Logical facts apply to emitted values only when packing preserves
      // the operands.
      bound_axioms_.push_back({bound_lhs, bound_rhs, strict});
    }
    if (!explicit_fact &&
        (prove::dependsOnNarrowedInput(lhs, *this) ||
         prove::dependsOnNarrowedInput(rhs, *this))) {
      return;
    }
    // Keep the comparison prover's working representation for operands
    // outside the signed proof normalizer, including mixed-width expressions
    // and arithmetic inside opaque operations.
    auto& constraints = strict ? less_than_ : less_equal_;
    auto* normalized_lhs = normalizedOperand(lhs);
    auto* normalized_rhs = normalizedOperand(rhs);
    constraints.emplace_back(
        normalized_lhs == lhs ? assoc_comm::flatten(lhs) : normalized_lhs,
        normalized_rhs == rhs ? assoc_comm::flatten(rhs) : normalized_rhs);
    if (explicit_fact) {
      auto& explicit_constraints =
          strict ? explicit_less_than_ : explicit_less_equal_;
      explicit_constraints.push_back(constraints.back());
    }
    if (explicit_fact && (is_product(lhs) || is_product(rhs))) {
      auto& raw_constraints = strict ? raw_less_than_ : raw_less_equal_;
      raw_constraints.emplace_back(lhs, rhs);
    }
  }

  void assume(Val* a, bool explicit_fact) {
    auto def = a->definition();
    if (auto bop = dynamic_cast<BinaryOp*>(def)) {
      switch (bop->getBinaryOpType()) {
        case BinaryOpType::Eq:
          if (a->isABool()) {
            assumeEquality(bop->lhs(), bop->rhs(), explicit_fact);
          }
          break;
        case BinaryOpType::LT:
          assumeOrdered(bop->lhs(), bop->rhs(), true, explicit_fact);
          break;
        case BinaryOpType::LE:
          assumeOrdered(bop->lhs(), bop->rhs(), false, explicit_fact);
          break;
        case BinaryOpType::GT:
          assumeOrdered(bop->rhs(), bop->lhs(), true, explicit_fact);
          break;
        case BinaryOpType::GE:
          assumeOrdered(bop->rhs(), bop->lhs(), false, explicit_fact);
          break;
        default:
          NVF_THROW("Unknown operator type ", bop->getBinaryOpType());
      }
    }
  }

 private:
  bool preserve_error_ = false;
  std::vector<Val*> var_order_;
  std::unordered_set<Val*> var_set_;
  std::unordered_set<Val*> unrolled_loop_index_;
  std::vector<std::pair<Val*, Val*>> less_than_;
  std::vector<std::pair<Val*, Val*>> less_equal_;
  std::vector<std::pair<Val*, Val*>> explicit_less_than_;
  std::vector<std::pair<Val*, Val*>> explicit_less_equal_;
  std::vector<std::pair<Val*, Val*>> raw_less_than_;
  std::vector<std::pair<Val*, Val*>> raw_less_equal_;
  std::vector<ProductUpperBound> product_upper_bounds_;
  std::vector<OrderedBound> bound_axioms_;
  DisjointSets<Val*> equalities_;
  std::unordered_map<Val*, Val*> input_conversions_;
  mutable std::unordered_map<Val*, Val*> logical_sources_;
  mutable std::unordered_map<Val*, Val*> normalized_operands_;
  mutable std::unordered_map<Val*, Val*> normalized_mathematical_operands_;
  std::unordered_map<const VectorOfUniqueEntries<Val*>*, Val*>
      equality_literals_;
  mutable std::unordered_map<Val*, const VectorOfUniqueEntries<Val*>*>
      equality_lookup_;
};

namespace {

bool hasSimilarType(DataType t1, DataType t2) {
  if (t1 == t2) {
    return true;
  }
  if (isIntegralOrPointerType(t1) && isIntegralOrPointerType(t2)) {
    return true;
  }
  if (isFloatingPointType(t1) && isFloatingPointType(t2)) {
    return true;
  }
  if (isComplexType(t1) && isComplexType(t2)) {
    return true;
  }
  return false;
}

// If `value` is a constant scalar, then evaluate the value of that constant and
// return the evaluated value. Otherwise, returns `value` itself.
Val* foldConstants(Val* value) {
  if (value->isConst()) {
    return value;
  }
  if (value->isConstScalar()) {
    return IrBuilder::create<Val>(value->evaluate(), value->getDataType());
  }
  return value;
}

// Get the set of variables that `value` depends on. Items in `variables` are
// considered variables, and items not in `variables` are considered constant.
// For example, if value = a + b + c + d + 3, and `variables` is {a, b, e, f},
// then this function returns {a, b}. All tensors are considered variables.
std::unordered_set<Val*> getSubexprDependency(
    Val* value,
    const std::unordered_set<Val*>& variables) {
  if (value->isA<kir::TensorIndex>()) {
    return {value};
  }
  if (variables.count(value) > 0) {
    return {value};
  }
  auto def = value->definition();
  if (def == nullptr) {
    return {};
  }
  std::unordered_set<Val*> result;
  for (auto i : def->inputs()) {
    auto deps = getSubexprDependency(i, variables);
    result.insert(deps.begin(), deps.end());
  }
  return result;
}

const std::string kPreservedProductGroups = "preserved_product_groups";

std::vector<Val*>* preservedProductGroups(Fusion* fusion) {
  if (!fusion->isA<kir::Kernel>() ||
      !fusion->hasManaged(kPreservedProductGroups)) {
    return nullptr;
  }
  return &fusion->getManaged<std::vector<Val*>>(kPreservedProductGroups);
}

bool hasPreservedProductGrouping(
    Val* value,
    const std::vector<Val*>* products) {
  return products != nullptr &&
      std::ranges::find(*products, value) != products->end();
}

// A rule that creates a replacement returns it without visiting the new
// subtree. Later traversals see any newly preserved product groups.
Val* recurseDown(
    Val* value,
    const std::function<Val*(Val*)>& rule,
    const std::vector<Val*>* products) {
  if (value->isOneOf<TensorView, kir::TensorIndex>() ||
      hasPreservedProductGrouping(value, products)) {
    return value;
  }
  auto transformed = rule(value);
  if (transformed != value) {
    return transformed;
  }
  auto def = value->definition();
  if (def == nullptr) {
    return value;
  }

  bool changed = false;
  std::vector<Val*> new_inputs;
  new_inputs.reserve(def->inputs().size());
  for (auto v : def->inputs()) {
    new_inputs.emplace_back(recurseDown(v, rule, products));
    if (new_inputs.back() != v) {
      changed = true;
    }
  }

  if (!changed) {
    return value;
  }

  Val* output = IrBuilder::create<Val>(value->getDataType());
  auto create_fn = def->newObjectFunc();
  create_fn(
      def->container(), std::move(new_inputs), {output}, def->attributes());
  return output;
}

Val* recurseDown(Val* value, const std::function<Val*(Val*)>& rule) {
  return recurseDown(value, rule, preservedProductGroups(value->container()));
}

inline RegisterType promoteRegisterType(RegisterType t1, RegisterType t2) {
  if (t1 == RegisterType::Unknown) {
    return t2;
  }
  if (t2 == RegisterType::Unknown) {
    return t1;
  }
  if (t1 == RegisterType::GeneralPurpose ||
      t2 == RegisterType::GeneralPurpose) {
    return RegisterType::GeneralPurpose;
  }
  if (t1 == RegisterType::Uniform || t2 == RegisterType::Uniform) {
    return RegisterType::Uniform;
  }
  return RegisterType::Immediate;
}

RegisterType getRegisterType(Val* value, const Context& context) {
  NVF_ERROR(value != nullptr);
  if (auto ns = dynamic_cast<NamedScalar*>(value)) {
    if (ns->getParallelIndex() == ParallelType::TIDx ||
        ns->getParallelIndex() == ParallelType::TIDy ||
        ns->getParallelIndex() == ParallelType::TIDz) {
      return RegisterType::GeneralPurpose;
    }
  }
  if (value->isConstScalar()) {
    return RegisterType::Immediate;
  }
  if (context.isUnrolledLoopIndex(value)) {
    return RegisterType::Immediate;
  }
  if (auto def = value->definition()) {
    RegisterType result = RegisterType::Unknown;
    for (auto inp : def->inputs()) {
      auto inp_rtype = getRegisterType(inp, context);
      result = promoteRegisterType(result, inp_rtype);
    }
    return result;
  }
  return RegisterType::Uniform;
}

bool hasUnrolledLoopIndex(Val* value, const Context& context) {
  if (context.isUnrolledLoopIndex(value)) {
    return true;
  }
  auto def = value->definition();
  if (def == nullptr) {
    return false;
  }
  for (auto inp : def->inputs()) {
    if (hasUnrolledLoopIndex(inp, context)) {
      return true;
    }
  }
  return false;
}

inline DataType inferDtypes(const std::vector<Val*>& vals) {
  auto dtype = vals.at(0)->getDataType();
  for (auto v : vals) {
    dtype = promoteType(dtype, v->getDataType());
  }
  return dtype;
}

} // namespace

RegisterType getRegisterType(Val* value) {
  return getRegisterType(value, {});
}

namespace assoc_comm {

// Note: [Reordering associative and commutative operators]
//
// For binary operators that is both associative and commutative, we can freely
// change the order of operands and add/remove parenthesis without changing the
// result. For example, + is both associative and commutative, so we have:
// a + b + c := (a + b) + c = a + (b + c) = (b + a) + c = b + (a + c) = ...
// For these operators, the most convenient way for handling them is to flatten
// them. For example, for the above a + b + c, all we need to know is we are
// adding these three variables together. We don't really care whether we are
// adding a and b first, or adding a and c first, or whether we are adding a to
// c or adding c to a. `FlattenedAssocCommOp` is the class that represents this
// flattened perspective.
//
// The reordering of associative and commutative operators is mostly useful for
// index hoisting. For example, if I have a loop structure and index:
//   FOR i1
//     FOR i2
//       FOR i3
//         index = ((i3 + i2) + i1) + 256
// There is no hoisting opportunity for this index in this loop structure.
// However, if I transform the index into index = ((256 + i1) + i2) + i3,
// then I can hoist the index as
//   FOR i1
//     i4 = (256 + i1)
//     FOR i2
//       i5 = i4 + i2
//       FOR i3
//         index = i5 + i3
// This minimizes the total number of computations.

inline bool isAssociativeAndCommutative(BinaryOpType type) {
  // gcd is associative and commutative, see:
  // https://en.wikipedia.org/wiki/Greatest_common_divisor#Properties
  return type == BinaryOpType::Add || type == BinaryOpType::Mul ||
      type == BinaryOpType::LogicalAnd || type == BinaryOpType::LogicalOr ||
      type == BinaryOpType::BitwiseAnd || type == BinaryOpType::BitwiseOr ||
      type == BinaryOpType::BitwiseXor || type == BinaryOpType::Max ||
      type == BinaryOpType::FMax || type == BinaryOpType::Min ||
      type == BinaryOpType::FMin || type == BinaryOpType::Gcd;
}

// No-op term `e` is a special number that, for all x:
//   x (op) e = e (op) x = op(x)
// Above, we are slightly abusing terms, because op is a binary operator, in
// principle, op(x) is not well defined. However, because this is only used to
// eliminate trivial computation, for the sake of simplicity, we can consider
// gcd(x) = abs(x) and op(x) = x for all other ops.
// Note that the concept of "no-op term" here is very similar to the concept of
// identity in mathematics, whose definition is
//   x (op) e = e (op) x = x
inline bool isNoOpTerm(Val* v, BinaryOpType type) {
  if (v->isConstScalar()) {
    v = foldConstants(v);
  }
  if (!v->isConst()) {
    return false;
  }
  switch (type) {
    case BinaryOpType::Add:
      return v->isZero();
    case BinaryOpType::Mul:
      return v->isOne();
    case BinaryOpType::LogicalAnd:
      return v->value() == true;
    case BinaryOpType::LogicalOr:
      return v->value() == false;
    case BinaryOpType::BitwiseAnd:
      return v->value() == -1;
    case BinaryOpType::BitwiseOr:
    case BinaryOpType::BitwiseXor:
      return v->value() == 0;
    case BinaryOpType::Gcd:
      return v->isZeroInt();
    default:
      return false;
  }
}

// Identity `b` is a special number that, for all x:
// x (op) b = b (op) x = b
inline bool isBlackhole(Val* v, BinaryOpType type) {
  if (v->isConstScalar()) {
    v = foldConstants(v);
  }
  if (!v->isConst()) {
    return false;
  }
  switch (type) {
    case BinaryOpType::Mul:
      return v->value() == 0;
    case BinaryOpType::LogicalAnd:
      return v->value() == false;
    case BinaryOpType::LogicalOr:
      return v->value() == true;
    case BinaryOpType::BitwiseAnd:
      return v->value() == 0;
    case BinaryOpType::BitwiseOr:
      return v->value() == -1;
    case BinaryOpType::Gcd:
      return v->isOneInt();
    default:
      return false;
  }
}

// If `op` is the inverse of an associative and commutative operator, for
// example:
// - a - b -> a + (-b)
// - a / b -> a * (1 / b) if b is real or complex number
// then return the corresponding associative and commutative operator and the
// inverse operator. Otherwise, return nullopt.
inline std::optional<std::pair<BinaryOpType, UnaryOpType>>
asInverseOfAssocCommOp(BinaryOpType op, DataType rhs_dtype) {
  if (op == BinaryOpType::Sub) {
    return std::make_pair(BinaryOpType::Add, UnaryOpType::Neg);
  }
  if (op == BinaryOpType::Div) {
    if (isFloatingPointType(rhs_dtype) || isComplexType(rhs_dtype)) {
      return std::make_pair(BinaryOpType::Mul, UnaryOpType::Reciprocal);
    }
  }
  return std::nullopt;
}

// The expression type that represents the flattened ops. For example, if I have
// out = a + b + 3 + c + 5, then I will have:
//   FlattenedAssocCommOp {
//     inputs: [a, b, 3, c, 5]
//     outputs: [out]
//   }
FlattenedAssocCommOp::FlattenedAssocCommOp(
    IrBuilderPasskey passkey,
    BinaryOpType op,
    Val* out,
    std::vector<Val*> terms)
    : Expr(passkey) {
  NVF_CHECK(
      isAssociativeAndCommutative(op),
      "Can only flatten associative and commutative ops");
  addDataAttribute(op);
  addOutput(out);
  for (auto v : terms) {
    NVF_CHECK(
        hasSimilarType(dtype(), v->getDataType()),
        "Input types should be similar, but got: ",
        dtype(),
        ", and ",
        v->getDataType());
    addInput(v);
  }
}

const char* FlattenedAssocCommOp::getOpString() const {
  switch (getOpType()) {
    case BinaryOpType::Add:
      return "FlattenedAdd";
    case BinaryOpType::Mul:
      return "FlattenedMul";
    case BinaryOpType::LogicalAnd:
      return "FlattenedLogicalAnd";
    case BinaryOpType::LogicalOr:
      return "FlattenedLogicalOr";
    case BinaryOpType::BitwiseAnd:
      return "FlattenedBitwiseAnd";
    case BinaryOpType::BitwiseOr:
      return "FlattenedBitwiseOr";
    case BinaryOpType::BitwiseXor:
      return "FlattenedBitwiseXor";
    case BinaryOpType::FMax:
    case BinaryOpType::Max:
      return "FlattenedMax";
    case BinaryOpType::FMin:
    case BinaryOpType::Min:
      return "FlattenedMin";
    default:
      NVF_THROW("Unknown operator type ", getOpType());
  }
}

// FlattenedAssocCommOp is unordered, so we should have
// FlattenedAdd(a, b)->sameAs(FlattenedAdd(b, a))
bool FlattenedAssocCommOp::sameAs(const Statement* other) const {
  if (this == other) {
    return true;
  }
  if (!other->isA<FlattenedAssocCommOp>()) {
    return false;
  }
  auto other_fop = other->as<FlattenedAssocCommOp>();
  if (getOpType() != other_fop->getOpType()) {
    return false;
  }
  // check if we can establish a 1:1 mapping between inputs() and
  // other_fop->inputs()
  std::list<Val*> other_inputs(
      other_fop->inputs().begin(), other_fop->inputs().end());
  for (const auto inp : inputs()) {
    auto it = std::ranges::find_if(
        other_inputs, [inp](Val* v) { return v->sameAs(inp); });
    if (it == other_inputs.end()) {
      return false;
    }
    other_inputs.erase(it);
  }
  return other_inputs.empty();
}

std::string FlattenedAssocCommOp::toString(int indent_size) const {
  std::stringstream ss;
  indent(ss, indent_size) << getOpString() << "(";
  bool needs_comma = false;
  for (auto v : inputs()) {
    if (needs_comma) {
      ss << ", ";
    }
    ss << v->toString();
    needs_comma = true;
  }
  ss << ")\n";
  return ss.str();
}

std::string FlattenedAssocCommOp::toInlineString(int indent_size) const {
  std::stringstream ss;
  ss << getOpString() << "(";
  bool needs_comma = false;
  for (auto v : inputs()) {
    if (needs_comma) {
      ss << ", ";
    }
    ss << v->toInlineString();
    needs_comma = true;
  }
  ss << ")";
  return ss.str();
}

// Get a vector of inputs, sorted as the order given by `variables`. Note that
// the sorting key is the rightmost variable that an input depends on. For
// example, if I have two inputs.
// v1 = a * c
// v2 = b
// and variables is [a, b, c], then v2 < v1 because the rightmost depending
// variable of v2 is b, and the rightmost depending variable of v1 is c,
// and b < c. So in this example, this function will return [v2, v1].
// Tensors are always considered as variables and they are always considered
// as the rightmost.
std::vector<Val*> FlattenedAssocCommOp::sortedInputs(const Context& context) {
  std::vector<Val*> sorted_inputs(inputs().begin(), inputs().end());
  std::unordered_map<Val*, std::unordered_set<Val*>> dependency;
  dependency.reserve(sorted_inputs.size());
  for (auto v : sorted_inputs) {
    dependency[v] = getSubexprDependency(v, context.variableSet());
  }
  auto compare = [&](Val* v1, Val* v2) {
    // Find all variables in context that v1 and v2 depends on. The input (v1
    // or v2) that exclusively has the right most variable in context.order()
    // will be to the right of the other input.
    bool v1_is_left_of_v2 = false;
    const auto& deps1 = dependency.at(v1);
    const auto& deps2 = dependency.at(v2);
    auto hasTensorIndex = [](const auto& deps) {
      return std::any_of(deps.begin(), deps.end(), [](auto val) {
        return val->template isA<kir::TensorIndex>();
      });
    };
    if (hasTensorIndex(deps2)) {
      return true;
    }
    if (hasTensorIndex(deps1)) {
      return false;
    }
    for (auto v : context.variableOrder()) {
      if (deps1.count(v) > 0 && deps2.count(v) == 0) {
        v1_is_left_of_v2 = false;
      } else if (deps2.count(v) > 0 && deps1.count(v) == 0) {
        v1_is_left_of_v2 = true;
      }
    }
    return v1_is_left_of_v2;
  };
  std::ranges::sort(sorted_inputs, compare);
  return sorted_inputs;
}

std::vector<PolymorphicValue> FlattenedAssocCommOp::evaluate(
    const ExpressionEvaluator& ee,
    const std::vector<PolymorphicValue>& inputs) const {
  using namespace PolymorphicValue_functions;
  std::vector<PolymorphicValue> inputs_ = inputs;
  PolymorphicValue result;
  result = inputs_.back();
  inputs_.pop_back();
  switch (getOpType()) {
    case BinaryOpType::Add:
      for (const auto& i : inputs_) {
        result += i;
      }
      break;
    case BinaryOpType::Mul:
      for (const auto& i : inputs_) {
        result *= i;
      }
      break;
    case BinaryOpType::LogicalAnd:
      for (const auto& i : inputs_) {
        result = result && i;
      }
      break;
    case BinaryOpType::LogicalOr:
      for (const auto& i : inputs_) {
        result = result || i;
      }
      break;
    case BinaryOpType::BitwiseAnd:
      for (const auto& i : inputs_) {
        result = result & i;
      }
      break;
    case BinaryOpType::BitwiseOr:
      for (const auto& i : inputs_) {
        result = result | i;
      }
      break;
    case BinaryOpType::BitwiseXor:
      for (const auto& i : inputs_) {
        result = result ^ i;
      }
      break;
    case BinaryOpType::FMin:
      for (const auto& i : inputs_) {
        result = fmin(result, i);
      }
    case BinaryOpType::Min:
      for (const auto& i : inputs_) {
        result = min(result, i);
      }
      break;
    case BinaryOpType::FMax:
      for (const auto& i : inputs_) {
        result = fmax(result, i);
      }
    case BinaryOpType::Max:
      for (const auto& i : inputs_) {
        result = max(result, i);
      }
      break;
    default:
      NVF_ERROR(
          "Unexpected operator type encountered"
          "in PolymorphicValue::evaluate: ",
          getOpType());
  }
  return {result};
}

NVFUSER_DEFINE_CLONE_AND_CREATE(FlattenedAssocCommOp)

using FOp = assoc_comm::FlattenedAssocCommOp;

inline Val* maybeFlattenedOpOf(BinaryOpType bop, std::vector<Val*> inputs) {
  std::vector<Val*> nontrivial_inputs;
  std::vector<Val*> trivial_inputs;
  for (auto inp : inputs) {
    if (!assoc_comm::isNoOpTerm(inp, bop)) {
      nontrivial_inputs.emplace_back(inp);
    } else {
      trivial_inputs.emplace_back(inp);
    }
  }
  if (nontrivial_inputs.empty()) {
    return trivial_inputs.at(0);
  }
  if (nontrivial_inputs.size() == 1) {
    if (bop == BinaryOpType::Gcd) {
      return IrBuilder::absExpr(nontrivial_inputs.at(0));
    }
    return nontrivial_inputs.at(0);
  }
  auto result = IrBuilder::create<Val>(inferDtypes(nontrivial_inputs));
  IrBuilder::create<FOp>(bop, result, std::move(nontrivial_inputs));
  return result;
}

// Recursively convert expressions like AddOp(AddOp(a, b), AddOp(c, d)) into
// FlattenedAdd(a, b, c, d). This function recursively transforms the entire
// expression, so divOp(AddOp(AddOp(a, b), AddOp(c, d)), addOp(e, f)) will
// become divOp(FlattenAdd(a, b, c, d), FlattenAdd(e, f))
Val* flatten(Val* value);

Val* flattenRule(Val* value) {
  auto def = value->definition();
  if (def == nullptr) {
    return value;
  }
  if (isProtectedWithMagicZero(value)) {
    return value;
  }
  value = foldConstants(value);
  if (value->isConst()) {
    return value;
  }

  NVF_ERROR(
      def->outputs().size() == 1,
      "Expressions with multiple output are not supported");

  BinaryOpType op = BinaryOpType::Atan2; // Initialize with an arbitrary
                                         // non-associative non-commutative op
  bool changed = false;
  if (auto bop = dynamic_cast<BinaryOp*>(def)) {
    op = bop->getBinaryOpType();
    if (!hasSimilarType(bop->lhs()->dtype(), bop->rhs()->dtype())) {
      // Avoid flattening ops with different types because different dtypes
      // follow different simplification rules, so we don't want to mix them
      // together. For example, 2.0 + 3 + 4 will be easier to analyze if we
      // flatten it as 2.0 + FlattenAdd(3, 4) instead of FlattenAdd(2.0, 3, 4)
      return value;
    }
    if (isAssociativeAndCommutative(op)) {
      changed = true;
    } else if (auto inv = asInverseOfAssocCommOp(op, bop->rhs()->dtype())) {
      // a - b -> FlattenAdd(a, -b)
      // a / b -> FlattenMul(a, b^(-1))
      auto assoc_comm_op = inv->first;
      auto inv_op = inv->second;
      std::vector<Val*> lhs_terms;
      std::vector<Val*> rhs_terms;
      auto collect_terms = [&](Val* operand, std::vector<Val*>& terms) {
        if (auto fop = dynamic_cast<FOp*>(operand->definition());
            fop != nullptr && fop->getOpType() == assoc_comm_op) {
          terms = fop->inputs();
        } else {
          terms.emplace_back(operand);
        }
      };
      collect_terms(flatten(bop->lhs()), lhs_terms);
      collect_terms(flatten(bop->rhs()), rhs_terms);
      for (auto term : rhs_terms) {
        auto inv_term = IrBuilder::create<Val>(bop->rhs()->dtype());
        IrBuilder::create<UnaryOp>(inv_op, inv_term, term);
        lhs_terms.emplace_back(inv_term);
      }
      return maybeFlattenedOpOf(assoc_comm_op, std::move(lhs_terms));
    }
  } else if (auto fop = dynamic_cast<FlattenedAssocCommOp*>(def)) {
    op = fop->getOpType();
  }

  if (isAssociativeAndCommutative(op)) {
    // Handle associative-and-commutative op:
    // Convert binary ops into flattened op, reflatten already flattened
    // FlattenedAssocCommOp
    std::vector<Val*> inputs;

    auto append_or_merge_inputs = [&](Val* operand) {
      auto fop = dynamic_cast<FlattenedAssocCommOp*>(operand->definition());
      if (fop != nullptr && fop->getOpType() == op &&
          hasSimilarType(fop->dtype(), value->getDataType())) {
        inputs.insert(inputs.end(), fop->inputs().begin(), fop->inputs().end());
        changed = true;
      } else {
        inputs.emplace_back(operand);
      }
    };

    for (auto inp : def->inputs()) {
      auto flattened = flatten(inp);
      if (flattened != inp) {
        changed = true;
      }
      append_or_merge_inputs(flattened);
    }

    if (!changed) {
      return value;
    }

    if (inputs.size() == 1) {
      return inputs.at(0);
    }

    auto output = IrBuilder::create<Val>(inferDtypes(inputs));
    IrBuilder::create<FlattenedAssocCommOp>(op, output, std::move(inputs));
    return output;
  }

  return value;
}

Val* flatten(Val* value) {
  return recurseDown(value, flattenRule);
}

// Recursively convert expressions like FlattenedAdd(a, b, c, d) into
// AddOp(AddOp(AddOp(a, b), c), d))
Val* unflatten(Val* value, const Context& context);

Val* unflattenRule(Val* value, const Context& context) {
  auto def = value->definition();
  if (def == nullptr) {
    return value;
  }
  if (isProtectedWithMagicZero(value)) {
    return value;
  }

  NVF_ERROR(
      def->outputs().size() == 1,
      "Expressions with multiple output are not supported");

  auto fop = dynamic_cast<FlattenedAssocCommOp*>(def);

  if (fop != nullptr) {
    // Handle flattened op:
    // Convert flattened op into original binary ops
    NVF_ERROR(fop->inputs().size() >= 2);
    auto sorted_inputs = fop->sortedInputs(context);
    // We need to recursively unflatten all inputs, because we might have
    // nested flattened expressions like
    // FlattenedAdd(a, b, FlattenedMul(c, d, e))
    Val* lhs = unflatten(sorted_inputs.at(0), context);
    int64_t next = 1;
    while (next < (int64_t)sorted_inputs.size()) {
      auto rhs = unflatten(sorted_inputs.at(next), context);
      if (fop->getOpType() == BinaryOpType::Add) {
        // Convert a + (-b) to a - b for better readibility on generated code
        auto uop = dynamic_cast<UnaryOp*>(rhs->definition());
        if (uop != nullptr && uop->getUnaryOpType() == UnaryOpType::Neg) {
          lhs = IrBuilder::subExpr(lhs, uop->in());
        } else {
          lhs = IrBuilder::addExpr(lhs, rhs);
        }
      } else {
        auto output = IrBuilder::create<Val>(
            promoteType(lhs->getDataType(), rhs->getDataType()));
        IrBuilder::create<BinaryOp>(fop->getOpType(), output, lhs, rhs);
        lhs = output;
      }
      next++;
    }
    return lhs;
  }
  return value;
}

Val* unflatten(Val* value, const Context& context) {
  return recurseDown(
      value, [&context](Val* val) { return unflattenRule(val, context); });
}

} // namespace assoc_comm

using FOp = assoc_comm::FlattenedAssocCommOp;
using assoc_comm::maybeFlattenedOpOf;

namespace {

// If x and y are both Null, then return Null. If one of them is Null, then
// return the other one. Otherwise, return the promoted type of x and y.
inline DataType promoteTypeWithNull(DataType x, DataType y) {
  if (x == DataType::Null) {
    return y;
  }
  if (y == DataType::Null) {
    return x;
  }
  return promoteType(x, y);
}

// If x is nullptr, return DataType::Null. Otherwise, return x->dtype().
inline DataType dataTypeOrNull(Val* x) {
  return x == nullptr ? DataType::Null : x->dtype();
}

// If x is nullptr, return 1. Otherwise, return x->value().as<int64_t>.
inline int64_t getIntOrOne(Val* x) {
  return x == nullptr ? 1 : x->value().as<int64_t>();
}

// If the data type is unknown, return nullptr. Otherwise, return a constant
// with the given value and data type.
template <typename T>
inline Val* getConstOrNullptr(T value, DataType dtype) {
  if (dtype == DataType::Null) {
    return nullptr;
  }
  return IrBuilder::create<Val>(value, dtype);
}

FOp* toFlattenedAdd(Expr* expr) {
  auto fop = dynamic_cast<FOp*>(expr);
  if (!fop) {
    return nullptr;
  }
  if (fop->getOpType() == BinaryOpType::Add) {
    return fop;
  }
  return nullptr;
}

bool isFlattenedAdd(Val* x) {
  return toFlattenedAdd(x->definition()) != nullptr;
}

FOp* toFlattenedMul(Expr* expr) {
  auto fop = dynamic_cast<FOp*>(expr);
  if (!fop) {
    return nullptr;
  }
  if (fop->getOpType() == BinaryOpType::Mul) {
    return fop;
  }
  return nullptr;
}

bool isFlattenedMul(Val* x) {
  return toFlattenedMul(x->definition()) != nullptr;
}

FOp* toFlattenedGcd(Expr* expr) {
  auto fop = dynamic_cast<FOp*>(expr);
  if (!fop) {
    return nullptr;
  }
  if (fop->getOpType() == BinaryOpType::Gcd) {
    return fop;
  }
  return nullptr;
}

bool isFlattenedGcd(Val* x) {
  return toFlattenedGcd(x->definition()) != nullptr;
}

BinaryOp* toDivModOp(Expr* expr) {
  auto bop = dynamic_cast<BinaryOp*>(expr);
  if (!bop) {
    return nullptr;
  }
  if (bop->getBinaryOpType() == BinaryOpType::Div ||
      bop->getBinaryOpType() == BinaryOpType::Mod) {
    // TODO: Add CeilDiv as well? Need mathematiclly prove its rules first
    return bop;
  }
  return nullptr;
}

// Classify terms of a FlattenedMul as (constant, symbolic), the constant may be
// nullptr if it is one. For example:
// a * 3 * b * 5 --> (15, {a, b})
// a * b --> (nullptr, {a, b})
// 1 * a * b --> (1, {a, b})
// 3 * 5 --> (15, {})
// If the given Val `x` is not a flattened mul, then return (nullptr, {x})
std::pair<Val*, std::list<Val*>> getConstAndSymbolicFactors(Val* x) {
  std::vector<Val*> factors;
  if (auto fop = toFlattenedMul(x->definition())) {
    factors = fop->inputs();
  } else {
    factors.emplace_back(x);
  }
  DataType const_dtype = DataType::Null;
  int64_t const_factor = 1;
  std::list<Val*> symbolic_factors;
  for (auto f : factors) {
    f = foldConstants(f);
    if (f->value().hasValue() && f->value().is<int64_t>()) {
      const_dtype = promoteTypeWithNull(const_dtype, f->dtype());
      const_factor *= f->value().as<int64_t>();
    } else {
      symbolic_factors.emplace_back(f);
    }
  }
  // When const_factor is 1 and the const_dtype is unknown, return a nullptr
  // instead of guessing a dtype.
  return {getConstOrNullptr(const_factor, const_dtype), symbolic_factors};
}

// Given a constant factor and a list of symbolic factors, return a flattened
// mul expression. There are cases where the result dtype can not be inferred
// from the inputs, for example when const_factor is nullptr and
// symbolic_factors is empty, then the result dtype is unknown. In this case,
// return a constant one with the default dtype.
Val* productOfFactors(
    Val* const_factor,
    std::vector<Val*> symbolic_factors,
    DataType default_dtype) {
  if (const_factor == nullptr) {
    if (symbolic_factors.empty()) {
      return IrBuilder::create<Val>(1L, default_dtype);
    }
    return assoc_comm::maybeFlattenedOpOf(
        BinaryOpType::Mul, std::move(symbolic_factors));
  }
  if (const_factor->value() != 1 || symbolic_factors.empty()) {
    symbolic_factors.emplace_back(const_factor);
  }
  return maybeFlattenedOpOf(BinaryOpType::Mul, std::move(symbolic_factors));
}

} // namespace

namespace sym_algebra {

// Common utilities for symbolic algebra.

// Rewrite x in the form x = x1 * x2 * x3 * ...
Val* factorize(Val* x);

// Given that x = x1 * x2 * x3 * x4 * ..., y = x2 * x4 * ..., where x is a
// multiple of y, evaluate x/y as x/y = x1 * x3 * ... Both x and y should have
// already been factorized in the form of products, otherwise, this function
// might not be able to get the desired result. Returns nullptr if not
// divisible. Note that this function does symbolic term cancellation, it does
// not require y to be non-zero.
Val* divideFactorized(Val* x, Val* y, const Context* context = nullptr) {
  auto x_factors = getConstAndSymbolicFactors(x);
  auto y_factors = getConstAndSymbolicFactors(y);

  int64_t xx = getIntOrOne(x_factors.first);
  int64_t yy = getIntOrOne(y_factors.first);
  auto xdtype = dataTypeOrNull(x_factors.first);
  auto ydtype = dataTypeOrNull(y_factors.first);
  auto const_type = promoteTypeWithNull(xdtype, ydtype);

  if (xx % yy != 0) {
    // not divisible
    return nullptr;
  }
  int64_t quoient_const_factor = xx / yy;

  std::vector<Val*> quotient_symbolic_factors;

  for (auto yf : y_factors.second) {
    auto it = std::ranges::find_if(x_factors.second, [&](Val* v) {
      return context == nullptr ? v->sameAs(yf) : context->areEqual(v, yf);
    });
    if (it == x_factors.second.end()) {
      // not divisible
      return nullptr;
    }
    x_factors.second.erase(it);
  }
  quotient_symbolic_factors.insert(
      quotient_symbolic_factors.end(),
      x_factors.second.begin(),
      x_factors.second.end());
  return productOfFactors(
      getConstOrNullptr(quoient_const_factor, const_type),
      std::move(quotient_symbolic_factors),
      promoteType(x->dtype(), y->dtype()));
}

// Symbolic gcd, for example: greatestCommonDivisor({6*a*b, 9*b*c}) -> 3*b
Val* greatestCommonDivisor(const std::vector<Val*>& inputs) {
  // The gcd of the constant part. Because gcd(0, a) = gcd(a, 0) = a, it is
  // great to use 0 as initial value because it does not need special handling.
  int64_t common_const_factor = 0;
  // The gcd of the symbolic part. nullptr serve as 0, empty vector serve as 1.
  std::unique_ptr<std::vector<Val*>> common_symbolic_factors = nullptr;

  DataType const_factor_dtype = DataType::Null;
  DataType common_dtype = DataType::Null;

  for (auto inp : inputs) {
    common_dtype = promoteTypeWithNull(common_dtype, inp->dtype());
    auto factors = getConstAndSymbolicFactors(inp);
    const_factor_dtype =
        promoteTypeWithNull(const_factor_dtype, dataTypeOrNull(factors.first));
    common_const_factor =
        std::gcd(common_const_factor, getIntOrOne(factors.first));
    std::vector<Val*> new_common_symbolic_factors;
    if (common_symbolic_factors == nullptr) {
      // gcd(0, x) -> x
      new_common_symbolic_factors.insert(
          new_common_symbolic_factors.end(),
          factors.second.begin(),
          factors.second.end());
    } else {
      for (auto f : (*common_symbolic_factors)) {
        auto it = std::ranges::find_if(
            factors.second, [f](Val* v) { return v->sameAs(f); });
        if (it != factors.second.end()) {
          new_common_symbolic_factors.emplace_back(f);
          factors.second.erase(it);
        }
      }
    }
    common_symbolic_factors = std::make_unique<std::vector<Val*>>(
        std::move(new_common_symbolic_factors));
  }

  NVF_ERROR(common_const_factor != 0);
  NVF_ERROR(common_symbolic_factors != nullptr);
  return productOfFactors(
      getConstOrNullptr(common_const_factor, const_factor_dtype),
      std::move(*common_symbolic_factors),
      common_dtype);
}

namespace {

Val* factorizeFlattenedMul(Val* x) {
  auto fop = toFlattenedMul(x->definition());
  NVF_ERROR(fop != nullptr);
  // Recursively factorize all its inputs, and combine their terms
  int64_t const_factor = 1;
  std::vector<Val*> symbolic_factors;
  DataType const_factor_dtype = DataType::Null;
  bool changed = false;
  for (auto inp : fop->inputs()) {
    auto factorized_inp = factorize(inp);
    auto factors = getConstAndSymbolicFactors(factorized_inp);
    const_factor_dtype =
        promoteTypeWithNull(const_factor_dtype, dataTypeOrNull(factors.first));
    const_factor *= getIntOrOne(factors.first);
    symbolic_factors.insert(
        symbolic_factors.end(), factors.second.begin(), factors.second.end());
    if (factors.second != std::list<Val*>{inp}) {
      changed = true;
    }
  }

  if (!changed) {
    return x;
  }
  return productOfFactors(
      getConstOrNullptr(const_factor, const_factor_dtype),
      std::move(symbolic_factors),
      x->dtype());
}

// Does the following factorization:
// - a * x + b * x -> (a + b) * x
// - gcd(a * x, b * x) -> gcd(a, b) * abs(x)
//
// Note (proof of the second rule): according to
// https://en.wikipedia.org/wiki/Greatest_common_divisor#Properties, We have:
// For m > 0, m*gcd(a,b) = gcd(m*a, m*b). If we further define gcd(0, 0) = 0,
// the above equation holds also for m = 0. Also, observe that gcd(a, b) is a
// even function w.r.t. both a and b, we have:
// - gcd(a * x, b * x) -> gcd(a, b) * abs(x)
Val* factorizeFlattenedAddOrGcd(Val* x) {
  // Warning: This implementation can only factorize out common divisor. It can
  // not factorize FlattenedAdd(x * x, 2 * x, 1) as FlattenedMul(x + 1, x + 1).
  // But I believe factorizing out common divisor is sufficient for index
  // simplification.
  auto fadd = toFlattenedAdd(x->definition());
  auto fgcd = toFlattenedGcd(x->definition());
  bool is_gcd = (fgcd != nullptr);
  auto fop = is_gcd ? fgcd : fadd;
  NVF_ERROR(fop != nullptr);
  std::vector<Val*> factorized_inputs;
  for (auto inp : fop->inputs()) {
    factorized_inputs.emplace_back(factorize(inp));
  }
  // Find common factors
  auto common_factor = greatestCommonDivisor(factorized_inputs);
  if (common_factor->isOne()) {
    return x;
  }
  // divide by common factors
  std::vector<Val*> quotient_inputs;
  quotient_inputs.reserve(factorized_inputs.size());
  for (auto inp : factorized_inputs) {
    auto quotient = divideFactorized(inp, common_factor);
    NVF_ERROR(quotient != nullptr);
    quotient_inputs.emplace_back(quotient);
  }
  auto quotient = IrBuilder::create<Val>(inferDtypes(quotient_inputs));
  IrBuilder::create<FOp>(
      fop->getOpType(), quotient, std::move(quotient_inputs));
  if (is_gcd) {
    common_factor = IrBuilder::absExpr(common_factor);
  }
  auto product = IrBuilder::create<Val>(
      promoteType(quotient->getDataType(), common_factor->getDataType()));
  IrBuilder::create<FOp>(
      BinaryOpType::Mul, product, std::vector<Val*>{quotient, common_factor});
  // Quotient might contain nested FlattenedOp, for example, if we have:
  //   FlattenedAdd(a * FlattenedAdd(b, c), a * FlattenedAdd(d, e))
  // then the common_factor will be a, and the quotient will be:
  //   FlattenedAdd(FlattenedAdd(b, c), FlattenedAdd(d, e))
  // So we need to reflatten to get rid of this nested FlattenedOp.
  return assoc_comm::flatten(product);
}

// Rule O
Val* factorizeMod(Val* x) {
  auto bop = dynamic_cast<BinaryOp*>(x->definition());
  NVF_ERROR(bop->getBinaryOpType() == BinaryOpType::Mod);
  auto flhs = factorize(bop->lhs());
  auto frhs = factorize(bop->rhs());
  auto gcd = greatestCommonDivisor({flhs, frhs});
  if (gcd->isOne()) {
    return x;
  }
  auto qlhs = divideFactorized(flhs, gcd);
  auto qrhs = divideFactorized(frhs, gcd);
  auto mod = IrBuilder::create<Val>(x->getDataType());
  IrBuilder::create<BinaryOp>(BinaryOpType::Mod, mod, qlhs, qrhs);
  auto product = IrBuilder::create<Val>(x->getDataType());
  IrBuilder::create<FOp>(
      BinaryOpType::Mul, product, std::vector<Val*>{mod, gcd});
  return product;
}

} // namespace

// Rewrite x in the form x = x1 * x2 * x3 * ...
Val* factorize(Val* x) {
  if (x->isConstScalar()) {
    return foldConstants(x);
  }
  if (isProtectedWithMagicZero(x)) {
    return x;
  }
  if (isFlattenedMul(x)) {
    return factorizeFlattenedMul(x);
  }
  if (isFlattenedAdd(x) || isFlattenedGcd(x)) {
    return factorizeFlattenedAddOrGcd(x);
  }
  if (auto bop = dynamic_cast<BinaryOp*>(x->definition())) {
    if (bop->getBinaryOpType() == BinaryOpType::Mod) {
      // Rule O
      return factorizeMod(x);
    }
  }
  return x;
}

} // namespace sym_algebra

namespace {
bool isValidDenominator(Val* denominator, const Context& context);
}

namespace prove {

// Prove properties of values. Note that functions in this namespace return
// boolean values. If true is returned, then this means the property is
// successfully proved. If false is returned, then this means that we are unable
// to prove the property. Be warned that a false being returned does not
// necessarily means the opposite of the property holds. For example, if you get
// isNonZero(x) == false, you shouldn't think that isZero(x) == true, because
// isNonZero(x) == false could mean:
// - x is actually non-zero, but we are not smart enough to prove it
// - x can be either zero or non-zero, it is just a symbolic number that depends
// - x is zero

bool lessThan(Val* x, Val* y, const Context& context, int depth = 0);
bool lessEqual(Val* x, Val* y, const Context& context);

bool greaterThan(Val* x, Val* y, const Context& context) {
  return lessThan(y, x, context);
}

bool greaterEqual(Val* x, Val* y, const Context& context) {
  return lessEqual(y, x, context);
}

enum class SignDomain { Logical, Emitted };

bool isPositive(
    Val* value,
    const Context& context,
    SignDomain domain = SignDomain::Logical);

bool isNonNegative(
    Val* value,
    const Context& context,
    SignDomain domain = SignDomain::Logical);

bool isNonNegativeHelper(Val* value, const Context& context) {
  if (dependsOnNarrowedInput(value, context)) {
    return isNonNegative(value, context, SignDomain::Emitted);
  }
  if (auto fop = dynamic_cast<FOp*>(value->definition())) {
    auto op = fop->getOpType();
    if (op == BinaryOpType::Add || op == BinaryOpType::Mul) {
      for (auto inp : fop->inputs()) {
        if (!isNonNegative(inp, context)) {
          return false;
        }
      }
      return true;
    }
  } else if (auto bop = dynamic_cast<BinaryOp*>(value->definition())) {
    auto op = bop->getBinaryOpType();
    if (op == BinaryOpType::Mod || op == BinaryOpType::Div ||
        op == BinaryOpType::CeilDiv) {
      return isNonNegative(bop->lhs(), context) &&
          isValidDenominator(bop->rhs(), context) &&
          isNonNegative(bop->rhs(), context);
    }
  }
  for (const auto& [a, b] : context.getKnownLessThan()) {
    if (a->isConst() && a->value() >= 0 && context.areEqual(b, value)) {
      return true;
    }
  }
  for (const auto& [a, b] : context.getKnownLessEqual()) {
    if (a->isConst() && a->value() >= 0 && context.areEqual(b, value)) {
      return true;
    }
  }
  return false;
}

bool isPositiveHelper(Val* value, const Context& context) {
  if (dependsOnNarrowedInput(value, context)) {
    return isPositive(value, context, SignDomain::Emitted);
  }
  if (auto fop = dynamic_cast<FOp*>(value->definition())) {
    auto op = fop->getOpType();
    if (op == BinaryOpType::Add) {
      bool has_positive = false;
      for (auto inp : fop->inputs()) {
        if (isPositive(inp, context)) {
          has_positive = true;
        } else if (!isNonNegative(inp, context)) {
          return false;
        }
      }
      return has_positive;
    } else if (op == BinaryOpType::Mul) {
      for (auto inp : fop->inputs()) {
        if (!isPositive(inp, context)) {
          return false;
        }
      }
      return true;
    }
  } else if (auto bop = dynamic_cast<BinaryOp*>(value->definition())) {
    auto op = bop->getBinaryOpType();
    if (op == BinaryOpType::CeilDiv) {
      return isPositive(bop->lhs(), context) &&
          isValidDenominator(bop->rhs(), context) &&
          isNonNegative(bop->rhs(), context);
    }
  }
  for (const auto& [a, b] : context.getKnownLessThan()) {
    if (a->isZero() && context.areEqual(b, value)) {
      return true;
    }
  }
  return false;
}

bool isNonZero(Val* value, const Context& context) {
  value = context.equalConstant(foldConstants(value));
  if (value->value().hasValue() && (bool)(value->value() != 0)) {
    return true;
  }
  if (isPositive(value, context)) {
    return true;
  }
  if (auto fop = toFlattenedMul(value->definition())) {
    for (auto inp : fop->inputs()) {
      if (!isNonZero(inp, context)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

// Tries to prove that x is a multiple of y, that is, there exist an integer `k`
// such that x = k*y
bool isMultipleOf(Val* x, Val* y, const Context& context) {
  auto lhs = sym_algebra::factorize(x);
  auto rhs = sym_algebra::factorize(y);
  return sym_algebra::divideFactorized(lhs, rhs, &context) != nullptr;
}

bool hasCompatibleSign(Val* x, Val* y, const Context& context) {
  return isNonNegative(x, context) && isNonNegative(y, context);
}

// Recursive sign and transitivity queries can revisit a comparison, even
// with a newly created constant on one side. Such a cycle proves nothing.
bool isActiveComparison(
    const std::vector<std::pair<Val*, Val*>>& active,
    Val* x,
    Val* y) {
  return std::ranges::any_of(active, [&](const auto& query) {
    return query.first->sameAs(x) && query.second->sameAs(y);
  });
}

#define CACHE_AND_RETURN_LT(value)                    \
  context.less_than_cache_.emplace(cache_key, value); \
  return value

bool lessThan(Val* x, Val* y, const Context& context, int depth) {
  const auto cache_key = std::make_pair(x, y);
  const auto cached = context.less_than_cache_.find(cache_key);
  if (cached != context.less_than_cache_.end()) {
    return cached->second;
  }
  if (isActiveComparison(context.active_less_than_, x, y)) {
    return false;
  }
  context.active_less_than_.push_back(cache_key);
  const auto leave =
      c10::make_scope_exit([&] { context.active_less_than_.pop_back(); });
  // Max recursion depth of 2 levels was tested to be sufficient transitivity
  // to address the test case in https://github.com/NVIDIA/Fuser/pull/1827. For
  // that test, I observed the following test CPU runtimes (average of ten
  // spaced runs) on a typical workstation:
  //   recursion depth  time (sec)  Simplified?
  //        0              1.5         no
  //        1              1.5         no
  //        2              1.9         yes
  //        3              9.3         yes
  //        4            133           yes
  // This reflects the combinatorial explosion of brute-forcing the lessThan
  // transitive closure. For now, we are setting this value to 2 since it
  // appears to have a relatively minor impact on compile time while still
  // providing the desired speedup for HSH matmul.
  const int max_recursion_depth = 2;
  if (depth >= 0) {
    // This is used to track recursion depth. Passing depth=-1 disables
    // incrementing, allowing infinite recursion.
    depth++;
  }
  x = context.equalConstant(foldConstants(x));
  y = context.equalConstant(foldConstants(y));
  if (x->value().hasValue() && y->value().hasValue()) {
    bool result = x->value() < y->value();
    CACHE_AND_RETURN_LT(result);
  }
  x = maybeUnwrapMagicZero(x);
  y = maybeUnwrapMagicZero(y);
  if (context.areEqual(x, y)) {
    CACHE_AND_RETURN_LT(false);
  }
  if (x->isZero() && isPositiveHelper(y, context)) {
    CACHE_AND_RETURN_LT(true);
  }
  // i1 % i2 < i2
  if (auto bop = dynamic_cast<BinaryOp*>(x->definition());
      bop != nullptr && bop->getBinaryOpType() == BinaryOpType::Mod) {
    auto denominator = bop->rhs();
    if (context.areEqual(denominator, y) &&
        isValidDenominator(denominator, context) &&
        isNonNegative(y, context, SignDomain::Emitted)) {
      CACHE_AND_RETURN_LT(true);
    }
  }
  // A checked multiplication can retain its original tree through the
  // rewrite. Match a scoped ordering fact on that exact tree.
  if (hasPreservedProductGrouping(y, preservedProductGroups(y->container()))) {
    for (const auto& [a, b] : context.getRawLessThan()) {
      if (context.areEqual(x, a) && y->sameAs(b)) {
        CACHE_AND_RETURN_LT(true);
      }
    }
  }
  // x <= a & a < b & b <= y  -->  x < y
  for (const auto& [a, b] : context.getKnownLessThan()) {
    if (lessEqual(x, a, context) && lessEqual(b, y, context)) {
      CACHE_AND_RETURN_LT(true);
    }
  }
  if (depth >= max_recursion_depth) {
    // Limit the recursion depth to avoid infinite recursion
    // In practice only a few levels are usually enough transitivity to prove
    // what is needed for index expressions.
    return false;
  }
  for (const auto& [a, b] : context.getKnownLessEqual()) {
    bool lta = lessThan(x, a, context, depth);
    bool ltb = lessThan(b, y, context, depth);
    // x < a implies x <= b
    bool lea = lta ? true : lessEqual(x, a, context);
    bool leb = ltb ? true : lessEqual(b, y, context);
    if (
        // x < a & a <= b & b <= y  -->  x < y
        (lta && leb) ||
        // x <= a & a <= b & b < y  -->  x < y
        (lea && ltb)) {
      return true;
    }
  }
  CACHE_AND_RETURN_LT(false);
}

#undef CACHE_AND_RETURN_LT

#define CACHE_AND_RETURN_LE(value)                     \
  context.less_equal_cache_.emplace(cache_key, value); \
  return value

bool lessEqual(Val* x, Val* y, const Context& context) {
  const auto cache_key = std::make_pair(x, y);
  const auto cached = context.less_equal_cache_.find(cache_key);
  if (cached != context.less_equal_cache_.end()) {
    return cached->second;
  }
  if (isActiveComparison(context.active_less_equal_, x, y)) {
    return false;
  }
  context.active_less_equal_.push_back(cache_key);
  const auto leave =
      c10::make_scope_exit([&] { context.active_less_equal_.pop_back(); });

  x = context.equalConstant(foldConstants(x));
  y = context.equalConstant(foldConstants(y));
  if (x->value().hasValue() && y->value().hasValue()) {
    bool result = x->value() <= y->value();
    CACHE_AND_RETURN_LE(result);
  }
  x = maybeUnwrapMagicZero(x);
  y = maybeUnwrapMagicZero(y);
  // x == y -> x <= y
  if (context.areEqual(x, y)) {
    CACHE_AND_RETURN_LE(true);
  }
  if (x->isZero() && isNonNegativeHelper(y, context)) {
    CACHE_AND_RETURN_LE(true);
  }
  for (const auto& [a, b] : context.getKnownLessThan()) {
    // x < y  -->  x <= y
    if (context.areEqual(a, x) && context.areEqual(b, y)) {
      CACHE_AND_RETURN_LE(true);
    }
  }
  for (const auto& [a, b] : context.getKnownLessEqual()) {
    if (context.areEqual(a, x) && context.areEqual(b, y)) {
      CACHE_AND_RETURN_LE(true);
    }
  }
  for (const auto& [a, b] : context.getKnownLessThan()) {
    // x < b & b <= y  -->  x <= y
    if (context.areEqual(a, x) && lessEqual(b, y, context)) {
      CACHE_AND_RETURN_LE(true);
    }
  }
  for (const auto& [a, b] : context.getKnownLessEqual()) {
    // x <= b & b <= y  -->  x <= y
    if (context.areEqual(a, x) && lessEqual(b, y, context)) {
      CACHE_AND_RETURN_LE(true);
    }
  }
  // if i is an integer, i > 0, then i >= 1
  if (x->isOneInt() && y->isIntegralScalar()) {
    if (isPositiveHelper(y, context)) {
      CACHE_AND_RETURN_LE(true);
    }
  }
  // if a >= 0, b >= 1, then a <= a * b
  if (auto fop = toFlattenedMul(y->definition())) {
    std::vector<Val*> remaining_inputs;
    remaining_inputs.reserve(fop->inputs().size());
    bool found = false;
    for (auto inp : fop->inputs()) {
      if (!found && context.areEqual(x, inp)) {
        found = true;
        continue;
      }
      remaining_inputs.emplace_back(inp);
    }
    if (found) {
      auto zero = IrBuilder::create<Val>(0L, x->getDataType());
      if (lessEqual(zero, x, context)) {
        auto remaining =
            maybeFlattenedOpOf(BinaryOpType::Mul, std::move(remaining_inputs));
        auto one = IrBuilder::create<Val>(1L, remaining->getDataType());
        if (lessEqual(one, remaining, context)) {
          CACHE_AND_RETURN_LE(true);
        }
      }
    }
  }
  // if a <= 0, b >= 1, then a * b <= a
  if (auto fop = toFlattenedMul(x->definition())) {
    std::vector<Val*> remaining_inputs;
    remaining_inputs.reserve(fop->inputs().size());
    bool found = false;
    for (auto inp : fop->inputs()) {
      if (!found && context.areEqual(y, inp)) {
        found = true;
        continue;
      }
      remaining_inputs.emplace_back(inp);
    }
    if (found) {
      auto zero = IrBuilder::create<Val>(0L, y->getDataType());
      if (lessEqual(y, zero, context)) {
        auto remaining =
            maybeFlattenedOpOf(BinaryOpType::Mul, std::move(remaining_inputs));
        auto one = IrBuilder::create<Val>(1L, remaining->getDataType());
        if (lessEqual(one, remaining, context)) {
          CACHE_AND_RETURN_LE(true);
        }
      }
    }
  }
  CACHE_AND_RETURN_LE(false);
}

#undef CACHE_AND_RETURN_LE

DataType resolveIndexDtype(DataType dtype, const Fusion* fusion) {
  if (dtype == DataType::Index && fusion->isA<kir::Kernel>()) {
    return fusion->as<kir::Kernel>()->indexType();
  }
  return dtype;
}

bool isNarrowedInput(Val* value, const Context& context) {
  return value->container()->isA<kir::Kernel>() &&
      resolveIndexDtype(value->dtype(), value->container()) ==
      DataType::Int32 &&
      (context.logicalSource(value) != value || value->isFusionInput() ||
       (value->definition() != nullptr && value->definition()->isA<GetItem>()));
}

bool isNarrowingCast(Val* value) {
  const auto* cast = dynamic_cast<const UnaryOp*>(value->definition());
  if (cast == nullptr || cast->getUnaryOpType() != UnaryOpType::Cast ||
      !cast->in()->isIntegralScalar()) {
    return false;
  }
  const auto from = resolveIndexDtype(cast->in()->dtype(), value->container());
  const auto to = resolveIndexDtype(value->dtype(), value->container());
  return isIntegralType(to) &&
      (isUnsignedIntegralType(from) != isUnsignedIntegralType(to) ||
       dataTypeSizeBit(from) > dataTypeSizeBit(to));
}

bool isImplicitlyNarrowed(Val* value) {
  if (resolveIndexDtype(value->dtype(), value->container()) !=
      DataType::Int32) {
    return false;
  }
  const auto* definition = value->definition();
  return definition != nullptr && definition->isOneOf<BinaryOp, FOp>() &&
      std::ranges::any_of(definition->inputs(), [&](Val* operand) {
           const auto dtype =
               resolveIndexDtype(operand->dtype(), operand->container());
           return isIntegralType(dtype) &&
               (dataTypeSizeBit(dtype) > 32 ||
                (isUnsignedIntegralType(dtype) &&
                 dataTypeSizeBit(dtype) == 32) ||
                (dtype == DataType::Int32 && operand->isConst() &&
                 !emitsSignedInteger(operand, dtype)));
         });
}

bool dependsOnNarrowedInput(Val* value, const Context& context) {
  if (!value->container()->isA<kir::Kernel>() || !value->isScalar()) {
    return false;
  }
  if (isNarrowedInput(value, context) || isNarrowingCast(value) ||
      isImplicitlyNarrowed(value)) {
    return true;
  }
  const auto* definition = value->definition();
  return definition != nullptr &&
      std::ranges::any_of(definition->inputs(), [&](Val* input) {
           return dependsOnNarrowedInput(input, context);
         });
}

// Prove the range of lhs * rhs by dividing the bounds before folding the
// product. The interval contains zero, so truncation rounds the lower bound
// up and the upper bound down, for either sign of rhs.
bool isProductInRange(
    Val* lhs,
    Val* rhs,
    DataType dtype,
    const Context& context) {
  const auto divisor = static_cast<int64_t>(rhs->value());
  dtype = resolveIndexDtype(dtype, lhs->container());
  if (dtype == DataType::Index) {
    // Before lowering, the kernel can still select 32-bit indexing.
    dtype = DataType::Int32;
  }
  const auto bits = dataTypeSizeBit(dtype);
  const bool is_unsigned = isUnsignedIntegralType(dtype);
  const auto magnitude_bits = bits - (is_unsigned ? 0 : 1);
  const auto max = bits == 64 ? std::numeric_limits<int64_t>::max()
                              : (int64_t{1} << magnitude_bits) - 1;
  // Folded integer constants use int64_t. Later simplification may take
  // the absolute value of a divisor or negate a predicate term.
  const auto signed_min = bits == 64 ? -max : -max - 1;
  const auto min = is_unsigned ? 0 : signed_min;
  if (is_unsigned) {
    // Integer folding stores constants as int64_t. A negative payload in
    // an unsigned constant can denote a large positive divisor in codegen.
    const auto multiplicand = lhs->value().as<int64_t>();
    if (multiplicand < min || multiplicand > max || divisor < min ||
        divisor > max) {
      return false;
    }
  }
  if (divisor == 0) {
    return true;
  }
  const auto lower = divisor > 0 ? min / divisor : max / divisor;
  const auto upper = divisor > 0 ? max / divisor : min / divisor;
  return greaterEqual(lhs, IrBuilder::create<Val>(lower), context) &&
      lessEqual(lhs, IrBuilder::create<Val>(upper), context);
}

struct ConstantBoundOptions {
  bool use_equivalent_bounds = true;
  bool use_inherited_ordering = true;
};

std::optional<int64_t> declaredBound(
    Val* value,
    bool upper,
    const Context& context);
bool narrowedInputsAreExact(Val* value, const Context& context);
std::optional<int64_t> productFactorUpperBound(
    Val* value,
    const Context& context,
    SignDomain domain);

std::optional<BinaryOpType> arithmeticOp(const Expr* definition) {
  if (auto* binary = dynamic_cast<const BinaryOp*>(definition)) {
    return binary->getBinaryOpType();
  }
  if (auto* flattened = dynamic_cast<const FOp*>(definition)) {
    return flattened->getOpType();
  }
  return std::nullopt;
}

std::optional<int64_t> inclusiveBound(int64_t value, bool upper, bool strict) {
  if (!strict) {
    return value;
  }
  if (upper && value > std::numeric_limits<int64_t>::min()) {
    return value - 1;
  }
  if (!upper && value < std::numeric_limits<int64_t>::max()) {
    return value + 1;
  }
  return std::nullopt;
}

// Find an inclusive bound in the value's arithmetic width.
std::optional<int64_t> constantBound(
    Val* value,
    bool upper,
    const Context& context,
    ConstantBoundOptions options = {}) {
  // The device's magic zero prevents compiler hoisting, but its runtime
  // value is zero. Use that fact only for bounds, keeping the IR value.
  if (value->container()->isA<kir::Kernel>() && isMagicZero(value)) {
    return 0;
  }
  if (auto* literal = context.equalConstant(value); literal->isConst()) {
    return literal->value().as<int64_t>();
  }
  std::optional<int64_t> result;
  const auto* definition = value->definition();
  const auto op = arithmeticOp(definition);
  const auto dtype = resolveIndexDtype(value->dtype(), value->container());
  const auto emitted_arithmetic = [&] {
    return (dtype == DataType::Int32 || dtype == DataType::Int) &&
        emitsSignedInteger(value, dtype);
  };
  if (isNarrowedInput(value, context)) {
    // The storage type bounds the converted value independently of its source.
    result = upper ? std::numeric_limits<int32_t>::max()
                   : std::numeric_limits<int32_t>::min();
  } else if (dtype == DataType::Int32 && isNarrowingCast(value)) {
    auto* input = definition->input(0);
    const auto lower = constantBound(input, false, context, options);
    const auto higher = constantBound(input, true, context, options);
    result = upper ? std::numeric_limits<int32_t>::max()
                   : std::numeric_limits<int32_t>::min();
    if (lower && higher && *lower >= std::numeric_limits<int32_t>::min() &&
        *higher <= std::numeric_limits<int32_t>::max()) {
      result = upper ? higher : lower;
    }
  } else if (
      (op == BinaryOpType::Min || op == BinaryOpType::Max) &&
      emitted_arithmetic()) {
    const bool is_min = op == BinaryOpType::Min;
    // One upper bound suffices for min and one lower bound for max.
    // In the opposite direction every operand needs a bound.
    const bool needs_all_bounds = is_min != upper;
    for (auto* input : definition->inputs()) {
      const auto bound = constantBound(input, upper, context, options);
      if (!bound) {
        if (needs_all_bounds) {
          result.reset();
          break;
        }
        continue;
      }
      if (!result) {
        result = bound;
        continue;
      }
      result = is_min ? std::min(*result, *bound) : std::max(*result, *bound);
    }
  } else if (op == BinaryOpType::Add && emitted_arithmetic()) {
    result = 0;
    for (auto* input : definition->inputs()) {
      const auto bound = constantBound(input, upper, context, options);
      if (!bound ||
          (*bound > 0 &&
           *result > std::numeric_limits<int64_t>::max() - *bound) ||
          (*bound < 0 &&
           *result < std::numeric_limits<int64_t>::min() - *bound)) {
        result.reset();
        break;
      }
      *result += *bound;
    }
  } else if (op == BinaryOpType::Mul && !upper && emitted_arithmetic()) {
    // A defined product is nonnegative when each factor is nonnegative.
    // A positive lower bound only needs each factor to be at least one.
    result = 1;
    for (auto* input : definition->inputs()) {
      const auto bound = constantBound(input, false, context, options);
      if (!bound || *bound < 0) {
        result.reset();
        break;
      }
      result = std::min(*result, *bound);
    }
  } else if (auto* unary = dynamic_cast<UnaryOp*>(value->definition());
             unary != nullptr && unary->getUnaryOpType() == UnaryOpType::Cast &&
             value->dtype() == DataType::Int &&
             unary->in()->isIntegralScalar() &&
             !isUnsignedIntegralType(unary->in()->dtype())) {
    result = constantBound(unary->in(), upper, context, options);
  } else if (auto* binary = dynamic_cast<BinaryOp*>(value->definition());
             binary != nullptr &&
             (op == BinaryOpType::Div || op == BinaryOpType::CeilDiv ||
              op == BinaryOpType::Mod)) {
    auto* denominator = binary->rhs();
    const bool is_literal = denominator->isConst() &&
        denominator->isIntegralScalar() &&
        !isUnsignedIntegralType(denominator->dtype());
    const auto divisor = is_literal ? denominator->value().as<int64_t>() : 0;
    if (divisor > 0 && op != BinaryOpType::Mod &&
        // A mixed-width result can narrow when scalar hoisting stores it.
        (dtype != DataType::Int32 || emitsSignedInteger(value, dtype))) {
      result = constantBound(binary->lhs(), upper, context, options);
      if (result) {
        // Division by a positive constant is monotone. The mathematical
        // ceiling is the truncated quotient plus one for a positive remainder.
        const auto limit = *result;
        *result = limit / divisor;
        if (op == BinaryOpType::CeilDiv && limit % divisor > 0) {
          ++*result;
        }
      }
    } else if (!upper && emitted_arithmetic()) {
      // With a positive divisor, a nonnegative numerator has a nonnegative
      // quotient and remainder in the same signed width.
      const auto numerator_lower =
          constantBound(binary->lhs(), false, context, options);
      if (numerator_lower && *numerator_lower >= 0) {
        const auto divisor_lower =
            constantBound(denominator, false, context, options);
        if (divisor_lower && *divisor_lower > 0) {
          result = op == BinaryOpType::CeilDiv && *numerator_lower > 0 ? 1 : 0;
        }
      }
    }
  }
  // Inherited axioms may refer to inputs before narrowing. Check those
  // bounds separately after establishing that the operands are representable.
  const bool packed = dependsOnNarrowedInput(value, context);
  const auto update = [&](const auto& comparisons, bool strict) {
    for (const auto& [a, b] : comparisons) {
      auto* subject = upper ? a : b;
      Val* bound = upper ? b : a;
      if (!bound->isConst() || !bound->isIntegralScalar() ||
          isUnsignedIntegralType(bound->dtype()) ||
          !context.areEqual(subject, value)) {
        continue;
      }
      const auto limit =
          inclusiveBound(bound->value().as<int64_t>(), upper, strict);
      if (limit && (!result || (upper ? *limit < *result : *limit > *result))) {
        result = limit;
      }
    }
  };
  const bool explicit_only = packed || !options.use_inherited_ordering;
  update(
      explicit_only ? context.getExplicitLessEqual()
                    : context.getKnownLessEqual(),
      false);
  update(
      explicit_only ? context.getExplicitLessThan()
                    : context.getKnownLessThan(),
      true);
  const auto improve = [&](std::optional<int64_t> bound) {
    if (bound && (!result || (upper ? *bound < *result : *bound > *result))) {
      result = bound;
    }
  };
  if (auto bound = declaredBound(value, upper, context);
      bound && (!packed || narrowedInputsAreExact(value, context))) {
    improve(bound);
  }
  if (upper && (!result || *result > 0)) {
    improve(productFactorUpperBound(value, context, SignDomain::Emitted));
  }
  if (options.use_equivalent_bounds) {
    if (const auto* equivalents = context.equivalentValues(value)) {
      for (auto* equivalent : *equivalents) {
        if (equivalent == value) {
          continue;
        }
        // An equality can relate a value to an expression using that same
        // value. Do not follow equivalence links again in the expression.
        const auto bound = constantBound(
            equivalent,
            upper,
            context,
            {.use_equivalent_bounds = false,
             .use_inherited_ordering = options.use_inherited_ordering});
        improve(bound);
      }
    }
  }
  if (!result && emitted_arithmetic() &&
      (definition == nullptr || definition->isA<GetItem>())) {
    if (dtype == DataType::Int) {
      result = upper ? std::numeric_limits<int64_t>::max()
                     : std::numeric_limits<int64_t>::min();
    } else {
      result = upper ? std::numeric_limits<int32_t>::max()
                     : std::numeric_limits<int32_t>::min();
    }
  }
  return result;
}

bool isPositive(Val* value, const Context& context, SignDomain domain) {
  if (domain == SignDomain::Emitted || dependsOnNarrowedInput(value, context)) {
    const auto lower = constantBound(
        value, /*upper=*/false, context, {.use_inherited_ordering = false});
    return lower && *lower > 0;
  }
  if (auto lower = declaredBound(value, false, context); lower && *lower > 0) {
    return true;
  }
  auto* zero = IrBuilder::create<Val>(0L, value->getDataType());
  return greaterThan(value, zero, context);
}

bool isNonNegative(Val* value, const Context& context, SignDomain domain) {
  const bool packed = dependsOnNarrowedInput(value, context);
  const bool emitted = domain == SignDomain::Emitted || packed;
  if (!emitted) {
    if (auto lower = declaredBound(value, false, context);
        lower && *lower >= 0) {
      return true;
    }
  }
  if (!packed) {
    auto* zero = IrBuilder::create<Val>(0L, value->getDataType());
    if (greaterEqual(value, zero, context)) {
      return true;
    }
  }
  if (!emitted) {
    return false;
  }

  // The emitted sign must account for narrowing conversions.
  const auto lower = constantBound(value, /*upper=*/false, context);
  return lower && *lower >= 0;
}

// A product over two integer intervals reaches its extrema at their endpoints.
bool isPredicateProductInRange(
    Val* lhs,
    Val* rhs,
    DataType dtype,
    const Context& context) {
  const auto lhs_lower = constantBound(lhs, false, context);
  const auto lhs_upper = constantBound(lhs, true, context);
  const auto rhs_lower = constantBound(rhs, false, context);
  const auto rhs_upper = constantBound(rhs, true, context);
  if (!lhs_lower || !lhs_upper || *lhs_upper < *lhs_lower || !rhs_lower ||
      !rhs_upper || *rhs_upper < *rhs_lower) {
    return false;
  }

  for (const auto& rhs_bound : {rhs_lower, rhs_upper}) {
    auto* multiplier = IrBuilder::create<Val>(*rhs_bound);
    for (const auto& lhs_bound : {lhs_lower, lhs_upper}) {
      if (!isProductInRange(
              IrBuilder::create<Val>(*lhs_bound), multiplier, dtype, context)) {
        return false;
      }
    }
  }
  // Folding the signed 32-bit minimum would emit a wider integer token.
  if ((dtype == DataType::Int32 || dtype == DataType::Index) &&
      lhs->isConst() && rhs->isConst() &&
      *lhs_lower * *rhs_lower == std::numeric_limits<int32_t>::min()) {
    return false;
  }
  return true;
}

// Bound every partial product after reassociation. A zero factor contributes
// one to the magnitude so it cannot hide overflow in an earlier product.
bool arePartialProductsInRange(
    std::span<Val* const> factors,
    DataType dtype,
    const Context& context) {
  const int64_t max = dtype == DataType::Int
      ? std::numeric_limits<int64_t>::max()
      : std::numeric_limits<int32_t>::max();
  int64_t magnitude_product = 1;
  for (auto* factor : factors) {
    const auto lower = constantBound(factor, false, context);
    const auto upper = constantBound(factor, true, context);
    const auto limit = max / magnitude_product;
    if (!lower || !upper || *upper < *lower || *lower < -limit ||
        *upper > limit) {
      return false;
    }
    // The lower bound fits in [-limit, limit], so its negation is safe.
    magnitude_product *= std::max({int64_t{1}, -*lower, *upper});
  }
  return true;
}

// Check which scalar expressions codegen emits in a given signed width.
// An inline operation can promote its operands independently of the Val dtype.
bool emitsSignedInteger(Val* value, DataType expected) {
  const auto dtype = resolveIndexDtype(value->dtype(), value->container());
  if (dtype != expected) {
    return false;
  }
  if (const auto* named = dynamic_cast<NamedScalar*>(value)) {
    if (!value->container()->isA<kir::Kernel>()) {
      return false;
    }
    // Codegen casts CUDA indices and dimensions to the kernel's index type.
    // The runtime declares the magic zero variable as int in either mode.
    if (isMagicZero(value)) {
      return expected == DataType::Int32;
    }
    return expected == value->kernel()->indexType() &&
        (named->getParallelIndex().has_value() ||
         named->getParallelDim().has_value());
  }
  if (value->isConst()) {
    const auto literal = value->value().as<int64_t>();
    // An integer literal's token must fit before the unary minus is applied.
    const auto max = dtype == DataType::Index || dtype == DataType::Int32
        ? std::numeric_limits<int32_t>::max()
        : std::numeric_limits<int64_t>::max();
    return literal >= -max && literal <= max;
  }
  auto* definition = value->definition();
  if (definition == nullptr || definition->isA<GetItem>()) {
    return true;
  }
  if (auto* unary = dynamic_cast<UnaryOp*>(definition)) {
    return unary->getUnaryOpType() == UnaryOpType::Cast ||
        (unary->getUnaryOpType() == UnaryOpType::Neg &&
         emitsSignedInteger(unary->in(), expected));
  }
  if (auto* flattened = dynamic_cast<FOp*>(definition)) {
    const auto op = flattened->getOpType();
    if (op == BinaryOpType::Add || op == BinaryOpType::Mul ||
        op == BinaryOpType::Min || op == BinaryOpType::Max) {
      return std::ranges::all_of(flattened->inputs(), [&](Val* input) {
        return emitsSignedInteger(input, expected);
      });
    }
  }
  if (auto* binary = dynamic_cast<BinaryOp*>(definition)) {
    const auto op = binary->getBinaryOpType();
    if (op == BinaryOpType::Add || op == BinaryOpType::Sub ||
        op == BinaryOpType::Mul || op == BinaryOpType::Div ||
        op == BinaryOpType::Mod || op == BinaryOpType::CeilDiv ||
        op == BinaryOpType::Min || op == BinaryOpType::Max) {
      return emitsSignedInteger(binary->lhs(), expected) &&
          emitsSignedInteger(binary->rhs(), expected);
    }
  }
  return false;
}

std::optional<int64_t> normalizedSignedLiteral(
    Val* value,
    const Context& context) {
  const auto dtype = resolveIndexDtype(value->dtype(), value->container());
  if (dtype != DataType::Index && dtype != DataType::Int32 &&
      dtype != DataType::Int) {
    return std::nullopt;
  }
  auto* literal = context.normalizedOperand(value);
  if (!literal->isConst() || !emitsSignedInteger(literal, dtype)) {
    return std::nullopt;
  }
  return literal->value().as<int64_t>();
}

// A constant Float expression is useful for a shape proof only when the
// host's double payload and CUDA's Float arithmetic give the same value.
std::optional<double> exactFloatConstant(Val* value, const Context& context) {
  if (value->dtype() != DataType::Float) {
    return std::nullopt;
  }
  const auto exact = [](double number) -> std::optional<double> {
    const auto magnitude = std::abs(number);
    if (!std::isfinite(number) ||
        magnitude > std::numeric_limits<float>::max() ||
        (magnitude != 0 && magnitude < std::numeric_limits<float>::min()) ||
        static_cast<float>(number) != number) {
      return std::nullopt;
    }
    return number;
  };
  if (value->isConst()) {
    return exact(value->value().as<double>());
  }
  const auto* definition = value->definition();
  if (const auto* cast = dynamic_cast<const UnaryOp*>(definition);
      cast != nullptr && cast->getUnaryOpType() == UnaryOpType::Cast) {
    const auto integer = normalizedSignedLiteral(cast->in(), context);
    // First ensure the integer survives conversion to the proof's double.
    constexpr auto limit = int64_t{1} << std::numeric_limits<double>::digits;
    if (integer && *integer >= -limit && *integer <= limit) {
      return exact(static_cast<double>(*integer));
    }
  } else if (const auto* mul = dynamic_cast<const BinaryOp*>(definition);
             mul != nullptr && mul->getBinaryOpType() == BinaryOpType::Mul) {
    const auto lhs = exactFloatConstant(mul->lhs(), context);
    const auto rhs = exactFloatConstant(mul->rhs(), context);
    if (lhs && rhs) {
      // A double can represent the exact product of two Float operands.
      return exact(*lhs * *rhs);
    }
  }
  return std::nullopt;
}

// Canonicalize facts for comparison only. The resulting expressions are
// never substituted into the kernel.
Val* normalizeOperand(
    Val* value,
    const Context& context,
    ProofOperandDomain domain) {
  const auto* definition = value->definition();
  const auto dtype = resolveIndexDtype(value->dtype(), value->container());
  if ((dtype != DataType::Index && dtype != DataType::Int32 &&
       dtype != DataType::Int) ||
      (domain == ProofOperandDomain::Emitted &&
       !emitsSignedInteger(value, dtype))) {
    return value;
  }
  // Unresolved Index must still permit Index32 lowering. Keep the magnitude
  // of new literals representable before a unary minus is applied.
  const auto max = dtype == DataType::Int ? std::numeric_limits<int64_t>::max()
                                          : std::numeric_limits<int32_t>::max();
  const auto constant = [&](int64_t number) {
    return IrBuilder::create<Val>(number, value->dtype());
  };
  const auto normalize_input = [&](Val* input) -> Val* {
    if (domain == ProofOperandDomain::Emitted) {
      return context.normalizedOperand(input);
    }
    // In a mathematical axiom a representable constant has the same value
    // in either signed width. Keep the emitted form's type checks separate.
    if (resolveIndexDtype(input->dtype(), value->container()) != dtype) {
      const auto number = normalizedSignedLiteral(input, context);
      return number && *number >= -max && *number <= max ? constant(*number)
                                                         : nullptr;
    }
    auto* normalized = context.normalizedOperand(input, domain);
    return emitsSignedInteger(normalized, dtype) ? normalized : nullptr;
  };
  if (const auto* cast = dynamic_cast<const UnaryOp*>(definition);
      cast != nullptr && cast->getUnaryOpType() == UnaryOpType::Cast) {
    auto number = normalizedSignedLiteral(cast->in(), context);
    if (!number) {
      const auto floating = exactFloatConstant(cast->in(), context);
      // The upper endpoint is exclusive. INT64_MAX rounds up in double.
      const auto limit = std::ldexp(1.0, dtype == DataType::Int ? 63 : 31);
      if (floating && *floating >= -limit && *floating < limit) {
        number = static_cast<int64_t>(*floating);
      }
    }
    return number && *number >= -max && *number <= max ? constant(*number)
                                                       : value;
  }
  if (const auto* unary = dynamic_cast<const UnaryOp*>(definition);
      unary != nullptr && unary->getUnaryOpType() == UnaryOpType::Neg) {
    auto* input = normalize_input(unary->in());
    if (input == nullptr) {
      return value;
    }
    if (input->isConst() && input->value().as<int64_t>() >= -max &&
        input->value().as<int64_t>() <= max) {
      return constant(-input->value().as<int64_t>());
    }
    return input == unary->in() ? value : IrBuilder::negExpr(input);
  }
  const auto op = arithmeticOp(definition);
  if (!op) {
    return value;
  }
  if (*op == BinaryOpType::Div || *op == BinaryOpType::Mod ||
      *op == BinaryOpType::CeilDiv) {
    auto* lhs = normalize_input(definition->input(0));
    auto* rhs = normalize_input(definition->input(1));
    if (lhs == nullptr || rhs == nullptr) {
      return value;
    }
    // Keep CeilDiv in the canonical expression so structural matching does
    // not change how its original signed operands are evaluated.
    if (*op != BinaryOpType::CeilDiv && lhs->isConst() && rhs->isConst()) {
      const auto n = lhs->value().as<int64_t>();
      const auto d = rhs->value().as<int64_t>();
      if (n >= -max && n <= max && d > 0 && d <= max) {
        return constant(*op == BinaryOpType::Mod ? n % d : n / d);
      }
    }
    if (lhs == definition->input(0) && rhs == definition->input(1)) {
      return value;
    }
    auto* result = IrBuilder::create<Val>(value->dtype());
    IrBuilder::create<BinaryOp>(*op, result, lhs, rhs);
    return result;
  }

  const auto canonical_op = *op == BinaryOpType::Sub ? BinaryOpType::Add : *op;
  if (canonical_op != BinaryOpType::Add && canonical_op != BinaryOpType::Mul &&
      canonical_op != BinaryOpType::Min && canonical_op != BinaryOpType::Max) {
    return value;
  }
  std::vector<Val*> operands;
  std::vector<Val*> negative_addends;
  int64_t offset = 0;
  const auto collect = [&](const auto& self, Val* input, bool negate) -> bool {
    // Preserve individual factors, even when the original tree grouped a
    // subset of its literals. Projection can use each positive factor.
    if (canonical_op == BinaryOpType::Mul &&
        resolveIndexDtype(input->dtype(), value->container()) == dtype &&
        arithmeticOp(input->definition()) == BinaryOpType::Mul) {
      return std::ranges::all_of(input->definition()->inputs(), [&](Val* term) {
        return self(self, term, false);
      });
    }
    input = normalize_input(input);
    if (input == nullptr) {
      return false;
    }
    if (const auto* flattened = dynamic_cast<const FOp*>(input->definition());
        flattened != nullptr && flattened->getOpType() == canonical_op) {
      return std::ranges::all_of(flattened->inputs(), [&](Val* term) {
        return self(self, term, negate);
      });
    }
    if (canonical_op != BinaryOpType::Add) {
      operands.push_back(input);
      return true;
    }
    if (const auto* unary = dynamic_cast<const UnaryOp*>(input->definition());
        unary != nullptr && unary->getUnaryOpType() == UnaryOpType::Neg) {
      return self(self, unary->in(), !negate);
    }
    if (input->isConst()) {
      const auto literal = input->value().as<int64_t>();
      if (literal < -max || literal > max) {
        return false;
      }
      const auto term = negate ? -literal : literal;
      if ((term > 0 && offset > max - term) ||
          (term < 0 && offset < -max - term)) {
        return false;
      }
      offset += term;
      return true;
    }
    // Cancel matching addends without distributing the negation in emitted IR.
    auto& addends = negate ? negative_addends : operands;
    auto& opposite = negate ? operands : negative_addends;
    auto cancelled = std::ranges::find_if(
        opposite, [&](Val* term) { return input->sameAs(term); });
    if (cancelled == opposite.end()) {
      addends.push_back(input);
    } else {
      opposite.erase(cancelled);
    }
    return true;
  };
  for (const auto i : arange(definition->inputs().size())) {
    if (!collect(
            collect,
            definition->input(i),
            *op == BinaryOpType::Sub && i == 1)) {
      return value;
    }
  }
  for (auto* addend : negative_addends) {
    operands.push_back(IrBuilder::negExpr(addend));
  }
  if (canonical_op == BinaryOpType::Add && (offset != 0 || operands.empty())) {
    operands.push_back(constant(offset));
  }
  if (operands.size() == 1 && operands.front()->dtype() == value->dtype()) {
    return operands.front();
  }
  const auto all_literals =
      std::ranges::all_of(operands, [](Val* term) { return term->isConst(); });
  if (canonical_op == BinaryOpType::Mul && all_literals) {
    // A constant product can be folded only if the original partial
    // products fit. Flattening may hide an overflow next to a zero factor.
    const auto evaluate = [&](const auto& self,
                              Val* term) -> std::optional<int64_t> {
      if (arithmeticOp(term->definition()) != BinaryOpType::Mul ||
          resolveIndexDtype(term->dtype(), value->container()) != dtype) {
        auto* literal = normalize_input(term);
        if (literal == nullptr || !literal->isConst()) {
          return std::nullopt;
        }
        const auto number = literal->value().as<int64_t>();
        if (number >= -max && number <= max) {
          return number;
        }
        return std::nullopt;
      }
      int64_t product = 1;
      for (auto* factor : term->definition()->inputs()) {
        const auto number = self(self, factor);
        if (!number ||
            (*number != 0 && std::abs(product) > max / std::abs(*number))) {
          return std::nullopt;
        }
        product *= *number;
      }
      return product;
    };
    if (const auto product = evaluate(evaluate, value)) {
      return constant(*product);
    }
    return value;
  }
  if ((canonical_op == BinaryOpType::Min ||
       canonical_op == BinaryOpType::Max) &&
      all_literals) {
    int64_t result = operands.front()->value().as<int64_t>();
    for (auto* term : operands) {
      const auto literal = term->value().as<int64_t>();
      result = canonical_op == BinaryOpType::Min ? std::min(result, literal)
                                                 : std::max(result, literal);
    }
    if (result >= -max && result <= max) {
      return constant(result);
    }
  }
  if (const auto* flattened = dynamic_cast<const FOp*>(definition);
      flattened != nullptr && operands == flattened->inputs()) {
    return value;
  }
  auto* result = IrBuilder::create<Val>(value->dtype());
  IrBuilder::create<FOp>(canonical_op, result, std::move(operands));
  return result;
}

// Known equalities can also match terms inside normalized operands.
bool sameProductFactor(
    Val* lhs,
    Val* rhs,
    const Context& context,
    ProofOperandDomain domain = ProofOperandDomain::Emitted) {
  const bool logical = domain == ProofOperandDomain::Mathematical;
  if (logical) {
    lhs = context.logicalSource(lhs);
    rhs = context.logicalSource(rhs);
  }
  if (context.areEqual(lhs, rhs)) {
    return true;
  }
  lhs = context.normalizedOperand(lhs, domain);
  rhs = context.normalizedOperand(rhs, domain);
  if (logical && lhs->isConstInt() && rhs->isConstInt() &&
      !isUnsignedIntegralType(lhs->dtype()) &&
      !isUnsignedIntegralType(rhs->dtype())) {
    return lhs->value() == rhs->value();
  }
  const auto* left = lhs->definition();
  const auto* right = rhs->definition();
  const auto dtype = resolveIndexDtype(lhs->dtype(), lhs->container());
  const auto op = arithmeticOp(left);
  const auto right_dtype =
      logical ? resolveIndexDtype(rhs->dtype(), rhs->container()) : dtype;
  if (!op || op != arithmeticOp(right) || !emitsSignedInteger(lhs, dtype) ||
      !emitsSignedInteger(rhs, right_dtype) ||
      left->inputs().size() != right->inputs().size()) {
    return false;
  }
  const auto equal_operand = [&](Val* a, Val* b) {
    return sameProductFactor(a, b, context, domain);
  };
  if (left->isA<FOp>() && right->isA<FOp>()) {
    return std::ranges::is_permutation(
        left->inputs(), right->inputs(), equal_operand);
  }
  return std::ranges::equal(left->inputs(), right->inputs(), equal_operand);
}

void collectProductFactors(Val* value, std::vector<Val*>& factors) {
  const auto* definition = value->definition();
  if (arithmeticOp(definition) == BinaryOpType::Mul) {
    for (auto* factor : definition->inputs()) {
      collectProductFactors(factor, factors);
    }
  } else {
    factors.push_back(value);
  }
}

std::optional<int64_t> declaredBound(
    Val* value,
    bool upper,
    const Context& context) {
  auto& cache = context.declared_bound_cache_;
  const auto key = std::pair{value, upper};
  if (const auto it = cache.find(key); it != cache.end()) {
    return it->second;
  }

  std::optional<int64_t> result;
  for (const auto& [lhs, rhs, strict] : context.getBoundAxioms()) {
    auto* subject = upper ? lhs : rhs;
    auto* bound = upper ? rhs : lhs;
    if (!bound->isConstInt() ||
        !sameProductFactor(
            subject, value, context, ProofOperandDomain::Mathematical)) {
      continue;
    }
    const auto limit =
        inclusiveBound(bound->evaluate().as<int64_t>(), upper, strict);
    if (limit && (!result || (upper ? *limit < *result : *limit > *result))) {
      result = limit;
    }
  }
  cache.emplace(key, result);
  return result;
}

std::optional<int64_t> logicalLowerBound(Val* value, const Context& context) {
  value = context.logicalSource(value);
  if (!dependsOnNarrowedInput(value, context)) {
    return constantBound(
        value, false, context, {.use_inherited_ordering = false});
  }
  auto* literal = context.equalConstant(value);
  if (literal->isConstInt() && !isUnsignedIntegralType(literal->dtype())) {
    return literal->evaluate().as<int64_t>();
  }
  if (auto lower = declaredBound(value, false, context)) {
    return lower;
  }
  const auto* definition = value->definition();
  if (arithmeticOp(definition) != BinaryOpType::Add) {
    return std::nullopt;
  }
  // Every nonnegative addend is itself a lower bound on the sum.
  int64_t lower = 0;
  for (auto* addend : definition->inputs()) {
    const auto bound = logicalLowerBound(addend, context);
    if (!bound || *bound < 0) {
      return std::nullopt;
    }
    lower = std::max(lower, *bound);
  }
  return lower;
}

// A sum bounds any sub-sum when the omitted addends are nonnegative.
template <typename LowerBound>
bool isBoundedBySum(
    Val* sum,
    Val* value,
    const Context& context,
    const LowerBound& lower_bound,
    ProofOperandDomain domain = ProofOperandDomain::Emitted) {
  if (sameProductFactor(sum, value, context, domain)) {
    return true;
  }
  const auto* definition = sum->definition();
  if (arithmeticOp(definition) != BinaryOpType::Add) {
    return false;
  }
  const auto nonnegative = [&](Val* operand) {
    return lower_bound(operand).value_or(-1) >= 0;
  };
  const auto* query = value->definition();
  if (arithmeticOp(query) == BinaryOpType::Add) {
    auto remaining = definition->inputs();
    const auto remove_match = [&](Val* addend) {
      const auto match = std::ranges::find_if(remaining, [&](Val* term) {
        return sameProductFactor(term, addend, context, domain);
      });
      if (match == remaining.end()) {
        return false;
      }
      remaining.erase(match);
      return true;
    };
    if (std::ranges::all_of(query->inputs(), remove_match) &&
        std::ranges::all_of(remaining, nonnegative)) {
      return true;
    }
  }
  bool matched = false;
  for (auto* operand : definition->inputs()) {
    if (!matched &&
        isBoundedBySum(operand, value, context, lower_bound, domain)) {
      matched = true;
    } else if (!nonnegative(operand)) {
      return false;
    }
  }
  return matched;
}

bool isBoundedByLogicalSum(Val* sum, Val* value, const Context& context) {
  return isBoundedBySum(
      sum,
      value,
      context,
      [&](Val* operand) { return logicalLowerBound(operand, context); },
      ProofOperandDomain::Mathematical);
}

std::optional<int64_t> logicalUpperBound(Val* value, const Context& context) {
  value = context.logicalSource(value);
  auto* literal = context.equalConstant(value);
  if (literal->isConstInt() && !isUnsignedIntegralType(literal->dtype())) {
    return literal->evaluate().as<int64_t>();
  }
  auto result = productFactorUpperBound(value, context, SignDomain::Logical);
  for (const auto& [subject, bound, strict] : context.getBoundAxioms()) {
    if (!bound->isConstInt() ||
        !isBoundedByLogicalSum(subject, value, context)) {
      continue;
    }
    const auto limit =
        inclusiveBound(bound->evaluate().as<int64_t>(), true, strict);
    if (limit && (!result || *limit < *result)) {
      result = limit;
    }
  }
  return result;
}

// A source bound applies after narrowing only when the conversion preserves
// the value. A bound on min(x, 16) does not establish that x fits.
bool narrowedInputsAreExact(Val* value, const Context& context) {
  if (!value->container()->isA<kir::Kernel>()) {
    return true;
  }
  auto& cache = context.narrowed_input_exactness_cache_;
  if (const auto it = cache.find(value); it != cache.end()) {
    return it->second;
  }

  bool exact = false;
  if (isNarrowedInput(value, context)) {
    const auto lower = logicalLowerBound(value, context);
    const auto upper = logicalUpperBound(value, context);
    exact = lower && *lower >= std::numeric_limits<int32_t>::min() && upper &&
        *upper <= std::numeric_limits<int32_t>::max();
  } else if (!isNarrowingCast(value) && !isImplicitlyNarrowed(value)) {
    const auto* definition = value->definition();
    exact =
        definition == nullptr ||
        std::ranges::all_of(definition->inputs(), [&](Val* input) {
          return !input->isScalar() || narrowedInputsAreExact(input, context);
        });
  }
  cache.emplace(value, exact);
  return exact;
}

// The factors k and ceilDiv(x, k) together bound x for positive k.
bool matchRoundedUpLogicalFactor(
    Val* value,
    std::span<Val* const> factors,
    std::vector<bool>& matched,
    const Context& context) {
  for (const auto& [index, factor] : enumerate(factors)) {
    const auto* ceiling = dynamic_cast<const BinaryOp*>(factor->definition());
    if (ceiling == nullptr ||
        ceiling->getBinaryOpType() != BinaryOpType::CeilDiv ||
        !sameProductFactor(
            ceiling->lhs(), value, context, ProofOperandDomain::Mathematical)) {
      continue;
    }
    const auto divisor = normalizedSignedLiteral(ceiling->rhs(), context);
    if (!divisor || *divisor <= 0) {
      continue;
    }
    for (const auto& [multiplier_index, multiplier] : enumerate(factors)) {
      if (multiplier->isConst() &&
          normalizedSignedLiteral(multiplier, context) == divisor) {
        matched[index] = true;
        matched[multiplier_index] = true;
        return true;
      }
    }
  }
  return false;
}

// Project a bound on a subproduct by dividing by positive lower bounds of
// the omitted factors. This proof neither folds the product nor emits any
// arithmetic.
std::optional<int64_t> productFactorUpperBound(
    Val* value,
    const Context& context,
    SignDomain domain) {
  if (context.getProductUpperBounds().empty()) {
    return std::nullopt;
  }
  std::optional<int64_t> result;
  const auto dtype = resolveIndexDtype(value->dtype(), value->container());
  std::vector<Val*> query_factors;
  collectProductFactors(context.normalizedOperand(value), query_factors);
  for (const auto& [product, upper, evaluated] :
       context.getProductUpperBounds()) {
    if ((domain == SignDomain::Logical && evaluated) ||
        !product->isIntegralScalar() ||
        isUnsignedIntegralType(product->dtype()) ||
        isUnsignedIntegralType(upper->dtype()) ||
        (evaluated && !emitsSignedInteger(product, dtype))) {
      continue;
    }
    const auto operand_domain = evaluated ? ProofOperandDomain::Emitted
                                          : ProofOperandDomain::Mathematical;
    auto limit = upper->evaluate().as<int64_t>();
    if (limit < 0) {
      continue;
    }
    std::vector<Val*> factors;
    collectProductFactors(product, factors);
    if (query_factors.size() > factors.size()) {
      continue;
    }
    std::vector<bool> matched(factors.size());
    const auto matches_factor = [&](Val* query) {
      for (const auto& [idx, factor] : enumerate(factors)) {
        if (!matched[idx] &&
            (domain == SignDomain::Logical && query_factors.size() == 1
                 ? isBoundedByLogicalSum(factor, query, context)
                 : sameProductFactor(factor, query, context, operand_domain))) {
          matched[idx] = true;
          return true;
        }
      }
      return false;
    };
    const bool matched_query =
        std::ranges::all_of(query_factors, matches_factor) ||
        (domain == SignDomain::Logical && query_factors.size() == 1 &&
         matchRoundedUpLogicalFactor(
             query_factors.front(), factors, matched, context));
    if (!matched_query ||
        (domain == SignDomain::Emitted && !evaluated &&
         !narrowedInputsAreExact(value, context))) {
      continue;
    }
    bool projected = true;
    for (const auto& [idx, factor] : enumerate(factors)) {
      if (matched[idx]) {
        continue;
      }
      const bool use_emitted = domain == SignDomain::Emitted &&
          (evaluated || narrowedInputsAreExact(factor, context));
      const auto lower = use_emitted
          ? constantBound(
                factor, false, context, {.use_inherited_ordering = false})
          : logicalLowerBound(factor, context);
      if (!lower || *lower <= 0) {
        projected = false;
        break;
      }
      limit /= *lower;
    }
    if (projected && (!result || limit < *result)) {
      result = limit;
    }
  }
  return result;
}

// Keep a proved product in its original order through later simplifier passes.
Val* preserveProduct(Val* product) {
  auto* groups = preservedProductGroups(product->container());
  if (groups == nullptr) {
    product->container()->manage(kPreservedProductGroups, std::vector<Val*>{});
    groups = preservedProductGroups(product->container());
  }
  for (auto* group : *groups) {
    if (group->sameAs(product)) {
      return group;
    }
  }
  // The original witness may also be used in host launch calculation.
  auto* multiply = product->definition()->as<BinaryOp>();
  auto* grouped = IrBuilder::mulExpr(multiply->lhs(), multiply->rhs());
  groups->push_back(grouped);
  return grouped;
}

// Explicit assumptions can certify an evaluated product tree, including its
// partial products in their original order.
Val* productFromAssumptions(
    std::span<Val* const> factors,
    DataType dtype,
    const Context& context) {
  if (dtype != DataType::Int || factors.size() < 2 ||
      !factors.front()->container()->isA<kir::Kernel>()) {
    return nullptr;
  }
  const auto& comparisons = context.getRawLessEqual();
  for (const auto& [product, upper] : comparisons) {
    auto* multiply = dynamic_cast<BinaryOp*>(product->definition());
    if (multiply == nullptr ||
        multiply->getBinaryOpType() != BinaryOpType::Mul ||
        !upper->isConstInt() || isUnsignedIntegralType(upper->dtype()) ||
        upper->evaluate().as<int64_t>() < 0 ||
        !emitsSignedInteger(product, dtype)) {
      continue;
    }
    std::vector<Val*> unmatched;
    collectProductFactors(product, unmatched);
    if (unmatched.size() != factors.size()) {
      continue;
    }
    for (auto* factor : factors) {
      auto member = std::ranges::find_if(unmatched, [&](Val* raw) {
        return sameProductFactor(raw, factor, context);
      });
      if (member == unmatched.end()) {
        break;
      }
      unmatched.erase(member);
    }
    if (!unmatched.empty() ||
        !std::ranges::any_of(comparisons, [&](const auto& lower) {
          return lower.first->isZero() && lower.second->sameAs(product);
        })) {
      continue;
    }
    if (factors.size() == 2 && std::ranges::all_of(factors, [&](Val* factor) {
          return emitsSignedInteger(factor, dtype) && !isFlattenedAdd(factor) &&
              !isFlattenedMul(factor);
        })) {
      return maybeFlattenedOpOf(BinaryOpType::Mul, {factors[0], factors[1]});
    }
    return preserveProduct(product);
  }
  return nullptr;
}

// On defined evaluations, a widening cast or division by a positive
// constant does not increase the magnitude of a factor and keeps zero.
Val* boundedProductOperand(Val* factor) {
  if (auto* unary = dynamic_cast<UnaryOp*>(factor->definition());
      unary != nullptr && unary->getUnaryOpType() == UnaryOpType::Cast &&
      factor->dtype() == DataType::Int &&
      (emitsSignedInteger(unary->in(), DataType::Int32) ||
       emitsSignedInteger(unary->in(), DataType::Int))) {
    return unary->in();
  }
  if (auto* binary = dynamic_cast<BinaryOp*>(factor->definition());
      binary != nullptr &&
      (binary->getBinaryOpType() == BinaryOpType::Div ||
       binary->getBinaryOpType() == BinaryOpType::CeilDiv) &&
      binary->rhs()->isConstInt() &&
      !isUnsignedIntegralType(binary->rhs()->dtype()) &&
      binary->rhs()->evaluate().as<int64_t>() > 0) {
    return binary->lhs();
  }
  return nullptr;
}

// Compare a nonnegative a + c (or a) to a + C using the same signed
// arithmetic width, without constructing either sum.
bool isBoundedByNonnegativeSum(
    Val* value,
    Val* reference,
    DataType dtype,
    const Context& context,
    ProofOperandDomain domain) {
  reference = context.normalizedOperand(reference, domain);
  value = context.normalizedOperand(value, domain);
  const auto* sum = reference->definition();
  const bool logical = domain == ProofOperandDomain::Mathematical;
  if (arithmeticOp(sum) != BinaryOpType::Add ||
      (!logical &&
       (!emitsSignedInteger(value, dtype) ||
        !emitsSignedInteger(reference, dtype)))) {
    return false;
  }
  const auto bound = [&](Val* term, bool upper) {
    if (logical) {
      return upper ? logicalUpperBound(term, context)
                   : logicalLowerBound(term, context);
    }
    return constantBound(
        term, upper, context, {.use_inherited_ordering = false});
  };
  if (isBoundedBySum(
          reference,
          value,
          context,
          [&](Val* operand) { return bound(operand, false); },
          domain)) {
    return bound(value, false).value_or(-1) >= 0;
  }

  const auto* value_sum = value->definition();
  if (sum->inputs().size() != 2 ||
      arithmeticOp(value_sum) != BinaryOpType::Add ||
      value_sum->inputs().size() != 2) {
    return false;
  }
  for (const auto i : arange(2)) {
    auto* base = sum->input(i);
    const auto reference_offset = bound(sum->input(1 - i), false);
    if (!reference_offset || *reference_offset < 0) {
      continue;
    }
    for (const auto j : arange(2)) {
      if (!sameProductFactor(base, value_sum->input(j), context, domain)) {
        continue;
      }
      auto* offset = value_sum->input(1 - j);
      const auto offset_lower = bound(offset, false);
      const auto offset_upper = bound(offset, true);
      if (offset_lower && *offset_lower >= 0 && offset_upper &&
          *offset_upper <= *reference_offset &&
          bound(value, false).value_or(-1) >= 0) {
        return true;
      }
    }
  }
  return false;
}

// A product of nonnegative factors bounds products obtained by decreasing
// factors or omitting factors of at least one. With any possibly zero factor,
// a bound on the whole product only suffices for a single multiplication.
bool isProductBoundedByNonnegativeProduct(
    std::span<Val* const> factors,
    std::span<Val* const> reference_factors,
    DataType dtype,
    const Context& context,
    ProofOperandDomain domain) {
  const bool logical = domain == ProofOperandDomain::Mathematical;
  if (factors.size() > reference_factors.size()) {
    return false;
  }
  std::vector<bool> used(reference_factors.size(), false);
  const auto match = [&](const auto& self, Val* factor) -> bool {
    for (auto* operand = factor; operand != nullptr;
         operand = boundedProductOperand(operand)) {
      for (const auto& [index, reference] : enumerate(reference_factors)) {
        if (!used[index] &&
            (sameProductFactor(reference, operand, context, domain) ||
             isBoundedByNonnegativeSum(
                 operand, reference, dtype, context, domain))) {
          used[index] = true;
          return true;
        }
      }
      // A nonnegative minimum is bounded by any of its operands.
      const auto* definition = operand->definition();
      if (arithmeticOp(definition) == BinaryOpType::Min &&
          emitsSignedInteger(operand, dtype) &&
          isNonNegative(operand, context, SignDomain::Emitted) &&
          std::ranges::any_of(definition->inputs(), [&](Val* input) {
            return self(self, input);
          })) {
        return true;
      }
    }
    return false;
  };
  std::vector<int64_t> unmatched_literals;
  for (auto* factor : factors) {
    if (match(match, factor)) {
      continue;
    }
    if (!factor->isConstInt() || !emitsSignedInteger(factor, dtype)) {
      return false;
    }
    const auto literal = factor->value().as<int64_t>();
    if (literal < 0) {
      return false;
    }
    unmatched_literals.push_back(literal);
  }

  const auto lower_bound = [&](Val* reference) {
    if (logical) {
      return logicalLowerBound(reference, context);
    }
    return constantBound(
        reference, /*upper=*/false, context, {.use_inherited_ordering = false});
  };
  // Match literal factors after the other factors have chosen their
  // references. The largest literals have the fewest choices.
  std::ranges::sort(unmatched_literals, std::ranges::greater{});
  for (const auto literal : unmatched_literals) {
    bool matched = false;
    for (const auto& [index, reference] : enumerate(reference_factors)) {
      if (!used[index] && lower_bound(reference).value_or(-1) >= literal) {
        used[index] = true;
        matched = true;
        break;
      }
    }
    if (matched) {
      continue;
    }
    if (literal <= 1) {
      return false;
    }

    // The query may have folded literals that the witness retains as
    // separate factors. Divide the required factor up at each step so the
    // witness product never needs to be computed.
    auto required = literal;
    for (const auto& [index, reference] : enumerate(reference_factors)) {
      if (used[index] || !reference->isConst()) {
        continue;
      }
      const auto multiplier = normalizedSignedLiteral(reference, context);
      if (!multiplier || *multiplier <= 1) {
        continue;
      }
      used[index] = true;
      required = required / *multiplier + (required % *multiplier != 0);
      if (required == 1) {
        break;
      }
    }
    if (required != 1) {
      return false;
    }
  }

  for (const auto& [index, reference] : enumerate(reference_factors)) {
    const auto lower = lower_bound(reference);
    const auto required = factors.size() > 2 || !used[index] ? 1 : 0;
    if (!lower || *lower < required) {
      return false;
    }
  }
  return true;
}

bool isProductBoundedByAxiom(
    std::span<Val* const> factors,
    DataType dtype,
    const Context& context) {
  const auto limit = dtype == DataType::Int
      ? std::numeric_limits<int64_t>::max()
      : std::numeric_limits<int32_t>::max();
  for (const auto& [product, upper, evaluated] :
       context.getProductUpperBounds()) {
    if (!product->isIntegralScalar() ||
        isUnsignedIntegralType(product->dtype()) ||
        isUnsignedIntegralType(upper->dtype()) ||
        (evaluated && !emitsSignedInteger(product, dtype))) {
      continue;
    }
    const auto bound = upper->evaluate().as<int64_t>();
    if (bound < 0 || bound > limit) {
      continue;
    }
    std::vector<Val*> reference_factors;
    collectProductFactors(product, reference_factors);
    const auto exact = [&](Val* factor) {
      return narrowedInputsAreExact(factor, context);
    };
    if (!evaluated &&
        (!std::ranges::all_of(factors, exact) ||
         !std::ranges::all_of(reference_factors, exact))) {
      continue;
    }
    const auto domain = evaluated ? ProofOperandDomain::Emitted
                                  : ProofOperandDomain::Mathematical;
    if (isProductBoundedByNonnegativeProduct(
            factors, reference_factors, dtype, context, domain)) {
      return true;
    }
  }
  return false;
}

} // namespace prove

namespace {

// If we want to do simplifications like (a * b) / b -> a, depending on whether
// we want to preserve error, the behavior could be different. If we don't care
// about preserving error, we can just go ahead and do the simplification.
// However, if we do want the division-by-zero error to be preserved, then we
// can only do the simplification if we can prove b != 0. This function tells us
// if the value of b is safe to do such optimization. Instead of completely
// ignoring error case, we do a bit extra: if b is proved to be zero, then we
// are sure that there will be an error, then we don't remove the error. That
// is, if we don't know if there will be an error, we procceed assuming no
// error. If we are sure there will be an error, then don't procceed.
bool isValidDenominator(Val* denominator, const Context& context) {
  // We ask two questions:
  // Q1: Can we prove the denominato is nonzero?
  // Q2: Can we prove the denominato is zero?
  // Depending on the outcome of these two question, we have different behavior:
  // | Q1 | Q2 | Div-by-zero err? | Behavior                                |
  // |----|----|------------------|-----------------------------------------|
  // | T  | T  | Not possible     | Not possible                            |
  // | T  | F  | Guaranteed no    | allow proceeding                        |
  // | F  | T  | Guaranteed yes   | disallow proceeding                     |
  // | F  | F  | don't know       | allow if not required to preserve error |
  bool proved_nonzero = prove::isNonZero(denominator, context);
  if (proved_nonzero) {
    return true;
  }
  if (context.preserveError()) {
    return false;
  }
  bool proved_zero = foldConstants(denominator)->isZero();
  if (proved_zero) {
    return false;
  }
  if (isDebugDumpEnabled(DebugDumpOption::ExprSimplification)) {
    TORCH_WARN_ONCE(
        "Assuming ",
        denominator->toInlineString(),
        " to be non-zero does not perserve division-by-zero error");
  }
  return true;
}

} // namespace

namespace rules {

// Sometimes we might have different pointers for the same variable, for
// example, we might have multiple different pointers for threadIdx.x. This pass
// convert all these different pointers into the pointer specified in the
// context. This canonicalization is important, because some passes use set of
// pointers to find variables, without canonicalization, this finding will fail.
Val* canonicalizeVariables(Val* value, const Context& context) {
  for (auto v : context.variableOrder()) {
    if (v->sameAs(value)) {
      return v;
    }
  }
  return value;
}

// Do simplifications like:
// 1 * a -> a
// 0 * a -> 0
// true && a -> a
// false && a -> false
// true || a -> true
// false || a -> a
// a % 1 -> 0
// a / 1 -> a
// x - x -> 0
// b && b -> b (assuming no side effect on b)
// b || b -> b (assuming no side effect on b)
// -(-x) -> x
// !(!x) -> x
// ...
Val* eliminateTrivialComputation(Val* value, const Context& context) {
  auto folded = foldConstants(value);
  if (folded != value) {
    return folded;
  }
  if (auto fop = dynamic_cast<FOp*>(value->definition())) {
    auto op = fop->getOpType();
    if (fop->isTrivial()) {
      // For gcd, we have gcd(a) -> |a|. For everything else, we have op(a) -> a
      if (op == BinaryOpType::Gcd) {
        return IrBuilder::absExpr(fop->input(0));
      }
      return fop->input(0);
    }
    if (op == BinaryOpType::Add) { // a + (-a) -> 0
      std::vector<std::tuple<Val*, Val*, size_t>> inv_inputs;
      for (size_t idx : arange(fop->inputs().size())) {
        auto inp = fop->input(idx);
        auto def = inp->definition();
        if (auto inv = dynamic_cast<UnaryOp*>(def)) {
          if (inv->getUnaryOpType() == UnaryOpType::Neg) {
            inv_inputs.emplace_back(inp, inv->in(), idx);
          }
        }
      }
      std::unordered_set<size_t> remove;
      for (auto [orig, inv, idx] : inv_inputs) {
        for (size_t idx2 : arange(fop->inputs().size())) {
          auto inp = fop->input(idx2);
          if (remove.count(idx) || remove.count(idx2)) {
            continue;
          }
          if (inp->sameAs(inv)) {
            remove.emplace(idx);
            remove.emplace(idx2);
          }
        }
      }
      if (!remove.empty()) {
        std::vector<Val*> new_inputs;
        for (size_t idx : arange(fop->inputs().size())) {
          if (!remove.count(idx)) {
            new_inputs.emplace_back(fop->input(idx));
          }
        }
        if (new_inputs.empty()) {
          return value->fusion()->zeroVal(value->dtype());
        } else {
          return maybeFlattenedOpOf(op, std::move(new_inputs));
        }
      }
    }
    { // 0 * a -> 0, 1 * a -> a
      std::vector<Val*> new_inputs;
      Val* const_term = nullptr;
      bool changed = false;
      for (auto inp : fop->inputs()) {
        if (inp->isConstScalar()) {
          if (const_term == nullptr) {
            const_term = inp;
          } else {
            auto out = IrBuilder::create<Val>(
                promoteType(const_term->getDataType(), inp->getDataType()));
            IrBuilder::create<BinaryOp>(op, out, const_term, inp);
            const_term = out;
            changed = true;
          }
        } else {
          new_inputs.emplace_back(inp);
        }
      }
      if (const_term != nullptr) {
        auto folded_const = foldConstants(const_term);
        if (folded_const != const_term) {
          changed = true;
          const_term = folded_const;
        }
        if (assoc_comm::isBlackhole(const_term, op)) {
          // 0 * a -> 0
          return const_term;
        }
        if (assoc_comm::isNoOpTerm(const_term, op)) {
          // 1 * a -> a
          const_term = nullptr;
          changed = true;
        }
      }
      if (changed) {
        if (const_term != nullptr) {
          new_inputs.emplace_back(const_term);
        }
        return maybeFlattenedOpOf(op, std::move(new_inputs));
      }
    }
    { // b && b -> b, b || b -> b, max(i, i) -> i, min(i, i) -> i
      if (op == BinaryOpType::LogicalAnd || op == BinaryOpType::LogicalOr ||
          op == BinaryOpType::BitwiseAnd || op == BinaryOpType::BitwiseOr ||
          op == BinaryOpType::Max || op == BinaryOpType::FMax ||
          op == BinaryOpType::Min || op == BinaryOpType::FMin) {
        std::vector<Val*> dedup_input;
        for (auto v : fop->inputs()) {
          bool found_dup = false;
          for (auto v2 : dedup_input) {
            if (v->sameAs(v2)) {
              found_dup = true;
              break;
            }
          }
          if (!found_dup) {
            dedup_input.emplace_back(v);
          }
        }
        if (dedup_input.size() < fop->inputs().size()) {
          return maybeFlattenedOpOf(op, std::move(dedup_input));
        }
      }
    }
    { // max(a, b) -> a if a >= b, min(a, b) -> b if a >= b
      if (op == BinaryOpType::Max || op == BinaryOpType::FMax ||
          op == BinaryOpType::Min || op == BinaryOpType::FMin) {
        std::vector<Val*> simplified_input;
        for (auto v : fop->inputs()) {
          bool found_redundant = false;
          for (auto& v2 : simplified_input) {
            if (((op == BinaryOpType::Max || op == BinaryOpType::FMax) &&
                 prove::lessEqual(v, v2, context)) ||
                ((op == BinaryOpType::Min || op == BinaryOpType::FMin) &&
                 prove::lessEqual(v2, v, context))) {
              found_redundant = true;
              break;
            } else if (
                ((op == BinaryOpType::Max || op == BinaryOpType::FMax) &&
                 prove::lessEqual(v2, v, context)) ||
                ((op == BinaryOpType::Min || op == BinaryOpType::FMin) &&
                 prove::lessEqual(v, v2, context))) {
              found_redundant = true;
              v2 = v;
              break;
            }
          }
          if (!found_redundant) {
            simplified_input.emplace_back(v);
          }
        }
        if (simplified_input.size() < fop->inputs().size()) {
          return maybeFlattenedOpOf(op, std::move(simplified_input));
        }
      }
    }
  } else if (auto bop = dynamic_cast<BinaryOp*>(value->definition())) {
    auto lhs = foldConstants(bop->lhs());
    auto rhs = foldConstants(bop->rhs());
    if (bop->getBinaryOpType() == BinaryOpType::Mod) {
      // a % 1 -> 0
      if (rhs->isOneInt()) {
        return IrBuilder::create<Val>(0L, value->getDataType());
      }
      // a % b -> a  if -|b| < a < |b|
      Val* absrhs = foldConstants(IrBuilder::absExpr(rhs));
      Val* negabsrhs = foldConstants(IrBuilder::negExpr(absrhs));
      if (prove::lessThan(lhs, absrhs, context) &&
          prove::lessThan(negabsrhs, lhs, context)) {
        return lhs;
      }
    } else if (bop->getBinaryOpType() == BinaryOpType::Div) {
      // a / b -> 0  if -|b| < a < |b|
      Val* absrhs = foldConstants(IrBuilder::absExpr(rhs));
      Val* negabsrhs = foldConstants(IrBuilder::negExpr(absrhs));
      if (prove::lessThan(lhs, absrhs, context) &&
          prove::lessThan(negabsrhs, lhs, context)) {
        return IrBuilder::create<Val>(0L, value->getDataType());
      }
      // a / 1 -> a
      // 0 / a -> 0
      if (rhs->isOne() ||
          (isValidDenominator(rhs, context) && lhs->value().hasValue() &&
           lhs->value().is<int64_t>() && lhs->value().as<int64_t>() == 0)) {
        return lhs;
      }
    } else if (bop->getBinaryOpType() == BinaryOpType::CeilDiv) {
      // a / 1 -> a
      // 0 / a -> 0
      if (rhs->isOne() ||
          (isValidDenominator(rhs, context) && lhs->value().hasValue() &&
           lhs->value().is<int64_t>() && lhs->value().as<int64_t>() == 0)) {
        return lhs;
      }
    }
  } else if (auto uop = dynamic_cast<UnaryOp*>(value->definition())) {
    auto optype = uop->getUnaryOpType();
    if (optype == UnaryOpType::Neg || optype == UnaryOpType::LogicalNot ||
        optype == UnaryOpType::BitwiseNot) {
      // -(-x) -> x, !(!x) -> x, ~(~x) -> x
      auto uop_in = dynamic_cast<UnaryOp*>(uop->in()->definition());
      if (uop_in != nullptr) {
        auto optype_in = uop_in->getUnaryOpType();
        if (optype == optype_in) {
          return uop_in->in();
        }
      }
    } else if (optype == UnaryOpType::Abs) {
      // abs(x) -> x if x >= 0
      auto abs_in = uop->in();
      if (prove::isNonNegative(abs_in, context)) {
        return abs_in;
      }
    }
  } else if (auto top = dynamic_cast<TernaryOp*>(value->definition())) {
    // where(true, x, y) -> x, where(false, x, y) -> y
    auto optype = top->getTernaryOpType();
    if (optype == TernaryOpType::Where) {
      auto cond = foldConstants(top->in1());
      if (cond->isTrue()) {
        return top->in2();
      } else if (cond->isFalse()) {
        return top->in3();
      }
    }
  }
  return value;
}

// If x can be proved to be non-negative, then replace x >= 0 as true, replace
// x < 0 as false
// If x can be proved to be positive, then replace x >= 0 and x > 0 as true,
// replace x <= 0 and x < 0 as false
// If x can be proved to be nonzero, then replace x != 0 as true, replace x == 0
// as false
// if x->sameAs(y), then replace x == y as true, replace x != y as false
Val* eliminateTrivialPredicate(Val* value, const Context& context) {
  if (!value->isABool()) {
    return value;
  }

  auto bop = dynamic_cast<BinaryOp*>(value->definition());
  if (!bop) {
    return value;
  }

  auto op = bop->getBinaryOpType();
  auto lhs = bop->lhs();
  auto rhs = bop->rhs();
  if (op == BinaryOpType::Eq) {
    if (context.areEqual(lhs, rhs)) {
      return value->fusion()->trueVal();
    } else if (
        (lhs->isZero() && prove::isNonZero(rhs, context)) ||
        (rhs->isZero() && prove::isNonZero(lhs, context))) {
      return value->fusion()->falseVal();
    }
  } else if (op == BinaryOpType::NE) {
    if ((lhs->isZero() && prove::isNonZero(rhs, context)) ||
        (rhs->isZero() && prove::isNonZero(lhs, context))) {
      return value->fusion()->trueVal();
    } else if (context.areEqual(lhs, rhs)) {
      return value->fusion()->falseVal();
    }
  } else if (op == BinaryOpType::GE) {
    if (prove::greaterEqual(lhs, rhs, context)) {
      return value->fusion()->trueVal();
    } else if (prove::lessThan(lhs, rhs, context)) {
      return value->fusion()->falseVal();
    }
  } else if (op == BinaryOpType::GT) {
    if (prove::greaterThan(lhs, rhs, context)) {
      return value->fusion()->trueVal();
    } else if (prove::lessEqual(lhs, rhs, context)) {
      return value->fusion()->falseVal();
    }
  } else if (op == BinaryOpType::LE) {
    if (prove::lessEqual(lhs, rhs, context)) {
      return value->fusion()->trueVal();
    } else if (prove::greaterThan(lhs, rhs, context)) {
      return value->fusion()->falseVal();
    }
  } else if (op == BinaryOpType::LT) {
    if (prove::lessThan(lhs, rhs, context)) {
      return value->fusion()->trueVal();
    } else if (prove::greaterEqual(lhs, rhs, context)) {
      return value->fusion()->falseVal();
    }
  }
  return value;
}

void appendPredicateFactors(Val* operand, std::vector<Val*>& factors) {
  if (auto* mul = toFlattenedMul(operand->definition())) {
    factors.insert(factors.end(), mul->inputs().begin(), mul->inputs().end());
  } else {
    factors.push_back(operand);
  }
}

// Match (x % E) / d < D when the existing denominator E is exactly D * d
// in the same signed arithmetic width.
Val* matchingRemainderProduct(
    Val* numerator,
    Val* threshold,
    Val* denominator,
    const Context& context) {
  auto* remainder = toDivModOp(numerator->definition());
  if (remainder == nullptr ||
      remainder->getBinaryOpType() != BinaryOpType::Mod ||
      !numerator->container()->isA<kir::Kernel>()) {
    return nullptr;
  }
  auto* product = remainder->rhs();
  auto* flattened = toFlattenedMul(product->definition());
  const auto dtype = prove::resolveIndexDtype(
      promoteType(threshold->dtype(), denominator->dtype()),
      numerator->container());
  if (flattened == nullptr ||
      (dtype != DataType::Int32 && dtype != DataType::Int) ||
      !prove::emitsSignedInteger(product, dtype) ||
      !prove::emitsSignedInteger(threshold, dtype) ||
      !prove::emitsSignedInteger(denominator, dtype)) {
    return nullptr;
  }
  std::vector<Val*> factors;
  appendPredicateFactors(threshold, factors);
  appendPredicateFactors(denominator, factors);
  return std::ranges::is_permutation(
             factors,
             flattened->inputs(),
             [&](Val* a, Val* b) { return context.areEqual(a, b); })
      ? product
      : nullptr;
}

Val* boundedPredicateProduct(
    Val* threshold,
    Val* denominator,
    DataType dtype,
    const Context& context) {
  if (dtype != DataType::Int && dtype != DataType::Int32 &&
      dtype != DataType::Index) {
    return nullptr;
  }
  const bool grouped = isFlattenedMul(threshold) || isFlattenedMul(denominator);
  const auto* products = preservedProductGroups(threshold->container());
  bool checked_group = false;
  std::vector<Val*> factors;
  for (auto* operand : {threshold, denominator}) {
    if (hasPreservedProductGrouping(operand, products)) {
      checked_group = true;
      prove::collectProductFactors(operand, factors);
    } else {
      appendPredicateFactors(operand, factors);
    }
  }
  const bool preserve_grouping =
      checked_group || std::ranges::any_of(factors, isFlattenedAdd);
  const bool in_kernel = threshold->container()->isA<kir::Kernel>();
  if ((preserve_grouping && !in_kernel) ||
      std::ranges::any_of(factors, [&](Val* factor) {
        return isFlattenedMul(factor) ||
            !prove::emitsSignedInteger(factor, dtype);
      })) {
    return prove::productFromAssumptions(factors, dtype, context);
  }
  if (grouped && !preserve_grouping &&
      prove::arePartialProductsInRange(factors, dtype, context)) {
    return maybeFlattenedOpOf(BinaryOpType::Mul, std::move(factors));
  }
  if (prove::isProductBoundedByAxiom(factors, dtype, context)) {
    if ((factors.size() == 2 && !preserve_grouping) || !in_kernel) {
      return maybeFlattenedOpOf(BinaryOpType::Mul, std::move(factors));
    }
    // A proved bound on the product does not justify distributing a sum.
    auto* product = IrBuilder::mulExpr(
        assoc_comm::unflatten(threshold, context),
        assoc_comm::unflatten(denominator, context));
    return prove::preserveProduct(product);
  }
  return prove::productFromAssumptions(factors, dtype, context);
}

// Set all but the sign bit to test the packed value in signed Int32.
Val* isPackedInt32Nonnegative(Val* value) {
  auto* low_bits = IrBuilder::create<Val>(
      int64_t{std::numeric_limits<int32_t>::max()}, DataType::Int32);
  return IrBuilder::eqExpr(IrBuilder::bitwiseOrExpr(value, low_bits), low_bits);
}

// Apply Theorem 4.16 in doc/math/integer-division.md to convert
// i / d < D into i < d * D
Val* convertDivToMulInPredicate(Val* value, const Context& context) {
  auto bop = dynamic_cast<BinaryOp*>(value->definition());
  if (!bop) {
    return value;
  }
  if (bop->getBinaryOpType() != BinaryOpType::LT) {
    return value;
  }
  auto lhs = bop->lhs();
  auto rhs = bop->rhs();
  bop = dynamic_cast<BinaryOp*>(lhs->definition());
  if (!bop) {
    return value;
  }
  if (bop->getBinaryOpType() != BinaryOpType::Div) {
    return value;
  }
  auto numerator = bop->lhs();
  auto denominator = bop->rhs();
  const auto is_signed_integer = [](Val* factor) {
    return factor->isIntegralScalar() &&
        !isUnsignedIntegralType(factor->dtype());
  };
  if (!is_signed_integer(numerator) || !is_signed_integer(denominator) ||
      !is_signed_integer(rhs)) {
    return value;
  }
  const auto product_dtype = promoteType(rhs->dtype(), denominator->dtype());
  const auto dtype =
      prove::resolveIndexDtype(product_dtype, value->container());
  const bool in_kernel = value->container()->isA<kir::Kernel>();
  const bool packed_numerator =
      prove::dependsOnNarrowedInput(numerator, context);
  const bool packed_denominator =
      prove::dependsOnNarrowedInput(denominator, context);
  if (in_kernel && (dtype == DataType::Int32 || dtype == DataType::Int) &&
      (!prove::emitsSignedInteger(rhs, dtype) ||
       !prove::emitsSignedInteger(denominator, dtype) ||
       (dtype == DataType::Int32 && !prove::emitsSignedInteger(lhs, dtype)))) {
    return value;
  }
  if ((packed_numerator || packed_denominator) && dtype == DataType::Int32 &&
      !context.preserveError() && isValidDenominator(denominator, context) &&
      matchingRemainderProduct(numerator, rhs, denominator, context) !=
          nullptr) {
    // When E = D*d, a defined (x % E) / d has magnitude strictly below
    // |D|. The comparison is true exactly when the packed D is positive.
    return isPackedInt32Nonnegative(rhs);
  }
  if (packed_denominator && context.preserveError()) {
    const auto lower = prove::constantBound(denominator, false, context);
    if (!lower || *lower <= 0) {
      return value;
    }
  } else if (!isValidDenominator(denominator, context)) {
    return value;
  }
  const auto* products = preservedProductGroups(rhs->container());
  const bool grouped = isFlattenedMul(rhs) || isFlattenedMul(denominator) ||
      hasPreservedProductGrouping(rhs, products) ||
      hasPreservedProductGrouping(denominator, products) ||
      isFlattenedAdd(rhs) || isFlattenedAdd(denominator);
  const bool nonnegative_denominator =
      prove::isNonNegative(denominator, context, prove::SignDomain::Emitted);
  if (!prove::isNonNegative(numerator, context, prove::SignDomain::Emitted) ||
      !nonnegative_denominator) {
    const auto is_unflattened_group = [](Val* operand) {
      const auto* binary = dynamic_cast<BinaryOp*>(operand->definition());
      return binary != nullptr &&
          (binary->getBinaryOpType() == BinaryOpType::Add ||
           binary->getBinaryOpType() == BinaryOpType::Mul);
    };
    if (!in_kernel || (dtype != DataType::Int32 && dtype != DataType::Int) ||
        grouped || is_unflattened_group(rhs) ||
        is_unflattened_group(denominator)) {
      return value;
    }
    if (nonnegative_denominator) {
      if (packed_numerator || packed_denominator ||
          prove::dependsOnNarrowedInput(rhs, context)) {
        return value;
      }
    } else if (
        dtype != DataType::Int32 || !packed_denominator ||
        context.preserveError() || numerator->dtype() != product_dtype) {
      return value;
    }
    // The signed-numerator identity requires a positive emitted threshold.
    if (!prove::isPositive(rhs, context, prove::SignDomain::Emitted) ||
        !prove::isPredicateProductInRange(rhs, denominator, dtype, context)) {
      return value;
    }
    // For integer D > 0, trunc(i / d) < D iff the real quotient is < D.
    // The sign of d determines the direction of the comparison.
    auto* product = IrBuilder::mulExpr(rhs, denominator);
    if (nonnegative_denominator) {
      return IrBuilder::ltExpr(numerator, product);
    }
    // Choose the operands before comparing. A comparison in either arm
    // could otherwise be folded using axioms about the unpacked extents.
    auto* nonnegative = isPackedInt32Nonnegative(denominator);
    return IrBuilder::ltExpr(
        IrBuilder::whereExpr(nonnegative, numerator, product),
        IrBuilder::whereExpr(nonnegative, product, numerator));
  }
  Val* new_rhs = nullptr;
  if (!rhs->isOne() && !denominator->isOne() &&
      (grouped ||
       !prove::isPredicateProductInRange(rhs, denominator, dtype, context))) {
    if (prove::isNonNegative(rhs, context, prove::SignDomain::Emitted)) {
      // The original remainder already evaluates this exact product.
      new_rhs = matchingRemainderProduct(numerator, rhs, denominator, context);
    }
    if (new_rhs == nullptr) {
      new_rhs = boundedPredicateProduct(rhs, denominator, dtype, context);
    }
    if (new_rhs == nullptr) {
      return value;
    }
  }
  if (new_rhs == nullptr) {
    new_rhs = maybeFlattenedOpOf(BinaryOpType::Mul, {rhs, denominator});
  }
  return IrBuilder::ltExpr(numerator, new_rhs);
}

// Apply rule L to replace x % y with 0 if x can be proved to be a multiple of y
// Also, according to rule M, if x can be factorized as x = k * y, then x / y
// can be simplified as x / y = (k * y) / y = k * (y / y) = k
Val* simplifyDivisibleDivMod(Val* value, const Context& context) {
  auto bop = dynamic_cast<BinaryOp*>(value->definition());
  if (!bop) {
    return value;
  }
  if (!isValidDenominator(bop->rhs(), context)) {
    return value;
  }
  if (bop->getBinaryOpType() == BinaryOpType::Mod) {
    if (prove::isMultipleOf(bop->lhs(), bop->rhs(), context)) {
      return IrBuilder::create<Val>(0L, value->getDataType());
    }
  } else if (bop->getBinaryOpType() == BinaryOpType::Div) {
    auto lhs = sym_algebra::factorize(bop->lhs());
    auto rhs = sym_algebra::factorize(bop->rhs());
    auto quotient = sym_algebra::divideFactorized(lhs, rhs, &context);
    if (quotient != nullptr) {
      return quotient;
    }
  }
  return value;
}

// Simplify div and mod by canceling common terms
//
// For div, use rule N): a / (b * c) = (a / b) / c to simplify division:
// Let y = gcd(x, y) * y' and x = gcd(x, y) * x'
// then we can simplify x / y as:
// x / y = x / (gcd(x, y) * y') = (x / gcd(x, y)) / y' = x' / y'
//
// For mod, use rule
// O) If d divides a and b, then a % b = ((a / d) % (b / d)) * d
// Let y = gcd(x, y) * y' and x = gcd(x, y) * x'
// If gcd is nonzero, then we can simplify x % y as:
// x' % y' * gcd(x, y)
Val* cancelDivMod(Val* value, const Context& context) {
  auto divmod = toDivModOp(value->definition());
  if (!divmod) {
    return value;
  }

  auto op = divmod->getBinaryOpType();
  if (op != BinaryOpType::Div && op != BinaryOpType::Mod) {
    return value;
  }

  auto lhs = sym_algebra::factorize(divmod->lhs());
  auto rhs = sym_algebra::factorize(divmod->rhs());

  if (op == BinaryOpType::Div) {
    if (BinaryOp* lhs_def = toDivModOp(lhs->definition())) {
      if (lhs_def->getBinaryOpType() == BinaryOpType::Div) {
        Val* lhs_lhs = lhs_def->lhs();
        Val* lhs_rhs = lhs_def->rhs();
        if (lhs_rhs->isConst() && rhs->isConst()) {
          const auto numerator_dtype = lhs_lhs->dtype();
          const auto inner_divisor_dtype = lhs_rhs->dtype();
          const auto outer_divisor_dtype = rhs->dtype();
          if ((isUnsignedIntegralType(numerator_dtype) ||
               isUnsignedIntegralType(inner_divisor_dtype) ||
               isUnsignedIntegralType(outer_divisor_dtype)) &&
              (numerator_dtype != inner_divisor_dtype ||
               numerator_dtype != outer_divisor_dtype)) {
            // The outer division can convert the signed quotient to unsigned.
            // Combining the divisors would convert the numerator instead.
            return value;
          }
          auto dtype = promoteType(inner_divisor_dtype, outer_divisor_dtype);
          if (isIntegralType(dtype) &&
              !prove::isProductInRange(lhs_rhs, rhs, dtype, context)) {
            return value;
          }
          const auto emitted_dtype =
              prove::resolveIndexDtype(dtype, value->container());
          // The emitted -2147483648 token has a wider positive operand of
          // unary minus. Keep the original divisions if folding would
          // change a signed 32-bit division's arithmetic width.
          if ((emitted_dtype == DataType::Int32 ||
               emitted_dtype == DataType::Index) &&
              lhs_rhs->value().as<int64_t>() * rhs->value().as<int64_t>() ==
                  std::numeric_limits<int32_t>::min()) {
            return value;
          }
          return IrBuilder::divExpr(
              lhs_lhs, SimplifyingIrBuilder::mulExpr(lhs_rhs, rhs));
        }
      }
    }
  }

  auto gcd = sym_algebra::greatestCommonDivisor({lhs, rhs});
  if (gcd->isOne() || !isValidDenominator(gcd, context)) {
    return value;
  }
  auto numerator = sym_algebra::divideFactorized(lhs, gcd);
  auto denominator = sym_algebra::divideFactorized(rhs, gcd);
  if (op == BinaryOpType::Div) {
    return IrBuilder::divExpr(numerator, denominator);
  } else {
    NVF_ERROR(op == BinaryOpType::Mod);
    return assoc_comm::flatten(
        IrBuilder::mulExpr(IrBuilder::modExpr(numerator, denominator), gcd));
  }
}

// Rule J.1, Q.1
Val* distributeDivisibleDivMod(Val* value, const Context& context) {
  auto divmod = toDivModOp(value->definition());
  if (!divmod) {
    return value;
  }
  auto lhs = divmod->lhs();
  auto rhs = divmod->rhs();
  if (!lhs->isIntegralScalar() || !rhs->isIntegralScalar() ||
      !isValidDenominator(rhs, context)) {
    return value;
  }
  auto fop = toFlattenedAdd(lhs->definition());
  if (!fop) {
    return value;
  }
  for (auto i : arange(fop->inputs().size())) {
    Val* divisible_term = fop->input(i);
    if (!prove::isMultipleOf(divisible_term, rhs, context)) {
      continue;
    }
    std::vector<Val*> other_terms;
    other_terms.reserve(fop->inputs().size() - 1);
    for (auto j : arange(fop->inputs().size())) {
      if (j == i) {
        continue;
      }
      other_terms.emplace_back(fop->input(j));
    }
    Val* sum_of_other_terms =
        maybeFlattenedOpOf(BinaryOpType::Add, std::move(other_terms));
    if (prove::hasCompatibleSign(divisible_term, sum_of_other_terms, context)) {
      std::vector<Val*> new_inputs;
      auto term1 = IrBuilder::create<Val>(
          promoteType(divisible_term->getDataType(), rhs->getDataType()));
      IrBuilder::create<BinaryOp>(
          divmod->getBinaryOpType(), term1, divisible_term, rhs);
      new_inputs.emplace_back(simplifyDivisibleDivMod(term1, context));
      new_inputs.emplace_back(IrBuilder::create<Val>(
          promoteType(sum_of_other_terms->getDataType(), rhs->getDataType())));
      IrBuilder::create<BinaryOp>(
          divmod->getBinaryOpType(), new_inputs[1], sum_of_other_terms, rhs);
      auto output = IrBuilder::create<Val>(inferDtypes(new_inputs));
      IrBuilder::create<FOp>(BinaryOpType::Add, output, std::move(new_inputs));
      return output;
    }
  }
  return value;
}

// Rule J.2, Q.2
Val* distributeGcdRemainderDivMod(Val* value, const Context& context) {
  auto divmod = toDivModOp(value->definition());
  if (!divmod) {
    return value;
  }
  auto lhs = divmod->lhs();
  auto rhs = divmod->rhs();
  if (!lhs->isIntegralScalar() || !rhs->isIntegralScalar() ||
      !isValidDenominator(rhs, context)) {
    return value;
  }
  auto fop = toFlattenedAdd(lhs->definition());
  if (!fop) {
    return value;
  }
  auto fdivisor = sym_algebra::factorize(rhs);
  // We should partition fop->inputs() into two parts. And we need to try all
  // possible partitions to check if we can find a pattern matching the
  // condition. However, trying all partition can be slow. So we take advantage
  // of our knowledge of our prover:
  // 1. If we can not prove -|c| < x < |c|, then it is unlikely for us to be
  //    able to prove -|gcd(c,...)| < x < |gcd(c,...)|
  // 2. If we can not prove -|c| < x < |c|, then it is unlikely for us to be
  //    able to prove -|c| < x + y < |c|
  // Note that the above observation is just an approximation, it is not
  // guaranteed. So if we use any of the above assumptions, we might lose
  // simplifying opportunities. But in practice, this should be fine.
  //
  // Taking advantage of the above two points, we come up with the following
  // algorithm:
  // We begin by xs = fop->inputs() and g = c; We dynamically update xs and g:
  // if we find an x in xs that we can not prove -|g| < x < |g|, we remove this
  // x from xs and update g = gcd(g, x). We repeat this process until converge.
  // After convergence, we will try all combinations of xs to find matching
  // pattern that satisfy -|gcd(...)| < x1 + x2 + ... < |gcd(...)|.

  // Step 1: find xs
  std::deque<Val*> xs;
  for (auto x : fop->inputs()) {
    xs.push_back(sym_algebra::factorize(x));
  }
  std::vector<Val*> other_terms;
  bool changed = true;
  Val* front = nullptr;
  Val* g = fdivisor;
  Val* abs_g = IrBuilder::absExpr(g);
  Val* neg_abs_g = IrBuilder::negExpr(abs_g);
  while (front != nullptr || changed) {
    if (front == nullptr) {
      changed = false;
      xs.push_back(nullptr);
    } else {
      bool in_range = prove::lessThan(front, abs_g, context) &&
          prove::greaterThan(front, neg_abs_g, context);
      if (in_range) {
        xs.push_back(front);
      } else {
        changed = true;
        other_terms.push_back(front);
        g = sym_algebra::greatestCommonDivisor({g, front});
        abs_g = IrBuilder::absExpr(g);
        neg_abs_g = IrBuilder::negExpr(abs_g);
      }
    }
    front = xs.front();
    xs.pop_front();
  }
  if (xs.empty()) {
    return value;
  }

  // Step 2: try all combinations of xs
  // The number of combinations of xs is exponential to the size of xs, so we
  // limit the maximum size of xs. If xs is larger, then we make another
  // assumptions that split xs into batches and only consider 1 batch each time.
  // In practice, I expect the size of xs to be just one or two elements, so I
  // don't think this approximation makes any trouble. I add this max size just
  // to make the algorithm more robust.
  constexpr size_t max_size_xs = 10;
  static_assert(
      max_size_xs < sizeof(size_t) * 8,
      "max_size_xs can not be larger than the number of bits in size_t, "
      "otherwise num_combinations will overflow");
  for (size_t batch = 0; batch * max_size_xs < xs.size(); batch++) {
    size_t start = batch * max_size_xs;
    size_t end = std::min(xs.size(), (batch + 1) * max_size_xs);
    size_t batch_size = end - start;
    size_t num_combinations = 1 << batch_size;
    for (size_t combo_id = 1; combo_id < num_combinations; combo_id++) {
      std::vector<Val*> combo_xs;
      std::vector<Val*> combo_other = other_terms;
      // dispatch xs into combo_xs and combo_other
      for (size_t i = 0; i < xs.size(); i++) {
        if (i < start || i >= end) {
          combo_other.push_back(xs[i]);
        } else {
          size_t batch_i = i - start;
          if (((combo_id >> batch_i) & size_t(1)) == 1) {
            combo_xs.push_back(xs[i]);
          } else {
            combo_other.push_back(xs[i]);
          }
        }
      }
      if (combo_xs.empty() || combo_other.empty()) {
        // This can happen when combo_id = 2^k - 1 for some k >= xs.size(). In
        // that case, ((combo_id >> i) & 1) == 1 for i = 0, ... , k - 1, and we
        // will place all elements into combo_xs.
        continue;
      }
      // compute sum of combo_xs and sum of combo_other
      Val* sum_xs = maybeFlattenedOpOf(BinaryOpType::Add, std::move(combo_xs));
      Val* sum_other =
          maybeFlattenedOpOf(BinaryOpType::Add, std::move(combo_other));
      // prove -|g| < sum_xs < |g|
      bool allowed_to_simplify =
          prove::hasCompatibleSign(sum_other, sum_xs, context);
      if (allowed_to_simplify) {
        Val* g = sym_algebra::greatestCommonDivisor({fdivisor, sum_other});
        Val* abs_g = IrBuilder::absExpr(g);
        Val* neg_abs_g = IrBuilder::negExpr(abs_g);
        allowed_to_simplify = prove::lessThan(sum_xs, abs_g, context) &&
            prove::greaterThan(sum_xs, neg_abs_g, context);
      }
      if (!allowed_to_simplify) {
        continue;
      }
      // allowed to simplify
      switch (divmod->getBinaryOpType()) {
        case BinaryOpType::Div: {
          // (a + b) / c = a / c
          auto result = IrBuilder::create<Val>(
              promoteType(sum_other->getDataType(), fdivisor->getDataType()));
          IrBuilder::create<BinaryOp>(
              BinaryOpType::Div, result, sum_other, fdivisor);
          return result;
        }
        case BinaryOpType::Mod: {
          // (a + b) % c = a % c + b
          auto term1 = IrBuilder::create<Val>(
              promoteType(sum_other->getDataType(), fdivisor->getDataType()));
          IrBuilder::create<BinaryOp>(
              BinaryOpType::Mod, term1, sum_other, fdivisor);
          auto result = IrBuilder::create<Val>(
              promoteType(term1->getDataType(), sum_xs->getDataType()));
          IrBuilder::create<FOp>(
              BinaryOpType::Add, result, std::vector<Val*>{term1, sum_xs});
          return assoc_comm::flatten(result);
        }
        default:
          NVF_THROW();
      }
    }
  }
  return value;
}

// a * (b + c) -> a * b + a * c
Val* distributeMul(Val* value, const Context& context) {
  auto fop = toFlattenedMul(value->definition());
  if (!fop) {
    return value;
  }
  Val* flattened_add = nullptr;
  std::vector<Val*> other_terms;
  for (auto inp : fop->inputs()) {
    if (flattened_add == nullptr && isFlattenedAdd(inp)) {
      flattened_add = inp;
    } else {
      other_terms.emplace_back(inp);
    }
  }
  if (flattened_add == nullptr) {
    return value;
  }
  auto fadd_op = toFlattenedAdd(flattened_add->definition());
  std::vector<Val*> add_terms;
  for (auto inp : fadd_op->inputs()) {
    std::vector<Val*> inputs = other_terms;
    inputs.emplace_back(inp);
    add_terms.emplace_back(IrBuilder::create<Val>(inferDtypes(inputs)));
    IrBuilder::create<FOp>(
        BinaryOpType::Mul, add_terms.back(), std::move(inputs));
  }
  auto output = IrBuilder::create<Val>(inferDtypes(add_terms));
  IrBuilder::create<FOp>(BinaryOpType::Add, output, std::move(add_terms));
  return output;
}

// This pass optimizes register usage of predicate evaluation, especially for
// unrolled for loop.
// For example, if I have an unrolled for loop like below:
//   base = ...
//   for i in 4
//     for j in 4
//       if base + i* stride0 + j*stride1 < T.size:
//         expr
// Then the above for loop uses 4 * 4 = 16 general purposed registers to
// evaluate the lhs of the predicate.
// However, if I transform the predicate as:
//   base = ...
//   lhs = base - T.size
//   for i in 4
//     for j in 4
//       if lhs < -i* stride0 - j*stride1:
//         expr
// Then it only takes 1 general purposed register for lhs, and the rhs is a
// compile time constant for nvRTC, so it can use the immediate fields of the
// instruction. This optimization results in a great save on registers.
// See also: https://github.com/csarofeen/pytorch/pull/1976
Val* reducePredicateRegisterUsage(Val* value, const Context& context) {
  auto bop = dynamic_cast<BinaryOp*>(value->definition());
  if (!value->isABool() || bop == nullptr) {
    return value;
  }
  auto op_type = bop->getBinaryOpType();
  if (!isLogicalOp(op_type)) {
    return value;
  }
  auto ltype = bop->lhs()->getDataType();
  auto rtype = bop->rhs()->getDataType();
  if (!hasSimilarType(ltype, rtype)) {
    return value;
  }

  // Classify terms into unroll and other
  auto classify = [&context](const std::vector<Val*>& terms) {
    std::vector<Val*> unroll, other;
    RegisterType unroll_rtype = RegisterType::Unknown,
                 other_rtype = RegisterType::Unknown;
    for (auto inp : terms) {
      if (inp->isZero()) {
        continue;
      }
      auto rtype = getRegisterType(inp, context);
      if (hasUnrolledLoopIndex(inp, context)) {
        unroll.push_back(inp);
        unroll_rtype = promoteRegisterType(unroll_rtype, rtype);
      } else {
        other.push_back(inp);
        other_rtype = promoteRegisterType(other_rtype, rtype);
      }
    }
    return std::make_tuple(unroll, unroll_rtype, other, other_rtype);
  };

  auto [lhs_unroll, lhs_unroll_rtype, lhs_other, lhs_other_rtype] = classify(
      isFlattenedAdd(bop->lhs()) ? bop->lhs()->definition()->inputs()
                                 : std::vector<Val*>{bop->lhs()});
  auto [rhs_unroll, rhs_unroll_rtype, rhs_other, rhs_other_rtype] = classify(
      isFlattenedAdd(bop->rhs()) ? bop->rhs()->definition()->inputs()
                                 : std::vector<Val*>{bop->rhs()});
  auto unroll_rtype = promoteRegisterType(lhs_unroll_rtype, rhs_unroll_rtype);
  auto other_rtype = promoteRegisterType(lhs_other_rtype, rhs_other_rtype);

  // it makes sense to move:
  // unroll + other == other
  // unroll + other == unroll
  // unroll + other == 0
  // but not:
  // unroll == other
  // unroll == unroll
  // other == other
  // unroll == 0
  // other == 0
  bool can_move = (!lhs_unroll.empty() && !lhs_other.empty()) ||
      (!rhs_unroll.empty() && !rhs_other.empty());
  if (!can_move) {
    return value;
  }

  bool can_save_general_purpose_register =
      (other_rtype == RegisterType::GeneralPurpose &&
       (unroll_rtype == RegisterType::Uniform ||
        unroll_rtype == RegisterType::Immediate));
  bool can_save_uniform_register =
      (other_rtype == RegisterType::Uniform &&
       unroll_rtype == RegisterType::Immediate);
  bool can_save_register =
      (can_save_general_purpose_register || can_save_uniform_register);
  if (!can_save_register) {
    return value;
  }

  std::vector<Val*> new_lhs = std::move(lhs_other);
  for (auto v : rhs_other) {
    new_lhs.push_back(IrBuilder::negExpr(v));
  }

  std::vector<Val*> new_rhs = std::move(rhs_unroll);
  for (auto v : lhs_unroll) {
    new_rhs.push_back(IrBuilder::negExpr(v));
  }

  Val* lhs = nullptr;
  Val* rhs = nullptr;
  if (new_lhs.empty()) {
    lhs = IrBuilder::create<Val>(0L, ltype);
  } else {
    lhs = maybeFlattenedOpOf(BinaryOpType::Add, std::move(new_lhs));
  }
  if (new_rhs.empty()) {
    rhs = IrBuilder::create<Val>(0L, rtype);
  } else {
    rhs = maybeFlattenedOpOf(BinaryOpType::Add, std::move(new_rhs));
  }
  auto output = IrBuilder::create<Val>(DataType::Bool);
  IrBuilder::create<BinaryOp>(op_type, output, lhs, rhs);
  return output;
}

// Merge values using the fundamental division-with-remainder property:
// a = a / b * b + a % b
// This pass do merges of the following patterns:
// Pattern 1: a / b * b + a % b -> a
// Pattern 2: a / b * (b*c) + a % b * c -> a * c
Val* fundamentalDivisionWithRemainderProperty(
    Val* value,
    const Context& context) {
  auto fadd = toFlattenedAdd(value->definition());
  if (!fadd) {
    return value;
  }
  // Get all patterns like: (a op b) * c, for example, if I have
  // (a / b) * (e / f), the this funciton will return:
  // {(a, b, e/f), (e, f, a/b)}
  auto get_a_op_b_mul_c = [](BinaryOpType op, Val* x) {
    std::vector<std::tuple<Val*, Val*, Val*>> result;
    auto fmul = toFlattenedMul(x->definition());
    if (fmul == nullptr) {
      return result;
    }
    for (auto j : arange(fmul->inputs().size())) {
      auto vmul = fmul->input(j);
      if (!isIntegralType(vmul->getDataType())) {
        continue;
      }
      auto bop = dynamic_cast<BinaryOp*>(vmul->definition());
      if (bop == nullptr) {
        continue;
      }
      if (bop->getBinaryOpType() == op) {
        auto a = bop->lhs();
        auto b = bop->rhs();
        std::vector<Val*> other_terms;
        for (auto k : arange(fmul->inputs().size())) {
          if (j == k) {
            continue;
          }
          other_terms.emplace_back(fmul->input(k));
        }
        Val* c = nullptr;
        if (other_terms.empty()) {
          continue;
        } else {
          c = maybeFlattenedOpOf(BinaryOpType::Mul, std::move(other_terms));
        }
        if (!isIntegralType(a->getDataType()) ||
            !isIntegralType(b->getDataType()) ||
            !isIntegralType(c->getDataType())) {
          continue;
        }
        result.emplace_back(a, b, c);
      }
    }
    return result;
  };
  // Find a / b * b or a / b * (b*c)
  std::vector<std::tuple<size_t, Val*, Val*, Val*>> divmuls;
  for (auto i : arange(fadd->inputs().size())) {
    auto vadd = fadd->input(i);
    if (!isIntegralType(vadd->getDataType())) {
      continue;
    }
    for (auto& [a, b, bc] : get_a_op_b_mul_c(BinaryOpType::Div, vadd)) {
      divmuls.emplace_back(i, a, b, bc);
    }
  }
  // Find a % b or a % b * c
  std::vector<std::tuple<size_t, Val*, Val*, Val*>> modmuls;
  for (auto i : arange(fadd->inputs().size())) {
    auto vadd = fadd->input(i);
    if (!isIntegralType(vadd->getDataType())) {
      continue;
    }
    auto bop = dynamic_cast<BinaryOp*>(vadd->definition());
    if (bop != nullptr && bop->getBinaryOpType() == BinaryOpType::Mod) {
      if (!isIntegralType(bop->lhs()->getDataType()) ||
          !isIntegralType(bop->rhs()->getDataType())) {
        continue;
      }
      modmuls.emplace_back(
          i,
          bop->lhs(),
          bop->rhs(),
          IrBuilder::create<Val>(1L, vadd->getDataType()));
    }
    for (auto& [a, b, c] : get_a_op_b_mul_c(BinaryOpType::Mod, vadd)) {
      modmuls.emplace_back(i, a, b, c);
    }
  }
  // Find matching divmul and modmul
  for (auto& [i, a1, b1, bc] : divmuls) {
    for (auto& [j, a2, b2, c] : modmuls) {
      if (i == j) {
        continue;
      }
      if (!a1->sameAs(a2) || !b1->sameAs(b2)) {
        continue;
      }
      if (!isValidDenominator(b1, context)) {
        continue;
      }
      auto factorized_b1c = sym_algebra::factorize(
          maybeFlattenedOpOf(BinaryOpType::Mul, {b1, c}));
      auto factorized_bc = sym_algebra::factorize(bc);
      auto quotient =
          sym_algebra::divideFactorized(factorized_bc, factorized_b1c);
      if (quotient != nullptr && quotient->isOne()) {
        // Found match!
        // Simplify [1] + [2] + ... + [i] + ... + [j] + ...
        // As: [1] + [2] + a * c ... + ...  + ...
        Val* ac = maybeFlattenedOpOf(BinaryOpType::Mul, {a1, c});
        std::vector<Val*> terms{ac};
        for (auto k : arange(fadd->inputs().size())) {
          if (k == i || k == j) {
            continue;
          }
          terms.emplace_back(fadd->input(k));
        }
        return maybeFlattenedOpOf(BinaryOpType::Add, terms);
      }
    }
  }
  return value;
}

// gcd(a * c, b * c) = |c| * gcd(a, b)
Val* factorizeGcd(Val* value, const Context& context) {
  if (isFlattenedGcd(value)) {
    return sym_algebra::factorize(value);
  }
  return value;
}

Val* cancelTermsInPredicate(Val* value, const Context& context) {
  auto bop = dynamic_cast<BinaryOp*>(value->definition());
  if (!bop) {
    return value;
  }
  auto op = bop->getBinaryOpType();
  if (op != BinaryOpType::Eq && op != BinaryOpType::GE &&
      op != BinaryOpType::GT && op != BinaryOpType::LE &&
      op != BinaryOpType::LT && op != BinaryOpType::NE) {
    return value;
  }

  auto get_terms = [](Val* operand) -> std::vector<Val*> {
    if (auto flattened = toFlattenedAdd(operand->definition())) {
      return flattened->inputs();
    } else {
      return {operand};
    }
  };

  const auto& lhs_terms = get_terms(bop->lhs());
  const auto& rhs_terms = get_terms(bop->rhs());

  std::vector<bool> common_lhs_terms(lhs_terms.size(), false);
  std::vector<bool> common_rhs_terms(rhs_terms.size(), false);
  for (const auto lhs_i : arange(lhs_terms.size())) {
    for (const auto rhs_i : arange(rhs_terms.size())) {
      // Make sure no multiple LHS terms are removed for the same RHS term
      if (common_rhs_terms.at(rhs_i)) {
        continue;
      }
      if (lhs_terms[lhs_i]->sameAs(rhs_terms[rhs_i])) {
        common_lhs_terms.at(lhs_i) = true;
        common_rhs_terms.at(rhs_i) = true;
        break;
      }
    }
  }

  if (std::ranges::none_of(common_lhs_terms, std::identity())) {
    return value;
  }

  std::vector<Val*> new_lhs_terms;
  for (const auto i : arange(lhs_terms.size())) {
    if (!common_lhs_terms.at(i)) {
      new_lhs_terms.push_back(lhs_terms[i]);
    }
  }

  std::vector<Val*> new_rhs_terms;
  for (const auto i : arange(rhs_terms.size())) {
    if (!common_rhs_terms.at(i)) {
      new_rhs_terms.push_back(rhs_terms[i]);
    }
  }

  Val* new_lhs = nullptr;
  if (new_lhs_terms.empty()) {
    new_lhs = value->fusion()->zeroVal(bop->lhs()->getDataType());
  } else {
    new_lhs = maybeFlattenedOpOf(BinaryOpType::Add, std::move(new_lhs_terms));
  }

  Val* new_rhs = nullptr;
  if (new_rhs_terms.empty()) {
    new_rhs = value->fusion()->zeroVal(bop->lhs()->getDataType());
  } else {
    new_rhs = maybeFlattenedOpOf(BinaryOpType::Add, std::move(new_rhs_terms));
  }

  auto new_val = IrBuilder::create<Val>(value->getDataType());
  IrBuilder::create<BinaryOp>(op, new_val, new_lhs, new_rhs);

  return new_val;
}

} // namespace rules

#define RUN_PASS(pass_name)                                     \
  if (disabled_passes == nullptr ||                             \
      (!disabled_passes->empty() &&                             \
       disabled_passes->count(#pass_name) == 0)) {              \
    simplified = recurseDown(simplified, [&context](Val* val) { \
      return rules::pass_name(val, context);                    \
    });                                                         \
    logger->record(#pass_name, simplified);                     \
  }

// Requires that all the passes before the barrier to be converged before
// procceeding to the passes after the barrier.
#define PASS_BARRIER                \
  if (old_simplified != simplified) \
  continue

Val* simplifyExpr(
    Val* value,
    const std::list<VarInfo>& variables,
    std::vector<Val*> assumptions,
    bool preserve_error) {
  FusionGuard fg(value->fusion());
  const Context context(variables, std::move(assumptions), preserve_error);
  auto logger = debug_print::createLogger(value);

  // nullptr -> disable nothing
  // empty set -> disable everything
  // {"abc", "def"} -> disable passes abc and def
  std::unique_ptr<std::unordered_set<std::string>> disabled_passes = nullptr;
  if (isOptionDisabled(DisableOption::ExprSimplify)) {
    const auto& v = getDisableOptionArguments(DisableOption::ExprSimplify);
    if (v.empty()) {
      return value;
    }
    disabled_passes =
        std::make_unique<std::unordered_set<std::string>>(v.begin(), v.end());
  }

  Val* simplified = value;
  Val* old_simplified = nullptr;
  while (old_simplified != simplified) {
    old_simplified = simplified;

    // Passes other than assoc_comm::flatten assumes that all
    // associative-and-commutative binary ops (such as + *) are flattened. So
    // that they don't need to worry about things like
    // (a + b) + c vs a + (b + c)
    // So the first step before running all other passes is always flattening
    //
    // Note that, some passes might create nested flattened ops, something like
    // FlattenedAdd(FlattenedAdd(...), ...), so we should rerun flatten at the
    // beginning of each round instead of flattening before the while loop.
    simplified = assoc_comm::flatten(simplified);
    logger->record(debug_print::kFlattenName, simplified);

    RUN_PASS(canonicalizeVariables);
    RUN_PASS(cancelTermsInPredicate);
    RUN_PASS(eliminateTrivialComputation);
    RUN_PASS(eliminateTrivialPredicate);
    RUN_PASS(simplifyDivisibleDivMod);
    RUN_PASS(cancelDivMod);
    RUN_PASS(fundamentalDivisionWithRemainderProperty);
    RUN_PASS(convertDivToMulInPredicate);
    PASS_BARRIER;
    RUN_PASS(distributeDivisibleDivMod);
    RUN_PASS(distributeGcdRemainderDivMod);
    RUN_PASS(factorizeGcd);
    PASS_BARRIER;
    RUN_PASS(distributeMul);
    PASS_BARRIER;
    RUN_PASS(reducePredicateRegisterUsage);
  }

  auto unflattened = assoc_comm::unflatten(simplified, context);
  logger->record(debug_print::kUnflattenName, unflattened);
  return unflattened;
}

#undef RUN_PASS

} // namespace nvfuser
