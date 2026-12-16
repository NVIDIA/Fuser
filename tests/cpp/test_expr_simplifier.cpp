// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on

#include <cctype>
#include <deque>
#include <limits>
#include <memory>
#include <random>
#include <regex>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <device_lower/pass/replace_size.h>
#include "device_lower/lower2device.h"
#include "exceptions.h"
#include "expr_evaluator.h"
#include "expr_simplifier.h"
#include "ir/utils.h"
#include "kernel.h"
#include "ops/all_ops.h"
#include "options.h"
#include "tests/cpp/utils.h"
#include "validator_utils.h"

namespace nvfuser {
namespace {

Val* declareTestInputConversion(kir::Kernel& kernel, Val* emitted) {
  auto* logical = IrBuilder::create<Val>(DataType::Int);
  kernel.assumeEqual(
      emitted, IrBuilder::maybeCastExpr(emitted->dtype(), logical));
  return logical;
}

// check if x and y are equivalent expressions by checking that x == y
// simplifies to true. We don't use x->sameAs(y), because we want to consider
// a(b+c), ab+ac, (b+c)a, ba+ca as equivalent, but `sameAs` can not do this job.
bool isEquivalent(Val* x, Val* y) {
  return simplifyExpr(IrBuilder::eqExpr(x, y))->value().as<bool>();
}

// assert that x/y -> z
void expectSimplifiedDiv(
    Val* x,
    Val* y,
    Val* z,
    std::vector<Val*> assumptions = {}) {
  auto simplified = simplifyExpr(IrBuilder::divExpr(x, y), {}, assumptions);
  EXPECT_TRUE(isEquivalent(simplified, z))
      << "Expect " << x->toInlineString() << " / " << y->toInlineString()
      << " to be simplified to " << z->toInlineString() << ", but get "
      << simplified->toInlineString();
}

// assert that x % y -> z
void expectSimplifiedMod(
    Val* x,
    Val* y,
    Val* z,
    std::vector<Val*> assumptions = {}) {
  auto simplified = simplifyExpr(IrBuilder::modExpr(x, y), {}, assumptions);
  EXPECT_TRUE(isEquivalent(simplified, z))
      << "Expect " << x->toInlineString() << " % " << y->toInlineString()
      << " to be simplified to " << z->toInlineString() << ", but get "
      << simplified->toInlineString();
}

} // namespace

// A stupid and simple compiler that compiles a string into fusion IR. It is
// stupid because of the following limitations:
// - only support named scalars as variables
// - tokens must be separated by one and only one space, for example, i1+i2 and
//   i1  + i2 are all illegal, you have to write i1 + i2. Also note -5 is a
//   single negative integer constant, but - 5 is an expression neg(5)
// - poor error message
namespace stupid_simple_compiler {

using fun1_t = Val* (*)(Val*);
using fun2_t = Val* (*)(Val*, Val*);
using fun3_t = Val* (*)(Val*, Val*, Val*);
struct LeftParenthesis {
  int64_t prev_lparen_pos;
};
struct FunctionCall {
  int64_t prev_lparen_pos;
  std::string_view name;
};
struct Comma {};
struct LowestPrecedence {};

using token_t = std::variant<
    Val*, // variable or constant
    fun1_t, // unary op
    fun2_t, // binary op
    fun3_t, // ternary op
    LeftParenthesis,
    FunctionCall,
    Comma,
    LowestPrecedence>;

Val* randomlyReuseOrCreateNamedScalar(
    std::string_view name_view,
    DataType dtype) {
  Fusion* fusion = FusionGuard::getCurFusion();
  auto name = std::string(name_view);
  if (!fusion->hasManaged(name)) {
    auto ns = IrBuilder::create<NamedScalar>(name, dtype);
    fusion->manage(name, std::vector<Val*>{ns});
    return ns;
  }
  auto& existing_vals = fusion->getManaged<std::vector<Val*>>(name);
  auto index = (size_t)std::rand() % (existing_vals.size() + 1);
  if (index == existing_vals.size()) {
    // create a new one
    auto ns = IrBuilder::create<NamedScalar>(name, dtype);
    existing_vals.push_back(ns);
    return ns;
  } else {
    // reuse an existing one
    return existing_vals[index];
  }
}

Val* parseIdentifier(std::string_view token_str) {
  if (token_str == "true") {
    return IrBuilder::create<Val>(true, DataType::Bool);
  } else if (token_str == "false") {
    return IrBuilder::create<Val>(false, DataType::Bool);
  } else if (token_str.at(0) == 'T') {
    std::string s(token_str);
    std::regex regex(R"((T\d+)\.(\w+)\[(\d+)\])");
    std::smatch match;
    std::regex_search(s, match, regex);
    NVF_CHECK(match.size() == 4, "Invalid tensor access: ", token_str);
    auto tensor_name = match[1];
    auto attr = match[2];
    auto index = std::stol(match[3]);
    Fusion* fusion = FusionGuard::getCurFusion();
    TensorView* tv = nullptr;
    if (fusion->hasManaged(tensor_name)) {
      tv = fusion->getManaged<TensorView*>(tensor_name);
    } else {
      tv = makeSymbolicTensor(10);
      fusion->manage(tensor_name, tv);
    }
    return IrBuilder::getItemExpr(
        IrBuilder::getAttrExpr(IrBuilder::metadataExpr(tv), attr), index);
  } else if (
      token_str.at(0) == 'i' || token_str == "threadIdx.x" ||
      token_str == "threadIdx.y" || token_str == "threadIdx.z" ||
      token_str == "blockIdx.x" || token_str == "blockIdx.y" ||
      token_str == "blockIdx.z" || token_str == "blockDim.x" ||
      token_str == "blockDim.y" || token_str == "blockDim.z" ||
      token_str == "gridDim.x" || token_str == "gridDim.y" ||
      token_str == "gridDim.z") {
    return randomlyReuseOrCreateNamedScalar(token_str, DataType::Int);
  } else if (token_str.at(0) == 'b') {
    return randomlyReuseOrCreateNamedScalar(token_str, DataType::Bool);
  } else if (token_str.at(0) == 'd') {
    return randomlyReuseOrCreateNamedScalar(token_str, DataType::Double);
  } else {
    NVF_THROW("Identifier with unknown type: ", token_str);
  }
}

Val* parseNumber(std::string_view token_str) {
  auto s = token_str;
  bool neg = (s.at(0) == '-');
  if (neg) {
    s = s.substr(1);
  }
  NVF_CHECK(!s.empty(), "Invalid number: ", token_str);
  int64_t i = 0;
  while (!s.empty()) {
    auto ch = s.at(0);
    if (ch == '.') {
      break;
    }
    NVF_CHECK(std::isdigit(ch), "Invalid number: ", token_str)
    i = i * 10 + (ch - '0');
    s = s.substr(1);
  }
  if (s.empty()) {
    if (neg) {
      i = -i;
    }
    return IrBuilder::create<Val>(i, DataType::Int);
  } else {
    s = s.substr(1);
    double d = i;
    double factor = 0.1;
    while (!s.empty()) {
      auto ch = s.at(0);
      NVF_CHECK(std::isdigit(ch), "Invalid number: ", token_str)
      d += factor * (ch - '0');
      factor /= 10;
      s = s.substr(1);
    }
    if (neg) {
      d = -d;
    }
    return IrBuilder::create<Val>(d, DataType::Double);
  }
}

Val* functionCall(std::string_view name, std::deque<Val*> args) {
  if (name == "gcd") {
    NVF_CHECK(args.size() == 2, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::gcdExpr(args.at(0), args.at(1));
  } else if (name == "max") {
    NVF_CHECK(args.size() == 2, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::maxExpr(args.at(0), args.at(1));
  } else if (name == "min") {
    NVF_CHECK(args.size() == 2, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::minExpr(args.at(0), args.at(1));
  } else if (name == "ceilDiv") {
    NVF_CHECK(args.size() == 2, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::ceilDivExpr(args.at(0), args.at(1));
  } else if (name == "where") {
    NVF_CHECK(args.size() == 3, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::whereExpr(args.at(0), args.at(1), args.at(2));
  } else if (name == "abs") {
    NVF_CHECK(args.size() == 1, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::absExpr(args.at(0));
  } else if (name == "neg") {
    NVF_CHECK(args.size() == 1, "Invalid argument: ", toDelimitedString(args));
    return IrBuilder::negExpr(args.at(0));
  }
  NVF_CHECK(false, "Unknown function: ", name);
}

token_t parseToken(std::string_view token_str, bool& expect_val) {
  if (std::isalpha(token_str.at(0))) {
    NVF_CHECK(
        expect_val,
        "Syntax error: not expecting identifier but get ",
        token_str);
    expect_val = false;
    return parseIdentifier(token_str);
  } else if (token_str == "-") {
    if (expect_val) {
      return fun1_t(&IrBuilder::negExpr);
    } else {
      expect_val = true;
      return fun2_t(&IrBuilder::subExpr);
    }
  }
  if (token_str.at(0) == '!' || token_str.at(0) == '~') {
    NVF_CHECK(
        expect_val, "Syntax error: not expecting unary op but get ", token_str);
    return fun1_t(&IrBuilder::logicalNotExpr);
  } else if (token_str.at(0) == '-' || std::isdigit(token_str.at(0))) {
    NVF_CHECK(
        expect_val, "Syntax error: not expecting number but get ", token_str);
    expect_val = false;
    return parseNumber(token_str);
  } else {
    NVF_CHECK(
        !expect_val,
        "Syntax error: not expecting operator but get ",
        token_str);
    expect_val = true;
    if (token_str.size() == 1) {
      switch (token_str.at(0)) {
        case '+':
          return fun2_t(&IrBuilder::addExpr);
        case '*':
          return fun2_t(&IrBuilder::mulExpr);
        case '/':
          return fun2_t(&IrBuilder::divExpr);
        case '%':
          return fun2_t(&IrBuilder::modExpr);
        case '>':
          return fun2_t(&IrBuilder::gtExpr);
        case '<':
          return fun2_t(&IrBuilder::ltExpr);
      }
    } else if (token_str == "==") {
      return fun2_t(&IrBuilder::eqExpr);
    } else if (token_str == "!=") {
      return fun2_t(&IrBuilder::neExpr);
    } else if (token_str == ">=") {
      return fun2_t(&IrBuilder::geExpr);
    } else if (token_str == "<=") {
      return fun2_t(&IrBuilder::leExpr);
    } else if (token_str == "&&") {
      return fun2_t(&IrBuilder::logicalAndExpr);
    } else if (token_str == "||") {
      return fun2_t(&IrBuilder::logicalOrExpr);
    }
    NVF_CHECK(false, "Unrecognized token: ", token_str);
  }
}

// https://en.cppreference.com/w/cpp/language/operator_precedence
int getOpPrecedence(token_t op) {
  if (std::holds_alternative<LowestPrecedence>(op)) {
    return std::numeric_limits<int>::max();
  }
  if (std::holds_alternative<Comma>(op)) {
    return 17;
  }
  if (std::holds_alternative<fun1_t>(op)) {
    auto uop = std::get<fun1_t>(op);
    if (uop == fun1_t(IrBuilder::negExpr) ||
        uop == fun1_t(IrBuilder::logicalNotExpr)) {
      return 3;
    }
    NVF_CHECK(false, "Unexpected unary op");
  }

  if (std::holds_alternative<fun2_t>(op)) {
    auto bop = std::get<fun2_t>(op);
    if (bop == fun2_t(&IrBuilder::mulExpr) ||
        bop == fun2_t(&IrBuilder::divExpr) ||
        bop == fun2_t(&IrBuilder::modExpr)) {
      return 5;
    }
    if (bop == fun2_t(&IrBuilder::addExpr) ||
        bop == fun2_t(&IrBuilder::subExpr)) {
      return 6;
    }
    if (bop == fun2_t(&IrBuilder::ltExpr) ||
        bop == fun2_t(&IrBuilder::leExpr) ||
        bop == fun2_t(&IrBuilder::gtExpr) ||
        bop == fun2_t(&IrBuilder::geExpr)) {
      return 9;
    }
    if (bop == fun2_t(&IrBuilder::eqExpr) ||
        bop == fun2_t(&IrBuilder::neExpr)) {
      return 10;
    }
    if (bop == fun2_t(&IrBuilder::logicalAndExpr)) {
      return 14;
    }
    if (bop == fun2_t(&IrBuilder::logicalOrExpr)) {
      return 15;
    }
    NVF_CHECK(false, "Unexpected binary op");
  }
  NVF_CHECK(false, "Unexpected token");
}

Val* parse(const char* str) {
  std::string_view remaining(str);
  std::vector<token_t> op_stack;
  std::vector<Val*> value_stack;

  Val* current = nullptr;

  auto eval_top = [&]() {
    token_t op = op_stack.back();
    op_stack.pop_back();
    std::visit(
        [&](auto&& op) {
          using T = std::decay_t<decltype(op)>;
          if constexpr (std::is_same_v<T, fun1_t>) {
            current = op(current);
          } else if constexpr (std::is_same_v<T, fun2_t>) {
            NVF_CHECK(!value_stack.empty(), "Missing operand for binary op");
            current = op(value_stack.back(), current);
            value_stack.pop_back();
          } else {
            NVF_CHECK(false, "Unexpected token");
          }
        },
        op);
  };

  auto eval_all_top = [&](token_t token) {
    NVF_CHECK(current != nullptr, "Expect value to evaluate top");
    while (!op_stack.empty() &&
           (std::holds_alternative<fun1_t>(op_stack.back()) ||
            std::holds_alternative<fun2_t>(op_stack.back())) &&
           getOpPrecedence(op_stack.back()) <= getOpPrecedence(token)) {
      eval_top();
    }
  };

  bool expect_val = true;
  int64_t last_lparen_pos = -1;

  while (!remaining.empty()) {
    const auto end_pos = remaining.find_first_of(' ');
    const auto token_str = remaining.substr(0, end_pos);

    if (token_str == "(") {
      NVF_CHECK(
          expect_val, "Syntax error: not expecting ( but get ", token_str);
      op_stack.push_back(LeftParenthesis{last_lparen_pos});
      last_lparen_pos = op_stack.size() - 1;
    } else if (token_str.back() == '(') {
      NVF_CHECK(
          expect_val,
          "Syntax error: not expecting function call but get ",
          token_str);
      op_stack.push_back(FunctionCall{
          last_lparen_pos, token_str.substr(0, token_str.size() - 1)});
      last_lparen_pos = op_stack.size() - 1;
    } else if (token_str == ",") {
      NVF_CHECK(!expect_val, "Syntax error: not expecting comma");
      expect_val = true;
      auto comma = Comma{};
      eval_all_top(comma);
      value_stack.emplace_back(current);
      op_stack.emplace_back(comma);
      current = nullptr;
    } else if (token_str == ")") {
      NVF_CHECK(
          !expect_val, "Syntax error: not expecting ) but get ", token_str);
      eval_all_top(LowestPrecedence{});
      auto last_lparen = op_stack.at(last_lparen_pos);
      NVF_CHECK(!op_stack.empty(), "Unmatched )");
      if (std::holds_alternative<LeftParenthesis>(last_lparen)) {
        NVF_ERROR(last_lparen_pos == (int64_t)op_stack.size() - 1);
        auto lparen = std::get<LeftParenthesis>(op_stack.back());
        last_lparen_pos = lparen.prev_lparen_pos;
        op_stack.pop_back();
      } else if (std::holds_alternative<FunctionCall>(last_lparen)) {
        std::deque<Val*> args{current};
        while (std::holds_alternative<Comma>(op_stack.back())) {
          op_stack.pop_back();
          args.push_front(value_stack.back());
          value_stack.pop_back();
        }
        auto fc = std::get<FunctionCall>(op_stack.back());
        last_lparen_pos = fc.prev_lparen_pos;
        op_stack.pop_back();
        current = functionCall(fc.name, std::move(args));
      } else {
        NVF_CHECK(false, "Unknown left parenthesis type");
      }
    } else {
      token_t token = parseToken(token_str, expect_val);
      if (std::holds_alternative<Val*>(token)) {
        NVF_CHECK(current == nullptr, "Don't expect value");
        current = std::get<Val*>(token);
      } else if (std::holds_alternative<fun1_t>(token)) {
        op_stack.push_back(token);
      } else if (std::holds_alternative<fun2_t>(token)) {
        eval_all_top(token);
        value_stack.push_back(current);
        op_stack.push_back(token);
        current = nullptr;
      } else {
        NVF_CHECK(false, "Unexpected token");
      }
    }

    remaining = (end_pos != std::string_view::npos)
        ? remaining.substr(end_pos + 1)
        : "";
  }

  while (!op_stack.empty()) {
    eval_top();
  }

  return current;
}

// syntatic sugar to conveniently compile string into Val*
namespace ops {

Val* operator""_(const char* str, size_t) {
  return parse(str);
}

} // namespace ops

} // namespace stupid_simple_compiler

using namespace stupid_simple_compiler::ops;

class ExprSimplifierTest : public NVFuserTest {
  std::unique_ptr<Fusion> fusion_ptr;
  std::unique_ptr<FusionGuard> fusion_guard_ptr;

  void SetUp() override {
    NVFuserTest::SetUp();
    fusion_ptr = std::make_unique<Fusion>();
    fusion_guard_ptr = std::make_unique<FusionGuard>(fusion_ptr.get());
  }
};

TEST_F(ExprSimplifierTest, StupidSimpleCompiler) {
  EXPECT_EQ(
      "( ( ( ( ( i2 * i3 ) + ( ( i4 + i5 ) + 3 ) ) + 3 ) * ( ( ( ( i0 + i1 ) + 3 ) + 5 ) + i2 ) ) * i0 )"_
          ->toInlineString(),
      "( ( ( ( ( i2 * i3 ) + ( ( i4 + i5 ) + 3 ) ) + 3 ) * ( ( ( ( i0 + i1 ) + "
      "3 ) + 5 ) + i2 ) ) * i0 )");
  EXPECT_EQ(
      "( ( i1 * i2 ) - ( i2 * i1 ) )"_->toInlineString(),
      "( ( i1 * i2 ) - ( i2 * i1 ) )");
}

TEST_F(ExprSimplifierTest, AssociativeAndCommutativeReordering) {
  std::vector<VarInfo> variables(6);
  variables[0].variable = "i0"_;
  variables[1].variable = "i1"_;
  variables[2].variable = "i2"_;
  variables[3].variable = "i3"_;
  variables[4].variable = "i4"_;
  variables[5].variable = "i5"_;

  {
    auto val = "( ( i3 * i2 ) + i4 ) + ( i1 + 3 )"_;
    auto simplified = simplifyExpr(val, {variables.begin(), variables.end()});
    auto expect = "( ( ( 3 + i1 ) + ( i2 * i3 ) ) + i4 )"_;
    EXPECT_TRUE(expect->sameAs(simplified) && simplified->sameAs(expect))
        << "Expect the simplified expression " << simplified->toInlineString()
        << " to be the same as " << expect->toInlineString();
  }

  {
    auto val = "i3 + i2 - i1 + i0"_;
    auto simplified = simplifyExpr(val, {variables.begin(), variables.end()});
    auto expect = "i0 - i1 + i2 + i3"_;
    EXPECT_TRUE(expect->sameAs(simplified) && simplified->sameAs(expect))
        << "Expect the simplified expression " << simplified->toInlineString()
        << " to be the same as " << expect->toInlineString();
  }

  {
    auto val = "i3 + i2 + i1 - i0"_;
    auto simplified = simplifyExpr(val, {variables.begin(), variables.end()});
    auto expect = "- i0 + i1 + i2 + i3"_;
    EXPECT_TRUE(expect->sameAs(simplified) && simplified->sameAs(expect))
        << "Expect the simplified expression " << simplified->toInlineString()
        << " to be the same as " << expect->toInlineString();
  }

  {
    auto val =
        "( ( ( ( i2 * i3 ) + ( ( i4 + i5 ) + 3 ) ) + 3 ) * ( ( ( ( i0 + i1 ) + 3 ) + 5 ) + i2 ) ) * i0"_;
    auto simplified = simplifyExpr(val, {variables.begin(), variables.end()});
    auto expect =
        "( i0 * ( ( ( 8 + i0 ) + i1 ) + i2 ) ) * ( ( ( 6 + ( i2 * i3 ) ) + i4 ) + i5 )"_;
    EXPECT_TRUE(
        // Use isEquivalent to check equivalence because distributeMul will
        // expand the expression.
        isEquivalent(simplified, expect))
        << "Expect the simplified expression " << simplified->toInlineString()
        << " to be the same as " << expect->toInlineString();
  }
}

TEST_F(ExprSimplifierTest, EliminateTrivialComputation) {
  auto simplify = [](Val* x, Val* assumption) {
    return simplifyExpr(x, {}, {assumption});
  };

  // constant folding
  EXPECT_TRUE(simplifyExpr("ceilDiv( 5 , 3 ) * 5"_)->sameAs("10"_));

  EXPECT_TRUE(simplifyExpr("1 * i"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("1.0 * d"_)->sameAs("d"_));
  EXPECT_TRUE(simplifyExpr("i * 1"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("d * 1.0"_)->sameAs("d"_));
  EXPECT_EQ(simplifyExpr("0 * i"_)->value(), 0);
  EXPECT_EQ(simplifyExpr("i * 0"_)->value(), 0);
  EXPECT_TRUE(simplifyExpr("gcd( i , 0 )"_)->sameAs("abs( i )"_));

  EXPECT_TRUE(simplifyExpr("0 + i"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("0.0 + d"_)->sameAs("d"_));
  EXPECT_TRUE(simplifyExpr("i + 0"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("d + 0.0"_)->sameAs("d"_));
  EXPECT_EQ(simplifyExpr("gcd( i , 1 )"_)->value(), 1);

  EXPECT_TRUE(simplifyExpr("true && b"_)->sameAs("b"_));
  EXPECT_TRUE(simplifyExpr("b && true"_)->sameAs("b"_));
  EXPECT_EQ(simplifyExpr("false && b"_)->value(), false);
  EXPECT_EQ(simplifyExpr("b && false"_)->value(), false);

  EXPECT_EQ(simplifyExpr("true || b"_)->value(), true);
  EXPECT_EQ(simplifyExpr("b || true"_)->value(), true);
  EXPECT_TRUE(simplifyExpr("false || b"_)->sameAs("b"_));
  EXPECT_TRUE(simplifyExpr("b || false"_)->sameAs("b"_));

  EXPECT_TRUE(simplifyExpr("b && b"_)->sameAs("b"_));
  EXPECT_TRUE(simplifyExpr("b || b"_)->sameAs("b"_));
  EXPECT_TRUE(simplifyExpr("max( i , i )"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("min( i , i )"_)->sameAs("i"_));
  EXPECT_TRUE(simplify("max( i1 , i2 )"_, "i1 <= i2"_)->sameAs("i2"_));
  EXPECT_TRUE(simplify("max( i2 , i1 )"_, "i1 <= i2"_)->sameAs("i2"_));
  EXPECT_TRUE(simplify("min( i1 , i2 )"_, "i1 <= i2"_)->sameAs("i1"_));
  EXPECT_TRUE(simplify("min( i2 , i1 )"_, "i1 <= i2"_)->sameAs("i1"_));

  EXPECT_TRUE(simplifyExpr("i / 1"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("d / 1.0"_)->sameAs("d"_));

  EXPECT_EQ(simplifyExpr("0 / i"_)->value(), 0);
  EXPECT_EQ(simplifyExpr("i % 1"_)->value(), 0);

  // -(-a) -> a
  EXPECT_TRUE(simplifyExpr("- - i"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("~ ~ i"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("! ! b"_)->sameAs("b"_));

  // Test constant folding
  EXPECT_TRUE(simplifyExpr("1 + i + 1"_)->sameAs("i + 2"_));
  EXPECT_TRUE(simplifyExpr("1.0 + d + 1.0"_)->sameAs("d + 2.0"_));

  // Test that FlattenedAssocCommOp::sameAs ignores order
  EXPECT_TRUE(simplifyExpr("( i1 * i2 ) == ( i2 * i1 )"_)->isTrue());

  // where(true, x, y) -> x, where(false, x, y) -> y
  EXPECT_TRUE(simplifyExpr("where( true , i1 , i2 )"_)->sameAs("i1"_));
  EXPECT_TRUE(simplifyExpr("where( false , i1 , i2 )"_)->sameAs("i2"_));

  // abs(x) -> x, if x >= 0
  EXPECT_TRUE(simplifyExpr("abs( i )"_, {}, {"i >= 0"_})->sameAs("i"_));

  // x - x -> 0
  EXPECT_TRUE(simplifyExpr("i - i"_)->isZeroInt());
  EXPECT_TRUE(simplifyExpr("i - i - i"_)->sameAs("- i"_));
  EXPECT_TRUE(simplifyExpr("i - i + i"_)->sameAs("i"_));
  EXPECT_TRUE(simplifyExpr("i - i + i - i"_)->isZeroInt());
  EXPECT_TRUE(simplifyExpr("i1 - ( i2 + i3 ) + i2"_)->sameAs("i1 - i3"_));
  EXPECT_TRUE(simplifyExpr("i2 - ( i2 - i3 ) - i3"_)->isZeroInt());
  EXPECT_TRUE(simplifyExpr("i1 - ( i2 - i3 ) - i3"_)->sameAs("i1 - i2"_));
  // Using the same Val* multiple times in FlattenedAdd so that we can test if
  // our passes are working correctly with the same Val* appearing multiple
  // times
  auto i = "i"_;
  EXPECT_TRUE(
      simplifyExpr(IrBuilder::subExpr(IrBuilder::addExpr(i, i), i))->sameAs(i));
}

TEST_F(ExprSimplifierTest, SimplifyDivisibleDivMod) {
  // assert that our system can correctly find that x is a multiple of y and z,
  // and simplify:
  // x % y -> 0
  // x % z -> 0
  // x / y -> z
  // and if x_div_z is true, also test
  // x / z -> y
  auto expectSimplifiedDivMod = [](Val* x, Val* y, Val* z) {
    expectSimplifiedMod(x, y, "0"_);
    expectSimplifiedMod(x, z, "0"_);
    expectSimplifiedDiv(x, y, z);
    expectSimplifiedDiv(x, z, y);
  };

  expectSimplifiedDivMod("6"_, "3"_, "2"_);
  expectSimplifiedDivMod("i1 * i2"_, "i1"_, "i2"_);
  expectSimplifiedDivMod("i1 * i2"_, "i1 * i2"_, "1"_);
  expectSimplifiedDivMod("i1 * i2 * i3"_, "i1"_, "i2 * i3"_);
  expectSimplifiedDivMod("i1 * i2 * i3"_, "i2"_, "i1 * i3"_);
  expectSimplifiedDivMod("i1 * i2 * i3"_, "i3"_, "i1 * i2"_);
  expectSimplifiedDivMod("i1 * i2 * i3"_, "i1 * ( i2 * i3 )"_, "1"_);
  expectSimplifiedDivMod(
      "i1 * i2 * i3 + i1 * i2 * i4"_, "i1"_, "i2 * i3 + i2 * i4"_);
  expectSimplifiedDivMod(
      "i1 * i2 * i3 + i1 * i2 * i4"_, "i2"_, "i1 * i3 + i1 * i4"_);
  expectSimplifiedDivMod(
      "i1 * i2 * i3 + i1 * i2 * i4"_, "i1 * i2"_, "i3 + i4"_);
  expectSimplifiedDivMod(
      "( i1 + i2 ) * i3 + ( i1 + i2 ) * i4"_, "i1 + i2"_, "i3 + i4"_);
  expectSimplifiedDivMod(
      "( i1 * i2 ) * ( i3 * 6 )"_, "( i1 * i2 ) * ( i3 * 6 )"_, "1"_);
  expectSimplifiedDivMod(
      "( i1 * i2 ) * ( i3 * 6 )"_, "i1 * ( i2 * i3 )"_, "6"_);
  expectSimplifiedDivMod(
      "( i1 * i2 ) * ( i3 * 6 )"_, "3"_, "( i1 * i2 ) * ( i3 * 2 )"_);
  expectSimplifiedDivMod(
      "( i1 * i2 ) * ( i3 * 6 )"_, "( i1 * i2 ) * ( i3 * 3 )"_, "2"_);
  expectSimplifiedDivMod(
      "( i1 * i2 ) * ( i3 * 6 )"_, "i1 * ( i3 * 3 )"_, "i2 * 2"_);
  expectSimplifiedDivMod("( i1 + ( i1 * i3 ) ) * i2"_, "i1 * i2"_, "1 + i3"_);
  expectSimplifiedDivMod(
      "( ( i1 * i2 ) + ( i1 * i3 ) ) * ( ( i2 * i1 ) + ( i2 * i4 ) )"_,
      "i1 * i2"_,
      "( i2 + i3 ) * ( i1 + i4 )"_);
  expectSimplifiedDivMod(
      "( 3 * i2 + 6 * i3 ) * ( i2 * i1 + i2 * i4 )"_,
      "3 * i2"_,
      "( i2 + 2 * i3 ) * ( i1 + i4 )"_);
  expectSimplifiedDivMod(
      "( 3 * i2 + 6 ) * ( i2 * i1 + i2 * i4 )"_,
      "3 * i2"_,
      "( i2 + 2 ) * ( i1 + i4 )"_);
  expectSimplifiedDivMod(
      "( 6 * i2 + 3 ) * ( i2 * i1 + i2 * i4 )"_,
      "3 * i2"_,
      "( 2 * i2 + 1 ) * ( i1 + i4 )"_);
  expectSimplifiedDivMod("i1 * i2 * 3 + i2 * i1 * 6"_, "3 * i2 * i1"_, "3"_);
}

TEST_F(ExprSimplifierTest, DoubleDiv) {
  EXPECT_TRUE(isEquivalent("i0 / 2 / 3"_, "i0 / 6"_));
}

TEST_F(ExprSimplifierTest, DoubleDivRepresentableConstantProduct) {
  auto check = [](DataType dtype, int64_t left, int64_t right = 2) {
    auto x = IrBuilder::create<Val>(dtype);
    auto b = IrBuilder::create<Val>(left, dtype);
    auto c = IrBuilder::create<Val>(right, dtype);
    auto nested = IrBuilder::divExpr(IrBuilder::divExpr(x, b), c);
    auto combined =
        IrBuilder::divExpr(x, IrBuilder::create<Val>(left * right, dtype));
    EXPECT_TRUE(simplifyExpr(nested)->sameAs(combined));
  };

  check(DataType::UInt64, 2);
  check(DataType::Int32, std::numeric_limits<int32_t>::max() / 2);
  check(DataType::Int, std::numeric_limits<int64_t>::max() / 2);
  check(DataType::Int32, std::numeric_limits<int32_t>::min() / 2 + 1);
  check(DataType::Int, std::numeric_limits<int64_t>::min() / 2 + 1);
  check(DataType::Int32, std::numeric_limits<int32_t>::max() / 2, -2);
  check(DataType::Int, std::numeric_limits<int64_t>::min() / 2 + 1, -2);
}

TEST_F(ExprSimplifierTest, DoubleDivSkipsUnsafeConstantProduct) {
  auto check = [](DataType dtype, int64_t left, int64_t right = 2) {
    auto x = IrBuilder::create<Val>(dtype);
    auto b = IrBuilder::create<Val>(left, dtype);
    auto c = IrBuilder::create<Val>(right, dtype);
    auto nested = IrBuilder::divExpr(IrBuilder::divExpr(x, b), c);
    EXPECT_TRUE(simplifyExpr(nested)->sameAs(nested));
  };

  check(DataType::Int32, std::numeric_limits<int32_t>::max() / 2 + 1);
  check(DataType::Int, std::numeric_limits<int64_t>::max() / 2 + 1);
  check(DataType::Int32, std::numeric_limits<int32_t>::min() / 2 - 1);
  check(DataType::Int, std::numeric_limits<int64_t>::min() / 2 - 1);
  check(DataType::Int32, std::numeric_limits<int32_t>::min() / 2, -2);
  check(DataType::Int, std::numeric_limits<int64_t>::min() / 2, -2);
  // The decimal literal for INT32_MIN would promote the kernel division.
  check(DataType::Int32, std::numeric_limits<int32_t>::min() / 2);
  check(DataType::Int32, std::numeric_limits<int32_t>::max() / 2 + 1, -2);
  check(DataType::Index, std::numeric_limits<int32_t>::min() / 2);
  // INT64_MIN fits, but taking its absolute value during further
  // simplification would overflow.
  check(DataType::Int, std::numeric_limits<int64_t>::min() / 2);
}

TEST_F(ExprSimplifierTest, DoubleDivKeepsUnsignedDivisorBitPatterns) {
  const auto dtype = DataType::UInt64;
  auto* numerator = IrBuilder::create<Val>(dtype);
  // Codegen interprets this int64_t payload as UINT64_MAX - 1.
  auto* divisor = IrBuilder::create<Val>(-2L, dtype);
  auto* nested =
      IrBuilder::divExpr(IrBuilder::divExpr(numerator, divisor), divisor);
  EXPECT_TRUE(simplifyExpr(nested)->sameAs(nested));
}

TEST_F(ExprSimplifierTest, DoubleDivKeepsMixedSignedAndUnsignedOperands) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int);
  FusionGuard guard(&kernel);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* two = IrBuilder::create<Val>(2L, DataType::Index);
  auto* three = IrBuilder::create<Val>(3L, DataType::UInt64);
  // The outer division converts the first quotient to unsigned. Combining
  // the divisions would instead convert the original signed numerator.
  auto* nested = IrBuilder::divExpr(IrBuilder::divExpr(numerator, two), three);
  EXPECT_TRUE(simplifyExpr(nested)->sameAs(nested));
}

TEST_F(ExprSimplifierTest, DoubleDivConstantProductUsesPromotedType) {
  auto x = IrBuilder::create<Val>(DataType::Int32);
  auto b = IrBuilder::create<Val>(int64_t{1} << 30, DataType::Int32);
  auto c = IrBuilder::create<Val>(2L, DataType::Int);
  auto nested = IrBuilder::divExpr(IrBuilder::divExpr(x, b), c);
  auto combined = IrBuilder::divExpr(
      x, IrBuilder::create<Val>(int64_t{1} << 31, DataType::Int));
  EXPECT_TRUE(simplifyExpr(nested)->sameAs(combined));
}

TEST_F(ExprSimplifierTest, DoubleDivConstantProductUsesKernelIndexType) {
  for (auto dtype : {DataType::Int32, DataType::Int}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), dtype);
    FusionGuard guard(&kernel);
    auto x = IrBuilder::create<Val>(DataType::Index);
    auto b = IrBuilder::create<Val>(int64_t{1} << 30, DataType::Index);
    auto c = IrBuilder::create<Val>(2L, DataType::Index);
    auto nested = IrBuilder::divExpr(IrBuilder::divExpr(x, b), c);
    auto combined = IrBuilder::divExpr(
        x, IrBuilder::create<Val>(int64_t{1} << 31, DataType::Index));
    EXPECT_TRUE(simplifyExpr(nested)->sameAs(
        dtype == DataType::Int32 ? nested : combined));
  }
}

TEST_F(ExprSimplifierTest, SignProve) {
  auto assertProvedPositive = [](Val* x,
                                 const std::vector<Val*>& assumptions = {}) {
    auto proved =
        (simplifyExpr(IrBuilder::gtExpr(x, "0"_), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::geExpr(x, "0"_), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::ltExpr("0"_, x), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::leExpr("0"_, x), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::leExpr(x, "0"_), {}, assumptions)->value() ==
         false) &&
        (simplifyExpr(IrBuilder::ltExpr(x, "0"_), {}, assumptions)->value() ==
         false) &&
        (simplifyExpr(IrBuilder::geExpr("0"_, x), {}, assumptions)->value() ==
         false) &&
        (simplifyExpr(IrBuilder::gtExpr("0"_, x), {}, assumptions)->value() ==
         false);
    EXPECT_TRUE(proved) << "Unable to prove " << x->toInlineString() << " > 0";
  };
  auto assertProvedNonNegative = [](Val* x,
                                    const std::vector<Val*>& assumptions = {}) {
    auto proved =
        (simplifyExpr(IrBuilder::geExpr(x, "0"_), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::leExpr("0"_, x), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::ltExpr(x, "0"_), {}, assumptions)->value() ==
         false) &&
        (simplifyExpr(IrBuilder::gtExpr("0"_, x), {}, assumptions)->value() ==
         false);
    EXPECT_TRUE(proved) << "Unable to prove " << x->toInlineString() << " >= 0";
  };
  auto assertProvedNonZero = [](Val* x,
                                const std::vector<Val*>& assumptions = {}) {
    auto proved =
        (simplifyExpr(IrBuilder::neExpr(x, "0"_), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::neExpr("0"_, x), {}, assumptions)->value() ==
         true) &&
        (simplifyExpr(IrBuilder::eqExpr(x, "0"_), {}, assumptions)->value() ==
         false) &&
        (simplifyExpr(IrBuilder::eqExpr("0"_, x), {}, assumptions)->value() ==
         false);
    EXPECT_TRUE(proved) << "Unable to prove " << x->toInlineString() << " != 0";
  };

  assertProvedPositive(NamedScalar::getParallelDim(ParallelType::TIDx));
  assertProvedPositive(NamedScalar::getParallelDim(ParallelType::TIDy));
  assertProvedPositive(NamedScalar::getParallelDim(ParallelType::TIDz));
  assertProvedNonNegative(NamedScalar::getParallelDim(ParallelType::TIDx));
  assertProvedNonNegative(NamedScalar::getParallelDim(ParallelType::TIDy));
  assertProvedNonNegative(NamedScalar::getParallelDim(ParallelType::TIDz));
  assertProvedNonZero(NamedScalar::getParallelDim(ParallelType::TIDx));
  assertProvedNonZero(NamedScalar::getParallelDim(ParallelType::TIDy));
  assertProvedNonZero(NamedScalar::getParallelDim(ParallelType::TIDz));

  assertProvedNonNegative(NamedScalar::getParallelIndex(ParallelType::TIDx));
  assertProvedNonNegative(NamedScalar::getParallelIndex(ParallelType::TIDy));
  assertProvedNonNegative(NamedScalar::getParallelIndex(ParallelType::TIDz));

  assertProvedPositive("1"_);
  assertProvedPositive("2"_);
  assertProvedNonNegative("1"_);
  assertProvedNonNegative("2"_);
  assertProvedNonZero("1"_);
  assertProvedNonZero("2"_);

  assertProvedNonNegative(
      "T123.logical_size[3]"_, {"T123.logical_size[3] >= 0"_});
  assertProvedNonNegative(
      "T123.alloc_stride[3]"_, {"T123.alloc_stride[3] >= 0"_});

  std::vector<Val*> assumptions{
      "i1 < 2 && i1 >= 0"_,
      "i2 < 2 && i2 >= 0"_,
      "i3 < 2 && i3 >= 0"_,
      "i4 < 2 && i4 >= 0"_,
  };

  assertProvedNonNegative("i1"_, assumptions);
  assertProvedNonNegative("i2"_, assumptions);
  assertProvedNonNegative("i3"_, assumptions);
  assertProvedNonNegative("i4"_, assumptions);
  assertProvedNonNegative("i1 + i2"_, assumptions);
  assertProvedNonNegative("i1 + ( i2 + i3 )"_, assumptions);
  assertProvedNonNegative("( i1 + i4 ) * ( i2 + i3 )"_, assumptions);
  assertProvedNonNegative("( i1 + 2 ) * ( i2 + i3 )"_, assumptions);

  assertProvedPositive("( i1 + 2 ) + ( i2 + i3 )"_, assumptions);
  assertProvedNonZero("( i1 + 2 ) + ( i2 + i3 )"_, assumptions);

  assertProvedNonNegative(
      "( i4 + 1 ) / ( ( i1 + 2 ) + ( i2 + i3 ) )"_, assumptions);
  assertProvedNonNegative(
      "( i4 + 1 ) % ( ( i1 + 2 ) + ( i2 + i3 ) )"_, assumptions);
}

TEST_F(ExprSimplifierTest, PredicateProve) {
  std::vector<Val*> assumptions{"i1 < 5 && i2 <= 5 && i3 > 5 && i4 >= 5"_};
  EXPECT_EQ(simplifyExpr("i1 < 5"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("i1 <= 5"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("5 > i1"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("5 >= i1"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("i2 <= 5"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("5 >= i2"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("i3 > 5"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("i3 >= 5"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("5 < i3"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("5 <= i3"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("i4 >= 5"_, {}, assumptions)->value(), true);
  EXPECT_EQ(simplifyExpr("5 <= i4"_, {}, assumptions)->value(), true);
}

TEST_F(ExprSimplifierTest, EquivalenceSimplification) {
  auto assertProvedEquiv = [](Val* x, Val* y) {
    auto proved = (simplifyExpr(IrBuilder::eqExpr(x, y))->value() == true) &&
        (simplifyExpr(IrBuilder::neExpr(x, y))->value() == false);
    EXPECT_TRUE(proved) << "Unable to prove " << x->toInlineString()
                        << " == " << y->toInlineString();
  };

  assertProvedEquiv("i"_, "i"_);
  assertProvedEquiv("i1 * i2"_, "i2 * i1"_);
  assertProvedEquiv("( i1 * i3 ) % i2"_, "( i3 * i1 ) % i2"_);
}

TEST_F(ExprSimplifierTest, CancelDivMod) {
  expectSimplifiedDiv(
      "6 * ( i1 * i3 )"_, "15 * ( i1 * i2 )"_, "( 2 * i3 ) / ( 5 * i2 )"_);
  expectSimplifiedMod(
      "6 * ( i1 * i3 )"_,
      "15 * ( i1 * i2 )"_,
      "( ( 2 * i3 ) % ( 5 * i2 ) ) * ( 3 * i1 )"_);
  expectSimplifiedDiv("( 3 * i1 )"_, "15 * ( i1 * i2 )"_, "1 / ( 5 * i2 )"_);
  expectSimplifiedMod(
      "( 3 * i1 )"_, "15 * ( i1 * i2 )"_, "( 1 % ( 5 * i2 ) ) * ( 3 * i1 )"_);
}

TEST_F(ExprSimplifierTest, DistributeDivisibleDivMod) {
  std::vector<Val*> assumptions{"i1 >= 0 && i2 >= 0 && i3 >= 0"_};

  expectSimplifiedDiv("i1 * i2 + i3"_, "i1"_, "i2 + i3 / i1"_, assumptions);
  expectSimplifiedMod("i1 * i2 + i3"_, "i1"_, "i3 % i1"_, assumptions);
}

TEST_F(ExprSimplifierTest, DistributeGcdRemainderDivMod) {
  expectSimplifiedDiv("i1 * 3 + 2"_, "6"_, "i1 / 2"_, {"i1 >= 0"_});
  expectSimplifiedMod("i1 * 3 + 2"_, "6"_, "( i1 % 2 ) * 3 + 2"_, {"i1 >= 0"_});
  expectSimplifiedDiv(
      "i1 * 4 + 3"_,
      "32 * T0.logical_size[0]"_,
      "i1 / ( 8 * T0.logical_size[0] )"_,
      {"i1 >= 0"_, "T0.logical_size[0] > 0"_});
  expectSimplifiedMod(
      "i1 * 4 + 3"_,
      "32 * T0.logical_size[0]"_,
      "( i1 % ( 8 * T0.logical_size[0] ) ) * 4 + 3"_,
      {"i1 >= 0"_, "T0.logical_size[0] > 0"_});
  expectSimplifiedDiv(
      "( ( ( blockIdx.x * 128 + threadIdx.x ) % ( T0.logical_size[3] * 24 ) ) * 4 ) + 3"_,
      "32 * T0.logical_size[3]"_,
      "( ( blockIdx.x * 128 + threadIdx.x ) % ( T0.logical_size[3] * 24 ) ) / ( 8 * T0.logical_size[3] )"_,
      {"T0.logical_size[3] > 0"_});
}

TEST_F(ExprSimplifierTest, DistributeMul) {
  EXPECT_TRUE(isEquivalent("i1 * ( i2 + i3 )"_, "( i1 * i2 ) + ( i1 * i3 )"_));
  EXPECT_TRUE(isEquivalent(
      "i1 * ( i2 + i3 + i4 )"_, "( i1 * i2 ) + ( i1 * i3 ) + ( i1 * i4 )"_));
}

TEST_F(ExprSimplifierTest, Compare) {
  auto simplify = [](Val* x, Val* assumption) {
    return simplifyExpr(x, {}, {assumption})->value();
  };

  EXPECT_TRUE(simplify("i1 <= i1"_, "i1 < i2"_).as<bool>());

  EXPECT_TRUE(simplify("i1 < i3"_, "i1 < i2 && i2 < i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 < i3"_, "i1 < i2 && i2 <= i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 < i3"_, "i1 <= i2 && i2 < i3"_).as<bool>());
  EXPECT_FALSE(simplify("i1 < i3"_, "i1 <= i2 && i2 <= i3"_).hasValue());

  EXPECT_TRUE(simplify("i1 > i3"_, "i1 > i2 && i2 > i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 > i3"_, "i1 > i2 && i2 >= i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 > i3"_, "i1 >= i2 && i2 > i3"_).as<bool>());
  EXPECT_FALSE(simplify("i1 > i3"_, "i1 >= i2 && i2 >= i3"_).hasValue());

  EXPECT_TRUE(simplify("i1 <= i3"_, "i1 < i2 && i2 < i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 <= i3"_, "i1 < i2 && i2 <= i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 <= i3"_, "i1 <= i2 && i2 < i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 <= i3"_, "i1 <= i2 && i2 <= i3"_).as<bool>());

  EXPECT_TRUE(simplify("i1 >= i3"_, "i1 > i2 && i2 > i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 >= i3"_, "i1 > i2 && i2 >= i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 >= i3"_, "i1 >= i2 && i2 > i3"_).as<bool>());
  EXPECT_TRUE(simplify("i1 >= i3"_, "i1 >= i2 && i2 >= i3"_).as<bool>());

  EXPECT_TRUE(
      simplify(
          "i1 < 3"_,
          "i1 < i2 && i2 <= i3 && i3 < i4 && i4 <= i5 && i5 <= i6 && i6 < i7 && i7 <= i8 && i8 <= 2"_)
          .as<bool>());

  EXPECT_TRUE(simplify("i1 <= i1 * i2"_, "i1 >= 0 && i2 > 0"_).as<bool>());
  EXPECT_TRUE(simplify("i1 >= i1 * i2"_, "i1 <= 0 && i2 > 0"_).as<bool>());
  EXPECT_TRUE(simplify("d1 <= d1 * d2"_, "d1 >= 0.0 && d2 >= 1.0"_).as<bool>());
  EXPECT_TRUE(simplify("d1 >= d1 * d2"_, "d1 <= 0.0 && d2 >= 1.0"_).as<bool>());
  EXPECT_TRUE(
      simplifyExpr(
          "ceilDiv( T0.logical_size[0] , 128 ) * 4 >= ceilDiv( T0.logical_size[0] , 128 )"_,
          {},
          {"T0.logical_size[0] >= 0"_})
          ->isTrue());

  EXPECT_TRUE(
      simplify("ceilDiv( i1 , i2 ) > 0"_, "i1 > 0 && i2 > 0"_).as<bool>());
  EXPECT_TRUE(
      simplify("ceilDiv( i1 , i2 ) >= 1"_, "i1 > 0 && i2 > 0"_).as<bool>());

  EXPECT_TRUE(simplify(
                  "blockIdx.x < ceilDiv( T0.logical_size[0] , 128 ) * 4"_,
                  "blockIdx.x < ceilDiv( T0.logical_size[0] , 128 ) * 4"_)
                  .as<bool>());

  EXPECT_TRUE(simplify("i1 % i2 < i2"_, "i2 >= 0"_).as<bool>());

  EXPECT_TRUE(simplifyExpr("T0.logical_size[0] - 1 < T0.logical_size[0]"_)
                  ->value()
                  .as<bool>());
  EXPECT_TRUE(
      simplifyExpr(
          "T0.logical_size[0] + 1 + 2 + 3 < T0.logical_size[0] + 1 + 2 + 3 + 4"_)
          ->value()
          .as<bool>());
  // Two terms of the LHS are both the same as the single RHS term,
  // but the removal should be done only for one of them. If doubly
  // removed, the predicate would be false
  EXPECT_TRUE(simplify("i1 + i1 > i1"_, "i1 > 0"_).as<bool>());
  EXPECT_TRUE(simplify("i1 < i1 + i1"_, "i1 > 0"_).as<bool>());
  EXPECT_TRUE(simplify("i1 + i1 < i1 + i1 + i1"_, "i1 > 0"_).as<bool>());
}

TEST_F(ExprSimplifierTest, FundamentalDivisionWithRemainderProperty) {
  EXPECT_TRUE(isEquivalent(
      "i1 / T1.logical_size[0] * T1.logical_size[0] + i1 % T1.logical_size[0]"_,
      "i1"_));
  EXPECT_TRUE(isEquivalent(
      "( i2 + i1 / T1.logical_size[0] * T1.logical_size[0] ) + i1 % T1.logical_size[0]"_,
      "i1 + i2"_));
  EXPECT_TRUE(isEquivalent(
      "( i1 / T1.logical_size[0] ) * ( T1.logical_size[0] * T1.logical_size[1] ) + T1.logical_size[1] * ( i1 % T1.logical_size[0] )"_,
      "i1 * T1.logical_size[1]"_));
  EXPECT_TRUE(isEquivalent(
      "i2 + ( i1 / T1.logical_size[0] ) * ( T1.logical_size[0] * T1.logical_size[1] ) + T1.logical_size[1] * ( i1 % T1.logical_size[0] )"_,
      "i1 * T1.logical_size[1] + i2"_));
}

TEST_F(ExprSimplifierTest, ReducePredicateRegisterUsage) {
  auto a = IrBuilder::create<NamedScalar>("a", DataType::Int);
  auto b = IrBuilder::create<NamedScalar>("b", DataType::Int);
  auto u1 = IrBuilder::create<NamedScalar>("u1", DataType::Int);
  auto u2 = IrBuilder::create<NamedScalar>("u2", DataType::Int);
  auto tidx = NamedScalar::getParallelIndex(ParallelType::TIDx);
  auto zero = "0"_;
  auto five = IrBuilder::create<Val>(5L);
  auto neg_five = IrBuilder::create<Val>(-5L);

  auto unroll_gp1 = mul(tidx, u1);
  auto unroll_uniform1 = mul(a, u1);
  auto unroll_imm1 = mul(five, u1);
  auto unroll_gp2 = mul(tidx, u2);
  auto unroll_uniform2 = mul(a, u2);
  auto unroll_imm2 = mul(five, u2);

  std::list<VarInfo> variables{VarInfo{u1, true}, VarInfo{u2, true}};

  // unroll + other == unroll + other
  {
    // can not save
    auto v1 = eq(add(b, unroll_gp1), add(five, unroll_gp2));
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(add(b, unroll_uniform1), add(five, unroll_uniform2));
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));

    // save general purpose register
    auto v3 = eq(add(unroll_uniform1, tidx), add(unroll_uniform2, five));
    auto v3_simplified =
        eq(add(tidx, neg_five), add(neg(unroll_uniform1), unroll_uniform2));
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3_simplified));
    auto v4 = eq(add(unroll_imm1, tidx), add(unroll_imm2, five));
    auto v4_simplified =
        eq(add(tidx, neg_five), add(neg(unroll_imm1), unroll_imm2));
    EXPECT_TRUE(simplifyExpr(v4, variables)->sameAs(v4_simplified));

    // unroll + other == unroll + other, save uniform register
    auto v5 = eq(add(unroll_imm1, a), add(unroll_imm2, five));
    auto v5_simplify = eq(add(a, neg_five), add(neg(unroll_imm1), unroll_imm2));
    EXPECT_TRUE(simplifyExpr(v5, variables)->sameAs(v5_simplify));
  }

  // unroll + other == unroll
  {
    // can not save
    auto v1 = eq(add(b, unroll_gp1), unroll_gp2);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(add(b, unroll_uniform1), unroll_uniform2);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));

    // save general purpose register
    auto v3 = eq(add(unroll_uniform1, tidx), unroll_uniform2);
    auto v3_simplified = eq(tidx, add(neg(unroll_uniform1), unroll_uniform2));
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3_simplified));
    auto v4 = eq(add(unroll_imm1, tidx), unroll_imm2);
    auto v4_simplified = eq(tidx, add(neg(unroll_imm1), unroll_imm2));
    EXPECT_TRUE(simplifyExpr(v4, variables)->sameAs(v4_simplified));

    // unroll + other == unroll + other, save uniform register
    auto v5 = eq(add(unroll_imm1, a), unroll_imm2);
    auto v5_simplify = eq(a, add(neg(unroll_imm1), unroll_imm2));
    EXPECT_TRUE(simplifyExpr(v5, variables)->sameAs(v5_simplify));
  }

  // unroll + other == other
  {
    // can not save
    auto v1 = eq(add(b, unroll_gp1), five);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(add(b, unroll_uniform1), five);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));

    // save general purpose register
    auto v3 = eq(add(unroll_uniform1, tidx), five);
    auto v3_simplified = eq(add(tidx, neg_five), neg(unroll_uniform1));
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3_simplified));
    auto v4 = eq(add(unroll_imm1, tidx), five);
    auto v4_simplified = eq(add(tidx, neg_five), neg(unroll_imm1));
    EXPECT_TRUE(simplifyExpr(v4, variables)->sameAs(v4_simplified));

    // unroll + other == unroll + other, save uniform register
    auto v5 = eq(add(unroll_imm1, a), five);
    auto v5_simplify = eq(add(a, neg_five), neg(unroll_imm1));
    EXPECT_TRUE(simplifyExpr(v5, variables)->sameAs(v5_simplify));
  }

  // unroll + other == 0
  {
    // can not save
    auto v1 = eq(add(b, unroll_gp1), zero);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(add(b, unroll_uniform1), zero);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));

    // save general purpose register
    auto v3 = eq(add(unroll_uniform1, tidx), zero);
    auto v3_simplified = eq(tidx, neg(unroll_uniform1));
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3_simplified));
    auto v4 = eq(add(unroll_imm1, tidx), zero);
    auto v4_simplified = eq(tidx, neg(unroll_imm1));
    EXPECT_TRUE(simplifyExpr(v4, variables)->sameAs(v4_simplified));

    // unroll + other == unroll + other, save uniform register
    auto v5 = eq(add(unroll_imm1, a), zero);
    auto v5_simplify = eq(a, neg(unroll_imm1));
    EXPECT_TRUE(simplifyExpr(v5, variables)->sameAs(v5_simplify));
  }

  // unroll == other
  {
    auto v1 = eq(unroll_gp1, five);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(unroll_uniform1, five);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));
    auto v3 = eq(unroll_imm1, five);
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3));
  }

  // other == unroll
  {
    auto v1 = eq(five, unroll_gp1);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(five, unroll_uniform1);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));
    auto v3 = eq(five, unroll_imm1);
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3));
  }

  // other == other
  {
    auto v1 = eq(five, tidx);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(five, a);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));
  }

  // unroll == unroll
  {
    auto v1 = eq(unroll_gp2, unroll_gp1);
    EXPECT_TRUE(simplifyExpr(v1, variables)->sameAs(v1));
    auto v2 = eq(unroll_gp2, unroll_uniform1);
    EXPECT_TRUE(simplifyExpr(v2, variables)->sameAs(v2));
    auto v3 = eq(unroll_gp2, unroll_imm1);
    EXPECT_TRUE(simplifyExpr(v3, variables)->sameAs(v3));
    auto v4 = eq(unroll_uniform2, unroll_gp1);
    EXPECT_TRUE(simplifyExpr(v4, variables)->sameAs(v4));
    auto v5 = eq(unroll_uniform2, unroll_uniform1);
    EXPECT_TRUE(simplifyExpr(v5, variables)->sameAs(v5));
    auto v6 = eq(unroll_uniform2, unroll_imm1);
    EXPECT_TRUE(simplifyExpr(v6, variables)->sameAs(v6));
    auto v7 = eq(unroll_imm2, unroll_gp1);
    EXPECT_TRUE(simplifyExpr(v7, variables)->sameAs(v7));
    auto v8 = eq(unroll_imm2, unroll_uniform1);
    EXPECT_TRUE(simplifyExpr(v8, variables)->sameAs(v8));
    auto v9 = eq(unroll_imm2, unroll_imm1);
    EXPECT_TRUE(simplifyExpr(v9, variables)->sameAs(v9));
  }
}

TEST_F(ExprSimplifierTest, MinMax) {
  auto simplify = [](Val* x, Val* assumption) {
    return simplifyExpr(x, {}, {assumption});
  };

  auto expr =
      "max( max( ceilDiv( T0.logical_size[0] , 128 ) * 4 , ceilDiv( T0.logical_size[0] , 128 ) ) , 4 )"_;
  EXPECT_TRUE(simplify(expr, "T0.logical_size[0] > 0"_)
                  ->sameAs("ceilDiv( T0.logical_size[0] , 128 ) * 4"_));
}

TEST_F(ExprSimplifierTest, ScalarEqualityAssumptions) {
  auto* x = IrBuilder::create<NamedScalar>("equality_x", DataType::Int);
  auto* x_copy = IrBuilder::create<NamedScalar>("equality_x", DataType::Int);
  auto* y = IrBuilder::create<Val>(DataType::Int);
  auto* z = IrBuilder::create<Val>(DataType::Int);
  auto* seven = IrBuilder::create<Val>(7L);
  auto* eight = IrBuilder::create<Val>(8L);
  ASSERT_NE(x, x_copy);
  ASSERT_TRUE(x->sameAs(x_copy));

  const std::vector<Val*> assumptions = {
      IrBuilder::logicalAndExpr(
          IrBuilder::eqExpr(x, y), IrBuilder::eqExpr(y, z)),
      IrBuilder::eqExpr(z, seven)};
  EXPECT_TRUE(
      simplifyExpr(IrBuilder::eqExpr(x_copy, z), {}, assumptions)->isTrue());
  EXPECT_TRUE(
      simplifyExpr(IrBuilder::neExpr(x_copy, z), {}, assumptions)->isFalse());
  EXPECT_TRUE(
      simplifyExpr(IrBuilder::leExpr(x_copy, z), {}, assumptions)->isTrue());
  EXPECT_TRUE(
      simplifyExpr(IrBuilder::ltExpr(x_copy, z), {}, assumptions)->isFalse());
  EXPECT_TRUE(simplifyExpr(IrBuilder::ltExpr(x_copy, eight), {}, assumptions)
                  ->isTrue());
}

TEST_F(ExprSimplifierTest, ScalarEqualityBoundsPreserveProductOperands) {
  auto* numerator = IrBuilder::create<Val>(DataType::Int);
  auto* divisor = IrBuilder::create<Val>(DataType::Int);
  auto* equivalent = IrBuilder::create<Val>(DataType::Int);
  auto* alias_bound = IrBuilder::create<Val>(DataType::Int);
  auto* threshold = IrBuilder::create<Val>(3L);
  auto* zero = IrBuilder::create<Val>(0L);
  auto* one = IrBuilder::create<Val>(1L);
  auto* eight = IrBuilder::create<Val>(8L);
  auto* capped = IrBuilder::minExpr(alias_bound, eight);
  auto* comparison =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), threshold);
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, zero),
      IrBuilder::geExpr(equivalent, one),
      IrBuilder::eqExpr(divisor, equivalent),
      IrBuilder::eqExpr(equivalent, capped)};
  auto* result = simplifyExpr(comparison, {}, assumptions)->definition();
  auto* less_than = dynamic_cast<BinaryOp*>(result);
  ASSERT_NE(less_than, nullptr);
  EXPECT_EQ(less_than->getBinaryOpType(), BinaryOpType::LT);
  EXPECT_TRUE(less_than->lhs()->sameAs(numerator));
  auto* product = dynamic_cast<BinaryOp*>(less_than->rhs()->definition());
  ASSERT_NE(product, nullptr);
  EXPECT_EQ(product->getBinaryOpType(), BinaryOpType::Mul);
  EXPECT_TRUE(
      product->lhs()->sameAs(divisor) || product->rhs()->sameAs(divisor));
}

TEST_F(ExprSimplifierTest, ScalarEqualityMatchesIntegerFactors) {
  auto* other = IrBuilder::create<Val>(DataType::Int);
  auto* factor = IrBuilder::create<Val>(DataType::Int);
  auto* denominator = IrBuilder::create<Val>(DataType::Int);
  auto* product = IrBuilder::mulExpr(other, factor);
  const std::vector<Val*> assumptions = {
      IrBuilder::eqExpr(factor, denominator),
      IrBuilder::gtExpr(denominator, IrBuilder::create<Val>(0L))};
  EXPECT_TRUE(
      simplifyExpr(
          IrBuilder::divExpr(product, denominator), {}, assumptions, true)
          ->sameAs(other));
  EXPECT_TRUE(
      simplifyExpr(
          IrBuilder::modExpr(product, denominator), {}, assumptions, true)
          ->isZeroInt());
}

TEST_F(ExprSimplifierTest, ScalarEqualityRejectsIncompatibleDomains) {
  auto* index = IrBuilder::create<Val>(DataType::Int32);
  for (const auto& dtype : {DataType::Int, DataType::Double}) {
    auto* other = IrBuilder::create<Val>(dtype);
    auto* equality = IrBuilder::eqExpr(index, other);
    EXPECT_TRUE(simplifyExpr(equality, {}, {equality})->sameAs(equality));
  }
}

TEST_F(ExprSimplifierTest, ScalarEqualityKeepsLogicalAndPackedBoundsSeparate) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* threshold = "T0.logical_size[0]"_;
  auto* alias = IrBuilder::create<Val>(DataType::Index);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* three = IrBuilder::create<Val>(3L, DataType::Index);
  auto* ten = IrBuilder::create<Val>(10L, DataType::Index);
  auto* minus_ten = IrBuilder::create<Val>(-10L, DataType::Index);
  auto* equality = IrBuilder::eqExpr(threshold, alias);
  kernel.assumePositive(declareTestInputConversion(kernel, threshold));
  EXPECT_TRUE(simplifyExpr(equality, {}, {equality})->sameAs(equality));
  EXPECT_NO_THROW(simplifyExpr(
      alias, {}, {IrBuilder::leExpr(threshold, kernel.zeroVal())}));

  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, three), threshold);
  std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, kernel.zeroVal())};
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));

  assumptions.push_back(IrBuilder::leExpr(threshold, ten));
  assumptions.push_back(IrBuilder::geExpr(threshold, minus_ten));
  auto* simplified = simplifyExpr(predicate, {}, assumptions);
  auto* comparison = dynamic_cast<BinaryOp*>(simplified->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
  EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
}

TEST(ExprSimplifierCpuTest, PredicateDivToMulUsesExplicitInputConversion) {
  constexpr int64_t safe_upper = std::numeric_limits<int32_t>::max() / 2;
  for (auto dtype : {DataType::Int32, DataType::Index}) {
    for (int64_t upper : {int64_t{0}, safe_upper, safe_upper + 1}) {
      SCOPED_TRACE(upper);
      Fusion fusion;
      kir::Kernel kernel(&fusion, DataType::Int32);
      FusionGuard guard(&kernel);
      auto* divisor = IrBuilder::create<Val>(dtype);
      auto* source = declareTestInputConversion(kernel, divisor);
      auto* numerator = IrBuilder::create<Val>(dtype);
      auto* two = IrBuilder::create<Val>(2L, dtype);
      kernel.assume(IrBuilder::geExpr(source, IrBuilder::create<Val>(1L)));
      if (upper != 0) {
        kernel.assume(IrBuilder::leExpr(source, IrBuilder::create<Val>(upper)));
      }

      auto* predicate =
          IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), two);
      const std::vector<Val*> assumptions = {
          IrBuilder::geExpr(numerator, kernel.zeroVal(dtype))};
      auto* simplified = simplifyExpr(predicate, {}, assumptions, true);
      if (upper == safe_upper) {
        auto* expected =
            IrBuilder::ltExpr(numerator, IrBuilder::mulExpr(two, divisor));
        EXPECT_TRUE(
            simplified->sameAs(simplifyExpr(expected, {}, assumptions, true)));
      } else {
        EXPECT_TRUE(simplified->sameAs(predicate));
      }
    }
  }
}

TEST(ExprSimplifierCpuTest, PredicateDivToMulKeepsPossibleZeroAfterConversion) {
  Fusion fusion;
  kir::Kernel kernel(&fusion, DataType::Int32);
  FusionGuard guard(&kernel);
  auto* divisor = IrBuilder::create<Val>(DataType::Int32);
  auto* source = declareTestInputConversion(kernel, divisor);
  auto* numerator = IrBuilder::create<Val>(DataType::Int32);
  auto* zero = kernel.zeroVal(DataType::Int32);
  auto* three = IrBuilder::create<Val>(3L, DataType::Int32);
  auto* sixty_four = IrBuilder::create<Val>(64L, DataType::Int32);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), three);
  kernel.assume(IrBuilder::geExpr(source, IrBuilder::create<Val>(1L)));

  // A positive source such as 2^32 can narrow to zero. The emitted
  // interval bounds the product but does not rule out division by zero.
  std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, zero),
      IrBuilder::geExpr(divisor, zero),
      IrBuilder::leExpr(divisor, sixty_four)};
  EXPECT_TRUE(
      simplifyExpr(predicate, {}, assumptions, true)->sameAs(predicate));

  assumptions.push_back(IrBuilder::gtExpr(divisor, zero));
  auto* expected =
      IrBuilder::ltExpr(numerator, IrBuilder::mulExpr(three, divisor));
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions, true)
                  ->sameAs(simplifyExpr(expected, {}, assumptions, true)));
}

TEST_F(ExprSimplifierTest, PredicateDivToMul) {
  auto predicate = "i1 / T0.logical_size[0] < i2"_;
  EXPECT_TRUE(simplifyExpr(
                  predicate,
                  {},
                  {"i1 >= 0"_,
                   "T0.logical_size[0] >= 0"_,
                   "T0.logical_size[0] <= 64"_,
                   "i2 >= -64"_,
                   "i2 <= 64"_})
                  ->sameAs("i1 < ( i2 * T0.logical_size[0] )"_));
  EXPECT_TRUE(simplifyExpr(predicate, {}, {"i1 >= 0"_})->sameAs(predicate));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulWithOneConstantFactor) {
  auto predicate = "i1 / 2 < i2"_;
  EXPECT_TRUE(
      simplifyExpr(predicate, {}, {"i1 >= 0"_, "i2 >= -64"_, "i2 < 65"_})
          ->sameAs("i1 < ( i2 * 2 )"_));
  EXPECT_TRUE(
      simplifyExpr(predicate, {}, {"i1 >= 0"_, "i2 < 65"_})->sameAs(predicate));
  EXPECT_TRUE(
      simplifyExpr("i1 / i2 < 2"_, {}, {"i1 >= 0"_, "1 <= i2"_, "i2 <= 64"_})
          ->sameAs("i1 < ( 2 * i2 )"_));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulKeepsGroupedFactor) {
  auto sum = "i1 / 2 < ( i2 + i3 )"_;
  EXPECT_TRUE(simplifyExpr(sum, {}, {"i1 >= 0"_})->sameAs(sum));
  auto product = "i1 / 2 < ( i2 * i3 )"_;
  EXPECT_TRUE(simplifyExpr(product, {}, {"i1 >= 0"_})->sameAs(product));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulUsesOrderedProductAssumption) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int);
  FusionGuard guard(&kernel);
  auto* index = IrBuilder::create<Val>(DataType::Index);
  auto* divisor = IrBuilder::create<Val>(DataType::Index);
  auto* first = IrBuilder::create<Val>(DataType::Index);
  auto* second = IrBuilder::create<Val>(DataType::Index);
  auto* threshold = IrBuilder::mulExpr(first, second);
  auto* product = IrBuilder::mulExpr(threshold, divisor);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(index, divisor), threshold);
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(index, kernel.zeroVal()),
      IrBuilder::gtExpr(divisor, kernel.zeroVal()),
      IrBuilder::ltExpr(index, product),
      IrBuilder::leExpr(kernel.zeroVal(), product),
      IrBuilder::leExpr(product, IrBuilder::create<Val>(100L))};
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->isTrue());
}

TEST_F(ExprSimplifierTest, PredicateProductRequiresStaticBound) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int);
  FusionGuard guard(&kernel);
  auto* index = IrBuilder::create<Val>(DataType::Index);
  auto* first = IrBuilder::create<Val>(DataType::Index);
  auto* second = IrBuilder::create<Val>(DataType::Index);
  auto* block = NamedScalar::getParallelIndex(ParallelType::BIDx);
  auto* extent = IrBuilder::mulExpr(first, second);
  auto* predicate = IrBuilder::ltExpr(IrBuilder::divExpr(index, first), second);
  std::vector<Val*> assumptions = {
      IrBuilder::geExpr(index, kernel.zeroVal()),
      IrBuilder::gtExpr(first, kernel.zeroVal()),
      IrBuilder::ltExpr(block, extent)};
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));

  assumptions.push_back(IrBuilder::leExpr(first, IrBuilder::create<Val>(10L)));
  assumptions.push_back(IrBuilder::leExpr(second, IrBuilder::create<Val>(10L)));
  assumptions.push_back(IrBuilder::geExpr(second, kernel.zeroVal()));
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)
                  ->sameAs(IrBuilder::ltExpr(
                      index, IrBuilder::mulExpr(second, first))));
}

TEST_F(ExprSimplifierTest, PredicateProductUsesOrdinaryProductBounds) {
  auto* index = IrBuilder::create<Val>(DataType::Int);
  auto* first = IrBuilder::create<Val>(DataType::Int);
  auto* second = IrBuilder::create<Val>(DataType::Int);
  auto* outer = IrBuilder::create<Val>(DataType::Int);
  auto* limit = IrBuilder::create<Val>(100L);
  auto* four = IrBuilder::create<Val>(4L, DataType::Int);
  auto* threshold = IrBuilder::ceilDivExpr(second, four);
  auto* volume = IrBuilder::mulExpr(IrBuilder::mulExpr(first, second), outer);

  auto* zero = FusionGuard::getCurFusion()->zeroVal();
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(index, first), threshold);
  std::vector<Val*> assumptions = {
      IrBuilder::geExpr(index, zero),
      IrBuilder::gtExpr(first, zero),
      IrBuilder::geExpr(second, zero),
      IrBuilder::geExpr(outer, zero),
      IrBuilder::leExpr(volume, limit)};
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));

  assumptions.push_back(IrBuilder::gtExpr(outer, zero));
  auto* result = simplifyExpr(predicate, {}, assumptions);
  EXPECT_TRUE(result->definition()->as<BinaryOp>()->lhs()->sameAs(index));

  auto* grouped = IrBuilder::ltExpr(
      IrBuilder::divExpr(index, first), IrBuilder::mulExpr(second, outer));
  EXPECT_TRUE(simplifyExpr(grouped, {}, assumptions)->sameAs(grouped));
  assumptions.push_back(IrBuilder::gtExpr(second, zero));
  result = simplifyExpr(grouped, {}, assumptions);
  EXPECT_TRUE(result->definition()->as<BinaryOp>()->lhs()->sameAs(index));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulUsesOutputShapeVolume) {
  EnableOptionsGuard enable_options;
  EnableOptionsGuard::getCurOptions().set(EnableOption::HostIrJit);

  Fusion fusion;
  FusionGuard fusion_guard(&fusion);
  auto* first = makeContigConcreteTensor({-1, 1});
  auto* second = makeContigTensor(1);
  fusion.addInput(first);
  fusion.addInput(second);
  auto* output = add(first, second);
  fusion.addOutput(output);
  auto allocation = output->getLogicalDomain();
  std::ranges::reverse(allocation);
  output->setAllocationDomain(allocation, true);

  GpuLower lowered(&fusion, {.index_type = PrimDataType::Int});
  auto* kernel = lowered.kernel();
  FusionGuard kernel_guard(kernel);
  const auto logical_extent = [&](size_t input) {
    return kernel->inputs()
        .at(input)
        ->as<TensorView>()
        ->getLogicalDomain()
        .at(0)
        ->extent();
  };
  auto* divisor = logical_extent(0);
  auto* threshold = logical_extent(1);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), threshold);
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, kernel->zeroVal()),
      IrBuilder::gtExpr(divisor, kernel->zeroVal()),
      IrBuilder::gtExpr(threshold, kernel->zeroVal())};

  auto* simplified = simplifyExpr(predicate, {}, assumptions);
  auto* comparison = simplified->definition()->as<BinaryOp>();
  EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
  EXPECT_EQ(
      comparison->rhs()->definition()->as<BinaryOp>()->getBinaryOpType(),
      BinaryOpType::Mul);

  EXPECT_TRUE(lowered.validations().empty());
}

TEST_F(ExprSimplifierTest, PredicateDivToMulBoundsClampedPackedDivisor) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* three = IrBuilder::create<Val>(3L, DataType::Index);
  auto* upper = IrBuilder::create<Val>(64L, DataType::Index);
  auto* packed = "T0.logical_size[1]"_;
  auto* divisor =
      IrBuilder::maxExpr(IrBuilder::minExpr(packed, upper), kernel.oneVal());
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), three);
  auto* expected =
      IrBuilder::ltExpr(numerator, IrBuilder::mulExpr(three, divisor));
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, kernel.zeroVal())};
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)
                  ->sameAs(simplifyExpr(expected, {}, assumptions)));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulChecksCeilDivProductBound) {
  for (auto dtype : {DataType::Int32, DataType::Int}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), dtype);
    FusionGuard guard(&kernel);
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* extent = IrBuilder::create<Val>(DataType::Index);
    auto* one = IrBuilder::create<Val>(1L, DataType::Index);
    auto* two = IrBuilder::create<Val>(2L, DataType::Index);
    auto* divisor =
        IrBuilder::maxExpr(IrBuilder::ceilDivExpr(extent, two), one);
    auto* predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), two);
    auto* expected =
        IrBuilder::ltExpr(numerator, IrBuilder::mulExpr(two, divisor));

    const int64_t max = dtype == DataType::Int32
        ? std::numeric_limits<int32_t>::max()
        : std::numeric_limits<int64_t>::max();
    std::vector<Val*> assumptions = {
        IrBuilder::geExpr(numerator, kernel.zeroVal()),
        IrBuilder::leExpr(extent, IrBuilder::create<Val>(max - 1))};
    EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)
                    ->sameAs(simplifyExpr(expected, {}, assumptions)));

    assumptions.back() = IrBuilder::leExpr(extent, IrBuilder::create<Val>(max));
    EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));
  }
}

TEST_F(
    ExprSimplifierTest,
    PredicateDivToMulWithPositiveThresholdAndPackedDivisor) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* packed = "T0.logical_size[1]"_;
  auto* four = IrBuilder::create<Val>(4L, DataType::Index);
  auto* three = IrBuilder::create<Val>(3L, DataType::Index);
  auto* divisor = IrBuilder::ceilDivExpr(packed, four);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), three);
  kernel.assumePositive(declareTestInputConversion(kernel, packed));

  auto* simplified = simplifyExpr(predicate);
  const auto expression = simplified->toInlineString();
  EXPECT_EQ(expression.find(" / "), std::string::npos);
  EXPECT_EQ(expression.find("__to_int64"), std::string::npos);
  EXPECT_TRUE(simplifyExpr(predicate, {}, {}, /*preserve_error=*/true)
                  ->sameAs(predicate));

  auto* literal_predicate = IrBuilder::ltExpr(
      IrBuilder::divExpr(IrBuilder::create<Val>(1L, DataType::Index), divisor),
      three);
  auto* literal_simplified = simplifyExpr(literal_predicate);

  constexpr int64_t min = std::numeric_limits<int32_t>::min();
  constexpr int64_t max = std::numeric_limits<int32_t>::max();
  // Use negative inputs for which the existing evaluator reaches the
  // mathematical ceiling, so each sample hits the stated product boundary.
  for (int64_t size : {min + 1, -11L, 9L, max - 4}) {
    const auto product = 3 * (size / 4 + (size % 4 > 0));
    ExpressionEvaluator literal_evaluator;
    literal_evaluator.bind(packed, size);
    EXPECT_EQ(
        literal_evaluator.evaluate(literal_predicate).as<bool>(),
        literal_evaluator.evaluate(literal_simplified).as<bool>())
        << size;
    for (int64_t index : {min, product - 1, product, product + 1, max}) {
      ExpressionEvaluator evaluator;
      evaluator.bind(numerator, index);
      evaluator.bind(packed, size);
      EXPECT_EQ(
          evaluator.evaluate(predicate).as<bool>(),
          evaluator.evaluate(simplified).as<bool>())
          << index << ", " << size;
    }
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulWithPositiveConstantThreshold) {
  for (auto dtype : {DataType::Int32, DataType::Int}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), dtype);
    FusionGuard guard(&kernel);
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* divisor = IrBuilder::create<Val>(96L, DataType::Index);
    auto* threshold = IrBuilder::create<Val>(32L, DataType::Index);
    auto* predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), threshold);
    auto* expected = IrBuilder::ltExpr(
        numerator, IrBuilder::create<Val>(3072L, DataType::Index));
    EXPECT_TRUE(simplifyExpr(predicate)->sameAs(expected));
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulKeepsUnprovenPackedDivisor) {
  auto* fusion = FusionGuard::getCurFusion();
  fusion->addInput(makeSymbolicTensor(1));
  kir::Kernel kernel(fusion, DataType::Int32);
  FusionGuard guard(&kernel);
  auto* sizes = IrBuilder::getAttrExpr(
      IrBuilder::metadataExpr(kernel.inputs().front()->as<TensorView>()),
      "logical_size");
  auto* divisor = IrBuilder::getItemExpr(sizes, PolymorphicValue(0L));
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* two = IrBuilder::create<Val>(2L, DataType::Index);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), two);
  // Logical shape positivity does not constrain the packed sign or range.
  kernel.assumePositive(declareTestInputConversion(kernel, divisor));
  EXPECT_TRUE(
      simplifyExpr(
          predicate, {}, {IrBuilder::geExpr(numerator, kernel.zeroVal())})
          ->sameAs(predicate));
}

TEST(ExprSimplifierCpuTest, SignedPredicateUsesConcretizedInputSize) {
  for (const int64_t size : {0L, -1L}) {
    Fusion fusion;
    FusionGuard fusion_guard(&fusion);
    auto* input = makeContigConcreteTensor({size});
    fusion.addInput(input);
    fusion.addOutput(sin(input));

    kir::Kernel kernel(&fusion, PrimDataType::Int);
    FusionGuard kernel_guard(&kernel);
    replaceSymbolicSizes(&kernel);
    auto* tensor = kernel.inputs().front()->as<TensorView>();
    auto* extent = tensor->getLogicalDomain().front()->extent();
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* divisor = IrBuilder::create<Val>(2L, DataType::Index);
    auto* cap = IrBuilder::create<Val>(100L, DataType::Index);
    auto* threshold = IrBuilder::minExpr(extent, cap);
    auto* original =
        IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), threshold);
    auto* simplified = simplifyExpr(original);

    if (size == 0) {
      ASSERT_TRUE(extent->isZeroInt());
      ExpressionEvaluator evaluator;
      evaluator.bind(numerator, int64_t{-1});
      EXPECT_FALSE(evaluator.evaluate(simplified).as<bool>());
    } else {
      ASSERT_TRUE(ir_utils::isTensorSize(extent));
      ASSERT_TRUE(simplified->definition()->isA<BinaryOp>());
      EXPECT_TRUE(
          simplified->definition()->as<BinaryOp>()->lhs()->sameAs(numerator));
    }
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulProjectsPackedProductBounds) {
  constexpr int64_t safe_cap = (std::numeric_limits<int32_t>::max() / 16) * 16;
  for (int64_t cap : {0L, safe_cap, safe_cap + 4}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
    FusionGuard guard(&kernel);
    auto* size = "T0.logical_size[0]"_;
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* four = IrBuilder::create<Val>(4L, DataType::Index);
    auto* threshold = IrBuilder::create<Val>(16L, DataType::Index);
    auto* sum = IrBuilder::addExpr(size, four);
    auto* divisor = IrBuilder::ceilDivExpr(sum, four);
    auto* predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), threshold);
    const std::vector<Val*> assumptions = {
        IrBuilder::geExpr(numerator, kernel.zeroVal())};
    kernel.assumePositive(size);
    if (cap != 0) {
      kernel.assume(IrBuilder::leExpr(
          IrBuilder::mulExpr(four, sum), IrBuilder::create<Val>(cap)));
    }

    auto* rewritten = simplifyExpr(predicate, {}, assumptions);
    if (cap == safe_cap) {
      auto* comparison = dynamic_cast<BinaryOp*>(rewritten->definition());
      ASSERT_NE(comparison, nullptr);
      EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
      EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
    } else {
      EXPECT_TRUE(rewritten->sameAs(predicate));
    }
  }
}

TEST(ExprSimplifierCpuTest, ProvesNonnegativeQuotientWithPackedProductDivisor) {
  Fusion fusion;
  kir::Kernel kernel(&fusion, DataType::Int32);
  FusionGuard guard(&kernel);
  auto* a = "T0.logical_size[0]"_;
  auto* b = "T0.logical_size[1]"_;
  auto* denominator = IrBuilder::mulExpr(a, b);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* zero = kernel.zeroVal();
  auto* quotient = IrBuilder::divExpr(numerator, denominator);
  auto* ceiling = IrBuilder::ceilDivExpr(numerator, denominator);
  auto* remainder = IrBuilder::modExpr(numerator, denominator);
  const std::vector<Val*> assumptions{IrBuilder::geExpr(numerator, zero)};
  auto* logical_a = declareTestInputConversion(kernel, a);
  auto* logical_b = declareTestInputConversion(kernel, b);
  kernel.assumePositive(logical_a);
  kernel.assumePositive(logical_b);

  for (auto* result : {quotient, ceiling, remainder}) {
    auto* predicate = IrBuilder::geExpr(result, zero);
    EXPECT_FALSE(simplifyExpr(predicate, {}, assumptions)->isTrue());
  }

  kernel.assume(IrBuilder::leExpr(
      IrBuilder::mulExpr(logical_a, logical_b), IrBuilder::create<Val>(64L)));
  for (auto* result : {quotient, ceiling, remainder}) {
    auto* predicate = IrBuilder::geExpr(result, zero);
    EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->isTrue());
    EXPECT_FALSE(simplifyExpr(predicate)->isTrue());
  }
  EXPECT_TRUE(simplifyExpr(
                  IrBuilder::gtExpr(ceiling, zero),
                  {},
                  {IrBuilder::gtExpr(numerator, zero)})
                  ->isTrue());
}

TEST(ExprSimplifierCpuTest, PredicateDivToMulProjectsRoundedUpProductBounds) {
  constexpr int64_t unsafe_cap =
      int64_t{std::numeric_limits<int32_t>::max()} + 1;
  const auto index = [](int64_t value) {
    return IrBuilder::create<Val>(value, DataType::Index);
  };
  for (const auto cap : {int64_t{1} << 30, unsafe_cap}) {
    Fusion fusion;
    kir::Kernel kernel(&fusion, DataType::Int32);
    FusionGuard guard(&kernel);
    auto* extent = "T0.logical_size[0]"_;
    auto* stride = "T0.logical_size[1]"_;
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* four = index(4);
    auto* rounded = IrBuilder::ceilDivExpr(extent, four);
    kernel.assumePositive(extent);
    kernel.assumePositive(stride);
    kernel.assumePositive(rounded);
    kernel.assume(IrBuilder::leExpr(
        IrBuilder::mulExpr(rounded, IrBuilder::mulExpr(four, stride)),
        IrBuilder::create<Val>(cap)));

    auto* predicate = IrBuilder::ltExpr(
        IrBuilder::divExpr(IrBuilder::divExpr(numerator, stride), rounded),
        four);
    auto* result = simplifyExpr(
        predicate, {}, {IrBuilder::geExpr(numerator, kernel.zeroVal())});
    if (cap == unsafe_cap) {
      // An extent of INT32_MAX and a stride of one allow a rounded-up
      // product of INT32_MAX + 1 under this axiom.
      EXPECT_TRUE(result->sameAs(predicate));
    } else {
      auto* comparison = dynamic_cast<BinaryOp*>(result->definition());
      ASSERT_NE(comparison, nullptr);
      EXPECT_EQ(comparison->getBinaryOpType(), BinaryOpType::LT);
      EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
      EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
    }
  }
}

TEST(ExprSimplifierCpuTest, CancelsNegatedSumInProofOperands) {
  Fusion fusion;
  kir::Kernel kernel(&fusion, DataType::Int32);
  FusionGuard guard(&kernel);
  auto* a = IrBuilder::create<Val>(DataType::Index);
  auto* b = IrBuilder::create<Val>(DataType::Index);
  auto* c = IrBuilder::create<Val>(DataType::Index);
  auto* equal_to_a = IrBuilder::create<Val>(DataType::Index);
  auto* total = IrBuilder::addExpr(IrBuilder::addExpr(a, b), c);
  const std::vector<Val*> assumptions{IrBuilder::eqExpr(a, equal_to_a)};
  for (auto* last_addend : {c, b}) {
    auto* tail = IrBuilder::addExpr(b, last_addend);
    auto* shifted = IrBuilder::addExpr(total, IrBuilder::negExpr(tail));
    auto* predicate = IrBuilder::eqExpr(shifted, equal_to_a);
    EXPECT_EQ(
        simplifyExpr(predicate, {}, assumptions)->isTrue(), last_addend == c);
  }
}

TEST(ExprSimplifierCpuTest, PredicateDivToMulBoundsSubSumsOfAProductFactor) {
  constexpr int64_t safe_cap = int64_t{1} << 30;
  for (const auto cap : {safe_cap, std::numeric_limits<int64_t>::max()}) {
    Fusion fusion;
    kir::Kernel kernel(&fusion, DataType::Int32);
    FusionGuard guard(&kernel);
    auto* a = "T0.logical_size[0]"_;
    auto* b = "T1.logical_size[0]"_;
    auto* c = "T2.logical_size[0]"_;
    auto* width = "T0.logical_size[1]"_;
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* four = IrBuilder::create<Val>(4L, DataType::Index);
    auto* total = IrBuilder::addExpr(IrBuilder::addExpr(a, b), c);
    for (auto* extent : {a, b, c, width}) {
      kernel.assumePositive(extent);
    }
    kernel.assume(IrBuilder::leExpr(
        IrBuilder::mulExpr(total, width), IrBuilder::create<Val>(cap)));

    for (auto* tail : {c, IrBuilder::addExpr(b, c)}) {
      auto* shifted = IrBuilder::addExpr(total, IrBuilder::negExpr(tail));
      auto* predicate = IrBuilder::ltExpr(
          IrBuilder::divExpr(numerator, IrBuilder::ceilDivExpr(width, four)),
          shifted);
      auto* result = simplifyExpr(
          predicate, {}, {IrBuilder::geExpr(numerator, kernel.zeroVal())});
      auto* comparison = dynamic_cast<BinaryOp*>(result->definition());
      ASSERT_NE(comparison, nullptr);
      EXPECT_EQ(comparison->getBinaryOpType(), BinaryOpType::LT);
      EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
      if (cap == safe_cap) {
        EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
        auto* multiply =
            dynamic_cast<BinaryOp*>(comparison->rhs()->definition());
        ASSERT_NE(multiply, nullptr);
        EXPECT_EQ(multiply->getBinaryOpType(), BinaryOpType::Mul);
      } else {
        // A = 2^30, B = C = 1, and W = 5 satisfy the wider volume bound
        // while A * ceilDiv(W, 4) overflows Index32.
        auto* division =
            dynamic_cast<BinaryOp*>(comparison->lhs()->definition());
        ASSERT_NE(division, nullptr);
        EXPECT_EQ(division->getBinaryOpType(), BinaryOpType::Div);
        EXPECT_TRUE(division->lhs()->sameAs(numerator));
      }
    }
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulBoundsPositiveSumFactors) {
  for (bool floating_padding : {false, true}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
    FusionGuard guard(&kernel);
    auto* rows = "T0.logical_size[0]"_;
    auto* columns = "T0.logical_size[1]"_;
    auto* linear_index = IrBuilder::create<Val>(DataType::Index);
    const auto index = [](int64_t value) {
      return IrBuilder::create<Val>(value, DataType::Index);
    };
    const int64_t padding = floating_padding ? 17 : 4;
    auto* pad = index(padding);
    if (floating_padding) {
      auto* multiplier =
          IrBuilder::maybeCastExpr(DataType::Float, IrBuilder::create<Val>(7L));
      auto* offset = IrBuilder::mulExpr(
          IrBuilder::create<Val>(2.5, DataType::Float), multiplier);
      pad = IrBuilder::maybeCastExpr(
          DataType::Index, IrBuilder::maybeCastExpr(DataType::Int, offset));
    }
    const auto padded = [&](Val* extent) {
      return IrBuilder::addExpr(IrBuilder::addExpr(extent, pad), pad);
    };
    kernel.assumePositive(rows);
    kernel.assumePositive(columns);
    kernel.assume(IrBuilder::leExpr(
        IrBuilder::mulExpr(padded(rows), padded(columns)),
        IrBuilder::create<Val>(int64_t{std::numeric_limits<int32_t>::max()})));

    const std::vector<Val*> assumptions{
        IrBuilder::geExpr(linear_index, kernel.zeroVal())};
    auto* divisor = IrBuilder::addExpr(columns, index(2 * padding));
    const auto predicate = [&](int64_t offset) {
      return IrBuilder::ltExpr(
          IrBuilder::divExpr(linear_index, divisor),
          IrBuilder::addExpr(rows, index(offset)));
    };

    auto* safe = simplifyExpr(predicate(padding), {}, assumptions);
    auto* comparison = dynamic_cast<BinaryOp*>(safe->definition());
    ASSERT_NE(comparison, nullptr);
    EXPECT_TRUE(comparison->lhs()->sameAs(linear_index));
    EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);

    auto* unsafe = predicate(2 * padding + 1);
    EXPECT_TRUE(simplifyExpr(unsafe, {}, assumptions)->sameAs(unsafe));
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulProjectsNormalizedVolumeBound) {
  constexpr int64_t index32_cap = int64_t{1} << 30;
  enum class WidthExpression { Nested, CastOffset, MixedWidth };
  for (const auto& [cap, width_expression] :
       {std::pair{index32_cap, WidthExpression::Nested},
        std::pair{index32_cap, WidthExpression::CastOffset},
        std::pair{index32_cap, WidthExpression::MixedWidth},
        std::pair{
            std::numeric_limits<int64_t>::max(),
            WidthExpression::MixedWidth}}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
    FusionGuard guard(&kernel);
    const auto index = [](int64_t value) {
      return IrBuilder::create<Val>(value, DataType::Index);
    };
    auto* size = "T0.logical_size[0]"_;
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* four = index(4);
    auto* width = IrBuilder::addExpr(size, index(1536));
    auto* resized_width =
        IrBuilder::addExpr(IrBuilder::subExpr(width, index(768)), index(768));
    if (width_expression == WidthExpression::CastOffset) {
      auto* pad = IrBuilder::create<Val>(768L);
      auto* offset = IrBuilder::maybeCastExpr(
          DataType::Index,
          IrBuilder::addExpr(
              IrBuilder::addExpr(kernel.zeroVal(DataType::Int), pad), pad));
      resized_width = IrBuilder::addExpr(size, offset);
    } else if (width_expression == WidthExpression::MixedWidth) {
      const auto index_op = [](BinaryOpType op, Val* lhs, Val* rhs) {
        auto* output = IrBuilder::create<Val>(DataType::Index);
        IrBuilder::create<BinaryOp>(op, output, lhs, rhs);
        return output;
      };
      auto* expanded =
          index_op(BinaryOpType::Add, size, IrBuilder::create<Val>(1536L));
      auto* cropped =
          index_op(BinaryOpType::Sub, expanded, IrBuilder::create<Val>(768L));
      resized_width = index_op(BinaryOpType::Add, cropped, index(768));
    }
    auto* volume =
        IrBuilder::mulExpr(IrBuilder::mulExpr(four, resized_width), index(64));
    auto* upper_bound = cap == index32_cap
        ? IrBuilder::mulExpr(index(1L << 15), index(1L << 15))
        : IrBuilder::create<Val>(cap);
    kernel.assumePositive(size);
    kernel.assume(IrBuilder::leExpr(volume, upper_bound));

    auto* predicate = IrBuilder::ltExpr(
        IrBuilder::divExpr(numerator, IrBuilder::ceilDivExpr(width, four)),
        index(256));
    auto* result = simplifyExpr(
        predicate, {}, {IrBuilder::geExpr(numerator, kernel.zeroVal())});
    if (cap == index32_cap) {
      auto* comparison = dynamic_cast<BinaryOp*>(result->definition());
      ASSERT_NE(comparison, nullptr);
      EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
      EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
    } else {
      EXPECT_TRUE(result->sameAs(predicate));
    }
  }
}

TEST(ExprSimplifierCpuTest, PredicateDivToMulBoundsAPartitionedLiteralFactor) {
  for (const bool has_extra_axis : {false, true}) {
    Fusion fusion;
    kir::Kernel kernel(&fusion, DataType::Int32);
    FusionGuard guard(&kernel);
    const auto index = [](int64_t value) {
      return IrBuilder::create<Val>(value, DataType::Index);
    };
    auto* a = "T0.logical_size[0]"_;
    auto* b = "T0.logical_size[1]"_;
    auto* c = "T0.logical_size[4]"_;
    auto* trailing = IrBuilder::mulExpr(b, c);
    for (auto* extent : {a, b, c}) {
      kernel.assumePositive(extent);
    }
    if (has_extra_axis) {
      auto* d = "T0.logical_size[5]"_;
      kernel.assumePositive(d);
      trailing = IrBuilder::mulExpr(trailing, d);
    }
    auto* volume = IrBuilder::mulExpr(
        IrBuilder::mulExpr(index(2), a),
        IrBuilder::mulExpr(index(4), trailing));
    kernel.assume(IrBuilder::leExpr(
        volume,
        IrBuilder::create<Val>(int64_t{std::numeric_limits<int32_t>::max()})));

    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    const std::vector<Val*> assumptions{
        IrBuilder::geExpr(numerator, kernel.zeroVal())};
    for (int64_t factor : {8, 9}) {
      auto* divisor = IrBuilder::mulExpr(index(factor), trailing);
      auto* predicate =
          IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), a);
      auto* result = simplifyExpr(predicate, {}, assumptions);
      auto* comparison = dynamic_cast<BinaryOp*>(result->definition());
      ASSERT_NE(comparison, nullptr);
      EXPECT_EQ(comparison->getBinaryOpType(), BinaryOpType::LT);
      EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
      if (factor == 8) {
        EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
      } else {
        // A = 238609295 and all other extents one satisfy the witness,
        // but A * 9 is greater than INT32_MAX.
        auto* division =
            dynamic_cast<BinaryOp*>(comparison->lhs()->definition());
        ASSERT_NE(division, nullptr);
        EXPECT_EQ(division->getBinaryOpType(), BinaryOpType::Div);
        EXPECT_TRUE(division->lhs()->sameAs(numerator));
      }
    }
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulBoundsLiteralFactor) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  const auto index = [](int64_t value) {
    return IrBuilder::create<Val>(value, DataType::Index);
  };
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* a = IrBuilder::create<Val>(DataType::Index);
  auto* b = IrBuilder::create<Val>(DataType::Index);
  auto* c = IrBuilder::create<Val>(DataType::Index);
  auto* divisor = IrBuilder::mulExpr(a, b);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), index(3));
  kernel.assume(IrBuilder::leExpr(
      IrBuilder::mulExpr(divisor, c),
      index(std::numeric_limits<int32_t>::max())));
  std::vector<Val*> assumptions{
      IrBuilder::geExpr(numerator, index(0)),
      IrBuilder::geExpr(a, index(3)),
      IrBuilder::geExpr(b, index(1)),
      IrBuilder::geExpr(c, index(2))};

  // Even if a is large enough to match 3, it must also match itself.
  // A factor c of size two cannot bound 3 * a * b.
  auto* unchanged =
      simplifyExpr(predicate, {}, assumptions)->definition()->as<BinaryOp>();
  EXPECT_EQ(
      unchanged->lhs()->definition()->as<BinaryOp>()->getBinaryOpType(),
      BinaryOpType::Div);

  assumptions.back() = IrBuilder::geExpr(c, index(3));
  auto* rewritten =
      simplifyExpr(predicate, {}, assumptions)->definition()->as<BinaryOp>();
  EXPECT_TRUE(rewritten->lhs()->sameAs(numerator));
  EXPECT_EQ(rewritten->rhs()->dtype(), DataType::Index);
}

TEST_F(ExprSimplifierTest, PredicateDivToMulMatchesReorderedMinFactors) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int);
  FusionGuard guard(&kernel);
  auto* a = "T0.logical_size[0]"_;
  auto* b = "T0.logical_size[1]"_;
  auto* depth = "T0.logical_size[2]"_;
  auto* width = "T0.logical_size[3]"_;
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  const auto index = [](int64_t value) {
    return IrBuilder::create<Val>(value, DataType::Index);
  };
  auto* five = index(5);
  auto* four = index(4);
  auto* padded_width = IrBuilder::addExpr(width, index(12));
  auto* capped_area = IrBuilder::mulExpr(
      IrBuilder::minExpr(a, five), IrBuilder::minExpr(b, four));
  kernel.assumePositive(a);
  kernel.assumePositive(b);
  kernel.assumePositive(depth);
  kernel.assumePositive(width);
  kernel.assume(IrBuilder::leExpr(
      IrBuilder::mulExpr(IrBuilder::mulExpr(capped_area, depth), padded_width),
      IrBuilder::create<Val>(std::numeric_limits<int64_t>::max())));

  auto* divisor = IrBuilder::ceilDivExpr(padded_width, index(2));
  auto* predicate = IrBuilder::ltExpr(
      IrBuilder::divExpr(IrBuilder::divExpr(numerator, divisor), depth),
      IrBuilder::mulExpr(
          IrBuilder::minExpr(five, a), IrBuilder::minExpr(four, b)));
  std::list<VarInfo> variables{{a}, {b}, {depth}, {width}, {numerator}};
  auto* comparison = dynamic_cast<BinaryOp*>(
      simplifyExpr(
          predicate,
          variables,
          {IrBuilder::geExpr(numerator, kernel.zeroVal())})
          ->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
  EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
}

TEST_F(ExprSimplifierTest, PredicateDivToMulProjectsMinFromProductBound) {
  for (auto dtype : {DataType::Int32, DataType::Int}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), dtype);
    FusionGuard guard(&kernel);
    const auto index = [](int64_t value) {
      return IrBuilder::create<Val>(value, DataType::Index);
    };
    auto* i = IrBuilder::create<Val>(DataType::Index);
    auto* a = IrBuilder::create<Val>(DataType::Index);
    auto* b = IrBuilder::create<Val>(DataType::Index);
    auto* c = IrBuilder::create<Val>(DataType::Index);
    auto* divisor = IrBuilder::minExpr(index(4), b);
    auto* predicate = IrBuilder::ltExpr(IrBuilder::divExpr(i, divisor), a);
    auto* volume = IrBuilder::mulExpr(IrBuilder::mulExpr(a, b), c);
    const int64_t max = dtype == DataType::Int32
        ? std::numeric_limits<int32_t>::max()
        : std::numeric_limits<int64_t>::max();
    kernel.assume(IrBuilder::leExpr(volume, index(max)));
    std::vector<Val*> assumptions{
        IrBuilder::geExpr(i, index(0)),
        IrBuilder::geExpr(a, index(1)),
        IrBuilder::geExpr(b, index(1)),
        IrBuilder::geExpr(c, index(0))};
    const auto retains_division = [&](Val* expression) {
      const auto* comparison = simplifyExpr(expression, {}, assumptions)
                                   ->definition()
                                   ->as<BinaryOp>();
      const auto* division =
          dynamic_cast<BinaryOp*>(comparison->lhs()->definition());
      return division != nullptr &&
          division->getBinaryOpType() == BinaryOpType::Div;
    };
    // If c can be zero, the volume does not bound a * min(4, b).
    EXPECT_TRUE(retains_division(predicate));

    // A bound on a alone can be as large as max. The relation min(4, b) <= b
    // and c >= 1 lets the prover bound the product in the original width.
    assumptions.back() = IrBuilder::geExpr(c, index(1));
    auto* comparison =
        simplifyExpr(predicate, {}, assumptions)->definition()->as<BinaryOp>();
    EXPECT_TRUE(comparison->lhs()->sameAs(i));
    EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);

    // A nonnegative b does not bound the magnitude of a negative minimum.
    auto* cap = IrBuilder::create<Val>(DataType::Index);
    auto* signed_threshold =
        IrBuilder::ltExpr(IrBuilder::divExpr(i, a), IrBuilder::minExpr(cap, b));
    EXPECT_TRUE(retains_division(signed_threshold));
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulChecksFixedInt32InputPacking) {
  auto* fusion = FusionGuard::getCurFusion();
  fusion->addInput(IrBuilder::create<Val>(DataType::Int32));
  kir::Kernel kernel(fusion, DataType::Int);
  FusionGuard guard(&kernel);
  auto* divisor = kernel.inputs().front();
  auto* numerator = IrBuilder::create<Val>(DataType::Int32);
  auto* two = IrBuilder::create<Val>(2L, DataType::Int32);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), two);
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, kernel.zeroVal(DataType::Int32))};
  auto* source = declareTestInputConversion(kernel, divisor);
  kernel.assumePositive(source);
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));
  auto* absolute = IrBuilder::absExpr(divisor);
  EXPECT_TRUE(simplifyExpr(absolute)->sameAs(absolute));

  kernel.assume(IrBuilder::leExpr(source, IrBuilder::create<Val>(64L)));
  auto* result = simplifyExpr(predicate, {}, assumptions);
  auto* comparison = dynamic_cast<BinaryOp*>(result->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
  EXPECT_EQ(comparison->rhs()->dtype(), DataType::Int32);
}

TEST_F(ExprSimplifierTest, PackedLogicalMinDoesNotBoundItsInput) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* size = "T0.logical_size[0]"_;
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* two = IrBuilder::create<Val>(2L, DataType::Index);
  auto* sixteen = IrBuilder::create<Val>(16L, DataType::Index);
  auto* divisor = IrBuilder::minExpr(size, sixteen);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), two);
  auto* source = declareTestInputConversion(kernel, size);
  auto* logical_divisor =
      IrBuilder::minExpr(source, IrBuilder::create<Val>(16L));
  kernel.assumePositive(source);
  kernel.assumePositive(logical_divisor);
  kernel.assume(IrBuilder::leExpr(
      IrBuilder::mulExpr(IrBuilder::create<Val>(2L), logical_divisor),
      IrBuilder::create<Val>(32L)));

  EXPECT_TRUE(
      simplifyExpr(
          predicate, {}, {IrBuilder::geExpr(numerator, kernel.zeroVal())})
          ->sameAs(predicate));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulKeepsNarrowedNegativeThreshold) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* three = IrBuilder::create<Val>(3L, DataType::Index);
  auto* nine = IrBuilder::create<Val>(9L, DataType::Index);
  // The min bounds the positive endpoint, but a packed negative extent
  // can make the new product fall below INT32_MIN.
  auto* size = "T0.logical_size[1]"_;
  kernel.assumeNonNegative(declareTestInputConversion(kernel, size));
  auto* threshold = IrBuilder::minExpr(size, nine);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, three), threshold);
  EXPECT_TRUE(
      simplifyExpr(
          predicate, {}, {IrBuilder::geExpr(numerator, kernel.zeroVal())})
          ->sameAs(predicate));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulUsesOriginalKernelIndexWidth) {
  for (auto dtype : {DataType::Int32, DataType::Int}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), dtype);
    FusionGuard guard(&kernel);
    auto* numerator = IrBuilder::create<Val>(DataType::Index);
    auto* threshold = IrBuilder::create<Val>(DataType::Index);
    auto* two = IrBuilder::create<Val>(2L, DataType::Index);
    auto* predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(numerator, two), threshold);
    const auto max = dtype == DataType::Int32
        ? int64_t{std::numeric_limits<int32_t>::max()}
        : std::numeric_limits<int64_t>::max();
    std::vector<Val*> assumptions = {
        IrBuilder::geExpr(numerator, kernel.zeroVal()),
        IrBuilder::geExpr(threshold, kernel.zeroVal()),
        IrBuilder::leExpr(threshold, IrBuilder::create<Val>(max / 2))};
    auto* expected =
        IrBuilder::ltExpr(numerator, IrBuilder::mulExpr(threshold, two));
    auto* simplified = simplifyExpr(predicate, {}, assumptions);
    EXPECT_TRUE(simplified->sameAs(simplifyExpr(expected, {}, assumptions)));
    EXPECT_EQ(
        simplified->definition()->as<BinaryOp>()->rhs()->dtype(),
        DataType::Index);
    assumptions.back() =
        IrBuilder::leExpr(threshold, IrBuilder::create<Val>(max / 2 + 1));
    EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulReusesRemainderDenominator) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int);
  FusionGuard guard(&kernel);
  auto* x = IrBuilder::create<Val>(DataType::Index);
  auto* threshold = IrBuilder::create<Val>(DataType::Index);
  auto* divisor = IrBuilder::create<Val>(DataType::Index);
  auto* product = IrBuilder::mulExpr(threshold, divisor);
  auto* remainder = IrBuilder::modExpr(x, product);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(remainder, divisor), threshold);
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(x, kernel.zeroVal()),
      IrBuilder::geExpr(threshold, kernel.oneVal()),
      IrBuilder::geExpr(divisor, kernel.oneVal())};
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->isTrue());
}

TEST_F(ExprSimplifierTest, PredicateDivToMulUsesPackedRemainderThresholdSign) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* x = IrBuilder::create<Val>(DataType::Index);
  auto* threshold = "T0.logical_size[0]"_;
  auto* divisor = IrBuilder::create<Val>(DataType::Index);
  auto* product = IrBuilder::mulExpr(threshold, divisor);
  auto* remainder = IrBuilder::modExpr(x, product);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(remainder, divisor), threshold);
  kernel.assumePositive(declareTestInputConversion(kernel, threshold));
  auto* simplified = simplifyExpr(predicate);
  auto* comparison = dynamic_cast<BinaryOp*>(simplified->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_EQ(comparison->getBinaryOpType(), BinaryOpType::Eq);
  EXPECT_TRUE(simplifyExpr(predicate, {}, {}, /*preserve_error=*/true)
                  ->sameAs(predicate));

  for (int64_t packed_threshold : {-3, 3}) {
    for (int64_t packed_divisor : {-2, 2}) {
      for (int64_t index : {-7, 7}) {
        ExpressionEvaluator evaluator;
        evaluator.bind(x, index);
        evaluator.bind(threshold, packed_threshold);
        evaluator.bind(divisor, packed_divisor);
        EXPECT_EQ(
            evaluator.evaluate(predicate).as<bool>(), packed_threshold > 0);
        EXPECT_EQ(
            evaluator.evaluate(simplified).as<bool>(), packed_threshold > 0);
      }
    }
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulUsesMagicZeroBound) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* i = IrBuilder::create<Val>(DataType::Index);
  auto* size = "T0.logical_size[0]"_;
  const auto index = [](int64_t value) {
    return IrBuilder::create<Val>(value, DataType::Index);
  };
  kernel.assumePositive(size);
  kernel.assume(IrBuilder::leExpr(size, index(256)));

  auto* divisor = IrBuilder::mulExpr(size, index(2));
  auto* protected_index = IrBuilder::addExpr(i, kernel.magicZeroVal());
  auto* numerator = IrBuilder::addExpr(protected_index, size);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), index(3));
  std::vector<Val*> assumptions{
      IrBuilder::geExpr(i, index(0)), IrBuilder::leExpr(i, index(127))};
  auto* comparison =
      simplifyExpr(predicate, {}, assumptions)->definition()->as<BinaryOp>();
  EXPECT_EQ(
      comparison->lhs()->definition()->as<BinaryOp>()->getBinaryOpType(),
      BinaryOpType::Add);
  EXPECT_NE(
      comparison->lhs()->toInlineString().find(kMagicZeroName),
      std::string::npos);
  EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
}

TEST_F(ExprSimplifierTest, PredicateDivToMulBoundsEachIndex32PartialProduct) {
  kir::Kernel kernel(FusionGuard::getCurFusion(), DataType::Int32);
  FusionGuard guard(&kernel);
  auto* numerator = IrBuilder::create<Val>(DataType::Index);
  auto* first = IrBuilder::create<Val>(DataType::Index);
  auto* second = IrBuilder::create<Val>(DataType::Index);
  auto* four = IrBuilder::create<Val>(4L, DataType::Index);
  auto* divisor = IrBuilder::mulExpr(first, four);
  auto* predicate =
      IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), second);
  const auto max_first = std::numeric_limits<int32_t>::max() / 16;
  std::vector<Val*> assumptions = {
      IrBuilder::geExpr(numerator, kernel.zeroVal()),
      IrBuilder::geExpr(first, kernel.oneVal()),
      IrBuilder::geExpr(second, kernel.oneVal()),
      IrBuilder::leExpr(second, four),
      IrBuilder::leExpr(first, IrBuilder::create<Val>(max_first))};
  auto* simplified = simplifyExpr(predicate, {}, assumptions);
  auto* comparison = dynamic_cast<BinaryOp*>(simplified->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_EQ(comparison->getBinaryOpType(), BinaryOpType::LT);
  EXPECT_TRUE(comparison->lhs()->sameAs(numerator));
  EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);
  auto* product = dynamic_cast<BinaryOp*>(comparison->rhs()->definition());
  ASSERT_NE(product, nullptr);
  EXPECT_EQ(product->getBinaryOpType(), BinaryOpType::Mul);
  for (int64_t index : {int64_t{16} * max_first - 1, int64_t{16} * max_first}) {
    ExpressionEvaluator evaluator;
    evaluator.bind(numerator, index);
    evaluator.bind(first, max_first);
    evaluator.bind(second, 4);
    EXPECT_EQ(
        evaluator.evaluate(predicate).as<bool>(),
        evaluator.evaluate(simplified).as<bool>());
  }
  assumptions.back() =
      IrBuilder::leExpr(first, IrBuilder::create<Val>(max_first + 1));
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulBoundsMinMaxFactors) {
  auto* i = IrBuilder::create<Val>(DataType::Int);
  auto* x = IrBuilder::create<Val>(DataType::Int);
  auto* y = IrBuilder::create<Val>(DataType::Int);
  auto* d = IrBuilder::create<Val>(DataType::Int);
  auto* zero = IrBuilder::create<Val>(0L);
  auto* five = IrBuilder::create<Val>(5L);
  auto* four = IrBuilder::create<Val>(4L);
  auto* one = IrBuilder::create<Val>(1L);
  auto* predicate = IrBuilder::ltExpr(
      IrBuilder::divExpr(i, d),
      IrBuilder::mulExpr(
          IrBuilder::minExpr(x, five), IrBuilder::minExpr(y, four)));
  const auto upper = std::numeric_limits<int64_t>::max() / 20;
  std::vector<Val*> assumptions{
      IrBuilder::geExpr(i, zero),
      IrBuilder::geExpr(x, zero),
      IrBuilder::geExpr(y, zero),
      IrBuilder::geExpr(d, one),
      IrBuilder::leExpr(d, IrBuilder::create<Val>(upper))};
  auto* comparison = dynamic_cast<BinaryOp*>(
      simplifyExpr(predicate, {}, assumptions)->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_TRUE(comparison->lhs()->sameAs(i));

  assumptions.back() = IrBuilder::leExpr(d, IrBuilder::create<Val>(upper + 1));
  EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(predicate));

  auto* two = IrBuilder::create<Val>(2L);
  auto* max = IrBuilder::maxExpr(x, IrBuilder::create<Val>(-5L));
  auto* max_predicate = IrBuilder::ltExpr(IrBuilder::divExpr(i, two), max);
  comparison = dynamic_cast<BinaryOp*>(
      simplifyExpr(
          max_predicate,
          {},
          {IrBuilder::geExpr(i, zero), IrBuilder::leExpr(x, five)})
          ->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_TRUE(comparison->lhs()->sameAs(i));
  EXPECT_TRUE(simplifyExpr(max_predicate, {}, {IrBuilder::geExpr(i, zero)})
                  ->sameAs(max_predicate));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulBoundsStaticInputExtent) {
  auto* fusion = FusionGuard::getCurFusion();
  fusion->addInput(makeConcreteTensor({-1, 100}));
  fusion->addInput(makeConcreteTensor({-1, 0}));
  kir::Kernel kernel(fusion, DataType::Int);
  FusionGuard guard(&kernel);
  replaceSymbolicSizes(&kernel);
  auto* index = IrBuilder::create<Val>(DataType::Index);
  auto* multiplier = IrBuilder::create<Val>(99L, DataType::Index);
  const std::vector<Val*> assumptions = {
      IrBuilder::geExpr(index, kernel.zeroVal())};
  for (const auto& [input, in_range] :
       {std::pair{kernel.inputs()[0], true},
        std::pair{kernel.inputs()[1], false}}) {
    auto* rows = IrBuilder::getItemExpr(
        IrBuilder::getAttrExpr(
            IrBuilder::metadataExpr(input->as<TensorView>()), "logical_size"),
        PolymorphicValue(0L));
    auto* predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(index, multiplier), rows);
    auto* expected = in_range
        ? IrBuilder::ltExpr(index, IrBuilder::mulExpr(rows, multiplier))
        : predicate;
    EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(expected));
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulKeepsUnprovenNarrowInputVolume) {
  auto* fusion = FusionGuard::getCurFusion();
  fusion->addInput(makeSymbolicTensor(3));
  kir::Kernel kernel(fusion, DataType::Int32);
  FusionGuard guard(&kernel);
  auto* sizes = IrBuilder::getAttrExpr(
      IrBuilder::metadataExpr(kernel.inputs().front()->as<TensorView>()),
      "logical_size");
  auto* batch = IrBuilder::getItemExpr(sizes, PolymorphicValue(0L));
  auto* rows = IrBuilder::getItemExpr(sizes, PolymorphicValue(1L));
  auto* columns = IrBuilder::getItemExpr(sizes, PolymorphicValue(2L));
  auto* tile = IrBuilder::create<Val>(32L, DataType::Index);
  auto* i = IrBuilder::create<Val>(DataType::Index);
  auto* predicate = IrBuilder::ltExpr(
      IrBuilder::divExpr(
          IrBuilder::divExpr(i, IrBuilder::ceilDivExpr(columns, tile)),
          IrBuilder::ceilDivExpr(rows, tile)),
      batch);
  // Even a checked signed 64-bit tensor volume cannot guarantee that
  // the product of these three packed Index32 factors fits Index32.
  EXPECT_TRUE(
      simplifyExpr(predicate, {}, {IrBuilder::geExpr(i, kernel.zeroVal())})
          ->sameAs(predicate));
}

TEST(ExprSimplifierCpuTest, InputShapeVolumeNeedsPositiveOmittedAxis) {
  for (const int64_t batch : {0L, 1L, -1L}) {
    Fusion fusion;
    FusionGuard fusion_guard(&fusion);
    auto* input = makeContigConcreteTensor({batch, -1, -1});
    fusion.addInput(input);

    kir::Kernel kernel(&fusion, PrimDataType::Int);
    FusionGuard kernel_guard(&kernel);
    replaceSymbolicSizes(&kernel);
    const auto& shape =
        kernel.inputs().front()->as<TensorView>()->getLogicalDomain();
    auto* rows = shape[1]->extent();
    auto* columns = shape[2]->extent();
    auto* index = IrBuilder::create<Val>(DataType::Index);
    auto* predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(index, columns), rows);
    const std::vector<Val*> assumptions = {
        IrBuilder::geExpr(index, kernel.zeroVal())};
    // An omitted zero or unexpanded broadcast axis can have raw size zero.
    // In either case, numel gives no bound on rows * columns.
    auto* expected = batch == -1
        ? IrBuilder::ltExpr(index, IrBuilder::mulExpr(rows, columns))
        : predicate;
    EXPECT_TRUE(simplifyExpr(predicate, {}, assumptions)->sameAs(expected));
  }
}

TEST_F(ExprSimplifierTest, PredicateDivToMulUsesInputShapeVolume) {
  auto* fusion = FusionGuard::getCurFusion();
  fusion->addInput(makeSymbolicTensor(4));
  kir::Kernel kernel(fusion, DataType::Int);
  FusionGuard guard(&kernel);
  replaceSymbolicSizes(&kernel);
  auto* input = kernel.inputs().front();
  auto* sizes = IrBuilder::getAttrExpr(
      IrBuilder::metadataExpr(input->as<TensorView>()), "logical_size");
  auto* rows = IrBuilder::getItemExpr(sizes, PolymorphicValue(0L));
  auto* columns = IrBuilder::getItemExpr(sizes, 1L);
  auto* depth = IrBuilder::getItemExpr(sizes, 2L);
  auto* tile = IrBuilder::create<Val>(32L, DataType::Index);
  auto* index = IrBuilder::create<Val>(DataType::Index);
  auto* threshold =
      IrBuilder::mulExpr(rows, IrBuilder::ceilDivExpr(columns, tile));
  auto make_predicate = [&](Val* extent) {
    return IrBuilder::ltExpr(
        IrBuilder::divExpr(index, IrBuilder::ceilDivExpr(extent, tile)),
        threshold);
  };
  std::vector<Val*> assumptions = {IrBuilder::geExpr(index, kernel.zeroVal())};
  for (auto* extent : {rows, columns, depth}) {
    assumptions.push_back(IrBuilder::gtExpr(extent, kernel.zeroVal()));
  }
  auto* predicate = make_predicate(depth);
  auto* simplified = simplifyExpr(predicate, {}, assumptions);
  auto* comparison = dynamic_cast<BinaryOp*>(simplified->definition());
  ASSERT_NE(comparison, nullptr);
  EXPECT_TRUE(comparison->lhs()->sameAs(index));
  EXPECT_EQ(comparison->rhs()->dtype(), DataType::Index);

  auto* repeated_axis = make_predicate(columns);
  EXPECT_TRUE(
      simplifyExpr(repeated_axis, {}, assumptions)->sameAs(repeated_axis));
}

TEST_F(ExprSimplifierTest, PredicateDivToMulConstantProductRange) {
  auto check = [](DataType dtype, int64_t threshold, bool in_range) {
    auto numerator = IrBuilder::create<Val>(dtype);
    auto zero = IrBuilder::create<Val>(0L, dtype);
    auto divisor = IrBuilder::create<Val>(2L, dtype);
    auto limit = IrBuilder::create<Val>(threshold, dtype);
    auto predicate =
        IrBuilder::ltExpr(IrBuilder::divExpr(numerator, divisor), limit);
    auto expected = in_range
        ? IrBuilder::ltExpr(
              numerator, IrBuilder::create<Val>(threshold * 2, dtype))
        : predicate;
    EXPECT_TRUE(
        simplifyExpr(predicate, {}, {IrBuilder::geExpr(numerator, zero)})
            ->sameAs(expected))
        << "Threshold: " << threshold;
  };

  check(DataType::Int32, std::numeric_limits<int32_t>::max() / 2, true);
  check(DataType::Int32, std::numeric_limits<int32_t>::max() / 2 + 1, false);
  check(DataType::Int, std::numeric_limits<int64_t>::max() / 2, true);
  check(DataType::Int, std::numeric_limits<int64_t>::max() / 2 + 1, false);

  for (auto dtype : {DataType::Int32, DataType::Int}) {
    kir::Kernel kernel(FusionGuard::getCurFusion(), dtype);
    FusionGuard guard(&kernel);
    check(DataType::Index, int64_t{1} << 30, dtype == DataType::Int);
  }
}

TEST_F(ExprSimplifierTest, FactorizeGcd) {
  EXPECT_TRUE(simplifyExpr("gcd( i1 * i2 , i3 * i2 )"_)
                  ->sameAs("gcd( i1 , i3 ) * abs( i2 )"_));
  EXPECT_TRUE(simplifyExpr("gcd( i1 * i2 , i3 * i2 )"_, {}, {"i2 >= 0"_})
                  ->sameAs("gcd( i1 , i3 ) * i2"_));
  EXPECT_TRUE(simplifyExpr("gcd( i1 * i2 , i2 )"_)->sameAs("abs( i2 )"_));
  EXPECT_TRUE(
      simplifyExpr("gcd( i1 * i2 , i2 )"_, {}, {"i2 >= 0"_})->sameAs("i2"_));
}

// See https://github.com/NVIDIA/Fuser/pull/1827
TEST_F(ExprSimplifierTest, DivModLessThan) {
  // Given these assumptions
  //   0 <= TIDx < 32
  //   0 <= i140 < 8
  // and these definitions
  //   i52 = 8 * TIDx
  //   i141 = i52 + i140 = ( 8 * TIDx ) + i140
  // we should make the following simplifications:
  //   i142 = i141 % 128  // = ( TIDx % 16 ) * 8 + i140
  //   i143 = i142 / 8    // = TIDx % 16
  //   i144 = i141 / 128  // = TIDx / 16
  //   i142 % 8           // = i140

  // simplify i142, with i0 = TIDx, i1 = i140
  EXPECT_TRUE(simplifyExpr(
                  "( ( 8 * i0 ) + i1 ) % 128"_,
                  {},
                  {"0 <= i0 && i0 < 32 && 0 <= i1 && i1 < 8"_})
                  ->sameAs("( i0 % 16 ) * 8 + i1"_));
  // i143
  EXPECT_TRUE(simplifyExpr(
                  "( ( ( 8 * i0 ) + i1 ) % 128 ) / 8"_,
                  {},
                  {"0 <= i0 && i0 < 32 && 0 <= i1 && i1 < 8"_})
                  ->sameAs("i0 % 16"_));
  // i144
  EXPECT_TRUE(simplifyExpr(
                  "( ( 8 * i0 ) + i1 ) / 128"_,
                  {},
                  {"0 <= i0 && i0 < 32 && 0 <= i1 && i1 < 8"_})
                  ->sameAs("i0 / 16"_));
  // i142 % 8
  EXPECT_TRUE(simplifyExpr(
                  "( ( ( 8 * i0 ) + i1 ) % 128 ) % 8"_,
                  {},
                  {"0 <= i0 && i0 < 32 && 0 <= i1 && i1 < 8"_})
                  ->sameAs("i1"_));
}

// See https://github.com/NVIDIA/Fuser/pull/1827
TEST_F(ExprSimplifierTest, OrderTransitivity) {
  // Macro is just for nicer error printing
#define EXPECT_VALUE_TRUE(val)            \
  EXPECT_TRUE(val->value().hasValue());   \
  if (val->value().hasValue()) {          \
    EXPECT_TRUE(val->value().as<bool>()); \
  }
  EXPECT_VALUE_TRUE(simplifyExpr("neg( 8 ) < 0"_, {}, {}));

  // This doesn't simplify at all
  // EXPECT_VALUE_TRUE(simplifyExpr("neg( 8 ) < neg( i0 )"_, {}, {"i0 < 8"_}));

  // This doesn't simplify at all
  // EXPECT_VALUE_TRUE(simplifyExpr("neg( i0 ) < 0"_, {}, {"0 < i0"_}));

  EXPECT_VALUE_TRUE(simplifyExpr("0 < abs( i0 )"_, {}, {"0 < i0"_}));
  EXPECT_VALUE_TRUE(simplifyExpr("abs( i0 ) > 0"_, {}, {"i0 > 0"_}));
  EXPECT_VALUE_TRUE(simplifyExpr("abs( i0 ) > 0"_, {}, {"0 < i0"_}));

  // This simplifies to ( ( -i0 ) < 0 ) but doesn't go one more step to
  // multiply both sides by -1 and check assumption
  // EXPECT_VALUE_TRUE(simplifyExpr("neg( abs( i0 ) ) < 0"_, {}, {"0 < i0"_}));

  // This simplifies to ( ( -i0 ) < i1 ) using i0 > 0 => abs(i0) = i0, but
  // misses the final step.
  // EXPECT_VALUE_TRUE(
  //    simplifyExpr("neg( abs( i0 ) ) < i1"_, {}, {"i1 >= 0 && i0 > 0"_}));

  EXPECT_VALUE_TRUE(simplifyExpr("neg( abs( 8 ) ) < i0"_, {}, {"i0 >= 0"_}));
#undef EXPECT_VALUE_TRUE
}

// This was not evaluated away because i5 is a loop index variable
// starting with a non-zero value.
//
// ((((i0 * 32) + (((i5 + nvfuser_zero) * 4) + 0)) >= 0)
TEST_F(ExprSimplifierTest, NonZeroLoopIndexStart) {
  EXPECT_TRUE(simplifyExpr("( i5 * 4 ) >= 0 "_, {}, {"5 <= i5 && i5 < 8"_})
                  ->value()
                  .as<bool>());
}

} // namespace nvfuser
