// clang-format off
/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-present NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
// clang-format on
#include <device_lower/lower2device.h>
#include <device_lower/output_shape_assumptions.h>

#include <ATen/cuda/CUDAContext.h>
#include <debug.h>
#include <device_lower/analysis/device_version.h>
#include <device_lower/analysis/divisible_split.h>
#include <device_lower/analysis/tensor_producer_aliases.h>
#include <device_lower/launch_range_assumptions.h>
#include <device_lower/pass/alias_memory.h>
#include <device_lower/pass/allocation.h>
#include <device_lower/pass/circular_buffer.h>
#include <device_lower/pass/expr_sort.h>
#include <device_lower/pass/fusion_simplifier.h>
#include <device_lower/pass/grid_serialization.h>
#include <device_lower/pass/index.h>
#include <device_lower/pass/inline_ptx.h>
#include <device_lower/pass/inplace_alias.h>
#include <device_lower/pass/insert_syncs.h>
#include <device_lower/pass/instrument.h>
#include <device_lower/pass/loops.h>
#include <device_lower/pass/magic_zero.h>
#include <device_lower/pass/predicate.h>
#include <device_lower/pass/replace_size.h>
#include <device_lower/pass/rng.h>
#include <device_lower/pass/unroll.h>
#include <device_lower/pass/vectorize_welford.h>
#include <device_lower/pass/warp_reduce.h>
#include <device_lower/utils.h>
#include <device_lower/validation.h>
#include <expr_evaluator.h>
#include <expr_simplifier.h>
#include <fusion.h>
#include <id_model/id_model.h>
#include <instrumentation.h>
#include <ir/utils.h>
#include <multidevice/utils.h>

#include <limits>
#include <list>
#include <span>
#include <unordered_map>
#include <unordered_set>

namespace nvfuser {

thread_local GpuLower* active_gpu_lower = nullptr; // NOLINT
namespace {

constexpr auto kLaunchExtentValidations = "launch_extent_validations";

class KIRCleaner : public OptOutDispatch {
 public:
  //! Remove nop IR nodes
  static std::vector<Expr*> cleanUp(const std::vector<Expr*>& loop_nests) {
    KIRCleaner cleaner;
    std::vector<Expr*> out_loop_nests;
    for (auto loop_nest : loop_nests) {
      cleaner.dispatch(loop_nest);
      // No need to keep the loop nest if it's determined to be nop
      if (!cleaner.is_nop_) {
        out_loop_nests.push_back(loop_nest);
      }
    }
    return out_loop_nests;
  }

 private:
  using OptOutDispatch::handle;
  void dispatch(Expr* expr) final {
    if (expr->isA<kir::ForLoop>() || expr->isA<kir::IfThenElse>()) {
      OptOutDispatch::dispatch(expr);
    } else {
      // Any non-scoping expr is not considered nop
      is_nop_ = false;
    }
  }

  void handle(kir::ForLoop* fl) final {
    auto exprs = fl->body().exprs();
    fl->body().clear();
    for (auto expr : exprs) {
      dispatch(expr);
      // Add the expr to the loop body only when the expr is not nop
      if (!is_nop_) {
        fl->body().pushBack(expr);
      }
    }
    // The loop is nop when no expr exists in the body
    is_nop_ = fl->body().empty();
  }

  void handle(kir::IfThenElse* ite) final {
    const auto conditional = ite->predicate()->value();

    // Visit the then block
    auto then_exprs = ite->thenBody().exprs();
    ite->thenBody().clear();
    if (!conditional->isConst() || conditional->value().as<bool>()) {
      for (auto expr : then_exprs) {
        dispatch(expr);
        if (!is_nop_) {
          ite->thenBody().pushBack(expr);
        }
      }
    }

    const bool then_nop = ite->thenBody().empty();

    // Visit the else block
    auto else_exprs = ite->elseBody().exprs();
    ite->elseBody().clear();
    if (!conditional->isConst() || !conditional->value().as<bool>()) {
      for (auto expr : else_exprs) {
        dispatch(expr);
        if (!is_nop_) {
          ite->elseBody().pushBack(expr);
        }
      }
    }

    const bool else_nop = ite->elseBody().empty();

    // If the then block is nop but the else is not, invert the
    // conditional and move the exprs in the else block to the then
    // block.
    if (then_nop && !else_nop) {
      Val* pred = ite->predicate()->value();
      Val* not_pred = SimplifyingIrBuilder::logicalNotExpr(pred);
      ite->predicate()->setValue(not_pred);
      for (auto expr : ite->elseBody().exprs()) {
        ite->thenBody().pushBack(expr);
      }
      ite->elseBody().clear();
    }

    // This IfThenElse is nop if both the then and else blocks are nop
    is_nop_ = then_nop && else_nop;
  }

 private:
  //! True if the last visited expr is nop
  bool is_nop_ = false;
};

} // namespace

void segmenterHintCleanup(Fusion* fusion) {
  for (auto expr : fusion->exprs()) {
    if (expr->isA<LoadStoreOp>()) {
      auto op = expr->as<LoadStoreOp>();
      if (op->opType() == LoadStoreOpType::SegmenterSet) {
        op->setOpType(LoadStoreOpType::Set);
      }
    }
  }
}

std::tuple<Val*, Val*, kir::GetRNGSeedAndOffsetFromHost*>
getRNGSeedAndOffsetFromHost();

void assignRNGOffset(Fusion* fusion) {
  Val* seed = nullptr;
  Val* first_offset = nullptr;
  kir::GetRNGSeedAndOffsetFromHost* getseed_op = nullptr;
  int64_t counter = 0;
  for (auto expr : fusion->exprs()) {
    if (auto rop = dynamic_cast<RNGOp*>(expr)) {
      if (!rop->isDeterministic()) {
        if (seed == nullptr) {
          std::tie(seed, first_offset, getseed_op) =
              getRNGSeedAndOffsetFromHost();
        }
        Val* offset = SimplifyingIrBuilder::addExpr(first_offset, counter);
        rop->setSeedAndOffset(seed, offset);
        counter++;
      }
    }
  }
  if (getseed_op != nullptr) {
    getseed_op->offsets() = counter;
  }
}

// Dump expr string if enable lower_verbose
void dumpExprsIfEnabled(
    const std::vector<Expr*>& exprs,
    std::string pass_name,
    bool force_enable = false) {
  auto enabled_by_env = [&pass_name]() {
    if (!isDebugDumpEnabled(DebugDumpOption::LowerVerbose)) {
      return false;
    }
    const auto& args = getDebugDumpArguments(DebugDumpOption::LowerVerbose);
    return (
        args.empty() ||
        std::find(args.begin(), args.end(), pass_name) != args.end());
  };
  if (force_enable || enabled_by_env()) {
    debug() << "After " << pass_name << ":" << std::endl;
    for (auto exp : exprs) {
      // `Expr::toString()` already ends with a new line.
      debug() << exp->toString();
    }
  }
}

GpuLower::GpuLower(Fusion* fusion, const CompileParams& cparams)
    : passes_(
          // Passes will be executed in the order they are added here
          // Each pass is a pair of (name, function), where the name will be
          // printed in verbose mode of lowering. The function must take a
          // const std::vector<Expr*>& and return a std::vector<Expr*>.
          {{"removeTensorProducerAliases", removeTensorProducerAliases},
           {"LoopNestGenerator", LoopNestGenerator::loweredExprs},
           {"loadStoreOpInserter", loadStoreOpInserter},
           {"insertGridSerializationSyncs", insertGridSerializationSyncs},
           {"insertAllocations", insertAllocations},
           {"setInplaceAlias", setInplaceAlias},
           {"reuseMemoryAllocations", reuseMemoryAllocations},
           {"CircularBufferPass", CircularBufferPass::run},
           {"insertRawThreadSynchronization", insertRawThreadSynchronization},
           {"insertWarThreadSynchronization", insertWarThreadSynchronization},
           {"insertWarAsyncWait", insertWarAsyncWait},
           {"UnrollPass", UnrollPass::runPass},
           {"IndexLowering", IndexLowering::getIndexedExprs},
           {"fuseWarpReduce", fuseWarpReduce},
           {"generateConditionalFromPredicate",
            generateConditionalFromPredicate},
           {"vectorizeWelford", vectorizeWelford},
           {"addRNG", addRNG},
           {"allocateCommonScalars", allocateCommonScalars},
           {"insertMagicZero", insertMagicZero},
           {"KIRCleaner", KIRCleaner::cleanUp},
           {"instrumentKernel", instrumentKernel},
           {"lowerToInlinePtx", lowerToInlinePtx}}),
      cparams_(cparams) {
  if (isDebugDumpEnabled(DebugDumpOption::FusionIrMath)) {
    fusion->printMath();
  }
  if (isDebugDumpEnabled(DebugDumpOption::FusionIr)) {
    fusion->print();
  }

  analysis(fusion);
}

namespace {
struct LowerGuard {
  LowerGuard(GpuLower* gpu_lower) {
    active_gpu_lower = gpu_lower;
  }
  ~LowerGuard() {
    active_gpu_lower = nullptr;
  }
};

} // namespace

kir::Kernel* GpuLower::run() {
  FusionGuard fg(fusion_);
  LowerGuard lower_guard(this);
  FusionInfoGuard fusion_info_guard(&info_);

  // Reorder expressions for loop-nest generation respecting computeAt
  // relationships
  auto exprs_lowered = reorderExprsForComputeAt();
  dumpExprsIfEnabled(exprs_lowered, "reorderExprsForComputeAt");

  commonScalarMap().initialize(exprs_lowered);

  // For RNG ops whose seed and offset are not yet set, grab the seed and offset
  // from the host and assign them to the ops.
  // This must be after expr sort, because we do not want the generated
  // computation of offset and seed to be considered as part of fusion
  // definition
  assignRNGOffset(fusion_);

  for (auto [name, pass] : passes()) {
    exprs_lowered = pass(exprs_lowered);
    dumpExprsIfEnabled(exprs_lowered, name);
  }

  // We now have the lowered expressions, finalize the kernel IR. This function
  // will also copy over some relevant information for code generation from
  // GpuLower.
  kernel_->finalize(exprs_lowered);

  return kernel_.get();
}

namespace {

// Get IdModelOptions set through NVFUSER_ENABLE and overwritten for the
// given Fusion
IdModelOptions getIdModelOptions(Fusion* fusion) {
  IdModelOptions options;

  // If not supported, disable use of TensorIndexer by default. It is
  // still used if explicitly opted-in (see, for example,
  // Index::getConsumerIndex)
  if (!TensorIndexer::isSupported(fusion)) {
    options.setTensorIndexer(false);
  }

  return options;
}

} // namespace

void GpuLower::analysis(Fusion* fusion) {
  FUSER_PERF_SCOPE("GpuLower::lower");
  NVF_ERROR(fusion != nullptr);
  NVF_ERROR(
      active_gpu_lower == nullptr, "Nested lowering passes are not supported");

  LowerGuard lower_guard(this);
  FusionInfoGuard fusion_info_guard(&info_);

  // Use int64 by default as the kernel index type
  if (!cparams_.index_type.has_value()) {
    cparams_.index_type = PrimDataType::Int;
  }

  // Copy fusion into a new kernel for processing
  kernel_ = std::make_unique<kir::Kernel>(fusion, indexType());
  // Alias the fusion kernel caries around as a view of itself.
  fusion_ = kernel_.get();

  dumpExprsIfEnabled(fusion_->exprs(), "initialize lowering");

  segmenterHintCleanup(fusion_);
  FusionGuard fg(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "segmenterHintCleanup");

  id_model_options_ = getIdModelOptions(fusion_);

  // Temporarily set allKnownVals to inputs. In the future, we will have a real
  // pass to determine how to set allKnownVals.
  // TODO: revisit all passes on how they handle exprs in the fusion. Should we
  // change their use of fusion_->exprs() to only include exprs that are not
  // between inputs and allKnownVals()?
  allKnownVals() = kernel_->inputs();
  dumpExprsIfEnabled(fusion_->exprs(), "set allKnownVals");

  // prepare for lowering
  validateIr(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateIr");

  // Determines minimum device version necessary to compile and run this fusion.
  std::tie(min_device_version_, min_device_version_reason_) =
      MinimumDeviceVersion::compute(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "MinimumDeviceVersion");

  // Checks if any TIDx dim is marked as padded to a warp. Also checks if we can
  // determine the padding is explicitly a single warp.
  info().set(std::make_unique<PaddedParallelDimensions>(
      collectPaddedParallelDims(fusion_)));
  dumpExprsIfEnabled(fusion_->exprs(), "collectPaddedParallelDims");

  // Replaces integers that are tensor sizes by named scalars as "T0.size[0]"
  replaceSymbolicSizes(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "replaceSymbolicSizes");

  // Does not need to be placed here as it has no dependency to any other
  // analysis.
  info().set(std::make_unique<TensorInitVal>(fusion_));

  // New IterDomains may be created, so it is expected that generated
  // code may use diffrent variable names
  info().set(std::make_unique<IdModel>(
      fusion_,
      /*build_graphs=*/true,
      /*allow_self_mapping=*/false,
      /*validate=*/false));
  info().idModel().validateAndPropagatePType();

  // Build what's refered to as the compute at map. This map contains the
  // mappings of all iteration domains across the fusion. There are three types
  // of mappings Permissive, Exact, and Loop, see compute_at_map.h/cpp for more
  // information.
  //
  // Depends on IdModel
  info().set(std::make_unique<ComputeAtMap>(fusion_));

  // Requires IdModel as expression sorting is necessary
  resolveComputeWith(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "resolveComputeWith");

  if (isDebugDumpEnabled(DebugDumpOption::ComputeAtMap)) {
    debug() << info().caMap().toString() << std::endl;
  }
  info().caMap().validateAndPropagatePType();
  dumpExprsIfEnabled(fusion_->exprs(), "validateAndPropagatePType");

  // Uses compute_at_map, find all splits that are enforced to be divisible
  divisible_splits_ = getAllDivisibleSplits(fusion_, &info().caMap());
  dumpExprsIfEnabled(fusion_->exprs(), "getAllDivisibleSplits");

  // Used in parallel dimension map
  info().set(std::make_unique<ConcretizedBroadcastDomains>(fusion_));
  dumpExprsIfEnabled(fusion_->exprs(), "build ConcretizedBroadcastDomains");

  info().set(std::make_unique<ParallelDimensionMap>(fusion_));
  if (isDebugDumpEnabled(DebugDumpOption::ParallelDimensions)) {
    debug() << "Parallel dimension map:" << std::endl;
    debug() << info().parallelDimensionMap().toString() << std::endl;
  }
  dumpExprsIfEnabled(fusion_->exprs(), "build parallelDimensionMap");

  validate1dTmaLoad(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validate1dTmaLoad");

  // Validate mma data format and compatibility if any on the fusion.
  validateMma(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateMma");

  validateReductions(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateReductions");

  // Compute thread predicates. Depends on parallel_dimension_map_
  info().set(std::make_unique<ThreadPredicateMap>(fusion_));
  dumpExprsIfEnabled(fusion_->exprs(), "build thread_pred_map_");

  // Fuse cetain patterns of reductions, such as a grid reduction
  // followed by a grid broadcast. Only depends on parallelization and
  // thread predicate map.
  info().set(std::make_unique<FusedReductionInfo>(
      fuseReductionsAndBroadcasts(fusion_)));
  dumpExprsIfEnabled(fusion_->exprs(), "fuseReductionsAndBroadcasts");

  // When allreduce is generated, rebuild thread predicate map
  if (!info().fusedReductionInfo().allreduceIds().empty()) {
    info().set(std::make_unique<ThreadPredicateMap>(fusion_));
  }

  // Depends on ComputeAtMap
  validateAndConvertIterDomainGrouping(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateAndConvertIterDomainGrouping");

  // Assumes all grouped reductions are convered to
  // GroupedReductionOp, which is done by
  // validateAndConvertIterDomainGrouping
  validateGroupedReductions(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateGroupedReductions");

  // Want to run this after parallel map is created.
  // Needs info about grouped reductions.
  // vectorized_accesses_ and vectorized_set_info_ are filled.
  validateAndCollectVectorizeInfo(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateAndCollectVectorizeInfo");

  // all of the lookup TVs are fusion inputs
  validateLookupTV(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateLookupTV");

  validateScatter(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "validateScatter");

  // Find trivial global to global broadcast, squeeze, and set operations and
  // mark their outputs as aliases of their inputs.
  findTensorProducerAliases(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "findTensorProducerAliases");

  // Depends on thread_pred_map_, validates parallelization collects which
  // tensor views need WAR or RAW syncs
  sync_map_ = std::make_shared<const SyncMap>(fusion_);
  if (isDebugDumpEnabled(DebugDumpOption::SyncMap)) {
    debug() << sync_map_->toString() << std::endl;
  }
  dumpExprsIfEnabled(fusion_->exprs(), "SyncMap");

  non_divisible_split_info_ = std::make_unique<NonDivisibleSplitInfo>(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "build nonDivisibleSplitInfo");

  circularBufferInfo().build(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "build circularBufferInfo");

  info().caMap().allocateIndexVariables();
  dumpExprsIfEnabled(fusion_->exprs(), "allocateIndexVariables");

  if (idModelOptions().isTensorIndexerEnabled()) {
    // Depends on CircularBufferInfo and compute_at_map_->allocateIndexVariables
    info().idModel().allocateLoopIndexVariables();
  }

  tensor_indexer_ = std::make_unique<TensorIndexer>(info().idModel());

  non_divisible_predicate_info_ =
      std::make_unique<NonDivisiblePredicateInfo>(fusion_);

  // Detects all exprssions that don't need predicates. Depends on
  // nonDivisibleSplitInfo.
  pred_elimination_ = std::make_unique<PredicateElimination>(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "build predicateElimination");

  consumerToTMAInfo() = getConsumerToTMAInfoMap(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "getConsumerToTMAInfoMap");

  tmemInfo() = computeTMemInfo(fusion_);
  dumpExprsIfEnabled(fusion_->exprs(), "computeTMemInfo");

  info().set(std::make_unique<BatchedTmaInfo>(fusion_));
  dumpExprsIfEnabled(fusion_->exprs(), "build BatchedTmaInfo");
}

kir::Kernel* GpuLower::kernel() const {
  NVF_CHECK(kernel_);
  return kernel_.get();
}

GpuLower* GpuLower::current() {
  NVF_ERROR(active_gpu_lower != nullptr, "No active GpuLower available");
  return active_gpu_lower;
}

bool GpuLower::hasCurrent() {
  return active_gpu_lower != nullptr;
}

std::vector<Val*> GpuLower::getMaterializedOutputShape(
    size_t output_index) const {
  // The host IR JIT launches directly without KernelExecutor's check for
  // preallocated outputs.
  if (indexType() != PrimDataType::Int ||
      isOptionEnabled(EnableOption::HostIrJit)) {
    return {};
  }
  const auto has_plain_sizes = [](const TensorView* tv) {
    const auto is_sharded_id = [](IterDomain* id) {
      return id->isDeviceDim() || id->isStream();
    };
    return getLastDimAdjustment(tv->dtype()).isTrivial() &&
        std::ranges::none_of(tv->getLogicalDomain(), is_sharded_id) &&
        std::ranges::none_of(tv->getLoopDomain(), is_sharded_id);
  };
  auto* tv = dynamic_cast<TensorView*>(fusion_->outputs().at(output_index));
  if (tv == nullptr || tv->isFusionInput() || tv->hasAllocation() ||
      fusion_->getOutputAlias(tv).type != AllocationType::New ||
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

void GpuLower::requireMaterializedOutputShape(
    size_t output_index,
    const std::vector<Val*>& shape) {
  const auto message = to_str(
      "Logical volume of output ", output_index, " does not fit in int64_t");
  if (std::ranges::any_of(validations_, [&](const auto& check) {
        return check.second == message;
      })) {
    return;
  }

  // Allocation establishes this bound on the resulting tensor. Validate the
  // inferred volume explicitly because callers can also supply output
  // buffers. Divide the remaining budget so the check never forms a product.
  auto* limit = IrBuilder::create<Val>(std::numeric_limits<int64_t>::max());
  auto* has_zero = fusion_->falseVal();
  auto* nonnegative = fusion_->trueVal();
  for (auto* extent : shape) {
    limit = IrBuilder::divExpr(
        limit, IrBuilder::maxExpr(extent, fusion_->oneVal()));
    has_zero = IrBuilder::logicalOrExpr(
        has_zero, IrBuilder::eqExpr(extent, fusion_->zeroVal()));
    nonnegative = IrBuilder::logicalAndExpr(
        nonnegative, IrBuilder::geExpr(extent, fusion_->zeroVal()));
  }
  auto* fits = IrBuilder::logicalAndExpr(
      nonnegative,
      IrBuilder::logicalOrExpr(
          has_zero, IrBuilder::gtExpr(limit, fusion_->zeroVal())));
  // Preserve the explicit zero check: empty tensors have zero volume even
  // when multiplying the remaining extents would overflow.
  validations_.emplace_back(fits, message);
  fusion_->manage(kRequiresExecutorShapeValidation, true);
}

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

void GpuLower::enableLaunchExtentValidations() {
  kernel()->manage(kLaunchExtentValidations, std::vector<Val*>{});
}

bool GpuLower::hasLaunchExtentValidations() const {
  return kernel()->hasManaged(kLaunchExtentValidations);
}

void GpuLower::requireLaunchExtent(Val* condition) {
  auto& checks =
      kernel()->getManaged<std::vector<Val*>>(kLaunchExtentValidations);
  if (std::ranges::none_of(
          checks, [&](Val* check) { return condition->sameAs(check); })) {
    checks.push_back(condition);
    kernel()->manage(kRequiresExecutorShapeValidation, true);
  }
}

void GpuLower::validateLaunchExtents(ExpressionEvaluator& evaluator) const {
  if (hasLaunchExtentValidations()) {
    for (auto* condition :
         kernel()->getManaged<std::vector<Val*>>(kLaunchExtentValidations)) {
      NVF_CHECK(
          evaluator.evaluate(condition).as<bool>(),
          "Launch extent exceeds the supported CUDA grid or integer range");
    }
  }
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

void GpuLower::propagateExprInfo(const Expr* old_expr, const Expr* new_expr) {
  predicateElimination().propagateRemovalInfo(old_expr, new_expr);
  if (old_expr->isA<kir::Allocate>()) {
    auto alloc_info_it =
        localAllocationInfoMap().find(old_expr->as<kir::Allocate>());
    if (alloc_info_it != localAllocationInfoMap().end()) {
      auto alloc_info =
          std::make_unique<LocalAllocationInfo>(*(alloc_info_it->second));
      localAllocationInfoMap().emplace(
          new_expr->as<kir::Allocate>(), std::move(alloc_info));
    }
  }
}

bool GpuLower::resolveComputeWith(Fusion* fusion) {
  std::vector<Expr*> exprs_sorted;

  bool updated = false;
  for (auto val : fusion->usedMathVals()) {
    auto tv = dynamic_cast<TensorView*>(val);
    if (tv == nullptr) {
      continue;
    }
    if (tv->hasComputeWith()) {
      if (exprs_sorted.empty()) {
        exprs_sorted = reorderExprsForComputeAt();
      }
      if (tv->resolveComputeWith(exprs_sorted)) {
        updated = true;
        info().caMap().updateComputeWith(tv);
      }
    }
  }

  // The Loop graph needs to be updated as the compute positions of
  // the updated tensors differ
  if (updated && info().hasIdModel()) {
    info().idModel().removeGraph(IdMappingMode::LOOP);
    info().idModel().buildGraph(IdMappingMode::LOOP);
    info().idModel().validateAndPropagatePType();
  }

  return updated;
}

Val* GpuLower::getLoopIndexVariable(
    IterDomain* id,
    CircularBufferLoopStage stage) const {
  if (idModelOptions().isTensorIndexerEnabled()) {
    return info().idModel().getLoopIndexVariable(id, stage);
  } else {
    return info().caMap().getIndexVariable(id, stage);
  }
}

void GpuLower::aliasTensorProducer(TensorView* consumer, TensorView* producer) {
  if (TensorView* producer_alias = getTensorProducerAlias(producer)) {
    // Chase reference. If producer itself is an alias, then get the tensor it
    // is aliased to.
    NVF_ERROR(
        getTensorProducerAlias(producer_alias) == nullptr,
        "Found unsimplified alias from ",
        producer->toString(),
        " to ",
        producer_alias->toString(),
        " which is then aliased to ",
        getTensorProducerAlias(producer_alias)->toString());
    producer = producer_alias;
  }
  tensor_producer_alias_map_[consumer] = producer;
  for (auto& [c, p] : tensor_producer_alias_map_) {
    // If anything was previously aliased _to_ consumer, update those links to
    // point to producer
    if (p == consumer) {
      p = producer;
    }
  }
}

const AllocationDomainInfo& GpuLower::getAllocationInfo(TensorView* tv) const {
  auto it = allocationInfo().find(tv);
  NVF_ERROR(
      it != allocationInfo().end(),
      "Allocation info not found for ",
      tv->toString());
  return it->second;
}

} // namespace nvfuser
