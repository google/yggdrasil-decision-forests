/*
 * Copyright 2022 Google LLC.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_utils.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <vector>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/learner/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/learner/decision_tree/label.h"
#include "yggdrasil_decision_forests/learner/decision_tree/utils.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/learner/gradient_boosted_trees/loss/loss_interface.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.pb.h"
#include "yggdrasil_decision_forests/utils/concurrency.h"
#include "yggdrasil_decision_forests/utils/logging.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace gradient_boosted_trees {

namespace {
// Returns true if the given loss returns logits.
bool IsLogitLoss(proto::Loss loss) {
  return loss == proto::BINOMIAL_LOG_LIKELIHOOD ||
         loss == proto::MULTINOMIAL_LOG_LIKELIHOOD ||
         loss == proto::BINARY_FOCAL_LOSS;
}
}  // namespace

// Set the value of a leaf node.
template <bool weighted>
absl::Status SetLeafValueWithNewtonRaphsonStep(
    const proto::GradientBoostedTreesTrainingConfig& gbt_config,
    const absl::Span<const UnsignedExampleIdx> selected_examples,
    const absl::Span<const float> weights, const GradientData& gradients,
    decision_tree::NodeWithChildren* node) {
  if constexpr (weighted) {
    DCHECK_LE(selected_examples.size(), weights.size());
  }
  if constexpr (!weighted) {
    DCHECK(weights.empty());
  }

  const auto& gradient = gradients.gradient;
  const auto& hessian = gradients.hessian;

  const bool use_hessian_gain = gbt_config.use_hessian_gain();

  double sum_weighted_gradient = 0;
  double sum_weighted_square_gradient = 0;
  double sum_weighted_hessian = 0;
  double sum_weights = 0;
  if constexpr (!weighted) {
    sum_weights = selected_examples.size();
  }

  for (const auto example_idx : selected_examples) {
    const float unit_gradient = gradient[example_idx];
    const float unit_hessian = hessian[example_idx];

    DCheckIsFinite(unit_gradient);
    DCheckIsFinite(unit_hessian);

    if constexpr (weighted) {
      const float weight = weights[example_idx];
      sum_weighted_gradient += weight * unit_gradient;
      sum_weighted_hessian += weight * unit_hessian;
      if (!use_hessian_gain) {
        sum_weighted_square_gradient += weight * unit_gradient * unit_gradient;
      }
      sum_weights += weight;
    } else {
      sum_weighted_gradient += unit_gradient;
      sum_weighted_hessian += unit_hessian;
      if (!use_hessian_gain) {
        sum_weighted_square_gradient += unit_gradient * unit_gradient;
      }
    }
  }

  DCheckIsFinite(sum_weighted_gradient);
  DCheckIsFinite(sum_weighted_hessian);

  if (sum_weighted_hessian <= kMinHessianForNewtonStep) {
    sum_weighted_hessian = kMinHessianForNewtonStep;
  }

  auto* reg = node->mutable_node()->mutable_regressor();

  // Save the label statistics used to train the child nodes.
  if (use_hessian_gain) {
    reg->set_sum_gradients(sum_weighted_gradient);
    reg->set_sum_hessians(sum_weighted_hessian);
    reg->set_sum_weights(sum_weights);
  } else {
    reg->mutable_distribution()->set_sum(sum_weighted_gradient);
    reg->mutable_distribution()->set_sum_squares(sum_weighted_square_gradient);
    reg->mutable_distribution()->set_count(sum_weights);
  }

  const double numerator = decision_tree::l1_threshold(
      sum_weighted_gradient, gbt_config.l1_regularization());
  const double denominator =
      sum_weighted_hessian + gbt_config.l2_regularization();
  float value = gbt_config.shrinkage() * numerator / denominator;
  // TODO - b/311636358: Move this information to the AbstractLoss class.
  const auto& loss = gbt_config.loss();
  if (IsLogitLoss(loss)) {
    value = std::clamp(value, -gbt_config.clamp_leaf_logit(),
                       gbt_config.clamp_leaf_logit());
  }
  reg->set_top_value(value);
  return absl::OkStatus();
}

template absl::Status SetLeafValueWithNewtonRaphsonStep<true>(
    const proto::GradientBoostedTreesTrainingConfig& gbt_config,
    absl::Span<const UnsignedExampleIdx> selected_examples,
    absl::Span<const float> weights, const GradientData& gradients,
    decision_tree::NodeWithChildren* node);

template absl::Status SetLeafValueWithNewtonRaphsonStep<false>(
    const proto::GradientBoostedTreesTrainingConfig& gbt_config,
    absl::Span<const UnsignedExampleIdx> selected_examples,
    absl::Span<const float> weights, const GradientData& gradients,
    decision_tree::NodeWithChildren* node);

decision_tree::CreateSetLeafValueFunctor
SetLeafValueWithNewtonRaphsonStepFunctor(
    const proto::GradientBoostedTreesTrainingConfig& gbt_config,
    const GradientData& gradients) {
  return [&gradients, &gbt_config](
             const dataset::VerticalDataset& train_dataset,
             const absl::Span<const UnsignedExampleIdx> selected_examples,
             const absl::Span<const float> weights,
             const model::proto::TrainingConfig& config,
             const model::proto::TrainingConfigLinking& config_link,
             decision_tree::NodeWithChildren* node) -> absl::Status {
    if (weights.empty()) {
      return SetLeafValueWithNewtonRaphsonStep</*weighted=*/false>(
          gbt_config, selected_examples, weights, gradients, node);
    } else {
      return SetLeafValueWithNewtonRaphsonStep</*weighted=*/true>(
          gbt_config, selected_examples, weights, gradients, node);
    }
  };
}

absl::Status SetLeafValueWithNewtonRaphsonStep(
    const proto::GradientBoostedTreesTrainingConfig& gbt_config,
    const decision_tree::proto::LabelStatistics& label_statistics,
    decision_tree::proto::Node* node) {
  node->set_num_pos_training_examples_without_weight(
      label_statistics.num_examples());

  double sum_gradients = 0;
  double sum_hessians = 0;

  switch (label_statistics.type_case()) {
    case decision_tree::proto::LabelStatistics::kRegressionWithHessian:
      sum_gradients = label_statistics.regression_with_hessian().labels().sum();
      sum_hessians = label_statistics.regression_with_hessian().sum_hessian();
      break;

    default:
      return absl::InternalError("No hessian data available");
  }

  if (sum_hessians <= kMinHessianForNewtonStep) {
    sum_hessians = kMinHessianForNewtonStep;
  }

  const double numerator = decision_tree::l1_threshold(
      sum_gradients, gbt_config.l1_regularization());
  const double denominator = sum_hessians + gbt_config.l2_regularization();
  float value = gbt_config.shrinkage() * numerator / denominator;
  const auto& loss = gbt_config.loss();
  if (IsLogitLoss(loss)) {
    value = std::clamp(value, -gbt_config.clamp_leaf_logit(),
                       gbt_config.clamp_leaf_logit());
  }
  auto* reg = node->mutable_regressor();
  reg->set_top_value(value);

  if (gbt_config.use_hessian_gain()) {
    reg->set_sum_gradients(sum_gradients);
    reg->set_sum_hessians(sum_hessians);
    reg->set_sum_weights(
        label_statistics.regression_with_hessian().labels().count());
  } else {
    *reg->mutable_distribution() =
        label_statistics.regression_with_hessian().labels();
  }

  return absl::OkStatus();
}

double UpdatePredictionWithSingleUnivariateTree(
    const dataset::VerticalDataset& dataset,
    const decision_tree::DecisionTree& tree, std::vector<float>* predictions,
    const UnsignedExampleIdx begin_idx, const UnsignedExampleIdx end_idx) {
  double sum_abs_predictions = 0;
  for (UnsignedExampleIdx example_idx = begin_idx; example_idx < end_idx;
       example_idx++) {
    const auto& leaf = tree.GetLeaf(dataset, example_idx);
    (*predictions)[example_idx] += leaf.regressor().top_value();
    sum_abs_predictions += std::abs(leaf.regressor().top_value());
  }
  return sum_abs_predictions;
}

double UpdatePredictionWithMultipleUnivariateTrees(
    const dataset::VerticalDataset& dataset,
    const std::vector<const decision_tree::DecisionTree*>& trees,
    std::vector<float>* predictions, const UnsignedExampleIdx begin_idx,
    const UnsignedExampleIdx end_idx) {
  double sum_abs_predictions = 0;
  const int num_trees = trees.size();
  for (UnsignedExampleIdx example_idx = begin_idx; example_idx < end_idx;
       example_idx++) {
    for (int grad_idx = 0; grad_idx < num_trees; grad_idx++) {
      const auto& leaf = trees[grad_idx]->GetLeaf(dataset, example_idx);
      (*predictions)[grad_idx + example_idx * num_trees] +=
          leaf.regressor().top_value();
      sum_abs_predictions += std::abs(leaf.regressor().top_value());
    }
  }
  return sum_abs_predictions;
}

absl::Status UpdatePredictions(
    const std::vector<const decision_tree::DecisionTree*>& trees,
    const dataset::VerticalDataset& dataset, std::vector<float>* predictions,
    double* mean_abs_prediction, utils::concurrency::ThreadPool* thread_pool) {
  const UnsignedExampleIdx num_examples = dataset.nrow();
  if (num_examples == 0) {
    if (mean_abs_prediction) {
      *mean_abs_prediction = 0.0;
    }
    return absl::OkStatus();
  }

  std::function<double(size_t, size_t)> update_range;
  if (trees.size() == 1) {
    update_range = [&](size_t begin_idx, size_t end_idx) {
      return UpdatePredictionWithSingleUnivariateTree(
          dataset, *trees.front(), predictions, begin_idx, end_idx);
    };
  } else {
    update_range = [&](size_t begin_idx, size_t end_idx) {
      return UpdatePredictionWithMultipleUnivariateTrees(
          dataset, trees, predictions, begin_idx, end_idx);
    };
  }

  double sum_abs_predictions = 0;
  if (thread_pool != nullptr && thread_pool->num_threads() > 1) {
    std::vector<double> block_sums(thread_pool->num_threads(), 0.0);
    utils::concurrency::ConcurrentForLoop(
        block_sums.size(), thread_pool, num_examples,
        [&](size_t block_idx, size_t begin_idx, size_t end_idx) {
          block_sums[block_idx] = update_range(begin_idx, end_idx);
        });
    for (const double block_sum : block_sums) {
      sum_abs_predictions += block_sum;
    }
  } else {
    sum_abs_predictions = update_range(0, num_examples);
  }
  if (mean_abs_prediction) {
    *mean_abs_prediction = sum_abs_predictions / num_examples;
  }
  return absl::OkStatus();
}

}  // namespace gradient_boosted_trees
}  // namespace model
}  // namespace yggdrasil_decision_forests
