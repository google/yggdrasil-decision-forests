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

// Give access to label values.
//
// A "label filler" is a class that adds/subtracts label values from label
// statistics accumulator (called "accumulator" for short) and label statistics
// buckets (called "label bucket" for short).
//
// An accumulator and a label bucket are similar objects from the point of view
// of the label filler. In practice, a dataset is always split into two
// accumulators while there can be one bucket per examples (therefore, they can
// have different internal structures / numerical precision). Additionally,
// examples can be removed from accumulator, but not from buckets.
//
// A label filler should implement the following methods:
//   InitializeAndZeroAccumulator(accumulator): Initialize an (label statistics)
//     accumulator to the empty state.
//   InitializeAndZeroBucket: Initialize a label bucket to the empty state.
//   Add(accumulator)/Sub(accumulator): Add/subtract an example to an
//     accumulator.
//   Add(label_bucket): Add an example to an accumulator.
//
#ifndef YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_DECISION_TREE_LABEL_ACCESSOR_H_
#define YGGDRASIL_DECISION_FORESTS_LEARNER_DISTRIBUTED_DECISION_TREE_LABEL_ACCESSOR_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/learner/decision_tree/splitter_accumulator.h"
#include "yggdrasil_decision_forests/learner/decision_tree/utils.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace distributed_decision_tree {

// How to represent an example index.
typedef UnsignedExampleIdx ExampleIndex;

// Categorical label filler. Alternative to LabelCategoricalBucket::Filler.
class ClassificationLabelFiller {
 public:
  // How to represent a label value.
  typedef int32_t Label;
  // TODO: Add special handling for unit weights.
  typedef decision_tree::LabelCategoricalBucket</*weighted*/ true> LabelBucket;
  typedef decision_tree::LabelCategoricalScoreAccumulator Accumulator;
  typedef LabelBucket::Initializer AccumulatorInitializer;

  ClassificationLabelFiller(const absl::Span<const Label> labels,
                            const absl::Span<const float> weights,
                            const Label num_classes)
      : labels_(labels), weights_(weights), num_classes_(num_classes) {}

  absl::Span<const Label> labels() const { return labels_; }
  absl::Span<const float> weights() const { return weights_; }
  size_t num_examples() const { return labels_.size(); }

  void InitializeAndZeroAccumulator(Accumulator* accumulator) const {
    accumulator->label.SetNumClasses(num_classes_);
    accumulator->label.Clear();
  }

  void InitializeAndZeroBucket(LabelBucket* bucket) const {
    bucket->value.Clear();
    bucket->value.SetNumClasses(num_classes_);
    bucket->count = 0;
  }

  void Add(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->label.Add(labels_[example_idx]);
    } else {
      accumulator->label.Add(labels_[example_idx], weights_[example_idx]);
    }
  }

  void Sub(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->label.Sub(labels_[example_idx]);
    } else {
      accumulator->label.Sub(labels_[example_idx], weights_[example_idx]);
    }
  }

  void Add(const ExampleIndex example_idx, LabelBucket* bucket) const {
    if (weights_.empty()) {
      bucket->value.Add(labels_[example_idx]);
    } else {
      bucket->value.Add(labels_[example_idx], weights_[example_idx]);
    }
    bucket->count++;
  }

 private:
  const absl::Span<const Label> labels_;
  const absl::Span<const float> weights_;
  const int num_classes_;
};

// Regression label filler. Alternative to LabelNumericalBucket::Filler.
class RegressionLabelFiller {
 public:
  // How to represent a label value.
  typedef float Label;
  // TODO: Add special handling for unit weights.
  typedef decision_tree::LabelNumericalBucket</*weighted*/ true> LabelBucket;
  typedef decision_tree::LabelNumericalScoreAccumulator Accumulator;
  typedef LabelBucket::Initializer AccumulatorInitializer;

  RegressionLabelFiller(const absl::Span<const Label> labels,
                        const absl::Span<const float> weights)
      : labels_(labels), weights_(weights) {}

  absl::Span<const Label> labels() const { return labels_; }
  absl::Span<const float> weights() const { return weights_; }
  size_t num_examples() const { return labels_.size(); }

  void InitializeAndZeroAccumulator(Accumulator* accumulator) const {
    accumulator->label.Clear();
  }

  void InitializeAndZeroBucket(LabelBucket* bucket) const {
    bucket->value.Clear();
    bucket->count = 0;
  }

  void Add(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->label.Add(labels_[example_idx]);
    } else {
      accumulator->label.Add(labels_[example_idx], weights_[example_idx]);
    }
  }

  void Sub(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->label.Sub(labels_[example_idx]);
    } else {
      accumulator->label.Sub(labels_[example_idx], weights_[example_idx]);
    }
  }

  void Add(const ExampleIndex example_idx, LabelBucket* bucket) const {
    if (weights_.empty()) {
      bucket->value.Add(labels_[example_idx]);
    } else {
      bucket->value.Add(labels_[example_idx], weights_[example_idx]);
    }
    bucket->count++;
  }

  float BucketSortKey(const LabelBucket& bucket) const {
    return bucket.value.Mean();
  }

 private:
  const absl::Span<const Label> labels_;
  const absl::Span<const float> weights_;
};

// Regression label filler. Alternative to
// LabelNumericalWithHessianBucket::Filler.
class RegressionWithHessianLabelFiller {
 public:
  // How to represent a label value.
  // TODO: Add special handling for unit weights.
  typedef decision_tree::LabelNumericalWithHessianBucket</*weighted=*/true>
      LabelBucket;
  typedef decision_tree::LabelNumericalWithHessianScoreAccumulator Accumulator;
  typedef LabelBucket::Initializer AccumulatorInitializer;

  RegressionWithHessianLabelFiller(const absl::Span<const float> labels,
                                   const absl::Span<const float> hessians,
                                   const absl::Span<const float> weights)
      : labels_(labels), hessians_(hessians), weights_(weights) {}

  absl::Span<const float> labels() const { return labels_; }
  absl::Span<const float> hessians() const { return hessians_; }
  absl::Span<const float> weights() const { return weights_; }
  size_t num_examples() const { return labels_.size(); }

  void InitializeAndZeroAccumulator(Accumulator* accumulator) const {
    accumulator->label.Clear();
    accumulator->sum_hessian = 0;
  }

  void InitializeAndZeroBucket(LabelBucket* bucket) const {
    bucket->value.Clear();
    bucket->sum_hessian = 0;
    bucket->count = 0;
  }

  void Add(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->label.Add(labels_[example_idx]);
      accumulator->sum_hessian += hessians_[example_idx];
    } else {
      accumulator->label.Add(labels_[example_idx], weights_[example_idx]);
      accumulator->sum_hessian +=
          hessians_[example_idx] * weights_[example_idx];
    }
  }

  void Sub(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->label.Sub(labels_[example_idx]);
      accumulator->sum_hessian -= hessians_[example_idx];
    } else {
      accumulator->label.Sub(labels_[example_idx], weights_[example_idx]);
      accumulator->sum_hessian -=
          hessians_[example_idx] * weights_[example_idx];
    }
  }

  void Add(const ExampleIndex example_idx, LabelBucket* bucket) const {
    if (weights_.empty()) {
      bucket->value.Add(labels_[example_idx]);
      bucket->sum_hessian += hessians_[example_idx];
    } else {
      bucket->value.Add(labels_[example_idx], weights_[example_idx]);
      bucket->sum_hessian += hessians_[example_idx] * weights_[example_idx];
    }
    bucket->count++;
  }

  float BucketSortKey(const LabelBucket& bucket) const {
    return bucket.value.Mean();
  }

 private:
  const absl::Span<const float> labels_;
  const absl::Span<const float> hessians_;
  const absl::Span<const float> weights_;
};

// Regression label filler using second-order Hessian gain and L1/L2
// regularization.
class RegressionHessianGainLabelFiller {
 public:
  typedef decision_tree::LabelHessianNumericalBucket</*weighted=*/true>
      LabelBucket;
  typedef decision_tree::LabelHessianNumericalScoreAccumulator Accumulator;
  typedef LabelBucket::Initializer AccumulatorInitializer;

  RegressionHessianGainLabelFiller(const absl::Span<const float> gradients,
                                   const absl::Span<const float> hessians,
                                   const absl::Span<const float> weights,
                                   const double hessian_l1,
                                   const double hessian_l2)
      : gradients_(gradients),
        hessians_(hessians),
        weights_(weights),
        hessian_l1_(hessian_l1),
        hessian_l2_(hessian_l2) {}

  absl::Span<const float> labels() const { return gradients_; }
  absl::Span<const float> hessians() const { return hessians_; }
  absl::Span<const float> weights() const { return weights_; }
  size_t num_examples() const { return gradients_.size(); }

  void InitializeAndZeroAccumulator(Accumulator* accumulator) const {
    accumulator->Clear();
    accumulator->SetRegularization(hessian_l1_, hessian_l2_);
  }

  void InitializeAndZeroBucket(LabelBucket* bucket) const {
    bucket->content.sum_gradient = 0.;
    bucket->content.sum_hessian = 0.;
    bucket->content.sum_weight = 0.;
    bucket->count = 0;
    bucket->priority = 0.f;
  }

  void Add(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->Add(gradients_[example_idx], hessians_[example_idx], 1.f);
    } else {
      accumulator->AddExample(gradients_[example_idx], hessians_[example_idx],
                              weights_[example_idx]);
    }
  }

  void Sub(const ExampleIndex example_idx, Accumulator* accumulator) const {
    if (weights_.empty()) {
      accumulator->Sub(gradients_[example_idx], hessians_[example_idx], 1.f);
    } else {
      accumulator->SubExample(gradients_[example_idx], hessians_[example_idx],
                              weights_[example_idx]);
    }
  }

  void Add(const ExampleIndex example_idx, LabelBucket* bucket) const {
    if (weights_.empty()) {
      bucket->content.sum_gradient += gradients_[example_idx];
      bucket->content.sum_hessian += hessians_[example_idx];
      bucket->content.sum_weight += 1.0;
    } else {
      const float weight = weights_[example_idx];
      bucket->content.sum_gradient +=
          static_cast<double>(gradients_[example_idx]) * weight;
      bucket->content.sum_hessian +=
          static_cast<double>(hessians_[example_idx]) * weight;
      bucket->content.sum_weight += weight;
    }
    bucket->count++;
  }

  float BucketSortKey(const LabelBucket& bucket) const {
    if (bucket.content.sum_hessian > 0) {
      const double clamped_hessian = std::max(
          static_cast<double>(bucket.content.sum_hessian),
          decision_tree::LabelHessianNumericalScoreAccumulator::
              kMinHessianForNewtonStep);
      return decision_tree::l1_threshold(bucket.content.sum_gradient,
                                         hessian_l1_) /
             (clamped_hessian + hessian_l2_);
    }
    return 0.f;
  }

 private:
  const absl::Span<const float> gradients_;
  const absl::Span<const float> hessians_;
  const absl::Span<const float> weights_;
  const double hessian_l1_;
  const double hessian_l2_;
};

// Gives access to label values.
class AbstractLabelAccessor {
 public:
  virtual ~AbstractLabelAccessor() = default;

  // Classification.
  virtual absl::StatusOr<ClassificationLabelFiller>
  CreateClassificationLabelFiller() const {
    return absl::InternalError(
        "CreateClassificationLabelFiller not implemented");
  }
  virtual absl::StatusOr<ClassificationLabelFiller::AccumulatorInitializer>
  CreateClassificationAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics) const {
    return absl::InternalError(
        "CreateClassificationAccumulatorInitializer not implemented");
  }

  // Regression.
  virtual absl::StatusOr<RegressionLabelFiller> CreateRegressionLabelFiller()
      const {
    return absl::InternalError("CreateRegressionLabelFiller not implemented");
  }
  virtual absl::StatusOr<RegressionLabelFiller::AccumulatorInitializer>
  CreateRegressionAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics) const {
    return absl::InternalError(
        "CreateRegressionAccumulatorInitializer not implemented");
  }

  // Regression with hessian information
  virtual absl::StatusOr<RegressionWithHessianLabelFiller>
  CreateRegressionWithHessianLabelFiller() const {
    return absl::InternalError(
        "CreateRegressionWithHessianLabelFiller not implemented");
  }
  virtual absl::StatusOr<
      RegressionWithHessianLabelFiller::AccumulatorInitializer>
  CreateRegressionWithHessianAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics) const {
    return absl::InternalError(
        "CreateRegressionWithHessianAccumulatorInitializer not implemented");
  }

  // Regression with second-order hessian gain.
  virtual absl::StatusOr<RegressionHessianGainLabelFiller>
  CreateRegressionHessianGainLabelFiller(bool is_categorical) const {
    return absl::InternalError(
        "CreateRegressionHessianGainLabelFiller not implemented");
  }
  virtual absl::StatusOr<
      RegressionHessianGainLabelFiller::AccumulatorInitializer>
  CreateRegressionHessianGainAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics,
      bool is_categorical, int8_t monotonic_direction = 0,
      const decision_tree::NodeConstraints& constraints = {}) const {
    return absl::InternalError(
        "CreateRegressionHessianGainAccumulatorInitializer not implemented");
  }
};

class ClassificationLabelAccessor : public AbstractLabelAccessor {
 public:
  ClassificationLabelAccessor(
      absl::Span<const ClassificationLabelFiller::Label> labels,
      absl::Span<const float> weights, const int num_classes)
      : labels_(labels), weights_(weights), num_classes_(num_classes) {}

  absl::StatusOr<ClassificationLabelFiller> CreateClassificationLabelFiller()
      const override {
    return ClassificationLabelFiller(labels_, weights_, num_classes_);
  }

  absl::StatusOr<ClassificationLabelFiller::AccumulatorInitializer>
  CreateClassificationAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics) const override {
    return ClassificationLabelFiller::AccumulatorInitializer(statistics);
  }

 private:
  const absl::Span<const ClassificationLabelFiller::Label> labels_;
  const absl::Span<const float> weights_;
  ClassificationLabelFiller::Label num_classes_;
};

class RegressionLabelAccessor : public AbstractLabelAccessor {
 public:
  RegressionLabelAccessor(
      const absl::Span<const RegressionLabelFiller::Label> labels,
      const absl::Span<const float> weights)
      : labels_(labels), weights_(weights) {}

  absl::StatusOr<RegressionLabelFiller> CreateRegressionLabelFiller()
      const override {
    return RegressionLabelFiller(labels_, weights_);
  }

  absl::StatusOr<RegressionLabelFiller::AccumulatorInitializer>
  CreateRegressionAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics) const override {
    return RegressionLabelFiller::AccumulatorInitializer(statistics);
  }

 private:
  const absl::Span<const RegressionLabelFiller::Label> labels_;
  const absl::Span<const float> weights_;
};

class RegressionWithHessianLabelAccessor : public AbstractLabelAccessor {
 public:
  RegressionWithHessianLabelAccessor(const absl::Span<const float> gradients,
                                     const absl::Span<const float> hessians,
                                     const absl::Span<const float> weights)
      : labels_(gradients), hessians_(hessians), weights_(weights) {}

  absl::StatusOr<RegressionWithHessianLabelFiller>
  CreateRegressionWithHessianLabelFiller() const override {
    return RegressionWithHessianLabelFiller(labels_, hessians_, weights_);
  }

  absl::StatusOr<RegressionWithHessianLabelFiller::AccumulatorInitializer>
  CreateRegressionWithHessianAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics) const override {
    return RegressionWithHessianLabelFiller::AccumulatorInitializer(statistics);
  }

 private:
  const absl::Span<const float> labels_;
  const absl::Span<const float> hessians_;
  const absl::Span<const float> weights_;
};

class RegressionHessianGainLabelAccessor : public AbstractLabelAccessor {
 public:
  RegressionHessianGainLabelAccessor(
      const absl::Span<const float> gradients,
      const absl::Span<const float> hessians,
      const absl::Span<const float> weights, const double hessian_l1,
      const double hessian_l2_numerical, const double hessian_l2_categorical,
      const double min_sum_hessian_in_leaf,
      const bool hessian_split_score_subtract_parent)
      : gradients_(gradients),
        hessians_(hessians),
        weights_(weights),
        hessian_l1_(hessian_l1),
        hessian_l2_numerical_(hessian_l2_numerical),
        hessian_l2_categorical_(hessian_l2_categorical),
        min_sum_hessian_in_leaf_(min_sum_hessian_in_leaf),
        hessian_split_score_subtract_parent_(
            hessian_split_score_subtract_parent) {}

  absl::StatusOr<RegressionHessianGainLabelFiller>
  CreateRegressionHessianGainLabelFiller(bool is_categorical) const override {
    return RegressionHessianGainLabelFiller(
        gradients_, hessians_, weights_, hessian_l1_,
        is_categorical ? hessian_l2_categorical_ : hessian_l2_numerical_);
  }

  absl::StatusOr<RegressionHessianGainLabelFiller::AccumulatorInitializer>
  CreateRegressionHessianGainAccumulatorInitializer(
      const decision_tree::proto::LabelStatistics& statistics,
      bool is_categorical, int8_t monotonic_direction = 0,
      const decision_tree::NodeConstraints& constraints = {}) const override {
    const auto& stats = statistics.regression_with_hessian();
    return RegressionHessianGainLabelFiller::AccumulatorInitializer(
        stats.labels().sum(), stats.sum_hessian(), stats.labels().count(),
        hessian_l1_,
        is_categorical ? hessian_l2_categorical_ : hessian_l2_numerical_,
        min_sum_hessian_in_leaf_, hessian_split_score_subtract_parent_,
        monotonic_direction, constraints);
  }

 private:
  const absl::Span<const float> gradients_;
  const absl::Span<const float> hessians_;
  const absl::Span<const float> weights_;
  const double hessian_l1_;
  const double hessian_l2_numerical_;
  const double hessian_l2_categorical_;
  const double min_sum_hessian_in_leaf_;
  const bool hessian_split_score_subtract_parent_;
};

}  // namespace distributed_decision_tree
}  // namespace model
}  // namespace yggdrasil_decision_forests

#endif
