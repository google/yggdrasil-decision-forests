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

#include "yggdrasil_decision_forests/serving/tf_example.h"

#include <stdint.h>

#include <cstddef>
#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/example.pb.h"
#include "yggdrasil_decision_forests/dataset/tensorflow_no_dep/tf_example.h"
#include "yggdrasil_decision_forests/serving/example_set.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests {
namespace serving {
namespace {

using test::EqualsProto;
using test::StatusIs;

dataset::proto::DataSpecification ToyDataSpec() {
  return PARSE_TEST_PROTO(R"pb(
    # Id:0
    columns {
      type: NUMERICAL
      name: "a"
      numerical { mean: -1 }
    }

    # Id:1
    columns {
      type: CATEGORICAL
      name: "b"
      categorical {
        is_already_integerized: true
        number_of_unique_values: 3
        most_frequent_value: 0
      }
    }

    # Id:2
    columns {
      type: CATEGORICAL
      name: "c"
      categorical {
        is_already_integerized: false
        number_of_unique_values: 3
        items {
          key: "x_c"
          value { index: 0 }
        }
        items {
          key: "y_c"
          value { index: 1 }
        }
        items {
          key: "z_c"
          value { index: 2 }
        }
      }
    }

    # Id:3
    columns {
      type: CATEGORICAL_SET
      name: "d"
      categorical { is_already_integerized: true number_of_unique_values: 5 }
    }

    # Id:4
    columns {
      type: CATEGORICAL_SET
      name: "e"
      categorical {
        is_already_integerized: false
        number_of_unique_values: 3
        items {
          key: "x_d"
          value { index: 0 }
        }
        items {
          key: "y_d"
          value { index: 1 }
        }
        items {
          key: "z_d"
          value { index: 2 }
        }
      }
    }

    # Id:5
    columns { type: NUMERICAL name: "UNUSED" }

    # Id:6
    columns {
      type: DISCRETIZED_NUMERICAL
      name: "f"
      numerical { mean: -1 }
      discretized_numerical {
        boundaries: 0
        boundaries: 1
        boundaries: 2
        boundaries: 3
      }
    }

    # Id:7
    columns {
      type: NUMERICAL
      name: "g_0"
      numerical { mean: 0 }
      is_unstacked: true
    }

    # Id:8
    columns {
      type: NUMERICAL
      name: "g_1"
      numerical { mean: 1 }
      is_unstacked: true
    }

    # Id:9
    columns {
      type: NUMERICAL
      name: "g_2"
      numerical { mean: 2 }
      is_unstacked: true
    }

    # Id:10
    columns {
      type: NUMERICAL
      name: "h_0"
      numerical { mean: 0 }
      is_unstacked: true
    }

    # Id:11
    columns {
      type: NUMERICAL
      name: "h_1"
      numerical { mean: 1 }
      is_unstacked: true
    }

    # Id: 12
    columns {
      type: DISCRETIZED_NUMERICAL
      name: "i_0"
      discretized_numerical { boundaries: 0 boundaries: 1 boundaries: 2 }
      is_unstacked: true
    }

    # Id: 13
    columns {
      type: DISCRETIZED_NUMERICAL
      name: "i_1"
      discretized_numerical { boundaries: 0 boundaries: 1 boundaries: 2 }
      is_unstacked: true
    }

    # Id:14
    columns {
      type: BOOLEAN
      name: "j"
      boolean { count_true: 5 count_false: 10 }
    }

    unstackeds {
      original_name: "g"
      begin_column_idx: 7
      size: 3
      type: NUMERICAL
    }
    unstackeds {
      original_name: "h"
      begin_column_idx: 10
      size: 2
      type: NUMERICAL
    }
    unstackeds {
      original_name: "i"
      begin_column_idx: 12
      size: 2
      type: DISCRETIZED_NUMERICAL
    }
  )pb");
}

struct ToyModel : serving::EmptyModel {
  // Skipping columns 7, 10 and 11 on purpose.
  ToyModel() {
    CHECK_OK(Initialize({0, 1, 2, 3, 4, 6, 8, 9, 12, 13, 14}, ToyDataSpec()));
  }
};

TEST(ExampleSet, FromTensorflowExample) {
  ToyModel model;
  ToyModel::ExampleSet example_set(5, model);

  tensorflow::Example example;
  tensorflow::SetFeatureValues({3.0f}, "a", &example);
  tensorflow::SetFeatureValues({1}, "b", &example);
  tensorflow::SetFeatureValues({"y_c"}, "c", &example);
  tensorflow::SetFeatureValues({2, 3}, "d", &example);
  tensorflow::SetFeatureValues({"y_d", "z_d"}, "e", &example);
  tensorflow::SetFeatureValues({1.9}, "f", &example);
  tensorflow::SetFeatureValues({10.f, 11.f, 12.f}, "g", &example);
  tensorflow::SetFeatureValues({1.5f, 1.5f}, "i", &example);
  tensorflow::SetFeatureValues({1.0f}, "j", &example);
  EXPECT_OK(TfExampleToExampleSet(example, 0, model.features(), &example_set));
  const dataset::proto::Example expected_example = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 3.0 }
        attributes { categorical: 1 }
        attributes { categorical: 1 }
        attributes { categorical_set { values: 2 values: 3 } }
        attributes { categorical_set { values: 1 values: 2 } }
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { numerical: 10 }
        attributes { numerical: 11 }
        attributes { numerical: 12 }
        attributes {}
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { discretized_numerical: 2 }
        attributes { boolean: true }
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(expected_example));

  tensorflow::Example example_1 = example;
  tensorflow::SetFeatureValues({1.0f}, "a", &example_1);
  EXPECT_OK(
      TfExampleToExampleSet(example_1, 1, model.features(), &example_set));
  const dataset::proto::Example expected_example_2 = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 1.0 }
        attributes { categorical: 1 }
        attributes { categorical: 1 }
        attributes { categorical_set { values: 2 values: 3 } }
        attributes { categorical_set { values: 1 values: 2 } }
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { numerical: 10 }
        attributes { numerical: 11 }
        attributes { numerical: 12 }
        attributes {}
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { discretized_numerical: 2 }
        attributes { boolean: true }
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(expected_example_2));

  tensorflow::Example example_2 = example;
  tensorflow::SetFeatureValues({1.0f, 2.0f}, "a", &example_2);
  EXPECT_THAT(
      TfExampleToExampleSet(example_2, 1, model.features(), &example_set),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Too many values for feature: a"));

  tensorflow::Example example_3 = example;
  tensorflow::SetFeatureValues({1, 2}, "b", &example_3);
  EXPECT_THAT(
      TfExampleToExampleSet(example_3, 1, model.features(), &example_set),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Too many values for feature: b"));

  tensorflow::Example example_4 = example;
  tensorflow::SetFeatureValues({"1.0f"}, "a", &example_4);
  EXPECT_THAT(
      TfExampleToExampleSet(example_4, 1, model.features(), &example_set),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Feature a is not numerical."));

  tensorflow::Example example_5 = example;
  tensorflow::SetFeatureValues({10.f, 11.f, 12.f, 13.f}, "g", &example_5);
  EXPECT_THAT(
      TfExampleToExampleSet(example_5, 1, model.features(), &example_set),
      StatusIs(absl::StatusCode::kInvalidArgument, "Wrong number of values."));
}

// Model with no unstacked features (fixed_length=5, categorical_set=2; M=7).
struct FlatToyModel : serving::EmptyModel {
  FlatToyModel() {
    CHECK_OK(Initialize({0, 1, 2, 3, 4, 6, 14}, ToyDataSpec()));
  }
};

dataset::proto::DataSpecification ToyDataSpecWithVectorSequence() {
  dataset::proto::DataSpecification spec = ToyDataSpec();
  auto* col = spec.add_columns();
  col->set_type(dataset::proto::ColumnType::NUMERICAL_VECTOR_SEQUENCE);
  col->set_name("k");
  col->mutable_numerical_vector_sequence()->set_vector_length(2);
  col->mutable_numerical()->set_mean(0);
  return spec;
}

// Model with no unstacked features and a numerical vector sequence feature
// (fixed_length=2, numerical_vector_sequence=1; M=3).
struct VectorSeqToyModel : serving::EmptyModel {
  VectorSeqToyModel() {
    CHECK_OK(Initialize({0, 1, 15}, ToyDataSpecWithVectorSequence()));
  }
};

void AddUnusedKeys(const int count, tensorflow::Example* example) {
  for (int i = 0; i < count; ++i) {
    tensorflow::SetFeatureValues({static_cast<double>(i)},
                                 "extra_" + std::to_string(i), example);
  }
}

void SetEmptyFeatureKind(const std::string& name,
                         tensorflow::Example* example) {
  (*example->mutable_features()->mutable_feature())[name].Clear();
}

dataset::proto::Example AllMissingToyExample() {
  return PARSE_TEST_PROTO(R"pb(
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
    attributes {}
  )pb");
}

TEST(ExampleSet, EmptyAndUninitializedInputs) {
  const tensorflow::Example empty_example;
  ASSERT_FALSE(empty_example.has_features());

  tensorflow::Example empty_features_example;
  empty_features_example.mutable_features()->Clear();
  ASSERT_TRUE(empty_features_example.has_features());
  ASSERT_TRUE(empty_features_example.features().feature().empty());

  FlatToyModel flat_model;
  FlatToyModel::ExampleSet flat_set(2, flat_model);
  flat_set.FillMissing(flat_model);
  EXPECT_OK(TfExampleToExampleSet(empty_example, 0, flat_model.features(),
                                  &flat_set));
  EXPECT_OK(TfExampleToExampleSet(empty_features_example, 1,
                                  flat_model.features(), &flat_set));
  EXPECT_THAT(flat_set.ExtractProtoExample(0, flat_model).value(),
              EqualsProto(AllMissingToyExample()));
  EXPECT_THAT(flat_set.ExtractProtoExample(1, flat_model).value(),
              EqualsProto(AllMissingToyExample()));

  ToyModel unstacked_model;
  ToyModel::ExampleSet unstacked_set(2, unstacked_model);
  unstacked_set.FillMissing(unstacked_model);
  EXPECT_OK(TfExampleToExampleSet(empty_example, 0, unstacked_model.features(),
                                  &unstacked_set));
  EXPECT_OK(TfExampleToExampleSet(empty_features_example, 1,
                                  unstacked_model.features(), &unstacked_set));
  EXPECT_THAT(unstacked_set.ExtractProtoExample(0, unstacked_model).value(),
              EqualsProto(AllMissingToyExample()));
  EXPECT_THAT(unstacked_set.ExtractProtoExample(1, unstacked_model).value(),
              EqualsProto(AllMissingToyExample()));

  // Uninitialized (empty) FeaturesDefinition is an O(1) no-op even when the
  // input example contains populated and KIND_NOT_SET keys.
  serving::EmptyModel empty_model;
  serving::EmptyModel::ExampleSet empty_set(1, empty_model);
  tensorflow::Example non_empty_example;
  tensorflow::SetFeatureValues({3.0f}, "a", &non_empty_example);
  SetEmptyFeatureKind("empty_kind", &non_empty_example);
  EXPECT_OK(TfExampleToExampleSet(empty_example, 0, empty_model.features(),
                                  &empty_set));
  EXPECT_OK(TfExampleToExampleSet(non_empty_example, 0, empty_model.features(),
                                  &empty_set));
}

TEST(ExampleSet, FlatModelForwardAndInvertedParity) {
  FlatToyModel model;
  ASSERT_TRUE(model.features().unstacked_features().empty());
  const std::size_t num_model_features =
      model.features().fixed_length_features().size() +
      model.features().categorical_set_features().size() +
      model.features().numerical_vector_sequence_features().size();
  ASSERT_EQ(num_model_features, std::size_t{7});

  // Sparse input (|src| < M, forward loop).
  FlatToyModel::ExampleSet example_set(5, model);
  example_set.FillMissing(model);
  tensorflow::Example sparse;
  tensorflow::SetFeatureValues({3.0f}, "a", &sparse);
  ASSERT_OK(TfExampleToExampleSet(sparse, 0, model.features(), &example_set));
  dataset::proto::Example expected_sparse = AllMissingToyExample();
  expected_sparse.mutable_attributes(0)->set_numerical(3.0f);
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(expected_sparse));

  // Full float/bytes/int64 input at exact threshold (|src| == M, forward loop).
  tensorflow::Example full;
  tensorflow::SetFeatureValues({3.0f}, "a", &full);
  tensorflow::SetFeatureValues({1}, "b", &full);
  tensorflow::SetFeatureValues({"y_c"}, "c", &full);
  tensorflow::SetFeatureValues({2, 3}, "d", &full);
  tensorflow::SetFeatureValues({"y_d", "z_d"}, "e", &full);
  tensorflow::SetFeatureValues({1.9f}, "f", &full);
  tensorflow::SetFeatureValues({1.0f}, "j", &full);
  ASSERT_EQ(full.features().feature().size(), std::size_t{7});
  ASSERT_OK(TfExampleToExampleSet(full, 1, model.features(), &example_set));

  // Exact inverted-loop threshold (|src| == M + 1) with an invalid KIND_NOT_SET
  // unused extra key.
  tensorflow::Example boundary_extra = full;
  SetEmptyFeatureKind("unused_empty", &boundary_extra);
  ASSERT_EQ(boundary_extra.features().feature().size(), std::size_t{8});
  ASSERT_OK(TfExampleToExampleSet(boundary_extra, 2, model.features(),
                                  &example_set));

  // Many extra/unused keys triggering inverted loop (|src| >> M), including
  // unused dataspec columns and invalid KIND_NOT_SET keys.
  tensorflow::Example many_extras = full;
  tensorflow::SetFeatureValues({99.0f}, "UNUSED", &many_extras);
  tensorflow::SetFeatureValues({1.0f, 2.0f}, "h", &many_extras);
  tensorflow::SetFeatureValues({1.0f}, "h_0", &many_extras);
  tensorflow::SetFeatureValues({"ignored"}, "extra_bytes", &many_extras);
  SetEmptyFeatureKind("UNUSED_EMPTY", &many_extras);
  AddUnusedKeys(20, &many_extras);
  ASSERT_GT(many_extras.features().feature().size(), num_model_features);
  ASSERT_OK(
      TfExampleToExampleSet(many_extras, 3, model.features(), &example_set));

  const dataset::proto::Example expected_full = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 3.0 }
        attributes { categorical: 1 }
        attributes { categorical: 1 }
        attributes { categorical_set { values: 2 values: 3 } }
        attributes { categorical_set { values: 1 values: 2 } }
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes {}
        attributes {}
        attributes {}
        attributes {}
        attributes {}
        attributes {}
        attributes {}
        attributes { boolean: true }
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(expected_full));
  EXPECT_THAT(example_set.ExtractProtoExample(2, model).value(),
              EqualsProto(expected_full));
  EXPECT_THAT(example_set.ExtractProtoExample(3, model).value(),
              EqualsProto(expected_full));

  // Scalar int64_list inputs on numerical/discretized/boolean in inverted loop.
  tensorflow::Example int64_scalars;
  tensorflow::SetFeatureValues({4}, "a", &int64_scalars);
  tensorflow::SetFeatureValues({10}, "f", &int64_scalars);
  tensorflow::SetFeatureValues({1}, "j", &int64_scalars);
  AddUnusedKeys(10, &int64_scalars);
  ASSERT_OK(
      TfExampleToExampleSet(int64_scalars, 4, model.features(), &example_set));
  dataset::proto::Example expected_int64 = AllMissingToyExample();
  expected_int64.mutable_attributes(0)->set_numerical(4.0f);
  expected_int64.mutable_attributes(6)->set_discretized_numerical(4);
  expected_int64.mutable_attributes(14)->set_boolean(true);
  EXPECT_THAT(example_set.ExtractProtoExample(4, model).value(),
              EqualsProto(expected_int64));
}

TEST(ExampleSet, InvertedLoopPropagatesActiveFeatureErrors) {
  FlatToyModel model;
  FlatToyModel::ExampleSet example_set(1, model);

  tensorflow::Example bad_fixed;
  tensorflow::SetFeatureValues({"bad"}, "a", &bad_fixed);
  AddUnusedKeys(10, &bad_fixed);
  EXPECT_THAT(
      TfExampleToExampleSet(bad_fixed, 0, model.features(), &example_set),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Feature a is not numerical."));

  tensorflow::Example bad_cat_set;
  tensorflow::SetFeatureValues({1.0f}, "e", &bad_cat_set);
  AddUnusedKeys(10, &bad_cat_set);
  EXPECT_THAT(
      TfExampleToExampleSet(bad_cat_set, 0, model.features(), &example_set),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "Feature e is not a categorical set."));
}

TEST(ExampleSet, UnstackedStackedAndChildKeys) {
  ToyModel model;
  ASSERT_FALSE(model.features().unstacked_features().empty());
  ToyModel::ExampleSet example_set(2, model);
  example_set.FillMissing(model);

  // Stacked unstacked key ("g") via int64_list alongside many extra keys.
  tensorflow::Example stacked;
  tensorflow::SetFeatureValues({10, 11, 12}, "g", &stacked);
  tensorflow::SetFeatureValues({99.0f}, "UNUSED", &stacked);
  tensorflow::SetFeatureValues({1.0f, 2.0f}, "h", &stacked);
  SetEmptyFeatureKind("unused_empty", &stacked);
  AddUnusedKeys(20, &stacked);
  ASSERT_OK(TfExampleToExampleSet(stacked, 0, model.features(), &example_set));
  dataset::proto::Example expected_stacked = AllMissingToyExample();
  expected_stacked.mutable_attributes(7)->set_numerical(10.0f);
  expected_stacked.mutable_attributes(8)->set_numerical(11.0f);
  expected_stacked.mutable_attributes(9)->set_numerical(12.0f);
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(expected_stacked));

  // Individual unstacked child key ("g_0") bypasses stacked path and writes
  // the unit column directly.
  tensorflow::Example child;
  tensorflow::SetFeatureValues({5.0f}, "g_0", &child);
  AddUnusedKeys(20, &child);
  ASSERT_OK(TfExampleToExampleSet(child, 1, model.features(), &example_set));
  dataset::proto::Example expected_child = AllMissingToyExample();
  expected_child.mutable_attributes(7)->set_numerical(5.0f);
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(expected_child));
}

TEST(ExampleSet, NumericalVectorSequenceUnsupportedParity) {
  VectorSeqToyModel model;
  ASSERT_TRUE(model.features().unstacked_features().empty());
  ASSERT_EQ(model.features().fixed_length_features().size(), std::size_t{2});
  ASSERT_EQ(model.features().numerical_vector_sequence_features().size(),
            std::size_t{1});

  VectorSeqToyModel::ExampleSet example_set(2, model);
  example_set.FillMissing(model);

  // Absent "k" succeeds on both forward (|src| <= 3) and inverted (|src| > 3).
  tensorflow::Example ok_forward;
  tensorflow::SetFeatureValues({2.0f}, "a", &ok_forward);
  EXPECT_OK(
      TfExampleToExampleSet(ok_forward, 0, model.features(), &example_set));

  tensorflow::Example ok_inverted = ok_forward;
  AddUnusedKeys(5, &ok_inverted);
  EXPECT_OK(
      TfExampleToExampleSet(ok_inverted, 1, model.features(), &example_set));
  const auto forward_proto = example_set.ExtractProtoExample(0, model).value();
  EXPECT_FLOAT_EQ(forward_proto.attributes(0).numerical(), 2.0f);
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(forward_proto));

  // Present "k" (float_list or KIND_NOT_SET) fails identically on both forward
  // (|src| <= 3) and inverted (|src| > 3) paths.
  for (const int extra_count : {0, 2, 3, 8}) {
    tensorflow::Example with_floats;
    tensorflow::SetFeatureValues({1.0f, 2.0f}, "k", &with_floats);
    AddUnusedKeys(extra_count, &with_floats);
    EXPECT_THAT(
        TfExampleToExampleSet(with_floats, 0, model.features(), &example_set),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 "Non supported feature type."))
        << "extra_count=" << extra_count;

    tensorflow::Example with_empty_kind;
    SetEmptyFeatureKind("k", &with_empty_kind);
    AddUnusedKeys(extra_count, &with_empty_kind);
    EXPECT_THAT(TfExampleToExampleSet(with_empty_kind, 0, model.features(),
                                      &example_set),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         "Non supported feature type."))
        << "extra_count=" << extra_count;
  }
}

}  // namespace
}  // namespace serving
}  // namespace yggdrasil_decision_forests
