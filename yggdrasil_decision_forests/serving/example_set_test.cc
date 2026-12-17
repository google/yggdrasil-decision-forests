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

#include <string>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/example.pb.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/utils/test.h"

#include "yggdrasil_decision_forests/serving/example_set.h"

namespace yggdrasil_decision_forests {
namespace serving {
namespace {

using test::EqualsProto;
using test::StatusIs;
using ::testing::Bool;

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

    # Id:15
    columns {
      type: NUMERICAL_VECTOR_SEQUENCE
      name: "k"
      numerical_vector_sequence { vector_length: 2 }
      numerical { mean: 0 }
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

struct ToyModel : EmptyModel {
  // Skipping columns 7, 10 and 11 on purpose.
  ToyModel(const bool enable_na_conditions) {
    uses_na_conditions = enable_na_conditions;
    CHECK_OK(
        Initialize({0, 1, 2, 3, 4, 6, 8, 9, 12, 13, 14, 15}, ToyDataSpec()));
  }
};

void SetToyValues(const ToyModel& model, ToyModel::ExampleSet* example_set,
                  const bool apply_fill_missing = true,
                  const bool apply_set_missing = true,
                  const bool apply_set_values = true) {
  const auto feature_a =
      ToyModel::ExampleSet::GetNumericalFeatureId("a", model).value();
  const auto feature_b =
      ToyModel::ExampleSet::GetCategoricalFeatureId("b", model).value();
  const auto feature_c =
      ToyModel::ExampleSet::GetCategoricalFeatureId("c", model).value();
  const auto feature_d =
      ToyModel::ExampleSet::GetCategoricalSetFeatureId("d", model).value();
  const auto feature_e =
      ToyModel::ExampleSet::GetCategoricalSetFeatureId("e", model).value();
  const auto feature_f =
      ToyModel::ExampleSet::GetNumericalFeatureId("f", model).value();
  const auto feature_g =
      ToyModel::ExampleSet::GetMultiDimNumericalFeatureId("g", model).value();
  const auto feature_i =
      ToyModel::ExampleSet::GetMultiDimNumericalFeatureId("i", model).value();
  const auto feature_j =
      ToyModel::ExampleSet::GetBooleanFeatureId("j", model).value();
  const auto feature_k =
      ToyModel::ExampleSet::GetNumericalVectorSequenceFeatureId("k", model)
          .value();

  // Applies some arbitrary values to make sure the test does not depend on
  // undefined behavior (i.e. reading without setting first). For the tests to
  // work, these values should be different from the ones set in the
  // "apply_set_values" block.
  example_set->SetNumerical(0, feature_a, 1000.0f, model);
  example_set->SetCategorical(0, feature_b, 2, model);
  example_set->SetCategorical(0, feature_c, "x_c", model);
  example_set->SetCategoricalSet(0, feature_d, std::vector<int>{1}, model);
  example_set->SetCategoricalSet(0, feature_e, std::vector<std::string>{"x_d"},
                                 model);
  example_set->SetNumerical(1, feature_f, 100.f, model);
  CHECK_OK(
      example_set->SetMultiDimNumerical(0, feature_g, {-4, -5, -6}, model));
  CHECK_OK(example_set->SetMultiDimNumerical(0, feature_i, {0.5, 0.5}, model));
  example_set->SetBoolean(0, feature_j, false, model);
  example_set->SetNumericalVectorSequence(
      0, feature_k, std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, model);

  if (apply_fill_missing) {
    example_set->FillMissing(model);
  }

  if (apply_set_missing) {
    example_set->SetMissingNumerical(0, feature_a, model);
    example_set->SetMissingCategorical(0, feature_b, model);
    example_set->SetMissingCategorical(0, feature_c, model);
    example_set->SetMissingCategoricalSet(0, feature_d, model);
    example_set->SetMissingCategoricalSet(0, feature_e, model);
    example_set->SetMissingNumerical(0, feature_f, model);
    example_set->SetMissingMultiDimNumerical(0, feature_g, model);
    example_set->SetMissingMultiDimNumerical(0, feature_i, model);
    example_set->SetMissingBoolean(0, feature_j, model);
    example_set->SetMissingNumericalVectorSequence(0, feature_k, model);
  }

  if (apply_set_values) {
    example_set->SetNumerical(1, feature_a, 1.0f, model);
    example_set->SetCategorical(1, feature_b, 1, model);
    example_set->SetCategorical(1, feature_c, "y_c", model);
    example_set->SetCategoricalSet(1, feature_d, {2, 3}, model);
    example_set->SetCategoricalSet(
        1, feature_e, std::vector<std::string>{"y_d", "z_d"}, model);
    example_set->SetNumerical(1, feature_f, 1.5f, model);
    CHECK_OK(example_set->SetMultiDimNumerical(1, feature_g, {4, 5, 6}, model));
    CHECK_OK(
        example_set->SetMultiDimNumerical(1, feature_i, {1.5, 1.5}, model));
    example_set->SetBoolean(1, feature_j, true, model);
    example_set->SetNumericalVectorSequence(
        1, feature_k, std::vector<float>{1.f, 2.f, 3.f, 4.f, 5.f, 6.f}, model);
  }
}

using ExampleSetTest = testing::TestWithParam<bool>;

TEST_P(ExampleSetTest, GetValue) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set);

  const auto feature_a =
      ToyModel::ExampleSet::GetNumericalFeatureId("a", model).value();
  const auto feature_b =
      ToyModel::ExampleSet::GetCategoricalFeatureId("b", model).value();
  const auto feature_c =
      ToyModel::ExampleSet::GetCategoricalFeatureId("c", model).value();
  const auto feature_j =
      ToyModel::ExampleSet::GetBooleanFeatureId("j", model).value();
  const auto feature_k =
      ToyModel::ExampleSet::GetNumericalVectorSequenceFeatureId("k", model)
          .value();

  const float kEpsilon = 0.0001;
  EXPECT_NEAR(example_set.GetNumerical(1, feature_a, model), 1.0f, kEpsilon);
  EXPECT_EQ(example_set.GetCategoricalInt(1, feature_b, model), 1);
  EXPECT_EQ(example_set.GetCategoricalString(1, feature_c, model), "y_c");
  EXPECT_EQ(example_set.GetBoolean(1, feature_j, model), true);

  const auto nvs_value =
      example_set.GetNumericalVectorSequence(1, feature_k, model);
  EXPECT_EQ(nvs_value.num_vectors, 3);
  EXPECT_EQ(nvs_value.vector_length, 2);
  EXPECT_THAT(nvs_value.vector_values,
              testing::ElementsAre(1.f, 2.f, 3.f, 4.f, 5.f, 6.f));
}

TEST(ExampleSetTest, OutOfRangeCategoricalIsOutOfVocabulary) {
  ToyModel model(/*enable_na_conditions=*/false);
  ToyModel::ExampleSet example_set(5, model);
  ASSERT_OK_AND_ASSIGN(
      const auto feature_b,
      ToyModel::ExampleSet::GetCategoricalFeatureId("b", model));

  // "b" has number_of_unique_values=3 i.e. valid values are [-1, 3).
  example_set.SetCategorical(0, feature_b, 2, model);
  example_set.SetCategorical(1, feature_b, 3, model);
  example_set.SetCategorical(2, feature_b, 1000, model);
  example_set.SetCategorical(3, feature_b, -5, model);

  EXPECT_EQ(example_set.GetCategoricalInt(0, feature_b, model), 2);
  EXPECT_EQ(example_set.GetCategoricalInt(1, feature_b, model),
            dataset::kOutOfDictionaryItemIndex);
  EXPECT_EQ(example_set.GetCategoricalInt(2, feature_b, model),
            dataset::kOutOfDictionaryItemIndex);
  EXPECT_EQ(example_set.GetCategoricalInt(3, feature_b, model),
            dataset::kOutOfDictionaryItemIndex);
}

TEST(ExampleSetTest, IsMissing) {
  ToyModel model(/*enable_na_conditions=*/true);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set, /*apply_fill_missing=*/false,
               /*apply_set_missing=*/true);

  ASSERT_OK_AND_ASSIGN(auto feature_a,
                       ToyModel::ExampleSet::GetNumericalFeatureId("a", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_b,
      ToyModel::ExampleSet::GetCategoricalFeatureId("b", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_c,
      ToyModel::ExampleSet::GetCategoricalFeatureId("c", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_d,
      ToyModel::ExampleSet::GetCategoricalSetFeatureId("d", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_g,
      ToyModel::ExampleSet::GetMultiDimNumericalFeatureId("g", model));
  ASSERT_OK_AND_ASSIGN(auto feature_j,
                       ToyModel::ExampleSet::GetBooleanFeatureId("j", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_k,
      ToyModel::ExampleSet::GetNumericalVectorSequenceFeatureId("k", model));

  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_a.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_a.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_b.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_b.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_c.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_c.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_g.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_g.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_j.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_j.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_k.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_k.index, model));

  EXPECT_TRUE(
      example_set.IsMissingNumericalVectorSequence(0, feature_d.index, model));
  EXPECT_FALSE(
      example_set.IsMissingNumericalVectorSequence(1, feature_d.index, model));
}

TEST(ExampleSetTest, IsMissingWithFillMissing) {
  ToyModel model(/*enable_na_conditions=*/true);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set, /*apply_fill_missing=*/true,
               /*apply_set_missing=*/false);

  ASSERT_OK_AND_ASSIGN(auto feature_a,
                       ToyModel::ExampleSet::GetNumericalFeatureId("a", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_b,
      ToyModel::ExampleSet::GetCategoricalFeatureId("b", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_c,
      ToyModel::ExampleSet::GetCategoricalFeatureId("c", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_d,
      ToyModel::ExampleSet::GetCategoricalSetFeatureId("d", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_g,
      ToyModel::ExampleSet::GetMultiDimNumericalFeatureId("g", model));
  ASSERT_OK_AND_ASSIGN(auto feature_j,
                       ToyModel::ExampleSet::GetBooleanFeatureId("j", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_k,
      ToyModel::ExampleSet::GetNumericalVectorSequenceFeatureId("k", model));

  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_a.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_a.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_b.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_b.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_c.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_c.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_g.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_g.index, model));
  EXPECT_TRUE(
      example_set.IsMissingCategoricalAndNumerical(0, feature_j.index, model));
  EXPECT_FALSE(
      example_set.IsMissingCategoricalAndNumerical(1, feature_j.index, model));

  EXPECT_TRUE(example_set.IsMissingCategoricalSet(0, feature_d.index, model));
  EXPECT_FALSE(example_set.IsMissingCategoricalSet(1, feature_d.index, model));

  EXPECT_TRUE(
      example_set.IsMissingNumericalVectorSequence(0, feature_k.index, model));
  EXPECT_FALSE(
      example_set.IsMissingNumericalVectorSequence(1, feature_k.index, model));
}

TEST(ExampleSetTest, IsMissingWithCopy) {
  ToyModel model(/*enable_na_conditions=*/true);
  ToyModel::ExampleSet src_example_set(5, model);
  SetToyValues(model, &src_example_set);
  ToyModel::ExampleSet dst_example_set(5, model);
  ASSERT_OK(src_example_set.Copy(0, 4, model.features(), &dst_example_set));

  ASSERT_OK_AND_ASSIGN(auto feature_a,
                       ToyModel::ExampleSet::GetNumericalFeatureId("a", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_b,
      ToyModel::ExampleSet::GetCategoricalFeatureId("b", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_c,
      ToyModel::ExampleSet::GetCategoricalFeatureId("c", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_d,
      ToyModel::ExampleSet::GetCategoricalSetFeatureId("d", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_g,
      ToyModel::ExampleSet::GetMultiDimNumericalFeatureId("g", model));
  ASSERT_OK_AND_ASSIGN(auto feature_j,
                       ToyModel::ExampleSet::GetBooleanFeatureId("j", model));
  ASSERT_OK_AND_ASSIGN(
      auto feature_k,
      ToyModel::ExampleSet::GetNumericalVectorSequenceFeatureId("k", model));

  EXPECT_TRUE(dst_example_set.IsMissingCategoricalAndNumerical(
      0, feature_a.index, model));
  EXPECT_FALSE(dst_example_set.IsMissingCategoricalAndNumerical(
      1, feature_a.index, model));
  EXPECT_TRUE(dst_example_set.IsMissingCategoricalAndNumerical(
      0, feature_b.index, model));
  EXPECT_FALSE(dst_example_set.IsMissingCategoricalAndNumerical(
      1, feature_b.index, model));
  EXPECT_TRUE(dst_example_set.IsMissingCategoricalAndNumerical(
      0, feature_c.index, model));
  EXPECT_FALSE(dst_example_set.IsMissingCategoricalAndNumerical(
      1, feature_c.index, model));
  EXPECT_TRUE(dst_example_set.IsMissingCategoricalAndNumerical(
      0, feature_g.index, model));
  EXPECT_FALSE(dst_example_set.IsMissingCategoricalAndNumerical(
      1, feature_g.index, model));
  EXPECT_TRUE(dst_example_set.IsMissingCategoricalAndNumerical(
      0, feature_j.index, model));
  EXPECT_FALSE(dst_example_set.IsMissingCategoricalAndNumerical(
      1, feature_j.index, model));

  EXPECT_TRUE(
      dst_example_set.IsMissingCategoricalSet(0, feature_d.index, model));
  EXPECT_FALSE(
      dst_example_set.IsMissingCategoricalSet(1, feature_d.index, model));

  EXPECT_TRUE(dst_example_set.IsMissingNumericalVectorSequence(
      0, feature_k.index, model));
  EXPECT_FALSE(dst_example_set.IsMissingNumericalVectorSequence(
      1, feature_k.index, model));
}

TEST_P(ExampleSetTest, HasFeature) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);

  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("a", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("b", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("c", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("d", model));
  EXPECT_FALSE(ToyModel::ExampleSet::HasInputFeature("toto", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("g", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("g_0", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("j", model));
  EXPECT_TRUE(ToyModel::ExampleSet::HasInputFeature("k", model));
}

TEST(ExampleSetTest, FindFeatureDefByNameOrNull) {
  ToyModel model(/*enable_na_conditions=*/false);
  const FeaturesDefinition& features = model.features();

  // Active normal features (fixed-length, categorical-set, vector sequence).
  const std::vector<std::string> active_names = {"a", "b", "c", "d",
                                                 "e", "f", "j", "k"};
  for (const std::string& name : active_names) {
    const FeatureDef* def = features.FindFeatureDefByNameOrNull(name);
    ASSERT_NE(def, nullptr) << name;
    EXPECT_EQ(def->name, name);
    ASSERT_OK_AND_ASSIGN(const FeatureDef* expected,
                         features.FindFeatureDefByName(name));
    EXPECT_EQ(def, expected);
    EXPECT_EQ(features.FindUnstackedFeatureDefByNameOrNull(name), nullptr);
  }

  // Active unstacked original names vs child unit names (including g_0, which
  // is registered even though column 7 was skipped in ToyModel::Initialize).
  const UnstackedFeature* g_def =
      features.FindUnstackedFeatureDefByNameOrNull("g");
  ASSERT_NE(g_def, nullptr);
  EXPECT_EQ(g_def->begin_spec_idx, 7);
  EXPECT_EQ(g_def->size, 3);
  ASSERT_OK_AND_ASSIGN(const UnstackedFeature* expected_g,
                       features.FindUnstackedFeatureDefByName("g"));
  EXPECT_EQ(g_def, expected_g);
  EXPECT_EQ(features.FindFeatureDefByNameOrNull("g"), nullptr);
  EXPECT_THAT(features.FindFeatureDefByName("g").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Unknown input feature \"g\""));

  const FeatureDef* g0_def = features.FindFeatureDefByNameOrNull("g_0");
  ASSERT_NE(g0_def, nullptr);
  EXPECT_EQ(g0_def->spec_idx, 7);
  ASSERT_OK_AND_ASSIGN(const FeatureDef* expected_g0,
                       features.FindFeatureDefByName("g_0"));
  EXPECT_EQ(g0_def, expected_g0);
  EXPECT_EQ(features.FindUnstackedFeatureDefByNameOrNull("g_0"), nullptr);
  EXPECT_THAT(features.FindUnstackedFeatureDefByName("g_0").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Unknown unstacked feature g_0"));

  // Unused columns present in dataspec (normal and unstacked).
  EXPECT_EQ(features.FindFeatureDefByNameOrNull("UNUSED"), nullptr);
  EXPECT_EQ(features.FindUnstackedFeatureDefByNameOrNull("UNUSED"), nullptr);
  EXPECT_THAT(features.FindFeatureDefByName("UNUSED").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "but it is not used by the model"));

  EXPECT_EQ(features.FindUnstackedFeatureDefByNameOrNull("h"), nullptr);
  EXPECT_THAT(features.FindUnstackedFeatureDefByName("h").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Unknown unstacked feature h"));
  EXPECT_EQ(features.FindFeatureDefByNameOrNull("h_0"), nullptr);
  EXPECT_THAT(features.FindFeatureDefByName("h_0").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "but it is not used by the model"));

  // Unknown feature name not in dataspec.
  EXPECT_EQ(features.FindFeatureDefByNameOrNull("non_existing"), nullptr);
  EXPECT_EQ(features.FindUnstackedFeatureDefByNameOrNull("non_existing"),
            nullptr);
  EXPECT_THAT(features.FindFeatureDefByName("non_existing").status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Unknown input feature \"non_existing\""));

  // Uninitialized FeaturesDefinition returns nullptr for both helpers.
  const FeaturesDefinition empty_features;
  EXPECT_EQ(empty_features.FindFeatureDefByNameOrNull("a"), nullptr);
  EXPECT_EQ(empty_features.FindUnstackedFeatureDefByNameOrNull("g"), nullptr);
}

TEST_P(ExampleSetTest, GetValueMissing) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set);

  EXPECT_THAT(
      ToyModel::ExampleSet::GetNumericalFeatureId("UNUSED", model).status(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               "but it is not used by the"));
  EXPECT_THAT(
      ToyModel::ExampleSet::GetNumericalFeatureId("Non existing feature", model)
          .status(),
      StatusIs(absl::StatusCode::kInvalidArgument, "Unknown input feature"));
}

TEST_P(ExampleSetTest, ExtractProtoExampleMissing) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);
  example_set.FillMissing(model);
  const dataset::proto::Example expected_example = PARSE_TEST_PROTO(
      R"pb(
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
        attributes {}
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(expected_example));
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(expected_example));
  EXPECT_THAT(example_set.ExtractProtoExample(2, model).value(),
              EqualsProto(expected_example));
}

TEST_P(ExampleSetTest, ExtractProtoExampleMissingManually) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set, /*apply_fill_missing=*/false,
               /*apply_set_missing=*/true, /*apply_set_values=*/false);
  const dataset::proto::Example expected_example = PARSE_TEST_PROTO(
      R"pb(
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
        attributes {}
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(expected_example));
}

TEST_P(ExampleSetTest, ExtractProtoManualExample) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set);

  const dataset::proto::Example expected_example_0 = PARSE_TEST_PROTO(
      R"pb(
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
        attributes {}
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(expected_example_0));

  const dataset::proto::Example expected_example_1 = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 1.0 }
        attributes { categorical: 1 }
        attributes { categorical: 1 }
        attributes { categorical_set { values: 2 values: 3 } }
        attributes { categorical_set { values: 1 values: 2 } }
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { numerical: 4 }
        attributes { numerical: 5 }
        attributes { numerical: 6 }
        attributes {}
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { discretized_numerical: 2 }
        attributes { boolean: true }
        attributes {
          numerical_vector_sequence {
            vectors { values: 1 values: 2 }
            vectors { values: 3 values: 4 }
            vectors { values: 5 values: 6 }
          }
        }
      )pb");
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(expected_example_1));
}

TEST_P(ExampleSetTest, FromProtoExample) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);

  const dataset::proto::Example example_0 = PARSE_TEST_PROTO(
      R"pb(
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
        attributes {}
      )pb");
  EXPECT_OK(example_set.FromProtoExample(example_0, 0, model));
  EXPECT_THAT(example_set.ExtractProtoExample(0, model).value(),
              EqualsProto(example_0));

  const dataset::proto::Example example_1 = PARSE_TEST_PROTO(
      R"pb(
        attributes { numerical: 1.0 }
        attributes { categorical: 1 }
        attributes { categorical: 1 }
        attributes { categorical_set { values: 2 values: 3 } }
        attributes { categorical_set { values: 1 values: 2 } }
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { numerical: 4 }
        attributes { numerical: 5 }
        attributes { numerical: 6 }
        attributes {}
        attributes {}
        attributes { discretized_numerical: 2 }
        attributes { discretized_numerical: 2 }
        attributes { boolean: true }
        attributes {
          numerical_vector_sequence {
            vectors { values: 1 values: 2 }
            vectors { values: 3 values: 4 }
            vectors { values: 5 values: 6 }
          }
        }
      )pb");

  EXPECT_OK(example_set.FromProtoExample(example_1, 1, model));
  EXPECT_THAT(example_set.ExtractProtoExample(1, model).value(),
              EqualsProto(example_1));
}

TEST_P(ExampleSetTest, MemoryUsage) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set(5, model);
  SetToyValues(model, &example_set);
  const auto usage = example_set.MemoryUsage();
  EXPECT_LE(usage, 2000);
}

TEST_P(ExampleSetTest, CopyVerticalDatasetToAbstractExampleSet) {
  const bool enable_na_conditions = GetParam();
  ToyModel model(enable_na_conditions);
  ToyModel::ExampleSet example_set_1(5, model);
  SetToyValues(model, &example_set_1);

  ASSERT_OK_AND_ASSIGN(const auto proto_example0_from_example_set,
                       example_set_1.ExtractProtoExample(0, model));
  ASSERT_OK_AND_ASSIGN(const auto proto_example1_from_example_set,
                       example_set_1.ExtractProtoExample(1, model));

  dataset::VerticalDataset vertical_dataset;
  vertical_dataset.set_data_spec(model.features().data_spec());
  ASSERT_OK(vertical_dataset.CreateColumnsFromDataspec());
  ASSERT_OK(vertical_dataset.AppendExampleWithStatus(
      proto_example0_from_example_set));
  ASSERT_OK(vertical_dataset.AppendExampleWithStatus(
      proto_example1_from_example_set));

  ToyModel::ExampleSet example_set_2(5, model);
  ASSERT_OK(CopyVerticalDatasetToAbstractExampleSet(
      vertical_dataset, 0, 2, model.features(), &example_set_2));

  EXPECT_THAT(example_set_2.ExtractProtoExample(0, model).value(),
              EqualsProto(proto_example0_from_example_set));
  EXPECT_THAT(example_set_2.ExtractProtoExample(1, model).value(),
              EqualsProto(proto_example1_from_example_set));
}

INSTANTIATE_TEST_SUITE_P(ExampleSetTestWithAndWithoutNA, ExampleSetTest,
                         Bool());

}  // namespace
}  // namespace serving
}  // namespace yggdrasil_decision_forests
