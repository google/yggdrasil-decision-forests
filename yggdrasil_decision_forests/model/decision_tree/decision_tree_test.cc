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

#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "yggdrasil_decision_forests/dataset/data_spec.h"
#include "yggdrasil_decision_forests/dataset/data_spec.pb.h"
#include "yggdrasil_decision_forests/dataset/data_spec_inference.h"
#include "yggdrasil_decision_forests/dataset/example.pb.h"
#include "yggdrasil_decision_forests/dataset/types.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset.h"
#include "yggdrasil_decision_forests/dataset/vertical_dataset_io.h"
#include "yggdrasil_decision_forests/model/decision_tree/builder.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.pb.h"
#include "yggdrasil_decision_forests/utils/filesystem.h"
#include "yggdrasil_decision_forests/utils/logging.h"
#include "yggdrasil_decision_forests/utils/protobuf.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"
#include "yggdrasil_decision_forests/utils/test.h"

namespace yggdrasil_decision_forests {
namespace model {
namespace decision_tree {
namespace {

using row_t = dataset::VerticalDataset::row_t;
using test::StatusIs;
using ::testing::ElementsAre;
using ::yggdrasil_decision_forests::dataset::proto::ColumnType;
using ::yggdrasil_decision_forests::dataset::proto::DataSpecification;

std::string DatasetDir() {
  return file::JoinPath(test::DataRootDirectory(),
                        "yggdrasil_decision_forests/"
                        "test_data/dataset");
}

TEST(DecisionTree, GetLeafAndGetPath) {
  DecisionTree tree;
  tree.CreateRoot();
  tree.mutable_root()->CreateChildren();
  tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
  tree.mutable_root()
      ->mutable_node()
      ->mutable_condition()
      ->mutable_condition()
      ->mutable_higher_condition()
      ->set_threshold(1);

  DataSpecification dataspec;
  auto* col_spec = dataspec.add_columns();
  col_spec->set_name("a");
  col_spec->set_type(ColumnType::NUMERICAL);

  dataset::VerticalDataset dataset;
  dataset.set_data_spec(dataspec);
  CHECK_OK(dataset.CreateColumnsFromDataspec());
  auto* col = dataset
                  .MutableColumnWithCastWithStatus<
                      dataset::VerticalDataset::NumericalColumn>(0)
                  .value();
  col->Add(0);
  col->Add(2);
  dataset.set_nrow(2);

  // We get the first positive child.
  CHECK_EQ(&tree.GetLeaf(dataset, 0), &tree.root().neg_child()->node());
  CHECK_EQ(&tree.GetLeaf(dataset, 1), &tree.root().pos_child()->node());

  {
    std::vector<const NodeWithChildren*> path;
    tree.GetPath(dataset, 0, &path);
    CHECK_EQ(path.size(), 2);
    CHECK_EQ(path[0], &tree.root());
    CHECK_EQ(path[1], tree.root().neg_child());
  }

  {
    std::vector<const NodeWithChildren*> path;
    tree.GetPath(dataset, 1, &path);
    CHECK_EQ(path.size(), 2);
    CHECK_EQ(path[0], &tree.root());
    CHECK_EQ(path[1], tree.root().pos_child());
  }

  // Switch the 0 and 1 rows.
  CHECK_EQ(&tree.GetLeafWithSwappedAttribute(dataset, 0, 0, 1),
           &tree.root().pos_child()->node());
  CHECK_EQ(&tree.GetLeafWithSwappedAttribute(dataset, 1, 0, 0),
           &tree.root().neg_child()->node());

  // Replace the row 0 and 1 by themself i.e. equivalent to "GetLeaf".
  CHECK_EQ(&tree.GetLeafWithSwappedAttribute(dataset, 0, 0, 0),
           &tree.root().neg_child()->node());
  CHECK_EQ(&tree.GetLeafWithSwappedAttribute(dataset, 1, 0, 1),
           &tree.root().pos_child()->node());

  // Switch the row 0 and 1 for an unused attribute.
  CHECK_EQ(&tree.GetLeafWithSwappedAttribute(dataset, 0, 2, 1),
           &tree.root().neg_child()->node());
  CHECK_EQ(&tree.GetLeafWithSwappedAttribute(dataset, 1, 2, 0),
           &tree.root().pos_child()->node());
}

class EvalConditions : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::string toy_dataset_path =
        absl::StrCat("csv:", file::JoinPath(DatasetDir(), "toy.csv"));
    dataset::proto::DataSpecificationGuide guide;
    guide.mutable_default_column_guide()
        ->mutable_categorial()
        ->set_min_vocab_frequency(1);
    DataSpecification data_spec;
    dataset::CreateDataSpec(toy_dataset_path, false, guide, &data_spec);
    CHECK_OK(LoadVerticalDataset(toy_dataset_path, data_spec, &dataset_));
  }

  // Check the evaluation of a condition on VerticalDataset and proto::Example.
  // Returns the string representation of the condition.
  std::string CheckCondition(absl::string_view text_proto_condition,
                             const int dataset_row,
                             const bool expected_result) {
    const proto::NodeCondition proto_condition =
        PARSE_TEST_PROTO(text_proto_condition);
    return CheckCondition(proto_condition, dataset_row, expected_result);
  }

  std::string CheckCondition(const proto::NodeCondition& condition,
                             const int dataset_row,
                             const bool expected_result) {
    // Evaluate on single example on dataset
    EXPECT_EQ(EvalCondition(condition, dataset_, dataset_row).value(),
              expected_result);

    // Evaluate on single proto example
    dataset::proto::Example example;
    dataset_.ExtractExample(dataset_row, &example);
    EXPECT_EQ(EvalCondition(condition, example).value(), expected_result);

    // Evaluate on full dataset
    std::vector<UnsignedExampleIdx> selected_examples;
    std::vector<UnsignedExampleIdx> selected_examples_buffer;
    selected_examples.push_back(dataset_row);
    auto selected_example_rb = SelectedExamplesRollingBuffer::Create(
        absl::MakeSpan(selected_examples), &selected_examples_buffer);
    ExampleSplitRollingBuffer example_split;
    CHECK_OK(EvalConditionOnDataset(dataset_, selected_example_rb, condition,
                                    /*dataset_is_dense=*/false,
                                    &example_split));
    EXPECT_EQ(example_split.positive_examples.size() == 1, expected_result);
    EXPECT_EQ(example_split.negative_examples.size() == 1, !expected_result);

    std::string description;
    AppendConditionDescription(dataset_.data_spec(), condition, &description);
    return description;
  }

  std::string DescribeCondition(const proto::NodeCondition& condition) {
    std::string description;
    AppendConditionDescription(dataset_.data_spec(), condition, &description);
    return description;
  }

  dataset::VerticalDataset dataset_;
};

TEST_F(EvalConditions, EvalConditionNA) {
  // The tested value is NA.
  CheckCondition(
      R"(
      na_value: true
      attribute: 1
      condition { na_condition {} }
      )",
      0, true);

  // The tested value is not NA.
  CheckCondition(
      R"(
      na_value: true
      attribute: 1
      condition { na_condition {} }
      )",
      1, false);
}

TEST_F(EvalConditions, EvalConditionHigher) {
  // The tested value is 2.
  CheckCondition(
      R"(
      na_value: true
      attribute: 1
      condition { higher_condition { threshold: 1 } }
      )",
      1, true);

  CheckCondition(
      R"(
      na_value: true
      attribute: 1
      condition { higher_condition { threshold: 3 } }
      )",
      1, false);

  // The tested value is NA.
  CheckCondition(
      R"(
      na_value: true
      attribute: 1
      condition { higher_condition { threshold: 1 } }
      )",
      0, true);

  CheckCondition(
      R"(
      na_value: false
      attribute: 1
      condition { higher_condition { threshold: 1 } }
      )",
      0, false);
}

TEST_F(EvalConditions, EvalConditionTrueValue) {
  // The tested value is false.
  CheckCondition(
      R"(
      na_value: true
      attribute: 6
      condition { true_value_condition {} }
      )",
      0, false);

  // The tested value is true.
  CheckCondition(
      R"(
      na_value: true
      attribute: 6
      condition { true_value_condition {} }
      )",
      1, true);
}

TEST_F(EvalConditions, EvalConditionContainsVector) {
  // The tested value is A=1.
  CheckCondition(
      R"(
      na_value: true
      attribute: 2
      condition { contains_condition { elements: 1 elements: 2 } }
      )",
      0, true);

  CheckCondition(
      R"(
      na_value: true
      attribute: 2
      condition { contains_condition { elements: 2 elements: 3 } }
      )",
      0, false);

  // The tested value is B=2.
  CheckCondition(
      R"(
      na_value: true
      attribute: 2
      condition { contains_condition { elements: 2 elements: 3 } }
      )",
      1, true);
}

TEST_F(EvalConditions, EvalConditionContainsVectorSet) {
  // The tested value is {X=1}.
  CheckCondition(
      R"(
      na_value: true
      attribute: 5
      condition { contains_condition { elements: 1 elements: 2 } }
      )",
      1, true);

  // The tested value is the *empty* set.
  CheckCondition(
      R"(
      na_value: true
      attribute: 5
      condition { contains_condition { elements: 1 elements: 2 } }
      )",
      0, false);
}

TEST_F(EvalConditions, EvalConditionContainsBitmap) {
  // The tested value is 1=A.
  CheckCondition(
      R"(
      na_value: true
      attribute: 2
      condition { contains_bitmap_condition { elements_bitmap: "\x06" } }
      )",
      0, true);

  CheckCondition(
      R"(
      na_value: true
      attribute: 2
      condition { contains_bitmap_condition { elements_bitmap: "\x0c" } }
      )",
      0, false);

  // The tested value is B=2.
  CheckCondition(
      R"(
      na_value: true
      attribute: 2
      condition { contains_bitmap_condition { elements_bitmap: "\x0c" } }
      )",
      1, true);
}

TEST_F(EvalConditions, EvalConditionContainsBitmapSet) {
  // The tested value is {X=1}. The condition is {1, 2}.
  CheckCondition(
      R"(
      na_value: true
      attribute: 5
      condition { contains_bitmap_condition { elements_bitmap: "\x06" } }
      )",
      1, true);

  // The tested value is the *empty* set. The condition is {1, 2}.
  CheckCondition(
      R"(
      na_value: true
      attribute: 5
      condition { contains_bitmap_condition { elements_bitmap: "\x06" } }
      )",
      0, false);
}

TEST(DecisionTree, EvalConditionContainsBitmapOutOfRangeIsOutOfVocabulary) {
  const DataSpecification dataspec = PARSE_TEST_PROTO(R"pb(
    columns {
      type: CATEGORICAL
      name: "a"
      categorical { number_of_unique_values: 4 is_already_integerized: true }
    }
  )pb");
  dataset::VerticalDataset dataset;
  dataset.set_data_spec(dataspec);
  ASSERT_OK(dataset.CreateColumnsFromDataspec());
  ASSERT_OK_AND_ASSIGN(auto* col,
                       dataset.MutableColumnWithCastWithStatus<
                           dataset::VerticalDataset::CategoricalColumn>(0));
  col->Add(2);   // In range, in the condition.
  col->Add(3);   // In range, not in the condition.
  col->Add(50);  // Larger than the bitmap: treated as out-of-vocabulary.
  col->Add(-5);  // Invalid negative value: treated as out-of-vocabulary.
  dataset.set_nrow(4);

  for (const bool oov_in_condition : {false, true}) {
    SCOPED_TRACE(absl::StrCat("oov_in_condition=", oov_in_condition));
    proto::NodeCondition condition;
    condition.set_attribute(0);
    condition.set_na_value(false);
    // The condition is "a in {2}" or "a in {OOV, 2}".
    condition.mutable_condition()
        ->mutable_contains_bitmap_condition()
        ->set_elements_bitmap(oov_in_condition ? "\x05" : "\x04");
    const std::vector<bool> expected = {true, false, oov_in_condition,
                                        oov_in_condition};

    for (int row = 0; row < dataset.nrow(); row++) {
      SCOPED_TRACE(absl::StrCat("row=", row));
      // Evaluate on single example on dataset.
      ASSERT_OK_AND_ASSIGN(const bool dataset_result,
                           EvalCondition(condition, dataset, row));
      EXPECT_EQ(dataset_result, expected[row]);

      // Evaluate on single proto example.
      dataset::proto::Example example;
      dataset.ExtractExample(row, &example);
      ASSERT_OK_AND_ASSIGN(const bool example_result,
                           EvalCondition(condition, example));
      EXPECT_EQ(example_result, expected[row]);
    }

    // Evaluate on full dataset.
    std::vector<UnsignedExampleIdx> selected_examples = {0, 1, 2, 3};
    std::vector<UnsignedExampleIdx> selected_examples_buffer;
    auto selected_example_rb = SelectedExamplesRollingBuffer::Create(
        absl::MakeSpan(selected_examples), &selected_examples_buffer);
    ExampleSplitRollingBuffer example_split;
    ASSERT_OK(EvalConditionOnDataset(dataset, selected_example_rb, condition,
                                     /*dataset_is_dense=*/false,
                                     &example_split));
    std::vector<UnsignedExampleIdx> positive_examples(
        example_split.positive_examples.active.begin(),
        example_split.positive_examples.active.end());
    if (oov_in_condition) {
      EXPECT_THAT(positive_examples, ElementsAre(0, 2, 3));
    } else {
      EXPECT_THAT(positive_examples, ElementsAre(0));
    }
  }
}

TEST_F(EvalConditions, EvalConditionOblique) {
  CheckCondition(
      R"(
      attribute: 0
      condition {
        oblique_condition {
          attributes: 0
          attributes: 1
          weights: 1
          weights: 1
          threshold: 1
        }
      }
      )",
      1, true);

  CheckCondition(
      R"(
      attribute: 0
      condition {
        oblique_condition {
          attributes: 0
          attributes: 1
          weights: 1
          weights: 1
          threshold: 5
        }
      }
      )",
      1, false);

  const auto description = CheckCondition(
      R"(
      attribute: 0
      condition {
        oblique_condition {
          attributes: 0
          attributes: 1
          weights: 1
          weights: -0.5
          threshold: 3.5
        }
      }
      )",
      1, false);
  EXPECT_EQ(description,
            R"("Num_1"x1+"Num_2"x-0.5>=3.5 [s:0 n:0 np:0 miss:0])");

  CheckCondition(
      R"(
      attribute: 0
      na_value: true
      condition {
        oblique_condition {
          attributes: 0
          attributes: 1
          weights: 1
          weights: 1
          threshold: 1
        }
      }
      )",
      0, true);

  CheckCondition(
      R"(
      attribute: 0
      na_value: false
      condition {
        oblique_condition {
          attributes: 0
          attributes: 1
          weights: 1
          weights: 1
          threshold: 1
        }
      }
      )",
      0, false);
}

TEST_F(EvalConditions, EvalConditionObliqueWithNaReplacements) {
  CheckCondition(
      R"(
      attribute: 1
      na_value: false
      condition {
        oblique_condition {
          attributes: 1
          attributes: 0
          weights: 1
          weights: 1
          na_replacements: 3
          na_replacements: 0
          threshold: 3.5
        }
      }
      )",
      0, true);

  CheckCondition(
      R"(
      attribute: 1
      na_value: true
      condition {
        oblique_condition {
          attributes: 1
          attributes: 0
          weights: 1
          weights: 1
          na_replacements: 3
          na_replacements: 0
          threshold: 4.5
        }
      }
      )",
      0, false);

  CheckCondition(
      R"(
      attribute: 0
      na_value: false
      condition {
        oblique_condition {
          attributes: 0
          attributes: 1
          weights: 1
          weights: 1
          na_replacements: 0
          na_replacements: 3
          threshold: 3.5
        }
      }
      )",
      0, true);
}

TEST_F(EvalConditions, EvalConditionSequenceVectorCloserThan) {
  dataset_ = dataset::VerticalDataset();
  auto* col_spec = dataset::AddColumn(
      "f1", dataset::proto::ColumnType::NUMERICAL_VECTOR_SEQUENCE,
      dataset_.mutable_data_spec());
  col_spec->mutable_numerical_vector_sequence()->set_vector_length(2);
  EXPECT_OK(dataset_.CreateColumnsFromDataspec());
  ASSERT_OK_AND_ASSIGN(
      auto* col,
      dataset_.MutableColumnWithCastWithStatus<
          dataset::VerticalDataset::NumericalVectorSequenceColumn>(0));

  col->AddNA();
  col->Add({0.f, 0.f, 1.f, 0.f});
  col->Add({0.f, 0.f, 1.f, 0.f, 1.f, 1.f});
  dataset_.set_nrow(3);

  const proto::NodeCondition condition_1 = PARSE_TEST_PROTO(R"pb(
    na_value: false
    attribute: 0
    condition {
      numerical_vector_sequence {
        closer_than {
          threshold2: 0.04
          anchor { grounded: 0.95 grounded: 0.95 }
        }
      }
    }
  )pb");

  EXPECT_EQ(
      DescribeCondition(condition_1),
      R"("f1" contains X with | X - [0.95, 0.95] |² <= 0.04 [s:0 n:0 np:0 miss:0])");

  CheckCondition(condition_1, 0, false);
  CheckCondition(condition_1, 1, false);
  CheckCondition(condition_1, 2, true);
}

TEST_F(EvalConditions, EvalConditionSequenceVectorProjectedMoreThan) {
  dataset_ = dataset::VerticalDataset();
  auto* col_spec = dataset::AddColumn(
      "f1", dataset::proto::ColumnType::NUMERICAL_VECTOR_SEQUENCE,
      dataset_.mutable_data_spec());
  col_spec->mutable_numerical_vector_sequence()->set_vector_length(2);
  EXPECT_OK(dataset_.CreateColumnsFromDataspec());
  ASSERT_OK_AND_ASSIGN(
      auto* col,
      dataset_.MutableColumnWithCastWithStatus<
          dataset::VerticalDataset::NumericalVectorSequenceColumn>(0));

  col->AddNA();
  col->Add({0.f, 0.f, 1.f, 0.f});
  col->Add({0.f, 0.f, 1.f, 0.f, 1.f, 1.f});
  dataset_.set_nrow(3);

  const proto::NodeCondition condition_1 = PARSE_TEST_PROTO(R"pb(
    na_value: false
    attribute: 0
    condition {
      numerical_vector_sequence {
        projected_more_than {
          threshold: 0.2
          anchor { grounded: 0.95 grounded: 0.95 }
        }
      }
    }
  )pb");

  EXPECT_EQ(
      DescribeCondition(condition_1),
      R"("f1" contains X with X @ [0.95, 0.95] >= 0.2 [s:0 n:0 np:0 miss:0])");

  CheckCondition(condition_1, 0, false);
  CheckCondition(condition_1, 1, true);
  CheckCondition(condition_1, 2, true);
}

TEST(DecisionTree, EvalConditionSequenceVectorExampleWithWrongVectorSize) {
  const dataset::proto::Example example = PARSE_TEST_PROTO(R"pb(
    attributes {
      numerical_vector_sequence {
        vectors { values: 1 values: 2 values: 3 values: 4 values: 5 }
      }
    }
  )pb");

  const proto::NodeCondition closer_than = PARSE_TEST_PROTO(R"pb(
    attribute: 0
    condition {
      numerical_vector_sequence {
        closer_than {
          threshold2: 0.04
          anchor { grounded: 0.95 grounded: 0.95 }
        }
      }
    }
  )pb");
  EXPECT_THAT(EvalCondition(closer_than, example).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Invalid numerical vector sequence value for column 0. "
                       "Expected vectors of size 2, got 5."));

  const proto::NodeCondition projected_more_than = PARSE_TEST_PROTO(R"pb(
    attribute: 0
    condition {
      numerical_vector_sequence {
        projected_more_than {
          threshold: 0.2
          anchor { grounded: 0.95 grounded: 0.95 }
        }
      }
    }
  )pb");
  EXPECT_THAT(EvalCondition(projected_more_than, example).status(),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Invalid numerical vector sequence value for column 0. "
                       "Expected vectors of size 2, got 5."));
}

TEST(DecisionTree, ScaleRegressorOutput) {
  DecisionTree tree;
  tree.CreateRoot();
  tree.mutable_root()->CreateChildren();
  tree.mutable_root()
      ->mutable_pos_child()
      ->mutable_node()
      ->mutable_regressor()
      ->set_top_value(1.f);
  tree.mutable_root()
      ->mutable_neg_child()
      ->mutable_node()
      ->mutable_regressor()
      ->set_top_value(2.f);
  tree.ScaleRegressorOutput(2.f);

  EXPECT_NEAR(tree.root().pos_child()->node().regressor().top_value(), 2.0f,
              0.0001f);
  EXPECT_NEAR(tree.root().neg_child()->node().regressor().top_value(), 4.0f,
              0.0001f);
}

TEST(DecisionTree, CountFeatureUsage) {
  DecisionTree tree;
  tree.CreateRoot();
  auto* n0 = tree.mutable_root();
  n0->CreateChildren();

  auto* c0 = n0->mutable_node()->mutable_condition();
  c0->set_attribute(0);
  c0->mutable_condition()->mutable_higher_condition()->set_threshold(1);

  auto* n2 = n0->mutable_neg_child();
  n2->CreateChildren();

  auto* c2 = n2->mutable_node()->mutable_condition();
  c2->set_attribute(1);
  c2->mutable_condition()->mutable_oblique_condition()->add_attributes(1);
  c2->mutable_condition()->mutable_oblique_condition()->add_attributes(2);

  std::unordered_map<int32_t, int64_t> feature_usage;
  tree.CountFeatureUsage(&feature_usage);

  EXPECT_EQ(feature_usage.size(), 3);
  EXPECT_EQ(feature_usage[0], 1);
  EXPECT_EQ(feature_usage[1], 1);
  EXPECT_EQ(feature_usage[2], 1);
}

TEST(DecisionTree, DoSortedRangesIntersect) {
  std::vector<int> a;
  std::vector<int> b;
  const auto intersect = [&]() -> bool {
    return DoSortedRangesIntersect(a.begin(), a.end(), b.begin(), b.end());
  };

  EXPECT_FALSE(intersect());

  a = {1, 2, 3};
  b = {0, 4, 5};
  EXPECT_FALSE(intersect());

  a = {1, 2, 3};
  b = {1, 4, 5};
  EXPECT_TRUE(intersect());

  a = {10};
  b = {10};
  EXPECT_TRUE(intersect());

  a = {1, 2, 3};
  b = {-2, -1, 3};
  EXPECT_TRUE(intersect());

  a = {1, 2, 3};
  b = {-2, 2, 8};
  EXPECT_TRUE(intersect());

  a = {};
  b = {0, 4, 5};
  EXPECT_FALSE(intersect());

  a = {1, 2, 3};
  b = {};
  EXPECT_FALSE(intersect());
}

TEST(DecisionTree, StructureNumberOfTimesAsRoot) {
  std::vector<std::unique_ptr<decision_tree::DecisionTree>> trees;
  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(1);
  }

  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(1);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(3);
  }

  auto vi = StructureNumberOfTimesAsRoot(trees);
  EXPECT_EQ(vi.size(), 2);

  EXPECT_EQ(vi[0].attribute_idx(), 0);
  EXPECT_EQ(vi[0].importance(), 2);
  EXPECT_EQ(vi[1].attribute_idx(), 1);
  EXPECT_EQ(vi[1].importance(), 1);
}

TEST(DecisionTree, StructureNumberOfTimesInNode) {
  std::vector<std::unique_ptr<decision_tree::DecisionTree>> trees;
  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(1);
  }

  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(1);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(3);
  }

  auto vi = StructureNumberOfTimesInNode(trees);
  EXPECT_EQ(vi.size(), 3);

  EXPECT_EQ(vi[0].attribute_idx(), 0);
  EXPECT_EQ(vi[0].importance(), 2);
  EXPECT_EQ(vi[1].attribute_idx(), 1);
  EXPECT_EQ(vi[1].importance(), 2);
  EXPECT_EQ(vi[2].attribute_idx(), 3);
  EXPECT_EQ(vi[2].importance(), 1);
}

TEST(DecisionTree, StructureMeanMinDepth) {
  std::vector<std::unique_ptr<decision_tree::DecisionTree>> trees;
  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(1);
  }

  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(1);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(3);
  }

  const float kMargin = 0.00001f;
  auto vi = StructureMeanMinDepth(trees, /*num_features=*/4);
  EXPECT_EQ(vi.size(), 3);

  EXPECT_EQ(vi[0].attribute_idx(), 0);
  EXPECT_NEAR(vi[0].importance(), 1, kMargin);

  EXPECT_EQ(vi[1].attribute_idx(), 1);
  EXPECT_NEAR(vi[1].importance(),
              1. / (1. + (1. + 1. + 1. + 0. + 0. + 0.) / 6.), kMargin);

  EXPECT_EQ(vi[2].attribute_idx(), 3);
  EXPECT_NEAR(vi[2].importance(),
              1. / (1. + (1. + 1. + 1. + 2. + 2. + 1.) / 6.), kMargin);
}

TEST(DecisionTree, StructureSumScore) {
  std::vector<std::unique_ptr<decision_tree::DecisionTree>> trees;
  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree.mutable_root()->mutable_node()->mutable_condition()->set_split_score(
        0.1f);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->set_num_training_examples_with_weight(10);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(1);
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_split_score(0.5f);
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_num_training_examples_with_weight(5);
  }

  trees.push_back(std::make_unique<DecisionTree>());
  {
    auto& tree = *trees.back();
    tree.CreateRoot();

    tree.mutable_root()->CreateChildren();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(0);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_oblique_condition()
        ->add_attributes(1);
    tree.mutable_root()->mutable_node()->mutable_condition()->set_split_score(
        0.2f);
    tree.mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->set_num_training_examples_with_weight(40);

    tree.mutable_root()->mutable_pos_child()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(3);
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_split_score(0.4f);
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_num_training_examples_with_weight(10);
  }

  auto vi = StructureSumScore(trees);
  EXPECT_EQ(vi.size(), 3);

  EXPECT_EQ(vi[0].attribute_idx(), 1);
  EXPECT_NEAR(vi[0].importance(), 0.5f * 5 + 0.2f * 40, 1e-6);

  EXPECT_EQ(vi[1].attribute_idx(), 0);
  EXPECT_NEAR(vi[1].importance(), 0.1f * 10 + 0.2f * 40, 1e-6);

  EXPECT_EQ(vi[2].attribute_idx(), 3);
  EXPECT_NEAR(vi[2].importance(), 0.4f * 10, 1e-6);
}

TEST(DecisionTree, Distance) {
  // Builds a decision tree with a single condition and two leaf nodes.
  //
  // attribute >= threshold
  //     ├─(neg)─ leaf #0
  //     └─(pos)─ leaf #1
  const auto make_tree = [](const float threshold)
      -> absl::StatusOr<std::unique_ptr<DecisionTree>> {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    STATUS_CHECK(root);
    tree->mutable_root()->CreateChildren();
    tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_higher_condition()
        ->set_threshold(threshold);
    tree->SetLeafIndices();
    return tree;
  };

  // Build a forest with two trees.
  std::vector<std::unique_ptr<DecisionTree>> trees;
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree, make_tree(0.5));
    trees.push_back(std::move(tree));
  }
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree, make_tree(1.5));
    trees.push_back(std::move(tree));
  }

  DataSpecification dataspec;
  dataset::AddColumn("a", ColumnType::NUMERICAL, &dataspec);

  dataset::VerticalDataset dataset1;
  dataset1.set_data_spec(dataspec);
  ASSERT_OK(dataset1.CreateColumnsFromDataspec());
  dataset1.AppendExample({{"a", "0"}});  // Leaves #0 (tree #0) and #0 (tree #1)
  dataset1.AppendExample({{"a", "2"}});  // Leaves #1 and #1

  dataset::VerticalDataset dataset2;
  dataset2.set_data_spec(dataspec);
  ASSERT_OK(dataset2.CreateColumnsFromDataspec());
  dataset2.AppendExample({{"a", "1"}});   // Leaves #1 and #0
  dataset2.AppendExample({{"a", "-1"}});  // Leaves #0 and #0

  std::vector<float> distances(2 * 2);
  EXPECT_OK(Distance(trees, dataset1, dataset2, absl::MakeSpan(distances)));

  EXPECT_THAT(distances, ElementsAre(0.5f, 0.f, 0.5f, 1.f));
}

TEST(DecisionTree, WeightedDistance) {
  // Builds a decision tree with a single condition and two leaf nodes.
  //
  // attribute >= threshold
  //     ├─(neg)─ leaf #0
  //     └─(pos)─ leaf #1
  const auto make_tree = [](const float threshold)
      -> absl::StatusOr<std::unique_ptr<DecisionTree>> {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    STATUS_CHECK(root);
    tree->mutable_root()->CreateChildren();
    tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_higher_condition()
        ->set_threshold(threshold);
    tree->SetLeafIndices();
    return tree;
  };

  // Build a forest with two trees.
  std::vector<std::unique_ptr<DecisionTree>> trees;
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree, make_tree(0.5));
    trees.push_back(std::move(tree));
  }
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree, make_tree(1.5));
    trees.push_back(std::move(tree));
  }

  DataSpecification dataspec;
  dataset::AddColumn("a", ColumnType::NUMERICAL, &dataspec);

  dataset::VerticalDataset dataset1;
  dataset1.set_data_spec(dataspec);
  ASSERT_OK(dataset1.CreateColumnsFromDataspec());
  dataset1.AppendExample({{"a", "0"}});  // Leaves #0 (tree #0) and #0 (tree #1)
  dataset1.AppendExample({{"a", "2"}});  // Leaves #1 and #1

  dataset::VerticalDataset dataset2;
  dataset2.set_data_spec(dataspec);
  ASSERT_OK(dataset2.CreateColumnsFromDataspec());
  dataset2.AppendExample({{"a", "1"}});   // Leaves #1 and #0
  dataset2.AppendExample({{"a", "-1"}});  // Leaves #0 and #0

  std::vector<float> distances(2 * 2);
  std::vector<float> weights{0.2, 0.8};
  EXPECT_OK(
      Distance(trees, dataset1, dataset2, absl::MakeSpan(distances), weights));

  EXPECT_THAT(distances, ElementsAre(0.2f, 0.f, 0.8f, 1.f));
}

TEST(DecisionTree, CheckStructureNACondition) {
  // Builds a decision tree with a single higherThan condition and two leaf
  // nodes.
  //
  // attribute >= threshold
  //     ├─(neg)─ leaf #0
  //     └─(pos)─ leaf #1
  const auto make_tree_without_na =
      []() -> absl::StatusOr<std::unique_ptr<DecisionTree>> {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    STATUS_CHECK(root);
    tree->mutable_root()->CreateChildren();
    tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_higher_condition()
        ->set_threshold(0.5);
    tree->SetLeafIndices();
    return tree;
  };
  // Builds a decision tree with a two conditions
  //
  // attribute>=0.5
  //     ├─(pos)─ attribute is NA
  //     |        ├─(pos)
  //     |        └─(neg)
  //     └─(neg)
  const auto make_tree_with_na =
      []() -> absl::StatusOr<std::unique_ptr<DecisionTree>> {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    STATUS_CHECK(root);
    tree->mutable_root()->CreateChildren();
    tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_higher_condition()
        ->set_threshold(0.5);
    tree->mutable_root()->mutable_pos_child()->CreateChildren();
    tree->mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(0);
    tree->mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_na_condition();

    tree->SetLeafIndices();
    return tree;
  };

  // Build a forest with one trees.
  std::vector<std::unique_ptr<DecisionTree>> trees;
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree,
                         make_tree_without_na());
    trees.push_back(std::move(tree));
  }

  DataSpecification dataspec;
  dataset::AddColumn("a", ColumnType::NUMERICAL, &dataspec);

  EXPECT_TRUE(
      CheckStructure(CheckStructureOptions::NACondition(), dataspec, trees));

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree,
                         make_tree_with_na());
    trees.push_back(std::move(tree));
  }

  EXPECT_FALSE(
      CheckStructure(CheckStructureOptions::NACondition(), dataspec, trees));
}

TEST(DecisionTree, CheckStructureObliqueCondition) {
  // Builds a decision tree with a single higherThan condition and two leaf
  // nodes.
  //
  // attribute >= 0.5
  //     ├─(neg)─ leaf #0
  //     └─(pos)─ leaf #1
  const auto make_tree_without_oblique =
      []() -> absl::StatusOr<std::unique_ptr<DecisionTree>> {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    STATUS_CHECK(root);
    tree->mutable_root()->CreateChildren();
    tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_higher_condition()
        ->set_threshold(0.5);
    tree->SetLeafIndices();
    return tree;
  };
  // Builds a decision tree with a two conditions
  //
  // attribute>=0.5
  //     ├─(pos)─ attribute*1 >= 0.5
  //     |        ├─(pos)
  //     |        └─(neg)
  //     └─(neg)
  const auto make_tree_with_oblique =
      []() -> absl::StatusOr<std::unique_ptr<DecisionTree>> {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    STATUS_CHECK(root);
    tree->mutable_root()->CreateChildren();
    tree->mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_higher_condition()
        ->set_threshold(0.5);
    tree->mutable_root()->mutable_pos_child()->CreateChildren();
    tree->mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_condition()
        ->set_attribute(0);
    auto* oblique_condition = tree->mutable_root()
                                  ->mutable_pos_child()
                                  ->mutable_node()
                                  ->mutable_condition()
                                  ->mutable_condition()
                                  ->mutable_oblique_condition();
    oblique_condition->mutable_attributes()->Add(0);
    oblique_condition->mutable_weights()->Add(1.);
    oblique_condition->set_threshold(0.5);

    tree->SetLeafIndices();
    return tree;
  };

  // Build a forest with one trees.
  std::vector<std::unique_ptr<DecisionTree>> trees;
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree,
                         make_tree_without_oblique());
    trees.push_back(std::move(tree));
  }

  DataSpecification dataspec;
  dataset::AddColumn("a", ColumnType::NUMERICAL, &dataspec);

  EXPECT_TRUE(CheckStructure(CheckStructureOptions::NoObliqueConditions(),
                             dataspec, trees));

  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<DecisionTree> tree,
                         make_tree_with_oblique());
    trees.push_back(std::move(tree));
  }

  EXPECT_FALSE(CheckStructure(CheckStructureOptions::NoObliqueConditions(),
                              dataspec, trees));
}

TEST(DecisionTree, CheckStructureDiscretizedHigherConditionFloatRounding) {
  auto make_tree = [](const int threshold, const bool na_value) {
    auto tree = std::make_unique<DecisionTree>();
    tree->CreateRoot();
    NodeWithChildren* root = tree->mutable_root();
    root->CreateChildren();
    auto* condition = root->mutable_node()->mutable_condition();
    condition->set_attribute(0);
    condition->set_na_value(na_value);
    condition->mutable_condition()
        ->mutable_discretized_higher_condition()
        ->set_threshold(threshold);
    tree->SetLeafIndices();
    return tree;
  };

  auto check = [&](const DataSpecification& dataspec, const int threshold,
                   const bool na_value) {
    std::vector<std::unique_ptr<DecisionTree>> trees;
    trees.push_back(make_tree(threshold, na_value));
    return CheckStructure(CheckStructureOptions::GlobalImputation(), dataspec,
                          trees);
  };

  // Large double mean that rounds UP to float32 boundary 33554436.0f:
  // double(mean) < 33554436.0, while static_cast<float>(mean) == 33554436.0f.
  {
    DataSpecification dataspec;
    auto* col = dataset::AddColumn("a", ColumnType::DISCRETIZED_NUMERICAL,
                                   &dataspec);
    col->mutable_numerical()->set_mean(33554434.333333336);
    col->mutable_discretized_numerical()->add_boundaries(33554430.f);
    col->mutable_discretized_numerical()->add_boundaries(33554436.f);
    col->mutable_discretized_numerical()->add_boundaries(33554440.f);

    // threshold=2 corresponds to boundaries[1] == 33554436.0f.
    EXPECT_TRUE(check(dataspec, /*threshold=*/2, /*na_value=*/true));
    EXPECT_FALSE(check(dataspec, /*threshold=*/2, /*na_value=*/false));
    // threshold=3 corresponds to boundaries[2] == 33554440.0f (> mean).
    EXPECT_TRUE(check(dataspec, /*threshold=*/3, /*na_value=*/false));
    EXPECT_FALSE(check(dataspec, /*threshold=*/3, /*na_value=*/true));
  }

  // Negative subnormal double mean that underflows to -0.0f at boundary 0.0f:
  // double(mean) < 0.0, while static_cast<float>(mean) == -0.0f >= 0.0f.
  {
    DataSpecification dataspec;
    auto* col = dataset::AddColumn("a", ColumnType::DISCRETIZED_NUMERICAL,
                                   &dataspec);
    col->mutable_numerical()->set_mean(-1e-46);
    col->mutable_discretized_numerical()->add_boundaries(0.0f);
    col->mutable_discretized_numerical()->add_boundaries(1.0f);

    // threshold=1 corresponds to boundaries[0] == 0.0f.
    EXPECT_TRUE(check(dataspec, /*threshold=*/1, /*na_value=*/true));
    EXPECT_FALSE(check(dataspec, /*threshold=*/1, /*na_value=*/false));
  }
}

TEST(DecisionTree, InputFeatures) {
  auto tree = std::make_unique<DecisionTree>();
  TreeBuilder builder(tree.get());

  dataset::proto::DataSpecification dataspec;
  dataset::AddColumn("l", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f1", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f2", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f3", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f4", dataset::proto::ColumnType::NUMERICAL, &dataspec);

  auto [pos, l1] = builder.ConditionIsGreater(1, 1);
  auto [l2, l3] = pos.ConditionOblique({2, 3}, {0.5f, 0.5f}, 1);
  l1.LeafRegression(1);
  l2.LeafRegression(2);
  l3.LeafRegression(3);

  std::vector<std::unique_ptr<decision_tree::DecisionTree>> trees;
  trees.push_back(std::move(tree));

  EXPECT_THAT(input_features(trees), ElementsAre(1, 2, 3));
}

TEST(DecisionTree, DebugCompare) {
  dataset::proto::DataSpecification dataspec;
  dataset::AddColumn("l", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f1", dataset::proto::ColumnType::NUMERICAL, &dataspec);

  DecisionTree tree1;
  TreeBuilder builder1(&tree1);
  DecisionTree tree2;
  TreeBuilder builder2(&tree2);
  DecisionTree tree3;
  TreeBuilder builder3(&tree3);

  {
    auto [pos, l1] = builder1.ConditionIsGreater(1, 1);
    auto [l2, l3] = pos.ConditionIsGreater(1, 2);
    l1.LeafRegression(1);
    l2.LeafRegression(2);
    l3.LeafRegression(3);
  }

  {
    // Same as builder 1
    auto [pos, l1] = builder2.ConditionIsGreater(1, 1);
    auto [l2, l3] = pos.ConditionIsGreater(1, 2);
    l1.LeafRegression(1);
    l2.LeafRegression(2);
    l3.LeafRegression(3);
  }

  {
    auto [pos, l1] = builder3.ConditionIsGreater(1, 1);
    auto [l2, l3] = pos.ConditionIsGreater(1, 3);  // Replace value 2 with 3.
    l1.LeafRegression(1);
    l2.LeafRegression(2);
    l3.LeafRegression(3);
  }

  // Tree 1 and tree 2 are equal.
  EXPECT_TRUE(tree1.DebugCompare(dataspec, 0, tree2).empty());
}

TEST(DecisionTree, Depth) {
  dataset::proto::DataSpecification dataspec;
  dataset::AddColumn("f", dataset::proto::ColumnType::NUMERICAL, &dataspec);

  DecisionTree tree;
  TreeBuilder builder(&tree);

  auto [pos, l1] = builder.ConditionIsGreater(1, 1);
  auto [l2, l3] = pos.ConditionIsGreater(1, 2);
  l1.LeafRegression(1);
  l2.LeafRegression(2);
  l3.LeafRegression(3);
  tree.SetLeafIndices();

  EXPECT_EQ(tree.root().depth(), 0);
  EXPECT_EQ(tree.root().pos_child()->depth(), 1);
  EXPECT_EQ(tree.root().neg_child()->depth(), 1);
  EXPECT_EQ(tree.root().pos_child()->pos_child()->depth(), 2);
  EXPECT_EQ(tree.root().pos_child()->neg_child()->depth(), 2);
}

TEST(DecisionTree, ValidateObliqueCondition) {
  dataset::proto::DataSpecification dataspec;
  dataset::AddColumn("f0", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f1", dataset::proto::ColumnType::NUMERICAL, &dataspec);
  dataset::AddColumn("f2", dataset::proto::ColumnType::CATEGORICAL, &dataspec);

  const auto fake_check_leaf = [](const decision_tree::proto::Node&) {
    return absl::OkStatus();
  };

  auto make_tree = [&]() {
    DecisionTree tree;
    tree.CreateRoot();
    tree.mutable_root()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0.0f);
    tree.mutable_root()
        ->mutable_neg_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0.0f);
    return tree;
  };

  // Valid oblique condition without NA replacements.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_attributes(1);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    oblique->set_threshold(0.5f);
    EXPECT_OK(tree.Validate(dataspec, fake_check_leaf));
  }

  // Valid oblique condition with matching NA replacements.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_attributes(1);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    oblique->add_na_replacements(0.0f);
    oblique->add_na_replacements(1.0f);
    oblique->set_threshold(0.5f);
    EXPECT_OK(tree.Validate(dataspec, fake_check_leaf));
  }

  // Empty weights.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    EXPECT_THAT(tree.Validate(dataspec, fake_check_leaf),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         "Empty oblique condition"));
  }

  // Non matching weights and attributes size.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    EXPECT_THAT(
        tree.Validate(dataspec, fake_check_leaf),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 "Non matching weights and attributes for oblique condition"));
  }

  // Non matching weights and na replacements size.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_attributes(1);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    oblique->add_na_replacements(0.0f);
    EXPECT_THAT(
        tree.Validate(dataspec, fake_check_leaf),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            "Non matching weights and na replacements for oblique condition"));
  }

  // Non matching attribute in oblique condition.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(1);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_weights(1.0f);
    EXPECT_THAT(tree.Validate(dataspec, fake_check_leaf),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         "Non matching attribute in oblique condition"));
  }

  // Invalid attribute out of upper bound.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_attributes(5);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    EXPECT_THAT(
        tree.Validate(dataspec, fake_check_leaf),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            "Oblique Condition has invalid attribute 5 outside the allowed "
            "range [0, 3)."));
  }

  // Invalid attribute out of lower bound.
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_attributes(-1);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    EXPECT_THAT(
        tree.Validate(dataspec, fake_check_leaf),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            "Oblique Condition has invalid attribute -1 outside the allowed "
            "range [0, 3)."));
  }

  // Invalid feature type (non-numerical).
  {
    auto tree = make_tree();
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    auto* oblique = tree.mutable_root()
                        ->mutable_node()
                        ->mutable_condition()
                        ->mutable_condition()
                        ->mutable_oblique_condition();
    oblique->add_attributes(0);
    oblique->add_attributes(2);
    oblique->add_weights(1.0f);
    oblique->add_weights(2.0f);
    EXPECT_THAT(
        tree.Validate(dataspec, fake_check_leaf),
        StatusIs(
            absl::StatusCode::kInvalidArgument,
            "Invalid oblique. Expected numerical feature, got type CATEGORICAL "
            "for attribute 2"));
  }
}

TEST(DecisionTree, ValidateDiscretizedHigherConditionThreshold) {
  dataset::proto::DataSpecification dataspec;
  auto* column = dataset::AddColumn(
      "f0", dataset::proto::ColumnType::DISCRETIZED_NUMERICAL, &dataspec);
  column->mutable_discretized_numerical()->add_boundaries(1.0f);
  column->mutable_discretized_numerical()->add_boundaries(2.0f);

  const auto fake_check_leaf = [](const decision_tree::proto::Node&) {
    return absl::OkStatus();
  };

  auto make_tree = [&](const int threshold) {
    DecisionTree tree;
    tree.CreateRoot();
    tree.mutable_root()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0.0f);
    tree.mutable_root()
        ->mutable_neg_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0.0f);
    auto* condition = tree.mutable_root()->mutable_node()->mutable_condition();
    condition->set_attribute(0);
    condition->mutable_condition()
        ->mutable_discretized_higher_condition()
        ->set_threshold(threshold);
    return tree;
  };

  EXPECT_OK(make_tree(1).Validate(dataspec, fake_check_leaf));
  EXPECT_OK(make_tree(2).Validate(dataspec, fake_check_leaf));
  for (const int threshold : {0, 3, 12, -5}) {
    EXPECT_THAT(
        make_tree(threshold).Validate(dataspec, fake_check_leaf),
        StatusIs(absl::StatusCode::kInvalidArgument, "Discretized threshold"))
        << "threshold=" << threshold;
  }
}

TEST(DecisionTree, ValidateNumericalVectorSequenceCondition) {
  dataset::proto::DataSpecification dataspec;
  auto* col = dataset::AddColumn(
      "vec", dataset::proto::ColumnType::NUMERICAL_VECTOR_SEQUENCE, &dataspec);
  col->mutable_numerical_vector_sequence()->set_vector_length(3);

  const auto fake_check_leaf = [](const decision_tree::proto::Node&) {
    return absl::OkStatus();
  };

  auto make_tree = [&]() {
    DecisionTree tree;
    tree.CreateRoot();
    tree.mutable_root()->CreateChildren();
    tree.mutable_root()
        ->mutable_pos_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0.0f);
    tree.mutable_root()
        ->mutable_neg_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0.0f);
    tree.mutable_root()->mutable_node()->mutable_condition()->set_attribute(0);
    return tree;
  };

  auto mutable_nvs = [](DecisionTree* tree) {
    return tree->mutable_root()
        ->mutable_node()
        ->mutable_condition()
        ->mutable_condition()
        ->mutable_numerical_vector_sequence();
  };

  {
    auto tree = make_tree();
    auto* closer_than = mutable_nvs(&tree)->mutable_closer_than();
    for (int i = 0; i < 3; i++) {
      closer_than->mutable_anchor()->add_grounded(1.f);
    }
    EXPECT_OK(tree.Validate(dataspec, fake_check_leaf));
  }

  {
    auto tree = make_tree();
    mutable_nvs(&tree)->mutable_closer_than()->mutable_anchor()->add_grounded(
        1.f);
    EXPECT_THAT(tree.Validate(dataspec, fake_check_leaf),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         "Invalid numerical vector sequence condition. The "
                         "anchor has 1 values but the column \"vec\" has "
                         "vector_length=3."));
  }

  {
    auto tree = make_tree();
    auto* projected = mutable_nvs(&tree)->mutable_projected_more_than();
    for (int i = 0; i < 4; i++) {
      projected->mutable_anchor()->add_grounded(1.f);
    }
    EXPECT_THAT(tree.Validate(dataspec, fake_check_leaf),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         "Invalid numerical vector sequence condition. The "
                         "anchor has 4 values but the column \"vec\" has "
                         "vector_length=3."));
  }
}

// Reader emitting an endless stream of non-leaf nodes, i.e., a tree of
// unbounded depth.
class EndlessNonLeafNodeReader final
    : public utils::ProtoReaderInterface<proto::Node> {
 public:
  absl::StatusOr<bool> Next(proto::Node* value) override {
    value->mutable_condition();
    return true;
  }
};

TEST(DecisionTree, ReadNodesFailsOnTooDeepTree) {
  EndlessNonLeafNodeReader reader;
  DecisionTree tree;

  EXPECT_THAT(tree.ReadNodes(&reader),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Tree depth exceeds the maximum supported depth"));
}

// In-memory stream of nodes.
class NodeBuffer final : public utils::ProtoWriterInterface<proto::Node>,
                         public utils::ProtoReaderInterface<proto::Node> {
 public:
  absl::Status Write(const proto::Node& value) override {
    nodes_.push_back(value);
    return absl::OkStatus();
  }

  absl::StatusOr<bool> Next(proto::Node* value) override {
    if (next_node_idx_ == nodes_.size()) {
      return false;
    }
    *value = nodes_[next_node_idx_++];
    return true;
  }

 private:
  std::vector<proto::Node> nodes_;
  size_t next_node_idx_ = 0;
};

// Dataspec with a single numerical column.
DataSpecification NumericalDataspec() {
  DataSpecification dataspec;
  dataset::AddColumn("a", ColumnType::NUMERICAL, &dataspec);
  return dataspec;
}

absl::Status AcceptLeaf(const proto::Node&) { return absl::OkStatus(); }

// Valid regression tree made of a chain of "depth" non-leaf nodes, i.e., whose
// deepest nodes are at depth "depth".
DecisionTree MakeChainTree(const int depth) {
  DecisionTree tree;
  tree.CreateRoot();
  NodeWithChildren* node = tree.mutable_root();
  for (int i = 0; i < depth; i++) {
    node->CreateChildren();
    auto* condition = node->mutable_node()->mutable_condition();
    condition->set_attribute(0);
    condition->mutable_condition()->mutable_higher_condition()->set_threshold(
        1);
    node->mutable_neg_child()
        ->mutable_node()
        ->mutable_regressor()
        ->set_top_value(0);
    node = node->mutable_pos_child();
  }
  node->mutable_node()->mutable_regressor()->set_top_value(0);
  return tree;
}

TEST(DecisionTree, TreeAtMaxDepthIsValidAndRoundTrips) {
  const DecisionTree tree = MakeChainTree(kMaxTreeDepth);
  NodeBuffer buffer;
  DecisionTree read_tree;

  EXPECT_OK(tree.Validate(NumericalDataspec(), AcceptLeaf));
  ASSERT_OK(tree.WriteNodes(&buffer));
  ASSERT_OK(read_tree.ReadNodes(&buffer));
  EXPECT_EQ(read_tree.MaximumDepth(), kMaxTreeDepth);
}

TEST(DecisionTree, WriteNodesFailsOnTooDeepTree) {
  const DecisionTree tree = MakeChainTree(kMaxTreeDepth + 1);
  NodeBuffer buffer;

  EXPECT_THAT(tree.WriteNodes(&buffer),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Tree depth exceeds the maximum supported depth"));
}

TEST(DecisionTree, ValidateFailsOnTooDeepTree) {
  const DecisionTree tree = MakeChainTree(kMaxTreeDepth + 1);

  EXPECT_THAT(tree.Validate(NumericalDataspec(), AcceptLeaf),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       "Tree depth exceeds the maximum supported depth"));
}

}  // namespace
}  // namespace decision_tree
}  // namespace model
}  // namespace yggdrasil_decision_forests
