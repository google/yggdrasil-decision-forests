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

#include "yggdrasil_decision_forests/serving/embed/java/java_embed.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <variant>
#include <vector>

#include "absl/container/node_hash_map.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "yggdrasil_decision_forests/model/abstract_model.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_forest_interface.h"
#include "yggdrasil_decision_forests/model/decision_tree/decision_tree.h"
#include "yggdrasil_decision_forests/model/gradient_boosted_trees/gradient_boosted_trees.h"
#include "yggdrasil_decision_forests/model/postprocessor/smoothed_pav_calibrator/smoothed_pav_calibrator.h"
#include "yggdrasil_decision_forests/model/random_forest/random_forest.h"
#include "yggdrasil_decision_forests/serving/embed/common.h"
#include "yggdrasil_decision_forests/serving/embed/embed.pb.h"
#include "yggdrasil_decision_forests/serving/embed/java/model_data_bank.h"
#include "yggdrasil_decision_forests/serving/embed/utils.h"
#include "yggdrasil_decision_forests/utils/bitmap.h"
#include "yggdrasil_decision_forests/utils/status_macros.h"

namespace yggdrasil_decision_forests::serving::embed::internal {

namespace {

absl::StatusOr<std::string> ObliqueFeatureTypeJava(const ModelDataBank& bank) {
  ASSIGN_OR_RETURN(const auto oblique_features_size,
                   bank.GetObliqueFeaturesSize());
  return JavaInteger(MaxSignedValueToNumBytes(oblique_features_size));
}

std::string GetResourceName(const proto::Options& options) {
  return absl::StrCat(options.name(), "Data.bin");
}

absl::Status AddTreeToBank(const dataset::proto::DataSpecification& dataspec,
                           const SpecializedConversion& specialized_conversion,
                           const proto::Options& options,
                           const JavaInternalOptions& internal_options,
                           const model::decision_tree::NodeWithChildren& node,
                           ModelDataBank* bank) {
  if (node.IsLeaf()) {
    const auto leaf_value = specialized_conversion.leaf_value_fn(node.node());
    if (specialized_conversion.leaf_value_spec.dims > 1) {
      ASSIGN_OR_RETURN(const auto leaf_value_size, bank->GetLeafValuesSize());
      const auto leaf_value_and_remainder = std::div(
          leaf_value_size, specialized_conversion.leaf_value_spec.dims);
      const int64_t encoded_leaf_value = leaf_value_and_remainder.quot;
      STATUS_CHECK_EQ(leaf_value_and_remainder.rem, 0);

      // Add the leaf values to the bank.
      if (std::holds_alternative<std::vector<float>>(leaf_value)) {
        const auto& typed_values = std::get<std::vector<float>>(leaf_value);
        STATUS_CHECK_EQ(typed_values.size(),
                        specialized_conversion.leaf_value_spec.dims);

        std::vector<float> leaf_values(typed_values.begin(),
                                       typed_values.end());
        RETURN_IF_ERROR(bank->AddNode(
            {.pos = 0, .val = encoded_leaf_value, .leaf_values = leaf_values}));
        return absl::OkStatus();
      } else {
        return absl::InvalidArgumentError("Unsupported leaf type");
      }
    } else {
      Int64OrFloat val;
      if (std::holds_alternative<std::vector<bool>>(leaf_value)) {
        const auto& v = std::get<std::vector<bool>>(leaf_value);
        if (v.empty()) return absl::InvalidArgumentError("Empty leaf value");
        val = static_cast<int64_t>(v.front());
      } else if (std::holds_alternative<std::vector<int32_t>>(leaf_value)) {
        const auto& v = std::get<std::vector<int32_t>>(leaf_value);
        if (v.empty()) return absl::InvalidArgumentError("Empty leaf value");
        val = static_cast<int64_t>(v.front());
      } else if (std::holds_alternative<std::vector<float>>(leaf_value)) {
        const auto& v = std::get<std::vector<float>>(leaf_value);
        if (v.empty()) return absl::InvalidArgumentError("Empty leaf value");
        val = v.front();
      } else {
        return absl::InvalidArgumentError("Unsupported leaf type.");
      }
      RETURN_IF_ERROR(bank->AddNode({.pos = 0, .val = val}));
      return absl::OkStatus();
    }
  }

  // This is the node offset between a parent node and the positive node. Note
  // that the offset to the negative node is 1 and does not need to be encoded.
  const auto delta_pos_node = node.neg_child()->NumNodes();

  // Get the dense feature index.
  const int attribute_idx = node.node().condition().attribute();
  const int feature_idx =
      internal_options.column_idx_to_feature_idx.at(attribute_idx);

  // Create a contains condition node.
  const auto categorical_contains_condition =
      [&](const std::vector<bool>& bitmap) -> absl::Status {
    // TODO: For bitmap requiring less bits than a bitmap bank index,
    // store the mask in the node directly (instead of using the bank).
    // TODO: Search if the bitmap bank already contains the current
    // bitmap. If so, use the existing bitmap segment instead.
    RETURN_IF_ERROR(
        bank->AddNode({.pos = delta_pos_node,
                       .feat = feature_idx,
                       .cat = static_cast<int64_t>(bank->categorical.size())}));
    bank->categorical.insert(bank->categorical.end(), bitmap.begin(),
                             bitmap.end());
    bank->num_conditions[static_cast<int>(
        RoutingConditionType::CONTAINS_CONDITION_BUFFER_BITMAP)]++;
    return absl::OkStatus();
  };

  // Encode all the possible condition nodes.
  switch (node.node().condition().condition().type_case()) {
    case model::decision_tree::proto::Condition::TypeCase::kHigherCondition: {
      // Condition of the type "a >= threshold".
      const auto& typed_condition =
          node.node().condition().condition().higher_condition();
      Int64OrFloat threshold = typed_condition.threshold();
      if (!internal_options.numerical_feature_is_float) {
        threshold =
            static_cast<int64_t>(std::ceil(typed_condition.threshold()));
      }
      RETURN_IF_ERROR(bank->AddNode(
          {.pos = delta_pos_node, .feat = feature_idx, .thr = threshold}));
      bank->num_conditions[static_cast<int>(
          RoutingConditionType::HIGHER_CONDITION)]++;
    } break;

    case model::decision_tree::proto::Condition::TypeCase::kContainsCondition: {
      // Condition of the type "a in Mask" where mask is represented by a list
      // of integers.
      const auto& typed_condition =
          node.node().condition().condition().contains_condition();
      std::vector<bool> bitmap(dataspec.columns(attribute_idx)
                                   .categorical()
                                   .number_of_unique_values(),
                               false);
      for (const auto item_idx : typed_condition.elements()) {
        bitmap[item_idx] = true;
      }
      RETURN_IF_ERROR(categorical_contains_condition(bitmap));
    } break;

    case model::decision_tree::proto::Condition::TypeCase::
        kContainsBitmapCondition: {
      // Condition of the type "a in Mask" where mask is represented by a
      // bitmap.
      const auto& typed_condition =
          node.node().condition().condition().contains_bitmap_condition();
      std::vector<bool> bitmap(dataspec.columns(attribute_idx)
                                   .categorical()
                                   .number_of_unique_values(),
                               false);
      for (size_t item_idx = 0; item_idx < bitmap.size(); item_idx++) {
        if (utils::bitmap::GetValueBit(typed_condition.elements_bitmap(),
                                       item_idx)) {
          bitmap[item_idx] = true;
        }
      }
      RETURN_IF_ERROR(categorical_contains_condition(bitmap));
    } break;

    case model::decision_tree::proto::Condition::TypeCase::kObliqueCondition: {
      // Sparse oblique condition.
      const auto& typed_condition =
          node.node().condition().condition().oblique_condition();
      // TODO: Compute oblique projections as integers instead of floats if
      // both the feature values and oblique weights are integers.

      const size_t num_projections = typed_condition.weights_size();
      std::vector<float> oblique_weights;
      oblique_weights.reserve(num_projections + 1);
      std::vector<size_t> oblique_features;
      oblique_features.reserve(num_projections + 1);

      // Magic values
      oblique_features.push_back(num_projections);
      oblique_weights.push_back(typed_condition.threshold());

      // Oblique weights + indexes
      for (size_t proj_idx = 0; proj_idx < num_projections; proj_idx++) {
        oblique_weights.push_back(typed_condition.weights(proj_idx));
        const int sub_feature_idx =
            internal_options.column_idx_to_feature_idx.at(
                typed_condition.attributes(proj_idx));
        oblique_features.push_back(sub_feature_idx);
      }

      ASSIGN_OR_RETURN(const int64_t oblique_features_size,
                       bank->GetObliqueFeaturesSize());

      RETURN_IF_ERROR(
          bank->AddNode({.pos = delta_pos_node,
                         .feat = ObliqueFeatureIndex(options, internal_options),
                         .obl = oblique_features_size,
                         .oblique_weights = oblique_weights,
                         .oblique_features = oblique_features}));
      bank->num_conditions[static_cast<int>(
          RoutingConditionType::OBLIQUE_CONDITION)]++;
    } break;

    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Non supported condition type: ",
                       model::decision_tree::ConditionTypeToString(
                           node.node().condition().condition().type_case())));
  }
  RETURN_IF_ERROR(AddTreeToBank(dataspec, specialized_conversion, options,
                                internal_options, *node.neg_child(), bank));
  RETURN_IF_ERROR(AddTreeToBank(dataspec, specialized_conversion, options,
                                internal_options, *node.pos_child(), bank));

  return absl::OkStatus();
}

// Returns the Java type for a given feature column.
absl::StatusOr<std::string> GetJavaFeatureType(
    const dataset::proto::Column& col,
    const JavaInternalOptions& internal_options) {
  STATUS_CHECK_GT(internal_options.feature_value_bytes, 0);
  // TODO: Add support for default values.
  // TODO: For integer numericals, use the min/max to possibly reduce the
  // required precision.
  switch (col.type()) {
    case dataset::proto::ColumnType::NUMERICAL: {
      if (internal_options.numerical_feature_is_float) {
        DCHECK_EQ(internal_options.feature_value_bytes, 4);
        return "float";
      } else {
        return JavaInteger(internal_options.feature_value_bytes);
      }
    } break;
    case dataset::proto::ColumnType::BOOLEAN:
    case dataset::proto::ColumnType::CATEGORICAL: {
      return absl::StrCat("Feature", StringToCamelCase(col.name()));
    } break;
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Non supported feature type: ",
                       dataset::proto::ColumnType_Name(col.type())));
  }
}

// Generates the struct for a single instance (i.e., an example without a
// label).
absl::StatusOr<std::string> GenInstanceStruct(
    const model::AbstractModel& model, const proto::Options& options,
    const JavaInternalOptions& internal_options,
    const internal::ModelStatistics& stats) {
  STATUS_CHECK_GT(internal_options.feature_value_bytes, 0);
  std::string content;

  std::string numerical_type;
  if (internal_options.numerical_feature_is_float) {
    DCHECK_EQ(internal_options.feature_value_bytes, 4);
    numerical_type = "float";
  } else {
    numerical_type = JavaInteger(internal_options.feature_value_bytes);
  }

  size_t num_input_features = model.input_features().size();

  bool has_numerical = false;
  bool has_categorical_or_boolean = false;
  for (const auto& input_feature : model.input_features()) {
    const auto& col = model.data_spec().columns(input_feature);
    switch (col.type()) {
      case dataset::proto::ColumnType::NUMERICAL:
        has_numerical = true;
        break;
      case dataset::proto::ColumnType::CATEGORICAL:
      case dataset::proto::ColumnType::BOOLEAN: {
        has_categorical_or_boolean = true;
        if (col.categorical().is_already_integerized()) {
          return absl::InvalidArgumentError(
              "Integerized categorical features are not yet supported for the "
              "Java export.");
        }
      } break;
      default:
        break;
    }
  }

  // Start
  for (int i = 0; i < model.num_postprocessors(); ++i) {
    if (internal_options.calibrate) {
      const auto& postprocessor = model.postprocessor(i);

      if (typeid(postprocessor) ==
          typeid(model::postprocessor::SmoothedPavCalibrator)) {
        const model::postprocessor::SmoothedPavCalibrator& sc =
            dynamic_cast<const model::postprocessor::SmoothedPavCalibrator&>(
                postprocessor);
        const auto& calibration_deltas = sc.GetDeltas();
        absl::SubstituteAndAppend(&content, R"(
private static final int N_DELTAS = $0;
private static final float INV_STEP = $1;
)",
                                  calibration_deltas.size(),     // $0
                                  calibration_deltas.size() - 1  // $1
        );
      }
    }
  }
  absl::SubstituteAndAppend(&content, R"(
private static final int NUM_FEATURES = $0;
private static final int NUM_TREES = $1;

public static class Instance {

)",
                            num_input_features,  // $0
                            stats.num_trees      // $1
  );

  if (has_numerical) {
    absl::SubstituteAndAppend(&content,
                              "  private final $0[] numericalFeatureValues;\n",
                              numerical_type);
  }
  if (has_categorical_or_boolean) {
    absl::StrAppend(
        &content, "  private final int[] categoricalOrBooleanFeatureValues;\n");
  }

  // Constructor
  absl::StrAppend(&content, "\n  public Instance(");
  std::vector<std::string> constructor_args;
  for (const auto& input_feature : model.input_features()) {
    const auto& col = model.data_spec().columns(input_feature);
    ASSIGN_OR_RETURN(const std::string feature_type,
                     internal::GetJavaFeatureType(col, internal_options));
    constructor_args.push_back(
        absl::StrCat(feature_type, " ", StringToLowerCamelCase(col.name())));
  }
  absl::StrAppend(&content, absl::StrJoin(constructor_args, ", "));
  absl::StrAppend(&content, ") {\n");

  if (has_numerical) {
    std::vector<std::string> numerical_values_names_or_sentinel;
    std::vector<std::string> numerical_values_nan_replacements;
    for (int feature_idx = 0; feature_idx < model.input_features().size();
         ++feature_idx) {
      const auto& col =
          model.data_spec().columns(model.input_features()[feature_idx]);
      if (col.type() == dataset::proto::ColumnType::NUMERICAL) {
        const auto variable_name = StringToLowerCamelCase(col.name());
        numerical_values_names_or_sentinel.push_back(variable_name);
        if (numerical_type == "float") {
          numerical_values_nan_replacements.push_back(
              absl::Substitute("    $0 = Float.isNaN($0) ? $1f : $0;",
                               variable_name, col.numerical().mean()));
        }
      } else {
        numerical_values_names_or_sentinel.push_back("0");  // Sentinel value
      }
    }
    if (!numerical_values_nan_replacements.empty()) {
      absl::StrAppend(
          &content,
          "    // NaN substitutions are required to handle missing values "
          "correctly.\n    // If no missing numerical values are used, "
          "this block can be removed.\n",
          absl::StrJoin(numerical_values_nan_replacements, "\n"), "\n\n");
    }
    absl::SubstituteAndAppend(
        &content, "    this.numericalFeatureValues = new $0[] {$1};\n",
        numerical_type,
        absl::StrJoin(numerical_values_names_or_sentinel, ", "));
  }

  if (has_categorical_or_boolean) {
    std::vector<std::string> categorical_values;
    for (int feature_idx = 0; feature_idx < model.input_features().size();
         ++feature_idx) {
      const auto& col =
          model.data_spec().columns(model.input_features()[feature_idx]);
      if (col.type() == dataset::proto::ColumnType::CATEGORICAL ||
          col.type() == dataset::proto::ColumnType::BOOLEAN) {
        categorical_values.push_back(
            absl::StrCat(StringToLowerCamelCase(col.name()), ".ordinal()"));
      } else {
        categorical_values.push_back("-1");  // Sentinel value
      }
    }
    absl::SubstituteAndAppend(
        &content,
        "    this.categoricalOrBooleanFeatureValues = new int[] {$0};\n",
        absl::StrJoin(categorical_values, ", "));
  }
  absl::StrAppend(&content, "  }\n");

  // End
  absl::StrAppend(&content, "}\n");
  return content;
}

// Generates the enum constants for the categorical string input features and
// the label.
absl::StatusOr<std::string> GenCategoricalStringDictionaries(
    const model::AbstractModel& model, const proto::Options& options,
    const JavaInternalOptions& internal_options,
    const internal::ModelStatistics& stats) {
  std::string content;

  for (const auto& dict : internal_options.categorical_dicts) {
    absl::SubstituteAndAppend(&content, R"(
public enum $0$1 {
)",
                              dict.second.is_label ? "" : "Feature",  // $0
                              dict.second.sanitized_name              // $1
    );
    // Create the enum values
    for (int item_idx = 0; item_idx < dict.second.sanitized_items.size();
         item_idx++) {
      absl::SubstituteAndAppend(&content, "  $0,\n",
                                dict.second.sanitized_items[item_idx]);
    }
    absl::StrAppend(&content, R"(};
)");

    if (dict.second.is_label && !stats.is_binary_classification() &&
        (options.classification_output() ==
             proto::ClassificationOutput::PROBABILITY ||
         options.classification_output() ==
             proto::ClassificationOutput::SCORE)) {
      absl::StrAppend(&content, R"(
/**
 * Returns the index in the prediction array corresponding to the given label.
 * @param label The label.
 * @return The index in the prediction array.
 */
// ordinal() is safe here because this code is generated and the Label enum is not expected to change.
@SuppressWarnings("EnumOrdinal")
public static int getLabelIndex(Label label) {
  return label.ordinal();
}
)");
    }

    if (options.categorical_from_string()) {
      return absl::UnimplementedError(
          "The categorical_from_string option is not yet implemented for "
          "Java.");
    }
  }
  return content;
}

}  // namespace

absl::StatusOr<absl::node_hash_map<Filename, Content>> EmbedModelJava(
    const model::AbstractModel& model, const proto::Options& options) {
  // Make sure the model is a decision forest.
  const auto* df_interface =
      dynamic_cast<const model::DecisionForestInterface*>(&model);
  if (!df_interface) {
    return absl::InvalidArgumentError(
        "The model is not a decision forest model.");
  }
  const bool has_global_imputation =
      df_interface->CheckStructure({.global_imputation_is_higher = true});
  if (!has_global_imputation) {
    return absl::InvalidArgumentError(
        "This model has been trained without global imputation. Only models "
        "trained with global imputation are supported for the Java export. "
        "Contact the YDF team for more options.");
  }

  // Check names.
  RETURN_IF_ERROR(CheckModelName(options.name(), proto::Options::kJava));
  for (const auto& column_idx : model.input_features()) {
    RETURN_IF_ERROR(
        CheckFeatureName(model.data_spec().columns(column_idx).name()));
  }

  ASSIGN_OR_RETURN(const internal::ModelStatistics stats,
                   internal::ComputeStatistics(model, *df_interface));

  ASSIGN_OR_RETURN(
      const JavaInternalOptions internal_options,
      ComputeJavaInternalOptions(model, *df_interface, stats, options));

  // Implementation specific specialization.
  internal::SpecializedConversion specialized_conversion;
  {
    const auto* model_gbt = dynamic_cast<
        const model::gradient_boosted_trees::GradientBoostedTreesModel*>(
        &model);
    const auto* model_rf =
        dynamic_cast<const model::random_forest::RandomForestModel*>(&model);
    if (model_gbt) {
      ASSIGN_OR_RETURN(specialized_conversion,
                       internal::SpecializedConversionGradientBoostedTreesJava(
                           *model_gbt, stats, internal_options, options));
    } else if (model_rf) {
      ASSIGN_OR_RETURN(specialized_conversion,
                       internal::SpecializedConversionRandomForestJava(
                           *model_rf, stats, internal_options, options));
    } else {
      return absl::InvalidArgumentError("The model type is not supported.");
    }
    RETURN_IF_ERROR(specialized_conversion.Validate(options));
  }

  // Generate the code.
  absl::node_hash_map<Filename, Content> result;
  std::string code = "";

  // Open define and namespace.
  absl::SubstituteAndAppend(&code, R"(package $0;

)",
                            options.java().package_name());

  absl::StrAppend(&code,
                  R"(import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
)");
  if (internal_options.calibrate) {
    absl::StrAppend(&code, "import java.lang.Math;\n");
  }
  if (internal_options.imports.bitset) {
    absl::StrAppend(&code, "import java.util.BitSet;\n");
  }

  absl::SubstituteAndAppend(&code, R"(
public final class $0 {
)",
                            options.name());

  std::string model_code;

  // Categorical dictionary
  ASSIGN_OR_RETURN(const auto categorical_dict,
                   GenCategoricalStringDictionaries(model, options,
                                                    internal_options, stats));
  absl::StrAppend(&model_code, categorical_dict);

  // Instance struct.
  ASSIGN_OR_RETURN(const auto instance_struct,
                   GenInstanceStruct(model, options, internal_options, stats));
  absl::StrAppend(&model_code, instance_struct, "\n");

  // Model data
  // Data stored in the nodes.
  ModelDataBank bank(internal_options, stats, specialized_conversion);

  if (options.algorithm() == proto::Algorithm::ROUTING) {
    RETURN_IF_ERROR(internal::GenRoutingModelDataJava(
        model, model.data_spec(), *df_interface, stats, specialized_conversion,
        options, internal_options, &model_code, &bank));
  } else {
    return absl::UnimplementedError(
        absl::StrCat("Unsupported algorithm for tha Java export: ",
                     proto::Algorithm_Enum_Name(options.algorithm())));
  }

  if (internal_options.calibrate) {
    absl::StrAppend(&model_code, R"(
  private static float binaryCalibrate(float p) {
    float pc = Math.max(0.0f, Math.min(p, 1.0f));

    float pos = pc * INV_STEP; // fractional grid index

    // In C++, std::modf splits a float into integer and fractional parts.
    // In Java, we can achieve this simply using casting and basic arithmetic.
    float integralPos = (float) Math.floor(pos);
    float fracPos = pos - integralPos;

    int i0 = (int) integralPos;
    int i1 = Math.min(i0 + 1, N_DELTAS - 1);

    // Linear Interpolation
    float delta = calDeltas[i0] + fracPos * (calDeltas[i1] - calDeltas[i0]);

    return Math.max(0.0f, Math.min(pc + delta, 1.0f));
  }
)");
  }

  // Predict method
  std::string predict_body;
  RETURN_IF_ERROR(
      CorePredictJava(model.data_spec(), *df_interface, specialized_conversion,
                      stats, internal_options, options, bank, &predict_body));
  STATUS_CHECK(!predict_body.empty());

  std::string predict_output_type;
  if (options.classification_output() != proto::ClassificationOutput::SCORE) {
    // The prediction type is defined by the task, and independent of the model
    // implementation.
    predict_output_type = internal_options.output_type;
  } else {
    // The prediction type is determined by the specific decision forest model
    // implementation.
    predict_output_type = specialized_conversion.accumulator_type;
  }
  STATUS_CHECK(!predict_output_type.empty());

  if (options.java().use_runtime_derived_resource_path()) {
    absl::SubstituteAndAppend(&model_code, R"(
private $0 internalPredict(Instance instance) {
)",
                              predict_output_type);
    absl::StrAppend(&model_code, predict_body);
    absl::SubstituteAndAppend(&model_code, R"(}

/**
 * Predicts the outcome for a given {@link Instance} using the loaded YDF model.
 *
 * <p>This method requires that the model has been successfully initialized by calling
 * {@link #maybeInit(InputStream)} at least once before this method is invoked. Failure to
 * initialize the model will result in an {@link IllegalStateException}.
 *
 * @param instance The input instance containing feature values for prediction.
 * @return The predicted float value from the model.
 * @throws IllegalStateException if the model has not been initialized via {@link #maybeInit(InputStream)}.
 * @throws AssertionError if an unexpected internal error occurs during the prediction process.
 */
public static $0 predict(Instance instance) {
  return getInstance().internalPredict(instance);
}
)",
                              predict_output_type);
  } else {
    absl::SubstituteAndAppend(&model_code, R"(
public static $0 predict(Instance instance) {
)",
                              predict_output_type);
    absl::StrAppend(&model_code, predict_body);
    absl::StrAppend(&model_code, "}\n");
  }

  absl::StrAppend(&code, IndentString(model_code, 2));

  // Close define and namespace.
  if (options.java().use_runtime_derived_resource_path()) {
    absl::SubstituteAndAppend(&code, R"(
  private $0() {}

  private static final $0 INSTANCE = new $0();

  public static $0 getInstance() {
    return INSTANCE;
  }

  public static void maybeInit(InputStream is) throws IOException {
    getInstance().init(is);
  }
}
)",
                              options.name());
  } else {
    absl::SubstituteAndAppend(&code, R"(

  private $0() {} // Prevent instantiation
}
)",
                              options.name());
  }

  result[absl::StrCat(options.name(), ".java")] = code;
  ASSIGN_OR_RETURN(result[GetResourceName(options)],
                   bank.SerializeData(internal_options));
  return result;
}

absl::StatusOr<JavaInternalOptions> ComputeJavaInternalOptions(
    const model::AbstractModel& model,
    const model::DecisionForestInterface& df_interface,
    const internal::ModelStatistics& stats, const proto::Options& options) {
  JavaInternalOptions internal_options;
  RETURN_IF_ERROR(ComputeBaseInternalOptionsFeature(stats, model, options,
                                                    &internal_options));
  RETURN_IF_ERROR(
      ComputeJavaInternalOptionsOutput(stats, options, &internal_options));
  RETURN_IF_ERROR(ComputeBaseInternalOptionsCategoricalDictionaries(
      model, stats, options, &internal_options));

  const bool calibrate = options.enable_calibration() &&
                         model.num_postprocessors() > 0 &&
                         stats.is_binary_classification();
  if (calibrate && options.classification_output() !=
                       proto::ClassificationOutput::PROBABILITY) {
    return absl::InvalidArgumentError(
        "Calibration is only supported for the PROBABILITY output type. "
        "Please disable calibration or change the output type.");
  }
  internal_options.calibrate = calibrate;

  return internal_options;
}

absl::Status ComputeJavaInternalOptionsOutput(
    const internal::ModelStatistics& stats, const proto::Options& options,
    JavaInternalOptions* out) {
  if (stats.has_conditions
          [model::decision_tree::proto::Condition::kContainsBitmapCondition] ||
      stats.has_conditions
          [model::decision_tree::proto::Condition::kContainsCondition]) {
    out->imports.bitset = true;
  }

  switch (stats.task) {
    case model::proto::Task::CLASSIFICATION: {
      switch (options.classification_output()) {
        case proto::ClassificationOutput::CLASS:
          out->output_type = "Label";
          break;
        case proto::ClassificationOutput::SCORE:
          // Nothing to do.
          break;
        case proto::ClassificationOutput::PROBABILITY:
          if (stats.is_binary_classification()) {
            out->output_type = "float";
          } else {
            out->output_type = "float[]";
          }
          break;
      }
    } break;
    case model::proto::Task::REGRESSION:
      if (options.integerize_output()) {
        out->output_type = SignedInteger(options.accumulator_precision_bytes());
      } else {
        out->output_type = "float";
      }
      break;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported task: ", model::proto::Task_Name(stats.task)));
  }
  return absl::OkStatus();
}

absl::StatusOr<SpecializedConversion> SpecializedConversionRandomForestJava(
    const model::random_forest::RandomForestModel& model,
    const internal::ModelStatistics& stats,
    const JavaInternalOptions& internal_options,
    const proto::Options& options) {
  SpecializedConversion spec;
  switch (stats.task) {
    case model::proto::Task::CLASSIFICATION: {
      // Leaf setter
      if (stats.is_binary_classification()) {
        if (model.winner_take_all_inference()) {
          // We accumulate the count of votes for the positive class.
          spec.accumulator_type =
              JavaInteger(MaxSignedValueToNumBytes(stats.num_trees));
          // No memory saving by using bool over int here.
          spec.leaf_value_spec = {.dtype = proto::DType::INT8, .dims = 1};
          spec.leaf_value_fn =
              [](const model::decision_tree::proto::Node& node) -> LeafValue {
            const int node_value = node.classifier().top_value();
            return std::vector<bool>{node_value == 2};
          };

          spec.routing_node = R"(
    accumulator += nodeVal[currentNodeIndex];
)";
        } else {
          // We accumulate the probability vote for the positive class.
          spec.accumulator_type = "float";
          spec.leaf_value_spec = {.dtype = proto::DType::FLOAT32, .dims = 1};
          spec.leaf_value_fn =
              [&](const model::decision_tree::proto::Node& node) -> LeafValue {
            const float node_value =
                node.classifier().distribution().counts(2) /
                (node.classifier().distribution().sum() * stats.num_trees);
            return std::vector<float>{node_value};
          };

          spec.routing_node = R"(
    accumulator += nodeVal[currentNodeIndex];
)";
        }
      } else {
        if (model.winner_take_all_inference()) {
          // We accumulate the count of votes for each class.
          spec.accumulator_type = absl::StrCat(
              JavaInteger(MaxSignedValueToNumBytes(stats.num_trees)), "[]");
          spec.accumulator_initial_value = absl::StrCat(
              "new ", JavaInteger(MaxSignedValueToNumBytes(stats.num_trees)),
              "[", stats.num_classification_classes, "]");
          spec.leaf_value_spec = {
              .dtype = UnsignedIntegerToDtype(
                  MaxUnsignedValueToNumBytes(stats.num_classification_classes)),
              .dims = 1};

          spec.leaf_value_fn =
              [&](const model::decision_tree::proto::Node& node) -> LeafValue {
            const int32_t node_value = node.classifier().top_value() - 1;
            return std::vector<int32_t>{node_value};
          };

          spec.routing_node = R"(
    accumulator[nodeVal[currentNodeIndex]]++;
)";
        } else {
          // We accumulate the probability for each class.
          spec.accumulator_type = "float[]";
          spec.accumulator_initial_value =
              absl::StrCat("new float[", stats.num_classification_classes, "]");
          spec.leaf_value_spec = {.dtype = proto::DType::FLOAT32,
                                  .dims = stats.num_classification_classes};
          spec.leaf_value_fn =
              [&](const model::decision_tree::proto::Node& node) -> LeafValue {
            std::vector<float> values;
            for (int output_idx = 0;
                 output_idx < stats.num_classification_classes; output_idx++) {
              const float node_value =
                  node.classifier().distribution().counts(output_idx + 1) /
                  (node.classifier().distribution().sum() * stats.num_trees);
              values.push_back(node_value);
            }
            return values;
          };

          spec.routing_node =
              absl::Substitute(R"(
    int offset = nodeVal[currentNodeIndex] * $0;
    for(int dim=0; dim!=$0; dim++) {
      accumulator[dim] += leafValues[offset + dim];
    }
)",
                               stats.num_classification_classes);
        }
      }
      // Return accumulator
      switch (options.classification_output()) {
        case proto::ClassificationOutput::CLASS:
          if (stats.is_binary_classification()) {
            spec.return_prediction = absl::Substitute(
                "  return Label.values()[accumulator > $0 ? 1 : 0];\n",
                stats.num_trees / 2);
          } else {
            spec.return_prediction =
                ("  int maxIndex = 0;\n"
                 "  for (int i = 1; i < accumulator.length; i++) {\n"
                 "    if (accumulator[i] > accumulator[maxIndex]) {\n"
                 "      maxIndex = i;\n"
                 "    }\n"
                 "  }\n"
                 "  return Label.values()[maxIndex];\n");
          }
          break;
        case proto::ClassificationOutput::SCORE:
          spec.return_prediction = "  return accumulator;\n";
          break;
        case proto::ClassificationOutput::PROBABILITY:
          if (model.winner_take_all_inference()) {
            if (stats.is_binary_classification()) {
              const std::string prob = absl::Substitute(
                  "(float) accumulator / $0f", stats.num_trees);
              if (internal_options.calibrate) {
                spec.return_prediction =
                    absl::Substitute("  return binaryCalibrate($0);\n", prob);
              } else {
                spec.return_prediction =
                    absl::Substitute("  return $0;\n", prob);
              }
            } else {
              spec.return_prediction = absl::Substitute(
                  R"(  float[] probas = new float[$0];
  for (int i = 0; i < $0; i++) {
    probas[i] = (float) accumulator[i] / $1f;
  }
  return probas;
)",
                  stats.num_classification_classes, stats.num_trees);
            }
          } else {
            if (stats.is_binary_classification() &&
                internal_options.calibrate) {
              spec.return_prediction =
                  "  return binaryCalibrate(accumulator);\n";
            } else {
              spec.return_prediction = "  return accumulator;\n";
            }
          }
          break;
      }
    } break;

    case model::proto::Task::REGRESSION:
      spec.accumulator_type = "float";
      spec.return_prediction = "  return accumulator;\n";
      spec.leaf_value_spec = {.dtype = proto::DType::FLOAT32, .dims = 1};

      spec.leaf_value_fn =
          [&](const model::decision_tree::proto::Node& node) -> LeafValue {
        const float node_value = node.regressor().top_value() / stats.num_trees;
        return std::vector<float>{node_value};
      };

      spec.routing_node = R"(
    accumulator += nodeVal[currentNodeIndex];
)";
      break;

    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported task: ", model::proto::Task_Name(stats.task)));
  }

  if (spec.accumulator_initial_value.empty()) {
    spec.accumulator_initial_value = "0";
  }
  return spec;
}

absl::StatusOr<internal::SpecializedConversion>
SpecializedConversionGradientBoostedTreesJava(
    const model::gradient_boosted_trees::GradientBoostedTreesModel& model,
    const internal::ModelStatistics& stats,
    const JavaInternalOptions& internal_options,
    const proto::Options& options) {
  SpecializedConversion spec;
  switch (stats.task) {
    case model::proto::Task::CLASSIFICATION: {
      // Leaf setter
      if (stats.is_binary_classification()) {
        spec.accumulator_type = "float";
        spec.leaf_value_fn =
            [&](const model::decision_tree::proto::Node& node) -> LeafValue {
          const float node_value = node.regressor().top_value();
          return std::vector<float>{node_value};
        };

        spec.routing_node = R"(
    accumulator += nodeVal[currentNodeIndex];
)";

      } else {
        spec.accumulator_type = absl::StrCat("float[]");
        spec.leaf_value_fn =
            [&](const model::decision_tree::proto::Node& node) -> LeafValue {
          const float node_value = node.regressor().top_value();
          return std::vector<float>{node_value};
        };

        spec.routing_node = absl::Substitute(R"(
    accumulator[treeIdx % $0] += nodeVal[currentNodeIndex];
)",
                                             stats.num_classification_classes);
      }
      // Return accumulator
      switch (options.classification_output()) {
        case proto::ClassificationOutput::CLASS:
          if (stats.is_binary_classification()) {
            spec.return_prediction =
                "  return Label.values()[accumulator >= 0 ? 1 : 0];\n";
          } else {
            spec.return_prediction =
                ("  int maxIndex = 0;\n"
                 "  for (int i = 1; i < accumulator.length; i++) {\n"
                 "    if (accumulator[i] > accumulator[maxIndex]) {\n"
                 "      maxIndex = i;\n"
                 "    }\n"
                 "  }\n"
                 "  return Label.values()[maxIndex];\n");
          }
          break;
        case proto::ClassificationOutput::SCORE:
          spec.return_prediction = "  return accumulator;\n";
          break;
        case proto::ClassificationOutput::PROBABILITY:
          if (stats.is_binary_classification()) {
            const std::string prob =
                R"(1.0f / (1.0f + (float) Math.exp(-accumulator)))";
            if (internal_options.calibrate) {
              spec.return_prediction = absl::Substitute(R"(  // Sigmoid
  return binaryCalibrate($0);
)",
                                                        prob);
            } else {
              spec.return_prediction = absl::Substitute(R"(  // Sigmoid
  return $0;
)",
                                                        prob);
            }
          } else {
            spec.return_prediction =
                absl::Substitute(R"(  // Softmax
  float[] probas = new float[$0];
  float maxLogit = Float.NEGATIVE_INFINITY;
  for (float val : accumulator) {
    if (val > maxLogit) {
      maxLogit = val;
    }
  }

  float sumExps = 0.0f;
  for (int i = 0; i < $0; i++) {
    probas[i] = (float) Math.exp(accumulator[i] - maxLogit);
    sumExps += probas[i];
  }

  for (int i = 0; i < $0; i++) {
    probas[i] /= sumExps;
  }
  return probas;
)",
                                 stats.num_classification_classes);
          }
          break;
      }
    } break;

    case model::proto::Task::REGRESSION:
      spec.accumulator_type = "float";
      spec.return_prediction = "  return accumulator;\n";
      spec.leaf_value_fn =
          [&](const model::decision_tree::proto::Node& node) -> LeafValue {
        const float node_value = node.regressor().top_value();
        return std::vector<float>{node_value};
      };

      spec.routing_node = R"(
    accumulator += nodeVal[currentNodeIndex];
)";
      break;

    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported task: ", model::proto::Task_Name(stats.task)));
  }

  // TODO: Integer optimization of leaf values.
  spec.leaf_value_spec = {.dtype = proto::DType::FLOAT32, .dims = 1};

  std::vector<std::string> initial_predictions_str;
  for (const float val : model.initial_predictions()) {
    initial_predictions_str.push_back(absl::StrCat(val, "f"));
  }
  spec.accumulator_initial_value = absl::StrJoin(initial_predictions_str, ", ");
  if (model.initial_predictions().size() > 1) {
    spec.accumulator_initial_value =
        absl::StrCat("{", spec.accumulator_initial_value, "}");
  }
  return spec;
}

absl::Status GenRoutingModelDataJava(
    const model::AbstractModel& model,
    const dataset::proto::DataSpecification& dataspec,
    const model::DecisionForestInterface& df_interface,
    const ModelStatistics& stats,
    const SpecializedConversion& specialized_conversion,
    const proto::Options& options, const JavaInternalOptions& internal_options,
    std::string* content, ModelDataBank* bank) {
  std::vector<int64_t> root_deltas;
  root_deltas.reserve(df_interface.num_trees());
  for (int tree_idx = 0; tree_idx < df_interface.num_trees(); tree_idx++) {
    const auto& tree = df_interface.decision_trees()[tree_idx];
    RETURN_IF_ERROR(AddTreeToBank(dataspec, specialized_conversion, options,
                                  internal_options, tree->root(), bank));
    RETURN_IF_ERROR(bank->AddRootDelta(tree->root().NumNodes()));
  }

  if (stats.has_multiple_condition_types) {
    ASSIGN_OR_RETURN(const auto condition_types,
                     GenRoutingModelDataConditionType(model, stats));
    RETURN_IF_ERROR(bank->AddConditionTypes(condition_types));
  }

  for (int i = 0; i < model.num_postprocessors(); ++i) {
    const auto& postprocessor = model.postprocessor(i);

    if (internal_options.calibrate) {
      if (typeid(postprocessor) ==
          typeid(model::postprocessor::SmoothedPavCalibrator)) {
        const model::postprocessor::SmoothedPavCalibrator& sc =
            dynamic_cast<const model::postprocessor::SmoothedPavCalibrator&>(
                postprocessor);
        const auto& calibration_deltas = sc.GetDeltas();
        RETURN_IF_ERROR(bank->AddCalDeltas(sc.GetDeltas()));
      }
    }
  }

  RETURN_IF_ERROR(bank->FinalizeJavaTypes());

  // Append the node bank Java code.
  ASSIGN_OR_RETURN(
      const std::string bank_code,
      bank->GenerateJavaCode(
          internal_options, options.name(), GetResourceName(options),
          options.java().use_runtime_derived_resource_path()));
  absl::StrAppend(content, bank_code);

  return absl::OkStatus();
}

absl::Status AddRoutingConditionsJava(
    std::vector<RoutingConditionCode> conditions, const ModelDataBank& bank,
    std::string* content) {
  // Get the number of used conditions.
  // is_condition_used[i] is true if conditions[i] is used by the model.
  std::vector<bool> is_condition_used(conditions.size(), false);
  int num_used_conditions = 0;
  for (int condition_idx = 0; condition_idx < conditions.size();
       condition_idx++) {
    const auto& condition = conditions[condition_idx];
    STATUS_CHECK_NE(condition.type, RoutingConditionType::kUndefined);
    if (bank.num_conditions[static_cast<int>(condition.type)] == 0) {
      // The model uses this condition code.
      continue;
    }
    is_condition_used[condition_idx] = true;
    num_used_conditions++;
  }
  const std::string prefix(6, ' ');

  if (num_used_conditions == 0) {
    // The model does not contain any condition.
    absl::StrAppend(
        content, prefix,
        "throw new AssertionError(\"This model has no conditions\");\n");
  }
  if (num_used_conditions == 1) {
    absl::StrAppend(content, "\n");
  }

  int num_exported_conditions = 0;
  for (int condition_idx = 0; condition_idx < conditions.size();
       condition_idx++) {
    if (!is_condition_used[condition_idx]) {
      continue;
    }
    const auto& condition = conditions[condition_idx];

    if (num_used_conditions >= 2) {
      // Select which condition to apply.
      std::string used_code = condition.used_code;
      if (used_code.empty()) {
        // Implicit condition to see if the condition should be evaluated.
        used_code = absl::Substitute("conditionTypes[featureIndex] == $0",
                                     static_cast<int>(condition.type));
      }
      if (num_exported_conditions == 0) {
        // First condition.
        absl::StrAppend(content, "\n", prefix);
      } else if (num_exported_conditions > 0) {
        // Not the first condition.
        absl::StrAppend(content, prefix, "} else ");
      }
      absl::StrAppend(content, "if (", used_code, ") {\n");
    }

    // Apply the condition.
    absl::StrAppend(content, condition.eval_code);

    num_exported_conditions++;
  }

  // Debug test to make sure at least one condition was evaluated.
  if (num_used_conditions >= 2) {
    absl::StrAppend(content, prefix, R"(} else {
        throw new AssertionError("Internal Error");
      })");
  }

  return absl::OkStatus();
}

absl::Status GenerateTreeInferenceRoutingJava(
    const dataset::proto::DataSpecification& dataspec,
    const model::DecisionForestInterface& df_interface,
    const proto::Options& options, const JavaInternalOptions& internal_options,
    const SpecializedConversion& specialized_conversion,
    const ModelStatistics& stats, const ModelDataBank& routing_bank,
    std::string* content) {
  STATUS_CHECK_GT(internal_options.node_offset_bytes, 0);
  STATUS_CHECK_GT(internal_options.tree_index_bytes, 0);
  STATUS_CHECK_GT(internal_options.feature_value_bytes, 0);
  [[maybe_unused]] const std::string node_offset_type =
      JavaInteger(internal_options.node_offset_bytes);
  const std::string tree_index_type =
      JavaInteger(internal_options.tree_index_bytes);

  std::string numerical_type;
  if (internal_options.numerical_feature_is_float) {
    numerical_type = "float";
    STATUS_CHECK_EQ(internal_options.feature_value_bytes, 4);
  } else {
    numerical_type = JavaInteger(internal_options.feature_value_bytes);
  }

  std::string categorical_type;
  if (internal_options.categorical_idx_bytes > 0) {
    categorical_type = JavaInteger(internal_options.feature_value_bytes);
  }

  const std::string feature_index_type =
      JavaInteger(internal_options.feature_index_bytes);

  // Top of the loop: For-loop on trees & while-loop on nodes.
  absl::SubstituteAndAppend(content, R"(
  int nodeIndex = 0;)");

  absl::SubstituteAndAppend(content, R"(
  for ($0 treeIdx = 0; treeIdx != NUM_TREES; treeIdx++) {
    int currentNodeIndex = nodeIndex;
    while(nodePos[currentNodeIndex] != 0) {
      boolean conditionResult;
      $1 featureIndex = nodeFeat[currentNodeIndex];)",
                            tree_index_type,    // $0
                            feature_index_type  // $1

  );
  // Condition
  // Note: emplace_back currently fails with the older GCC from the open-source
  // build.
  std::vector<RoutingConditionCode> conditions;
  if (stats.has_conditions[model::decision_tree::proto::Condition::TypeCase::
                               kObliqueCondition]) {
    ASSIGN_OR_RETURN(const auto oblique_feature_type,
                     ObliqueFeatureTypeJava(routing_bank));
    conditions.push_back(
        {RoutingConditionType::OBLIQUE_CONDITION,
         absl::Substitute("featureIndex == ($0) $1", feature_index_type,
                          ObliqueFeatureIndex(options, internal_options)),
         absl::Substitute(
             R"(        $0 num_projs = obliqueFeatures[nodeObl[currentNodeIndex]];
        float obliqueAcc = -obliqueWeights[nodeObl[currentNodeIndex]];
        for ($0 projIdx = 0; projIdx < num_projs; projIdx++){
          int off = nodeObl[currentNodeIndex] + projIdx + 1;
          $1 numericalFeature = instance.numericalFeatureValues[obliqueFeatures[off]];
          obliqueAcc += numericalFeature * obliqueWeights[off];
        }
        conditionResult = obliqueAcc >= 0;
)",
             oblique_feature_type, numerical_type)});
  }
  conditions.push_back(
      {RoutingConditionType::HIGHER_CONDITION,
       {},
       absl::Substitute(
           R"(        $0 numericalFeatureValue = instance.numericalFeatureValues[featureIndex];
        $0 threshold = nodeThr[currentNodeIndex];
        conditionResult = numericalFeatureValue >= threshold;
)",
           numerical_type)});
  conditions.push_back(
      {RoutingConditionType::CONTAINS_CONDITION_BUFFER_BITMAP,
       {},
       R"(        int categoricalFeatureValue = instance.categoricalOrBooleanFeatureValues[featureIndex];
        int bitIndex = categoricalFeatureValue + nodeCat[currentNodeIndex];
        conditionResult = categoricalBank.get(bitIndex);
)"});
  RETURN_IF_ERROR(AddRoutingConditionsJava(conditions, routing_bank, content));

  // Middle of the loop: Select the next node.
  absl::StrAppend(content, R"(
      currentNodeIndex += conditionResult ? nodePos[currentNodeIndex] + 1 : 1;
    })");

  // Add the leaf value to the accumulator.
  absl::StrAppend(content, specialized_conversion.routing_node);

  // Bottom of the loop: Go to the next tree.

  absl::StrAppend(content,
                  R"(    nodeIndex += rootDeltas[treeIdx];
  }

)");
  return absl::OkStatus();
}

absl::Status CorePredictJava(
    const dataset::proto::DataSpecification& dataspec,
    const model::DecisionForestInterface& df_interface,
    const SpecializedConversion& specialized_conversion,
    const ModelStatistics& stats, const JavaInternalOptions& internal_options,
    const proto::Options& options, const ModelDataBank& routing_bank,
    std::string* content) {
  if (options.java().use_runtime_derived_resource_path()) {
    absl::StrAppend(content, R"(
  if (!isInitialized()) {
    throw new IllegalStateException("Model is not loaded");
  }
)");
  }
  // Accumulator
  absl::SubstituteAndAppend(content, "  $0 accumulator = $1;\n",
                            specialized_conversion.accumulator_type,
                            specialized_conversion.accumulator_initial_value);

  // Accumulate leaf values
  switch (options.algorithm()) {
    case proto::Algorithm::IF_ELSE:
      // Note: The limitation on the size of Java functions makes it unlikely
      // that this will ever be implemented.
      return absl::UnimplementedError(
          "IF-Else algorithm is not implemented for Java.");
      break;
    case proto::Algorithm::ROUTING:
      RETURN_IF_ERROR(GenerateTreeInferenceRoutingJava(
          dataspec, df_interface, options, internal_options,
          specialized_conversion, stats, routing_bank, content));
      break;
    default:
      return absl::InvalidArgumentError("Unsupported algorithm.");
  }

  // Accumulator to predictions.
  absl::StrAppend(content, specialized_conversion.return_prediction);
  return absl::OkStatus();
}

}  // namespace yggdrasil_decision_forests::serving::embed::internal
