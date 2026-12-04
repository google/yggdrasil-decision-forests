load("@pybind11_bazel//:build_defs.bzl", "pybind_library")
load("@ydf_cc//yggdrasil_decision_forests/utils:compile.bzl", "py_library_ydf", "py_test_ydf")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

py_library_ydf(
    name = "init",
    srcs = ["__init__.py"],
)

# Libraries
# =========

pybind_library(
    name = "gradient_boosted_trees_wrapper",
    srcs = ["gradient_boosted_trees_wrapper.cc"],
    hdrs = ["gradient_boosted_trees_wrapper.h"],
    deps = [
        "//ydf/model/decision_forest_model:decision_forest_wrapper",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@ydf_cc//yggdrasil_decision_forests/metric:metric_cc_proto",
        "@ydf_cc//yggdrasil_decision_forests/model:abstract_model",
        "@ydf_cc//yggdrasil_decision_forests/model:abstract_model_cc_proto",
        "@ydf_cc//yggdrasil_decision_forests/model/gradient_boosted_trees",
        "@ydf_cc//yggdrasil_decision_forests/model/gradient_boosted_trees:gradient_boosted_trees_cc_proto",
        "@ydf_cc//yggdrasil_decision_forests/utils:logging",
        "@ydf_cc//yggdrasil_decision_forests/utils:status_macros",
    ],
)

py_library_ydf(
    name = "gradient_boosted_trees_model",
    srcs = ["gradient_boosted_trees_model.py"],
    deps = [
        "//ydf/cc:ydf",
        "//ydf/learner:custom_loss_py",
        "//ydf/metric",
        "//ydf/model:generic_model",
        "//ydf/model/decision_forest_model",
        "@pypi_ydf//numpy",
        "@ydf_cc//yggdrasil_decision_forests/model/gradient_boosted_trees:gradient_boosted_trees_py_proto",
    ],
)

# Tests
# =====

py_test_ydf(
    name = "gradient_boosted_trees_model_test",
    srcs = ["gradient_boosted_trees_model_test.py"],
    data = [
        "//test_data",
        "@ydf_cc//yggdrasil_decision_forests/test_data",
    ],
    deps = [
        ":gradient_boosted_trees_model",
        "//ydf/dataset:dataspec",
        "//ydf/learner:custom_loss_py",
        "//ydf/learner:custom_metric_py",
        "//ydf/learner:specialized_learners",
        "//ydf/learner:tuner",
        "//ydf/model:generic_model",
        "//ydf/model:model_lib",
        "//ydf/model/tree",
        "//ydf/model/tree:condition",
        "//ydf/model/tree:node",
        "//ydf/model/tree:value",
        "//ydf/utils:test_utils",
        "@abseil-py//absl/logging",
        "@abseil-py//absl/testing:absltest",
        "@abseil-py//absl/testing:parameterized",
        "@pypi_ydf//numpy",
        "@pypi_ydf//pandas",
    ],
)
