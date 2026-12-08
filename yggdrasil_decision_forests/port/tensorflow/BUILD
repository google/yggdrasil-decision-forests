load("@rules_python//python/uv:lock.bzl", "lock")

package(
    default_visibility = ["//visibility:public"],
    licenses = ["notice"],
)

exports_files([
    "README.md",
    "version.py",
])

# Universal hash-pinned lock file of the test dependencies across all
# supported Python versions and platforms (used by tools/release.sh).
#
# Update with:
#   bazel run //:requirements.update
lock(
    name = "requirements",
    srcs = ["pyproject.toml"],
    out = "requirements_lock.txt",
    args = [
        "--universal",
        # The oldest supported Python version (see MODULE.bazel).
        "--python-version=3.10",
    ],
)
