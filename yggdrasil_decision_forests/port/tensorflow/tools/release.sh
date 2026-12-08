#!/bin/bash
# Copyright 2022 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Builds and tests the YDF-TF pip package (wheel) for release on PyPI, for the
# platform of the host (Linux x86_64 or macOS arm64).
# The built wheel is placed in the dist/ directory.
#
# Because `ydf_tf/inference.so` links only against TensorFlow's
# `libtensorflow_framework` (not `libpython`), a single `py3-none-<platform>`
# wheel is compiled once and then tested in clean virtual environments across
# all supported Python versions using the hash-pinned `requirements_lock.txt`.
#
# On Linux, the C++ toolchain (see MODULE.bazel) and the Python interpreters
# are hermetic, so the wheel is manylinux_2_27 compatible when built on any
# Linux x86_64 host (no Docker image needed).
#
# Requirements: Bazelisk (as `bazel`), binutils (`nm`, `c++filt`, `readelf`) on
# Linux, and Xcode command line tools (`otool`, `vtool`) on macOS.
#
# Usage examples:
#   # Build the wheel and test it across all supported Python versions.
#   ./tools/release.sh
#
#   # Build the wheel and test it on a subset of Python versions.
#   PYTHON_VERSIONS="3.10 3.14" ./tools/release.sh
#
#   # Test against locally built `ydf` wheels instead of PyPI.
#   YDF_LOCAL_DEPENDENCY_DIR=/path/to/ydf/dist ./tools/release.sh
#
# Options:
#  PYTHON_VERSIONS: Space-separated Python versions used to test the wheel.
#    Default: all supported versions (see MODULE.bazel).
#  BAZEL_FLAGS: Additional Bazel flags. Default: "".
#  YDF_TF_VERSION: Override TensorFlow version from version.py. Default: "".
#    Note: when testing a different TensorFlow version, update pyproject.toml
#    and run `bazel run //:requirements.update` so requirements_lock.txt matches.
#  YDF_TF_PACKAGE_NAME: Distribution name, e.g. "ydf-tf-staging".
#    Default: "ydf-tf".
#  YDF_TF_VERSION_SUFFIX: Appended to the version, e.g. ".dev20261207114415".
#  YDF_LOCAL_DEPENDENCY_DIR: Optional directory of local `ydf` wheels for tests.

set -vex

: "${PYTHON_VERSIONS:=3.10 3.11 3.12 3.13 3.14}"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

function build_wheel() {
  echo "Building YDF-TF wheel"
  # The OS-specific flags are in .bazelrc.
  bazel build ${BAZEL_FLAGS} //tools:wheel
  local wheel
  wheel="$(bazel cquery ${BAZEL_FLAGS} --output=files //tools:wheel)"
  mkdir -p dist
  install -m 644 "${wheel}" dist/
  WHEEL_PATH="$(pwd)/dist/$(basename "${wheel}")"
}

function test_wheel_py() {
  local version="$1"
  local test_script="$(pwd)/tools/wheel_test.py"
  local lock_file="$(pwd)/requirements_lock.txt"
  local venv_dir="${TMP_DIR}/venv_${version}"
  local work_dir="${TMP_DIR}/work_${version}"

  echo "Testing ${WHEEL_PATH} on Python ${version}"
  bazel run ${BAZEL_FLAGS} \
    --@rules_python//python/config_settings:python_version="${version}" \
    @rules_python//python/bin:python -- -m venv --clear "${venv_dir}"

  # Install all test dependencies strictly from the hash-pinned lock file, then
  # install the built wheel with --no-deps so pip never fetches unverified
  # packages from PyPI.
  "${venv_dir}/bin/python" -m pip install \
    --no-cache-dir --only-binary=:all: --require-hashes \
    -r "${lock_file}"

  if [[ -n "${YDF_LOCAL_DEPENDENCY_DIR:-}" ]]; then
    "${venv_dir}/bin/python" -m pip install \
      --no-cache-dir --no-index --no-deps --force-reinstall \
      --find-links "${YDF_LOCAL_DEPENDENCY_DIR}" "ydf>=0.17.0"
  fi

  "${venv_dir}/bin/python" -m pip install \
    --no-cache-dir --no-deps "${WHEEL_PATH}"

  # Run outside the source tree so Python imports `ydf_tf` from the venv.
  mkdir -p "${work_dir}"
  (
    cd "${work_dir}"
    "${venv_dir}/bin/python" "${test_script}" --wheel "${WHEEL_PATH}"
  )

  rm -rf "${venv_dir}" "${work_dir}"
}

function main() {
  build_wheel
  for version in ${PYTHON_VERSIONS}; do
    test_wheel_py "${version}"
  done
  echo "Success! Wheel available at ${WHEEL_PATH}"
}

main
