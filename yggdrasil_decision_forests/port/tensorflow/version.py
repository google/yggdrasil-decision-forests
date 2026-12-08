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

"""Version of the YDF-TF pip package.

YDF-TF versions match the TensorFlow version they are compiled against.
Set `post_release` (e.g. "post1") only for rebuilds/fixes of the same
TensorFlow version.
"""

tf_version = "2.22.0"
post_release = ""
