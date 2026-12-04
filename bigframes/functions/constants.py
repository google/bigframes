# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared internal constants for the bigframes.functions package."""

# Protocol version 4 is available in Python 3.4 and above.
# https://docs.python.org/3/library/pickle.html#data-stream-format
PICKLE_PROTOCOL_VERSION = 4

# Naming convention for generated function artifacts.
BIGFRAMES_FUNCTION_PREFIX = "bigframes"
BQ_FUNCTION_NAME_SEPARATOR = "_"
GCF_FUNCTION_NAME_SEPARATOR = "-"
