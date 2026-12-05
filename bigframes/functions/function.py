# Copyright 2023 Google LLC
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

"""Legacy global-session wrappers for BigFrames functions."""

from __future__ import annotations


def remote_function(*args, **kwargs):
    """Legacy wrapper around :func:`bigframes.pandas.remote_function`.

    Prefer :func:`bigframes.pandas.remote_function` or
    :meth:`bigframes.session.Session.remote_function`.
    """
    # Avoid circular import with top-level bigframes package.
    import bigframes

    function_session = bigframes.get_global_session()._function_session
    return function_session.remote_function(*args, **kwargs)


def udf(*args, **kwargs):
    """Legacy wrapper around :func:`bigframes.pandas.udf`.

    Prefer :func:`bigframes.pandas.udf` or
    :meth:`bigframes.session.Session.udf`.
    """
    # Avoid circular import with top-level bigframes package.
    import bigframes

    function_session = bigframes.get_global_session()._function_session
    return function_session.udf(*args, **kwargs)
