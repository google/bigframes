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

from __future__ import annotations

from typing import TYPE_CHECKING

import google.api_core.exceptions
from google.cloud import bigquery

import bigframes.formatting_helpers as bf_formatting
from bigframes.functions import routines
from bigframes.functions import specs as func_specs

if TYPE_CHECKING:
    # Avoid circular import with bigframes.session.
    from bigframes.session import Session


def _get_routine_reference(
    routine_ref_str: str, bigquery_client: bigquery.Client, session: Session
) -> bigquery.RoutineReference:
    try:
        # Handle cases "<project_id>.<dataset_name>.<routine_name>" and
        # "<dataset_name>.<routine_name>".
        return bigquery.RoutineReference.from_string(
            routine_ref_str,
            default_project=bigquery_client.project,
        )
    except ValueError:
        # Handle case of "<routine_name>".
        dataset_ref = bigquery.DatasetReference(
            bigquery_client.project, session._anonymous_dataset.dataset_id
        )
        return dataset_ref.routine(routine_ref_str)


def _try_import_routine(
    routine: bigquery.Routine,
    bq_client: bigquery.Client,
    *,
    is_row_processor: bool = False,
) -> routines.BigqueryCallableRoutine:
    bq_udf = _routine_as_udf_def(routine, is_row_processor=is_row_processor)
    is_remote = (
        hasattr(routine, "remote_function_options") and routine.remote_function_options
    )
    return routines.BigqueryCallableRoutine(bq_udf, bq_client, is_managed=not is_remote)


def _routine_as_udf_def(
    routine: bigquery.Routine, is_row_processor: bool = False
) -> func_specs.BigqueryUdf:
    try:
        return func_specs.BigqueryUdf.from_routine(
            routine, is_row_processor=is_row_processor
        )
    except func_specs.ReturnTypeMissingError:
        raise bf_formatting.create_exception_with_feedback_link(
            ValueError, "Function return type must be specified."
        )


def read_gbq_function(
    function_name: str,
    *,
    session: Session,
    is_row_processor: bool = False,
) -> routines.BigqueryCallableRoutine:
    """
    Read an existing BigQuery function and prepare it for use in future queries.
    """
    bigquery_client = session.bqclient

    routine_ref = _get_routine_reference(function_name, bigquery_client, session)

    # Find the routine and get its arguments.
    try:
        routine = bigquery_client.get_routine(routine_ref)
    except google.api_core.exceptions.NotFound:
        raise bf_formatting.create_exception_with_feedback_link(
            ValueError, f"Unknown function '{routine_ref}'."
        )

    # TODO(493293086): Deprecate is_row_processor.
    return _try_import_routine(
        routine, bigquery_client, is_row_processor=is_row_processor
    )
