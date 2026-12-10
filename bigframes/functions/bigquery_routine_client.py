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

import logging
import re
import sys
import textwrap
from typing import TYPE_CHECKING, Any

import google.api_core.exceptions
from google.cloud import bigquery

import bigframes.formatting_helpers as bf_formatting
from bigframes import clients
from bigframes.functions import function_template as bff_template
from bigframes.functions import package_requirements
from bigframes.functions import specs as func_specs

if TYPE_CHECKING:
    # Avoid circular import
    import bigframes.core.events

logger = logging.getLogger(__name__)

# BQ managed functions (@udf) currently only support Python 3.11.
_MANAGED_FUNC_PYTHON_VERSION = "python-3.11"


def _get_python_runtime_version() -> str:
    """Return the BigQuery managed function Python runtime string (e.g., ``python-3.11``)."""
    return f"python-{sys.version_info.major}.{sys.version_info.minor}"


def _validate_routine_name(name: str) -> None:
    """Validate that the given name is a valid BigQuery routine name."""
    # Routine IDs can contain only letters (a-z, A-Z), numbers (0-9), or underscores (_)
    # must also start with a letter or underscore only
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", name):
        raise ValueError(
            "Routine ID can contain only letters (a-z, A-Z), numbers (0-9), or underscores (_)"
        )


def _format_function_options(function_options: dict[str, Any]) -> str:
    # Deferred import to avoid circular dependency with bigframes.operations
    from bigframes.core.compile.sqlglot import sql as sg_sql

    return ", ".join(
        [
            f"{key}={sg_sql.to_sql(sg_sql.literal(val))}"
            for key, val in function_options.items()
            if val is not None
        ]
    )


def _build_managed_function_options(
    config: func_specs.ManagedFunctionConfig,
) -> dict[str, Any]:
    managed_function_options: dict[str, Any] = {
        "runtime_version": _MANAGED_FUNC_PYTHON_VERSION,
        "entry_point": "bigframes_handler",
    }
    if config.max_batching_rows:
        managed_function_options["max_batching_rows"] = config.max_batching_rows
    if config.container_cpu:
        managed_function_options["container_cpu"] = config.container_cpu
    if config.container_memory:
        managed_function_options["container_memory"] = config.container_memory

    # Augment user package requirements with any internal package
    # requirements.
    packages = package_requirements.resolve(
        config.code.package_requirements or [],
        config.signature.is_row_processor,
        config.capture_references,
        ignore_package_version=True,
    )
    if packages:
        managed_function_options["packages"] = packages
    return managed_function_options


class BigQueryRoutineClient:
    """Client for provisioning and managing BigQuery routines (remote and managed UDFs)."""

    def __init__(
        self,
        bq_location: str,
        bq_client: bigquery.Client,
        bq_connection_manager: clients.BqConnectionManager,
        publisher: bigframes.core.events.Publisher,
    ):
        self._bq_location = bq_location
        self._bq_client = bq_client
        self._bq_connection_manager = bq_connection_manager
        self._publisher = publisher

    @property
    def bq_client(self) -> bigquery.Client:
        return self._bq_client

    def _create_bq_connection(
        self,
        connection_id: str,
        bq_project_id: str,
    ) -> str:
        return self._bq_connection_manager.create_bq_connection(
            bq_project_id,
            self._bq_location,
            connection_id,
        )

    def _ensure_dataset_exists(self, dataset_ref: bigquery.DatasetReference) -> None:
        # Make sure the dataset exists, i.e. if it doesn't exist, go ahead and
        # create it.
        try:
            # This check does not require bigquery.datasets.create IAM
            # permission. So, if the data set already exists, then user can work
            # without having that permission.
            self._bq_client.get_dataset(dataset_ref)
        except google.api_core.exceptions.NotFound:
            # This requires bigquery.datasets.create IAM permission.
            dataset = bigquery.Dataset(dataset_ref)
            dataset.location = self._bq_location
            self._bq_client.create_dataset(dataset, exists_ok=True)

    def _create_bq_function(self, create_function_ddl: str) -> None:
        # TODO(swast): plumb through the original, user-facing api_name.
        import bigframes.session._io.bigquery

        _, query_job = bigframes.session._io.bigquery.start_query_with_job(
            self._bq_client,
            create_function_ddl,
            job_config=bigquery.QueryJobConfig(),
            location=self._bq_location,
            project=None,
            timeout=None,
            metrics=None,
            publisher=self._publisher,
        )
        logger.info(f"Created bigframes function {query_job.ddl_target_routine}")

    def _compile_remote_function_ddl(
        self,
        routine_ref: bigquery.RoutineReference,
        config: func_specs.RemoteFunctionConfig,
    ) -> str:
        # Deferred import to avoid circular dependency with bigframes.operations
        from bigframes.core.compile.sqlglot import sql as sg_sql

        remote_function_options = {
            "endpoint": config.endpoint,
            "max_batching_rows": config.max_batching_rows,
        }
        if config.bq_metadata:
            # We are using the description field to store this structured
            # bigframes specific metadata for the lack of a better option
            remote_function_options["description"] = config.bq_metadata

        remote_function_options_str = _format_function_options(remote_function_options)
        _validate_routine_name(routine_ref.routine_id)
        bq_function_id = sg_sql.to_sql(
            sg_sql.qualified_identifier(
                routine_ref.project, routine_ref.dataset_id, routine_ref.routine_id
            )
        )
        bq_connection_id = sg_sql.to_sql(
            sg_sql.qualified_identifier(
                routine_ref.project, self._bq_location, config.connection_id
            )
        )
        return f"""
            CREATE OR REPLACE FUNCTION {bq_function_id}({config.signature.to_sql_input_signature()})
            RETURNS {config.signature.with_devirtualize().output.sql_type}
            REMOTE WITH CONNECTION {bq_connection_id}
            OPTIONS ({remote_function_options_str})"""

    def create_bq_remote_function(
        self,
        routine_ref: bigquery.RoutineReference,
        config: func_specs.RemoteFunctionConfig,
        maybe_reuse: bool,
        try_create_connection: bool,
        *,
        cloud_run_service: str | None = None,
        cloud_function_created: bool = False,
    ) -> None:
        """Create a BigQuery remote function given the artifacts of a user defined
        function and the http endpoint of a corresponding cloud function."""
        _validate_routine_name(routine_ref.routine_id)

        routine_exists = False
        if maybe_reuse:
            existing_rf_spec = self.get_remote_function_specs(routine_ref)
            if existing_rf_spec and existing_rf_spec == config:
                logger.info(f"Remote function {str(routine_ref)} already exists.")
                routine_exists = True
                if not cloud_function_created:
                    return

        if try_create_connection:
            service_account_id = self._create_bq_connection(
                config.connection_id, routine_ref.project
            )
            if cloud_run_service is not None:
                self._bq_connection_manager.ensure_cloud_run_invoker(
                    cloud_run_service=cloud_run_service,
                    service_account_id=service_account_id,
                )

        if routine_exists:
            return

        create_function_ddl = self._compile_remote_function_ddl(routine_ref, config)
        logger.info(f"Creating BQ remote function: {create_function_ddl}")

        self._ensure_dataset_exists(
            bigquery.DatasetReference(routine_ref.project, routine_ref.dataset_id)
        )
        self._create_bq_function(create_function_ddl)

    def _compile_managed_function_ddl(
        self,
        routine_ref: bigquery.RoutineReference,
        config: func_specs.ManagedFunctionConfig,
    ) -> str:
        # Deferred import to avoid circular dependency with bigframes.operations
        from bigframes.core.compile.sqlglot import sql as sg_sql

        _validate_routine_name(routine_ref.routine_id)
        bq_function_args = config.signature.to_sql_input_signature()
        bq_function_return_type = config.signature.with_devirtualize().output.sql_type
        managed_function_options_str = _format_function_options(
            _build_managed_function_options(config)
        )
        persistent_func_id = sg_sql.to_sql(
            sg_sql.qualified_identifier(
                routine_ref.project, routine_ref.dataset_id, routine_ref.routine_id
            )
        )
        with_connection_clause = (
            "WITH CONNECTION "
            + sg_sql.to_sql(
                sg_sql.qualified_identifier(
                    routine_ref.project, self._bq_location, config.bq_connection_id
                )
            )
            if config.bq_connection_id
            else ""
        )
        python_code_block = bff_template.generate_managed_function_code(
            config.code, config.signature, config.capture_references
        )
        python_code_literal = sg_sql.to_sql(sg_sql.literal(python_code_block))

        return textwrap.dedent(
            f"""
                CREATE OR REPLACE FUNCTION {persistent_func_id}({bq_function_args})
                RETURNS {bq_function_return_type}
                LANGUAGE python
                {with_connection_clause}
                OPTIONS ({managed_function_options_str})
                AS {python_code_literal}
            """
        ).strip()

    def provision_bq_managed_function(
        self,
        routine_ref: bigquery.RoutineReference,
        config: func_specs.ManagedFunctionConfig,
    ) -> None:
        """Create a BigQuery managed function."""

        # TODO(b/406283812): Expose the capability to pass down
        # capture_references=True in the public udf API.
        if config.capture_references:
            python_version = _get_python_runtime_version()
            if python_version != _MANAGED_FUNC_PYTHON_VERSION:
                raise bf_formatting.create_exception_with_feedback_link(
                    NotImplementedError,
                    f"Capturing references for udf is currently supported only in Python version {_MANAGED_FUNC_PYTHON_VERSION}, you are running {python_version}.",
                )

        create_function_ddl = self._compile_managed_function_ddl(routine_ref, config)
        self._ensure_dataset_exists(
            bigquery.DatasetReference(routine_ref.project, routine_ref.dataset_id)
        )
        self._create_bq_function(create_function_ddl)

    def get_remote_function_specs(
        self, remote_function_name: bigquery.RoutineReference
    ) -> func_specs.RemoteFunctionConfig | None:
        """Check whether a remote function already exists for the udf."""
        try:
            routine = self._bq_client.get_routine(str(remote_function_name))
            if routine.reference == remote_function_name:
                try:
                    return func_specs.RemoteFunctionConfig.from_bq_routine(routine)
                except func_specs.ReturnTypeMissingError:
                    # The remote function exists, but it's missing a return type.
                    # Something is wrong with the function, so we should replace it.
                    return None
        except google.api_core.exceptions.NotFound:
            # The dataset or routine might not exist.
            pass
        return None

    def delete_routine(self, routine_name: bigquery.RoutineReference) -> None:
        self._bq_client.delete_routine(str(routine_name), not_found_ok=True)
