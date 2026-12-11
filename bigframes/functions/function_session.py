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

from __future__ import annotations

import dataclasses
import functools
import logging
import secrets
import string
import threading
import time
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, cast

import google.api_core.exceptions
from google.cloud import bigquery, functions_v2, resourcemanager_v3

import bigframes.exceptions as bfe
import bigframes.formatting_helpers as bf_formatting
from bigframes import clients
from bigframes.functions import (
    bigquery_routine_client,
    cloud_function_client,
    constants,
    package_requirements,
    routines,
)
from bigframes.functions import specs as func_specs

if TYPE_CHECKING:
    # Avoid circular imports
    import bigframes.core.events
    from bigframes.session import anonymous_dataset


_DEFAULT_FUNCTION_MEMORY_MIB = 1024
_MAX_CLOUD_FUNCTION_CREATE_ATTEMPTS = 3
_DEFAULT_THREADS_PER_WORKER = 4

_IngressSetting = Literal["all", "internal-only", "internal-and-gclb"]
_VpcEgressSetting = Literal["all", "private-ranges-only", "unspecified"]


logger = logging.getLogger(__name__)


def gcf_location_from_bq_location(bq_location: str) -> str:
    """Get the cloud functions region that corresponds to a BQ location."""
    bq_location = bq_location.lower()

    # BigQuery has multi region but cloud functions does not.
    # Any region in the multi region that supports cloud functions should work
    # https://cloud.google.com/functions/docs/locations
    if bq_location == "us":
        return "us-central1"
    elif bq_location == "eu":
        return "europe-west1"

    return bq_location


def _validate_common_options(
    *,
    name: str | None,
    packages: Sequence[str] | None,
) -> None:
    if name is not None:
        bigquery_routine_client._validate_routine_name(name)
    if packages is not None:
        package_requirements.validate(packages)


def _resolve_callable_signature(
    func,
    input_types: type | Sequence[type] | None,
    output_type: type | None,
    *,
    remote_function_compatible: bool = False,
) -> func_specs.UdfSignature:
    """Validate that ``func`` is callable and resolve its BigFrames UDF signature."""
    if not callable(func):
        raise bf_formatting.create_exception_with_feedback_link(
            TypeError, f"func must be a callable, got {func}"
        )

    udf_sig = func_specs.UdfSignature.from_func(func, input_types, output_type)
    if remote_function_compatible:
        return udf_sig.to_remote_function_compatible()
    return udf_sig


def _warn_if_row_processor(udf_sig: func_specs.UdfSignature) -> None:
    if udf_sig.is_row_processor:
        msg = bfe.format_message("input_types=Series is in preview.")
        warnings.warn(msg, stacklevel=2, category=bfe.PreviewWarning)


def _infer_milli_cpus_from_memory(memory_mib: int) -> int:
    # observed values, not formally documented by cloud run functions
    if memory_mib < 128:
        raise ValueError("Cloud run supports at minimum 128MiB per instance")
    elif memory_mib == 128:
        return 83
    elif memory_mib <= 256:
        return 167
    elif memory_mib <= 512:
        return 333
    elif memory_mib <= 1024:
        return 583
    elif memory_mib <= 2048:
        return 1000
    elif memory_mib <= 8192:
        return 2000
    elif memory_mib <= 16384:
        return 4000
    elif memory_mib <= 32768:
        return 8000
    else:
        raise ValueError("Cloud run supports at most 32768MiB per instance")


def _build_cloud_run_function_config(
    func,
    udf_sig: func_specs.UdfSignature,
    *,
    packages: Sequence[str] | None,
    cloud_function_service_account: str,
    cloud_function_kms_key_name: str | None,
    cloud_function_docker_repository: str | None,
    cloud_function_timeout: int | None,
    cloud_function_max_instances: int | None,
    cloud_function_vpc_connector: str | None,
    cloud_function_vpc_connector_egress_settings: _VpcEgressSetting | None,
    cloud_function_memory_mib: int | None,
    cloud_function_cpus: float | None,
    cloud_function_ingress_settings: _IngressSetting,
    cloud_build_service_account: str | None,
) -> func_specs.CloudRunFunctionConfig:
    """Compute Cloud Run sizing defaults and build a ``CloudRunFunctionConfig``."""
    full_package_requirements = package_requirements.resolve(
        packages or [], udf_sig.is_row_processor
    )
    memory_mib = cloud_function_memory_mib or _DEFAULT_FUNCTION_MEMORY_MIB

    # Assumption is most bigframes functions are CPU-bound, single-threaded, and
    # many won't release the GIL; allocate one worker per CPU and allow
    # concurrent requests per worker.
    expected_milli_cpus = (
        int(cloud_function_cpus * 1000)
        if (cloud_function_cpus is not None)
        else _infer_milli_cpus_from_memory(memory_mib)
    )
    workers = -(expected_milli_cpus // -1000)  # ceil(cpus) without invoking floats
    threads = _DEFAULT_THREADS_PER_WORKER
    # Cloud Run enforces max concurrency == 1 for vCPUs < 1.
    concurrency = (workers * threads) if (expected_milli_cpus >= 1000) else 1

    return func_specs.CloudRunFunctionConfig(
        code=func_specs.CodeDef.from_func(func, full_package_requirements),
        signature=udf_sig,
        timeout_seconds=cloud_function_timeout,
        max_instance_count=cloud_function_max_instances,
        vpc_connector=cloud_function_vpc_connector,
        vpc_connector_egress_settings=cloud_function_vpc_connector_egress_settings
        or "private-ranges-only",
        memory_mib=memory_mib,
        cpus=cloud_function_cpus,
        ingress_settings=cloud_function_ingress_settings,
        workers=workers,
        threads=threads,
        concurrency=concurrency,
        kms_key_name=cloud_function_kms_key_name,
        docker_repository=cloud_function_docker_repository,
        cloud_build_service_account=cloud_build_service_account,
        cloud_run_service_account=(
            None
            if (cloud_function_service_account == "default")
            else cloud_function_service_account
        ),
    )


@dataclasses.dataclass(frozen=True)
class CloudFunctionDeployment:
    """Result of reusing or deploying a Cloud Function for a remote function."""

    name: str
    function: cloud_function_client.DeployedCloudFunction
    created: bool
    unique_suffix: str | None = None


class FunctionSession:
    """Session-scoped manager for BigFrames remote functions and managed Python UDFs."""

    def __init__(
        self,
        *,
        gcp_project_id: str,
        location: str,
        bq_client: bigquery.Client,
        bq_connection_manager: clients.BqConnectionManager,
        cloud_functions_client: functions_v2.FunctionServiceClient,
        publisher: bigframes.core.events.Publisher,
        dataset_manager: anonymous_dataset.AnonymousDatasetManager,
        default_connection: str,
        session_id: str,
        manage_connections: bool,
        cloud_resource_manager_client: resourcemanager_v3.ProjectsClient | None = None,
    ) -> None:
        self._temp_cloud_functions: set[str] = set()
        self._temp_remote_functions: set[bigquery.RoutineReference] = set()

        # Lock to synchronize the update of the session artifacts
        self._artifacts_lock = threading.Lock()

        self._deployed_routines: set[bytes] = set()
        self._deploying_routines: set[bytes] = set()

        self._bq_routine_client = bigquery_routine_client.BigQueryRoutineClient(
            bq_location=location,
            bq_client=bq_client,
            bq_connection_manager=bq_connection_manager,
            publisher=publisher,
        )
        self._cloud_function_client = cloud_function_client.CloudFunctionClient(
            gcp_project_id=gcp_project_id,
            cf_location=gcf_location_from_bq_location(location),
            cloud_functions_client=cloud_functions_client,
            cloud_resource_manager_client=cloud_resource_manager_client,
        )
        self._dataset_manager: anonymous_dataset.AnonymousDatasetManager = (
            dataset_manager
        )
        self._default_connection: str = default_connection
        self._location: str = location
        self._session_id: str = session_id
        self._manage_connections: bool = manage_connections

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def default_dataset(self) -> bigquery.DatasetReference:
        # We defer this as a property since this can actually take a query to determine
        # which dataset it is.
        return self._dataset_manager.dataset

    def _resolve_dataset_reference(
        self,
        dataset: str | None,
    ) -> bigquery.DatasetReference:
        """Resolve the dataset reference for the bigframes function."""
        return (
            bigquery.DatasetReference.from_string(
                dataset, default_project=self.default_dataset.project
            )
            if dataset
            else self.default_dataset
        )

    def _resolve_routine_reference(
        self,
        function_name: str,
        dataset: bigquery.DatasetReference | None = None,
    ) -> bigquery.RoutineReference:
        """Resolve the routine reference for a BQ routine."""
        dataset_ref = dataset if dataset else self.default_dataset
        return dataset_ref.routine(function_name)

    def _resolve_bigquery_connection_id(
        self,
        dataset_ref: bigquery.DatasetReference,
        bigquery_connection: str | None = None,
    ) -> str:
        """Resolve BigQuery connection id."""
        if not bigquery_connection:
            bigquery_connection = self._default_connection

        bigquery_connection = clients.get_canonical_bq_connection_id(
            bigquery_connection,
            default_project=dataset_ref.project,
            default_location=self._location,
        )
        # Guaranteed to be the form of <project>.<location>.<connection_id>
        (
            gcp_project_id,
            bq_connection_location,
            bq_connection_id,
        ) = bigquery_connection.split(".")
        if gcp_project_id.casefold() != dataset_ref.project.casefold():
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                "The project_id does not match BigQuery connection "
                f"gcp_project_id: {dataset_ref.project}.",
            )
        if bq_connection_location.casefold() != self._location.casefold():
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                "The location does not match BigQuery connection location: "
                f"{self._location}.",
            )
        return bq_connection_id

    def _add_temp_cloud_function(self, gcf_path: str) -> None:
        with self._artifacts_lock:
            self._temp_cloud_functions.add(gcf_path)

    def _add_temp_remote_function(
        self, bqrf_routine: bigquery.RoutineReference
    ) -> None:
        with self._artifacts_lock:
            self._temp_remote_functions.add(bqrf_routine)

    def _get_or_create_reusable_cloud_function(
        self,
        cloud_func_spec: func_specs.CloudRunFunctionConfig,
        *,
        session_id: str | None,
        is_temp: bool,
    ) -> CloudFunctionDeployment:
        """Reuse an existing matching Cloud Function or deploy a new one."""
        cf_name = cloud_func_spec.get_name(session_id=session_id)
        deployed_cf = self._cloud_function_client.find_reusable_cloud_function(
            cf_name, expected_config=cloud_func_spec
        )
        if is_temp:
            self._add_temp_cloud_function(cf_name)

        cf_created = False
        if deployed_cf is None:
            deployed_cf = self._cloud_function_client.create_cloud_function(
                cf_name, cloud_func_spec, maybe_reuse=True
            )
            cf_created = True
        else:
            logger.info(f"Cloud function {cf_name} already exists.")
        return CloudFunctionDeployment(
            name=cf_name,
            function=deployed_cf,
            created=cf_created,
        )

    def _create_unique_cloud_function(
        self,
        cloud_func_spec: func_specs.CloudRunFunctionConfig,
        *,
        session_id: str | None,
        is_temp: bool,
    ) -> CloudFunctionDeployment:
        """Deploy a fresh Cloud Function with a random suffix, retrying on collision."""
        for attempt in range(_MAX_CLOUD_FUNCTION_CREATE_ATTEMPTS):
            unique_suffix = "".join(
                secrets.choice(string.ascii_lowercase + string.digits) for _ in range(4)
            )
            cf_name = cloud_func_spec.get_name(
                session_id=session_id,
                unique_suffix=unique_suffix,
            )
            try:
                deployed_cf = self._cloud_function_client.create_cloud_function(
                    cf_name, cloud_func_spec, maybe_reuse=False
                )
            except google.api_core.exceptions.AlreadyExists:
                if attempt == _MAX_CLOUD_FUNCTION_CREATE_ATTEMPTS - 1:
                    raise
            else:
                if is_temp:
                    self._add_temp_cloud_function(cf_name)
                return CloudFunctionDeployment(
                    name=cf_name,
                    function=deployed_cf,
                    created=True,
                    unique_suffix=unique_suffix,
                )

        raise AssertionError("Unreachable: loop either returns or raises.")

    def _get_or_create_cloud_function(
        self,
        cloud_func_spec: func_specs.CloudRunFunctionConfig,
        *,
        name: str | None,
        reuse: bool,
    ) -> CloudFunctionDeployment:
        """Get an existing Cloud Function or deploy a new one."""
        # Only session-scope a temporary (unnamed) function.
        session_id = self.session_id if (name is None) else None
        is_temp = not name
        if reuse:
            return self._get_or_create_reusable_cloud_function(
                cloud_func_spec, session_id=session_id, is_temp=is_temp
            )
        return self._create_unique_cloud_function(
            cloud_func_spec, session_id=session_id, is_temp=is_temp
        )

    def _deploy_bq_remote_function(
        self,
        config: func_specs.RemoteFunctionConfig,
        *,
        name: str | None,
        dataset: bigquery.DatasetReference,
        reuse: bool,
        cf_deployment: CloudFunctionDeployment,
    ) -> func_specs.BigqueryUdf:
        remote_function_name = name or config.get_name(
            session_id=self.session_id,
            unique_suffix=cf_deployment.unique_suffix,
        )
        routine_ref = self._resolve_routine_reference(
            remote_function_name, dataset=dataset
        )
        if not name:
            self._add_temp_remote_function(routine_ref)

        self._bq_routine_client.create_bq_remote_function(
            config=config,
            routine_ref=routine_ref,
            maybe_reuse=reuse,
            try_create_connection=self._manage_connections,
            cloud_run_service=cf_deployment.function.cloud_run_service,
            cloud_function_created=cf_deployment.created,
        )
        return func_specs.BigqueryUdf(
            routine_ref=routine_ref,
            signature=config.signature,
        )

    def _deploy_managed_function(
        self,
        config: func_specs.ManagedFunctionConfig,
        name: str,
        temp: bool,
        dataset: bigquery.DatasetReference | None = None,
    ) -> func_specs.BigqueryUdf:
        routine_ref = self._resolve_routine_reference(name, dataset=dataset)
        if temp:
            self._add_temp_remote_function(routine_ref)
        self._bq_routine_client.provision_bq_managed_function(
            routine_ref=routine_ref, config=config
        )
        return func_specs.BigqueryUdf(
            routine_ref=routine_ref,
            signature=config.signature,
        )

    def _deploy_udf(
        self,
        bq_udf: func_specs.PythonUdf,
    ) -> func_specs.BigqueryUdf:
        """Deploy a UDF to BigQuery if not already deployed."""
        udf_hash = bq_udf.stable_hash()

        config = bq_udf.to_managed_function_config()
        bq_function_name = config.get_name(self.session_id)
        routine_ref = self._resolve_routine_reference(bq_function_name)
        while True:
            with self._artifacts_lock:
                if udf_hash in self._deployed_routines:
                    return func_specs.BigqueryUdf(
                        routine_ref=routine_ref,
                        signature=bq_udf.signature,
                    )

                if udf_hash not in self._deploying_routines:
                    self._deploying_routines.add(udf_hash)
                    break

            time.sleep(0.1)
        try:
            self._bq_routine_client.provision_bq_managed_function(
                routine_ref=routine_ref, config=config
            )
        except Exception:
            with self._artifacts_lock:
                self._deploying_routines.discard(udf_hash)
            raise
        self._add_temp_remote_function(routine_ref)
        with self._artifacts_lock:
            self._deploying_routines.discard(udf_hash)
            self._deployed_routines.add(udf_hash)
        return func_specs.BigqueryUdf(
            routine_ref=routine_ref,
            signature=bq_udf.signature,
        )

    def clean_up(self) -> None:
        """Delete function artifacts created in the current session."""
        with self._artifacts_lock:
            for bqrf_routine in self._temp_remote_functions:
                self._bq_routine_client.delete_routine(bqrf_routine)
            for gcf_name in self._temp_cloud_functions:
                self._cloud_function_client.delete_cloud_function(gcf_name)

            self._temp_remote_functions.clear()
            self._temp_cloud_functions.clear()

    # Inspired by @udf decorator implemented in ibis-bigquery package
    # https://github.com/ibis-project/ibis-bigquery/blob/main/ibis_bigquery/udf/__init__.py
    # which has moved as @js to the ibis package
    # https://github.com/ibis-project/ibis/blob/master/ibis/backends/bigquery/udf/__init__.py
    def remote_function(
        self,
        *,
        input_types: type | Sequence[type] | None = None,
        output_type: type | None = None,
        dataset: str | None = None,
        bigquery_connection: str | None = None,
        reuse: bool = True,
        name: str | None = None,
        packages: Sequence[str] | None = None,
        cloud_function_service_account: str,
        cloud_function_kms_key_name: str | None = None,
        cloud_function_docker_repository: str | None = None,
        max_batching_rows: int | None = None,
        cloud_function_timeout: int | None = 600,
        cloud_function_max_instances: int | None = None,
        cloud_function_vpc_connector: str | None = None,
        cloud_function_vpc_connector_egress_settings: _VpcEgressSetting | None = None,
        cloud_function_memory_mib: int | None = None,
        cloud_function_cpus: float | None = None,
        cloud_function_ingress_settings: _IngressSetting = "internal-only",
        cloud_build_service_account: str | None = None,
    ):
        """Internal implementation of :meth:`bigframes.session.Session.remote_function`."""
        # If the user forces the cloud function service argument to None, throw
        # an exception.
        if cloud_function_service_account is None:
            raise ValueError(
                'You must provide a user managed cloud_function_service_account, or "default" if you would like to let the default service account be used.'
            )

        _validate_common_options(name=name, packages=packages)

        # If any CMEK is intended then check that a docker repository is also specified.
        if (
            cloud_function_kms_key_name is not None
            and cloud_function_docker_repository is None
        ):
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                "cloud_function_docker_repository must be specified with cloud_function_kms_key_name."
                " For more details see https://cloud.google.com/functions/docs/securing/cmek#before_you_begin.",
            )

        # A VPC connector is required to specify VPC egress settings.
        if (
            cloud_function_vpc_connector_egress_settings is not None
            and cloud_function_vpc_connector is None
        ):
            raise bf_formatting.create_exception_with_feedback_link(
                ValueError,
                "cloud_function_vpc_connector must be specified before cloud_function_vpc_connector_egress_settings.",
            )

        if cloud_function_ingress_settings is None:
            cloud_function_ingress_settings = "internal-only"
            msg = bfe.format_message(
                "The `cloud_function_ingress_settings` is being set to 'internal-only' by default."
            )
            warnings.warn(msg, category=UserWarning, stacklevel=2)

        # BQ remote function must be persisted, for which we need a dataset and connection.
        # https://cloud.google.com/bigquery/docs/reference/standard-sql/remote-functions#create_a_remote_function
        dataset_ref = self._resolve_dataset_reference(dataset)
        bq_connection_id = self._resolve_bigquery_connection_id(
            dataset_ref, bigquery_connection
        )

        def wrapper(func):
            udf_sig = _resolve_callable_signature(
                func,
                input_types,
                output_type,
                remote_function_compatible=True,
            )
            cloud_func_spec = _build_cloud_run_function_config(
                func,
                udf_sig,
                packages=packages,
                cloud_function_service_account=cloud_function_service_account,
                cloud_function_kms_key_name=cloud_function_kms_key_name,
                cloud_function_docker_repository=cloud_function_docker_repository,
                cloud_function_timeout=cloud_function_timeout,
                cloud_function_max_instances=cloud_function_max_instances,
                cloud_function_vpc_connector=cloud_function_vpc_connector,
                cloud_function_vpc_connector_egress_settings=cloud_function_vpc_connector_egress_settings,
                cloud_function_memory_mib=cloud_function_memory_mib,
                cloud_function_cpus=cloud_function_cpus,
                cloud_function_ingress_settings=cloud_function_ingress_settings,
                cloud_build_service_account=cloud_build_service_account,
            )
            cf_deployment = self._get_or_create_cloud_function(
                cloud_func_spec,
                name=name,
                reuse=reuse,
            )

            remote_function_config = func_specs.RemoteFunctionConfig(
                endpoint=cf_deployment.function.uri,
                connection_id=bq_connection_id,
                max_batching_rows=max_batching_rows or 1000,
                signature=udf_sig,
                bq_metadata=udf_sig.protocol_metadata,
            )
            udf_definition = self._deploy_bq_remote_function(
                remote_function_config,
                name=name,
                dataset=dataset_ref,
                reuse=reuse,
                cf_deployment=cf_deployment,
            )
            _warn_if_row_processor(udf_sig)

            cf_full_path = (
                self._cloud_function_client.get_cloud_function_fully_qualified_name(
                    cf_deployment.name
                )
            )
            return functools.wraps(func)(
                routines.BigqueryCallableRoutine(
                    udf_definition,
                    self._bq_routine_client.bq_client,
                    cloud_function_ref=cf_full_path,
                    local_func=func,
                    is_managed=False,
                )
            )

        return wrapper

    def deploy_remote_function(
        self,
        func,
        **kwargs,
    ):
        """Internal implementation of :meth:`bigframes.session.Session.deploy_remote_function`."""
        # TODO(tswast): If we update remote_function to defer deployment, update
        # this method to deploy immediately.
        return self.remote_function(**kwargs)(func)

    def udf(
        self,
        input_types: type | Sequence[type] | None = None,
        output_type: type | None = None,
        dataset: str | None = None,
        bigquery_connection: str | None = None,
        name: str | None = None,
        packages: Sequence[str] | None = None,
        max_batching_rows: int | None = None,
        container_cpu: float | None = None,
        container_memory: str | None = None,
        *,
        _force_deploy: bool = False,
    ):
        """Internal implementation of :meth:`bigframes.session.Session.udf`."""
        warnings.warn("udf is in preview.", category=bfe.PreviewWarning, stacklevel=5)
        _validate_common_options(name=name, packages=packages)

        # BQ managed function must be persisted, for which we need a dataset.
        dataset_ref = self._resolve_dataset_reference(dataset)
        # A connection is optional for BQ managed function.
        bq_connection_id = (
            self._resolve_bigquery_connection_id(dataset_ref, bigquery_connection)
            if bigquery_connection
            else None
        )

        def wrapper(func):
            udf_sig = _resolve_callable_signature(func, input_types, output_type)
            _warn_if_row_processor(udf_sig)

            code_def = func_specs.CodeDef.from_func(func, package_requirements=packages)
            requirements = func_specs.RuntimeRequirements(
                container_cpu=container_cpu,
                container_memory=container_memory,
                bq_connection_id=bq_connection_id,
                max_batching_rows=max_batching_rows,
                packages=tuple(packages) if packages else (),
            )
            udf_definition = func_specs.PythonUdf(
                signature=udf_sig,
                code=code_def,
                requirements=requirements,
            )

            if (
                not name and not dataset and not _force_deploy
            ):  # session-owned resource - deferred deployment
                return routines.UdfRoutine(func=func, _udf_def=udf_definition)

            # Deploy immediately
            config = udf_definition.to_managed_function_config()
            function_name = name or config.get_name(self.session_id)
            rf_def = self._deploy_managed_function(
                config,
                name=function_name,
                temp=(name is None),
                dataset=dataset_ref,
            )
            return routines.BigqueryCallableRoutine(
                rf_def,
                self._bq_routine_client.bq_client,
                local_func=func,
                is_managed=True,
            )

        return wrapper

    def deploy_udf(
        self,
        func,
        **kwargs,
    ):
        """Internal implementation of :meth:`bigframes.session.Session.deploy_udf`."""
        return self.udf(_force_deploy=True, **kwargs)(func)


def clean_up_by_session_id(
    bqclient: bigquery.Client,
    gcfclient: functions_v2.FunctionServiceClient,
    dataset: bigquery.DatasetReference,
    session_id: str,
) -> None:
    """Delete remote function artifacts for an arbitrary session id.

    Useful when a previous BigQuery DataFrames session object was lost and the
    user wants to clean up its temporary resources by session id.
    """
    # First clean up the BQ remote functions and then the underlying cloud
    # functions, so that at no point we are left with a remote function that is
    # pointing to a cloud function that does not exist.
    endpoints_to_be_deleted: set[str] = set()
    match_prefix = "".join(
        [
            constants.BIGFRAMES_FUNCTION_PREFIX,
            constants.BQ_FUNCTION_NAME_SEPARATOR,
            session_id,
            constants.BQ_FUNCTION_NAME_SEPARATOR,
        ]
    )
    for routine in bqclient.list_routines(dataset):
        routine = cast(bigquery.Routine, routine)

        # Skip past routines not belonging to the given session id, or
        # non-remote-function routines.
        if (
            routine.type_ != bigquery.RoutineType.SCALAR_FUNCTION
            or not cast(str, routine.routine_id).startswith(match_prefix)
            or not routine.remote_function_options
            or not routine.remote_function_options.endpoint
        ):
            continue

        # Forgive the edge case where the BQ remote function was deleted
        # concurrently by the user.
        bqclient.delete_routine(routine, not_found_ok=True)
        endpoints_to_be_deleted.add(routine.remote_function_options.endpoint)

    # Now clean up the cloud functions.
    bq_location = bqclient.get_dataset(dataset).location
    gcf_location = gcf_location_from_bq_location(bq_location)
    parent_path = gcfclient.common_location_path(
        project=dataset.project, location=gcf_location
    )
    for gcf in gcfclient.list_functions(parent=parent_path):
        # Skip past cloud functions not attached to any BQ remote function
        # belonging to the given session id.
        if gcf.service_config.uri not in endpoints_to_be_deleted:
            continue

        # Forgive the edge case where the cloud function was deleted
        # concurrently by the user.
        try:
            gcfclient.delete_function(name=gcf.name)
        except google.api_core.exceptions.NotFound:
            pass
