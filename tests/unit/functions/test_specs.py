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

import inspect

from bigframes.functions import specs as func_specs


def _create_sample_cloud_run_config(
    func=None,
    *,
    packages=(),
    ingress_settings="internal-only",
    cloud_run_service_account="alice-sa@test-project.iam.gserviceaccount.com",
    kms_key_name=None,
    docker_repository=None,
    vpc_connector=None,
    vpc_connector_egress_settings="private-ranges-only",
    cloud_build_service_account=None,
) -> func_specs.CloudRunFunctionConfig:
    if func is None:

        def add_one(x: int) -> int:
            return x + 1

        func = add_one
    sig = func_specs.UdfSignature.from_func(func).to_remote_function_compatible()
    return func_specs.CloudRunFunctionConfig(
        code=func_specs.CodeDef.from_func(func, packages),
        signature=sig,
        timeout_seconds=600,
        max_instance_count=None,
        vpc_connector=vpc_connector,
        vpc_connector_egress_settings=vpc_connector_egress_settings,
        memory_mib=1024,
        cpus=None,
        ingress_settings=ingress_settings,
        workers=1,
        threads=4,
        concurrency=1,
        kms_key_name=kms_key_name,
        docker_repository=docker_repository,
        cloud_build_service_account=cloud_build_service_account,
        cloud_run_service_account=cloud_run_service_account,
    )


def test_stable_hash_returns_deterministic_128bit_digest():
    config = _create_sample_cloud_run_config()

    first_digest = config.stable_hash()
    second_digest = config.stable_hash()

    assert len(first_digest) == 16
    assert len(first_digest.hex()) == 32
    assert len(config.code.stable_hash()) == 16
    assert len(config.signature.stable_hash()) == 16
    assert first_digest == second_digest


def test_cloud_run_function_config_get_name_fits_gcp_length_limit():
    config = _create_sample_cloud_run_config()
    expected_hex = config.stable_hash().hex()

    cf_name = config.get_name(session_id="sessionabcdef", unique_suffix="a1b2")

    assert len(cf_name) <= 63
    assert cf_name == f"bigframes-sessionabcdef-{expected_hex}-a1b2"


def test_remote_function_config_get_name():
    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one).to_remote_function_compatible()
    config = func_specs.RemoteFunctionConfig(
        endpoint="https://example.a.run.app",
        signature=sig,
        connection_id="conn_id",
        max_batching_rows=1000,
    )

    remote_name = config.get_name(session_id="sessionabcdef", unique_suffix="a1b2")

    assert remote_name == f"bigframes_sessionabcdef_{config.stable_hash().hex()}_a1b2"


def test_managed_function_config_get_name():
    def add_one(x: int) -> int:
        return x + 1

    sig = func_specs.UdfSignature.from_func(add_one)
    config = func_specs.ManagedFunctionConfig(
        code=func_specs.CodeDef.from_func(add_one),
        signature=sig,
        max_batching_rows=None,
        container_cpu=None,
        container_memory=None,
        bq_connection_id=None,
    )

    managed_name = config.get_name(session_id="sessionabcdef")

    assert managed_name == f"bigframes_sessionabcdef_{config.stable_hash().hex()}"


def test_code_def_stable_hash_delimits_package_requirements():
    def add_one(x: int) -> int:
        return x + 1

    code_a = func_specs.CodeDef.from_func(add_one, ["ab", "c"])
    code_b = func_specs.CodeDef.from_func(add_one, ["a", "bc"])

    hash_a = code_a.stable_hash()
    hash_b = code_b.stable_hash()

    assert hash_a != hash_b


def test_runtime_requirements_stable_hash_distinguishes_none_from_string():
    req_none = func_specs.RuntimeRequirements(container_memory=None)
    req_str = func_specs.RuntimeRequirements(container_memory="None")

    hash_none = req_none.stable_hash()
    hash_str = req_str.stable_hash()

    assert hash_none != hash_str


def test_cloud_run_config_stable_hash_distinguishes_ingress_settings():
    def add_one(x: int) -> int:
        return x + 1

    cfg_internal = _create_sample_cloud_run_config(
        add_one, ingress_settings="internal-only"
    )
    cfg_all = _create_sample_cloud_run_config(add_one, ingress_settings="all")

    hash_internal = cfg_internal.stable_hash()
    hash_all = cfg_all.stable_hash()

    assert hash_internal != hash_all


def test_cloud_run_config_stable_hash_distinguishes_service_account():
    def add_one(x: int) -> int:
        return x + 1

    cfg_sa1 = _create_sample_cloud_run_config(
        add_one, cloud_run_service_account="sa1@proj.iam"
    )
    cfg_sa2 = _create_sample_cloud_run_config(
        add_one, cloud_run_service_account="sa2@proj.iam"
    )

    hash_sa1 = cfg_sa1.stable_hash()
    hash_sa2 = cfg_sa2.stable_hash()

    assert hash_sa1 != hash_sa2


def test_udf_signature_to_sql_input_signature_quotes_reserved_keywords():
    def reserved_keyword_params(group: int, order: str) -> str:
        return f"{group}:{order}"

    sig = func_specs.UdfSignature.from_func(reserved_keyword_params)

    sql_sig = sig.to_sql_input_signature()

    assert sql_sig == "`group` INT64,`order` STRING"


def test_udf_signature_to_sql_input_signature_escapes_adversarial_parameter_name():
    adversarial_sig = func_specs.UdfSignature(
        inputs=(
            func_specs.UdfArg(
                name="x` INT64); DROP TABLE t; --",
                dtype=func_specs.DirectScalarType(int),
            ),
        ),
        output=func_specs.DirectScalarType(int),
    )

    sql_sig = adversarial_sig.to_sql_input_signature()

    assert sql_sig == r"`x\` INT64); DROP TABLE t; --` INT64"


def test_has_conflict_input_type_too_few_inputs():
    def one_arg(x: int) -> int:
        return x

    signature = inspect.signature(one_arg)

    assert func_specs._has_conflict_input_type(signature, input_types=[])


def test_has_conflict_input_type_too_many_inputs():
    def one_arg(x: int) -> int:
        return x

    signature = inspect.signature(one_arg)

    assert func_specs._has_conflict_input_type(signature, input_types=[int, str])


def test_has_conflict_input_type_type_mismatch():
    def two_args(x: int, y: str):
        return f"{x}{y}"

    signature = inspect.signature(two_args)

    assert func_specs._has_conflict_input_type(signature, input_types=[int, bool])


def test_has_conflict_input_type_matches_annotated_signature():
    def two_args(x: int, y: str):
        return f"{x}{y}"

    signature = inspect.signature(two_args)

    assert not func_specs._has_conflict_input_type(signature, input_types=[int, str])


def test_has_conflict_input_type_matches_unannotated_signature():
    def two_args(x, y):
        return f"{x}{y}"

    signature = inspect.signature(two_args)

    assert not func_specs._has_conflict_input_type(signature, input_types=[int, float])


def test_has_conflict_output_type_detects_mismatch():
    def one_arg(x: int) -> int:
        return x

    signature = inspect.signature(one_arg)

    assert func_specs._has_conflict_output_type(signature, output_type=float)


def test_has_conflict_output_type_matches_annotated_return():
    def one_arg(x: int) -> int:
        return x

    signature = inspect.signature(one_arg)

    assert not func_specs._has_conflict_output_type(signature, output_type=int)


def test_has_conflict_output_type_ignores_unannotated_return():
    def one_arg(x):
        return x

    signature = inspect.signature(one_arg)

    assert not func_specs._has_conflict_output_type(signature, output_type=int)
