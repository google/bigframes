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

import pytest

from bigframes import dtypes

pytest.importorskip("jinja2")

from bigquery_generator import constants, data_models, template_renderer


@pytest.mark.parametrize(
    ("yaml_type", "expected_dtype"),
    [
        # Flat named struct (like DLP_KEY_CHAIN)
        (
            "nstruct<kms_resource_name: string, wrapped_key: binary>",
            dtypes.struct_type(
                [
                    ("kms_resource_name", dtypes.STRING_DTYPE),
                    ("wrapped_key", dtypes.BYTES_DTYPE),
                ]
            ),
        ),
        # Case-insensitive and extra spaces
        (
            "NSTRUCT< a : i64 , b : fp64 >",
            dtypes.struct_type([("a", dtypes.INT_DTYPE), ("b", dtypes.FLOAT_DTYPE)]),
        ),
        # Nested struct inside a struct (recursion!)
        (
            "nstruct<box: nstruct<xmin: fp64, xmax: fp64>, label: string>",
            dtypes.struct_type(
                [
                    (
                        "box",
                        dtypes.struct_type(
                            [("xmin", dtypes.FLOAT_DTYPE), ("xmax", dtypes.FLOAT_DTYPE)]
                        ),
                    ),
                    ("label", dtypes.STRING_DTYPE),
                ]
            ),
        ),
        # List of structs (recursion!)
        (
            "list<nstruct<token: string, count: i64>>",
            dtypes.list_type(
                dtypes.struct_type(
                    [("token", dtypes.STRING_DTYPE), ("count", dtypes.INT_DTYPE)]
                )
            ),
        ),
        # Struct containing a list (recursion!)
        (
            "nstruct<tags: list<string>, score: fp64>",
            dtypes.struct_type(
                [
                    ("tags", dtypes.list_type(dtypes.STRING_DTYPE)),
                    ("score", dtypes.FLOAT_DTYPE),
                ]
            ),
        ),
        # A type name with its own comma inside
        (
            "nstruct<amount: decimal<38,9>, label: string>",
            dtypes.struct_type(
                [("amount", dtypes.NUMERIC_DTYPE), ("label", dtypes.STRING_DTYPE)]
            ),
        ),
        # List inside a list (recursion!)
        (
            "list<list<i64>>",
            dtypes.list_type(dtypes.list_type(dtypes.INT_DTYPE)),
        ),
    ],
)
def test_get_concrete_type_expr_nstruct(yaml_type: str, expected_dtype):
    expr = template_renderer._get_concrete_type_expr(yaml_type)
    actual_dtype = eval(expr, {"dtypes": dtypes})

    assert actual_dtype == expected_dtype


@pytest.mark.parametrize(
    ("bad_type", "error_match"),
    [
        ("nstruct<>", "Empty nstruct"),
        ("nstruct<missing_colon>", "Invalid nstruct field"),
        ("nstruct<: string>", "Invalid nstruct field"),
        ("nstruct<missing_type:>", "Invalid nstruct field"),
        ("nstruct<a: string,>", "Invalid nstruct field"),
        ("nstruct<a: list<i64>", "Unbalanced angle brackets"),
        ("nstruct<a: i64>>", "Unbalanced angle brackets"),
        ("nstruct<a: string>, nstruct<b: i64>", "Unbalanced angle brackets"),
        ("nstruct<a: unknown_type>", "Not a concrete type"),
    ],
)
def test_get_concrete_type_expr_nstruct_invalid(bad_type: str, error_match: str):
    with pytest.raises(ValueError, match=error_match):
        template_renderer._get_concrete_type_expr(bad_type)


def test_render_signature_def_single_nstruct_return():
    func = data_models.BQFunc(
        name="dlp_key_chain",
        description="test",
        series_accessor_arg=None,
        impls=(
            data_models.BQFuncImpl(
                args=(
                    data_models.BQFuncArg("kms_resource_name", "string", False, False),
                    data_models.BQFuncArg("wrapped_key", "binary", False, False),
                ),
                return_type="nstruct<kms_resource_name: string, wrapped_key: binary>",
            ),
        ),
    )
    expected_dtype = dtypes.struct_type(
        [
            ("kms_resource_name", dtypes.STRING_DTYPE),
            ("wrapped_key", dtypes.BYTES_DTYPE),
        ]
    )

    sig_expr, sig_def = template_renderer.render_signature_def(func)
    fn = eval(sig_expr, {"dtypes": dtypes})
    actual_dtype = fn()

    assert sig_def is None
    assert actual_dtype == expected_dtype


@pytest.fixture
def multi_overload_nstruct_sig_fn():
    func = data_models.BQFunc(
        name="demo_multi",
        description="test",
        series_accessor_arg=None,
        impls=(
            data_models.BQFuncImpl(
                args=(data_models.BQFuncArg("x", "nstruct<a: string>", False, False),),
                return_type="nstruct<a: string, b: i64>",
            ),
            data_models.BQFuncImpl(
                args=(
                    data_models.BQFuncArg(
                        "x", "list<nstruct<a: string>>", False, False
                    ),
                ),
                return_type="list<nstruct<a: string>>",
            ),
        ),
    )

    sig_name, sig_def = template_renderer.render_signature_def(func)
    assert sig_def is not None

    namespace: dict[str, object] = {"dtypes": dtypes}
    exec(sig_def, namespace)
    sig_fn = namespace[sig_name]
    assert callable(sig_fn)

    return sig_fn


@pytest.mark.parametrize(
    ("input_dtype", "expected_dtype"),
    [
        (
            dtypes.struct_type([("a", dtypes.STRING_DTYPE)]),
            dtypes.struct_type([("a", dtypes.STRING_DTYPE), ("b", dtypes.INT_DTYPE)]),
        ),
        (
            dtypes.list_type(dtypes.struct_type([("a", dtypes.STRING_DTYPE)])),
            dtypes.list_type(dtypes.struct_type([("a", dtypes.STRING_DTYPE)])),
        ),
    ],
    ids=["nstruct", "list_of_nstruct"],
)
def test_render_signature_def_multi_overload_with_nstruct(
    multi_overload_nstruct_sig_fn, input_dtype, expected_dtype
):
    actual_dtype = multi_overload_nstruct_sig_fn(input_dtype)

    assert actual_dtype == expected_dtype


def test_render_signature_def_multi_overload_with_nstruct_type_error(
    multi_overload_nstruct_sig_fn,
):
    with pytest.raises(TypeError):
        multi_overload_nstruct_sig_fn(dtypes.INT_DTYPE)


def test_render_signature_def_upper_case_list_arg():
    func = data_models.BQFunc(
        name="demo_upper",
        description="test",
        series_accessor_arg=None,
        impls=(
            data_models.BQFuncImpl(
                args=(data_models.BQFuncArg("x", "LIST<string>", False, False),),
                return_type="string",
            ),
            data_models.BQFuncImpl(
                args=(data_models.BQFuncArg("x", "i64", False, False),),
                return_type="i64",
            ),
        ),
    )
    sig_name, sig_def = template_renderer.render_signature_def(func)
    namespace: dict[str, object] = {"dtypes": dtypes}
    exec(sig_def, namespace)
    sig_fn = namespace[sig_name]

    actual_dtype = sig_fn(dtypes.list_type(dtypes.STRING_DTYPE))

    assert actual_dtype == dtypes.STRING_DTYPE


@pytest.mark.parametrize(
    ("types", "expected"),
    [
        (frozenset(), "Literal[sentinels.Sentinel.ARGUMENT_DEFAULT]"),
        (frozenset({"string"}), "Literal[sentinels.Sentinel.ARGUMENT_DEFAULT] | str"),
        (
            frozenset({"string", "binary"}),
            "Literal[sentinels.Sentinel.ARGUMENT_DEFAULT] | bytes | str",
        ),
        (
            frozenset({"i64", "int64"}),
            "Literal[sentinels.Sentinel.ARGUMENT_DEFAULT] | int",
        ),
    ],
)
def test_func_arg_type_hint_uses_pipe_union(types: frozenset[str], expected: str):
    arg = data_models.BigFramesFuncArg(
        name="x", types=types, optional=True, keyword_only=False
    )
    assert arg.type_hint == expected


def test_render_uses_pep604_type_hints():
    module = data_models.BQModule(
        yaml_file=constants.DATA_DIR / "global_namespace" / "demo.yaml",
        functions=(
            data_models.BQFunc(
                name="demo",
                description="test",
                series_accessor_arg="x",
                impls=(
                    data_models.BQFuncImpl(
                        args=(
                            data_models.BQFuncArg("x", "string", False, False),
                            data_models.BQFuncArg("y", "string", True, False),
                        ),
                        return_type="string",
                    ),
                    data_models.BQFuncImpl(
                        args=(
                            data_models.BQFuncArg("x", "string", False, False),
                            data_models.BQFuncArg("y", "binary", True, False),
                        ),
                        return_type="string",
                    ),
                ),
            ),
        ),
    )

    op_content = template_renderer.render_operation(module)
    core_content, pandas_content, bigframes_content = template_renderer.render_accessor(
        [module]
    )

    for content in (op_content, core_content, pandas_content, bigframes_content):
        assert "Optional" not in content
        assert "Union" not in content

    assert (
        "y: series.Series | bigframes.core.col.Expression | "
        "Literal[sentinels.Sentinel.ARGUMENT_DEFAULT] | bytes | str = "
        "sentinels.Sentinel.ARGUMENT_DEFAULT,"
    ) in op_content
    assert ") -> series.Series | bigframes.core.col.Expression:" in op_content
    assert (
        "y: series.Series | col.Expression | "
        "Literal[sentinels.Sentinel.ARGUMENT_DEFAULT] | bytes | str = "
        "sentinels.Sentinel.ARGUMENT_DEFAULT,"
    ) in core_content
    assert "session: session.Session | None = None," in core_content
    assert "self, session: session.Session | None = None" in pandas_content
    assert "self, session: session.Session | None = None" in bigframes_content
