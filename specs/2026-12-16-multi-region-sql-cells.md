# Multi-Region Support for Colab SQL Cells (`bpd._read_gbq_colab`)

*   **Author:** Tim Swena
*   **Status:** In Progress
*   **Date:** 2026-12-16
*   **Last Updated:** 2026-12-18

--------------------------------------------------------------------------------

## Overview

Colab SQL Cells execute queries through BigQuery DataFrames (`bigframes`) via `bigframes.pandas._read_gbq_colab` (also used by BigFrames' `%%bqsql` notebook magic). Today, BigFrames pins its single global `Session` to one BigQuery location on the first query in a notebook. Once that global session starts in `US`, any subsequent Colab SQL Cell that creates or queries resources in another region fails with a location mismatch error.

This design removes the single-region restriction for Colab SQL Cells while keeping general Python BigFrames APIs single-region. It enables non-US users—specifically users running planned launch sample notebooks and Google Cloud Express Mode free-tier projects (b/595513975)—to query `US` public datasets and then create or query datasets in their own regional locations within the same notebook, without restarting the runtime or invalidating earlier DataFrames.

## The Problem

In BigQuery DataFrames, the `bigframes.pandas` (`bpd`) module manages one global `Session` bound to a single BigQuery location. When a user runs a first query without an explicit `bpd.options.bigquery.location`, BigFrames auto-detects the location of the referenced table or query and writes it into `bpd.options.bigquery.location` before creating the global session.

This creates a direct failure mode in consumer Colab and planned launch sample notebooks (b/595513975):

1. A user runs a launch sample notebook cell or Data Explorer snippet against `bigquery-public-data` (hosted in `US`). BigFrames auto-detects `US`, writes `"US"` into `bpd.options.bigquery.location`, and locks the global session to `US`.
2. In the same notebook, a non-US user—or a Google Cloud Express Mode free-tier user whose project enforces a `gcp.resourceLocations` org policy limiting dataset creation to `us-west3`, `europe-west1`, or `asia-southeast3`—runs a Colab SQL Cell targeting their own region:

```sql
CREATE SCHEMA IF NOT EXISTS my_dataset
OPTIONS (location = 'us-west3', default_table_expiration_days = 7);
```

3. Both the editor's dry-run cost estimation (`dry_run=True`) and execution (`dry_run=False`) delegate to the `US`-pinned global session and fail with a location mismatch error.

Users can work around this today only by resetting BigFrames in a Python cell (`bpd.close_session(); bpd.options.bigquery.location = None`) or restarting the Colab runtime. That workaround is non-obvious inside a SQL Cell workflow and invalidates every BigFrames DataFrame created in earlier cells.

**Proposed direction:** Run Colab SQL Cells without locking to the global session's location (for both `dry_run=True` and `dry_run=False`) unless the user explicitly pinned a region or referenced an existing BigFrames `DataFrame`. Attach each query's result to an internal `Session` matching the region where BigQuery actually ran the query, and use an upfront dry run to detect the region only when a query needs regional staging first (such as uploading an embedded `pandas.DataFrame` or using `allow_large_results=True`). To keep code reviews small, the work lands in incremental phases: a minimal per-location session pool for SQL Cells first (Phase 0–1, with one mandatory dry-run index bug fix), followed by multi-cell workflow cleanup (Phase 2) and independent latency/cleanup fixes (Phase 3).

## Goals

*   **Multi-region Colab SQL Cell execution:** Allow unanchored `bpd._read_gbq_colab` calls (both `dry_run=True` and `dry_run=False`, including `%%bqsql`) to execute queries and single-statement regional DDL (such as `CREATE SCHEMA ... OPTIONS(location='us-west3')`) across multiple BigQuery regions in one notebook without resetting or invalidating DataFrames from other regions.
*   **Zero extra RPC latency on common SQL Cells:** Preserve single-RPC execution (`jobs.query` with optional job creation) for unanchored SQL Cells that do not embed a `pandas.DataFrame` and do not enable `allow_large_results=True`.
*   **Consistent same-region joinability & global session reuse:** Attach every SQL Cell output—whether small results returned inline in the `jobs.query` response (`ReadLocalNode`), DDL/DML job statistics (`ReadLocalNode`), or larger results written to a destination table (`ReadTableNode`)—to the session for the query's actual execution region (`rows.location` / `query_job.location`), so two cells querying the same region can always be joined regardless of result size. Leave the primary global session unset when unanchored SQL Cells run first; when a Python API later initializes the global session, reuse an existing regional session if one already exists for the detected location so same-region SQL Cell and Python DataFrames share one session.
*   **Multi-region `pandas.DataFrame` interpolation:** Keep embedded `pandas.DataFrame` variables (`{pd_df}` in `pyformat_args`), including DataFrames larger than 5 KB and DataFrames with named indexes or MultiIndexes, joinable with BigQuery tables in any region.
*   **Strict enforcement of explicit anchors:** Track user-explicit `bpd.options.bigquery.location` separately from auto-detected location so explicit regional settings (`location`, `use_regional_endpoints`, and interpolated `{bf_df}` variables) always pin execution to their configured region or session.
*   **Preserved observability, options, and lifecycle contracts:**
    *   Enforce uniform credentials and billing project across all SQL Cells in a notebook by setting `_session_started = True` once any primary or auxiliary session starts, until `bpd.close_session()` / `bpd.reset_session()`.
    *   Preserve `bigframes.execution_history()` (chronologically ordered across primary, auxiliary, Polars, and jobless executions without eagerly booting `_global_session`), `callback` progress/job events, hybrid Polars execution, `maximum_bytes_billed`, `extra_query_labels`, and `allow_large_results=True`.
    *   Clean up both primary and auxiliary regional sessions in one `bpd.close_session()` / `bpd.reset_session()` call across both global and thread-local `option_context` scopes.
*   **Incremental, reviewable rollout:** Keep each PR small (~40–200 LoC) by delivering a minimal SQL-Cell-only `dict[str, Session]` pool first (Phase 0–1), then cleaning up multi-cell workflow friction (Phase 2) and pre-existing efficiency/resource bugs (Phase 3) in independent follow-up PRs.

## Non-Goals

*   **Multi-region Python BigFrames APIs:** General Python entry points (`bpd.read_gbq`, `bpd.read_gbq_table`, `bpd.read_pandas`, and Colab Data Explorer Python snippets) remain single-region on the primary global session. Python users who need multiple regions in one notebook can instantiate explicit `bigframes.Session` objects, whereas SQL Cell users have no per-cell session parameter.
*   **Cross-region joins of any kind:** Combining data from two different BigQuery regions—whether via BigQuery SQL joins, Python `DataFrame.merge()`, or interpolating a `{bf_df}` from one region into a SQL Cell querying another region—is out of scope, even when one result is small enough to fit in local memory. Users who want to combine small results across regions can convert explicitly via `.to_pandas()`.
*   **Mixing credentials or billing projects across SQL Cells:** SQL Cells in a notebook share one credential and billing-project configuration until `bpd.close_session()` / `bpd.reset_session()`. Mixing credentials or projects requires explicit Python `bigframes.Session` instances.
*   **Multi-statement `CREATE SCHEMA` routing without `SET @@location`:** Working around BigQuery Router's limitation where multi-statement scripts containing `CREATE SCHEMA ... OPTIONS(location=...)` fall back to the default location unless `SET @@location = '...'` is specified is out of scope.

## Open Questions

None. All open design questions have been resolved and folded into the architecture and rollout plan (including enabling multi-region SQL Cell routing by default with no release gate, validated via notebook tests prior to release).

## Critical User Journeys (CUJs)

### CUJ 1: Non-US or Google Cloud Express Mode User Explores a `US` Sample Table, Then Works in Their Regional Dataset (b/595513975)

*   **Given**: A Colab notebook in a project where `bigquery-public-data` is in `US` and dataset creation is restricted to `us-west3` (or `europe-west1`). `bpd.options.bigquery.location` has not been explicitly set by the user. Cell 1 runs a launch sample query or Data Explorer snippet reading a `bigquery-public-data` table (`US`), starting the primary global session in `US` (auto-detected) and producing `df_us`.
*   **When**: The user runs Cell 2 (a SQL Cell) executing `CREATE SCHEMA IF NOT EXISTS my_dataset OPTIONS (location = 'us-west3', default_table_expiration_days = 7);`, then Cell 3 creating/querying `my_dataset.orders` in `us-west3` (with Colab running `dry_run=True` validation before `dry_run=False` execution).
*   **Then**: Both `dry_run=True` and `dry_run=False` succeed in `us-west3`; Cell 2 returns a 1-row job-stats DataFrame bound to the `us-west3` session; Cell 3 returns `df_west` bound to the `us-west3` session; and `df_us` from Cell 1 remains valid and usable in `US`.

### CUJ 2: Same-Region Consistency Across Inline and Spilled SQL Cell Results

*   **Given**: A notebook whose primary global session was auto-started in `US`.
*   **When**: SQL Cell A queries a `us-west3` table returning 50 rows (completes via jobless inline `jobs.query` as a `ReadLocalNode`, assigned to `df_small`), and SQL Cell B queries a `us-west3` table returning 500,000 rows (spills to a destination table as a `ReadTableNode`, assigned to `df_large`). The user then combines them via `df_small.merge(df_large, on="id")` in Python or references `{df_small}` in SQL Cell C joining `us-west3` tables.
*   **Then**: Both `df_small` and `df_large` share the same `us-west3` session (resolved from `rows.location` and `query_job.location`), so both the Python merge and SQL Cell C succeed regardless of whether results stayed inline or spilled.

### CUJ 3: Interpolating `pandas.DataFrame` and BigFrames `DataFrame` in Multi-Region SQL Cells

*   **Given**: A notebook with primary global session auto-started in `US`, a local `pandas.DataFrame` `pd_lookup` (either small `<= 5 KB` or large `> 5 KB`, optionally with a named index), and a BigFrames DataFrame `df_west` bound to the `us-west3` session.
*   **When**:
    1. A SQL Cell runs `SELECT * FROM my_west_ds.events JOIN {pd_lookup} USING (id)` (both `dry_run=True` and `dry_run=False`).
    2. A SQL Cell runs `SELECT * FROM {df_west} WHERE amount > 100`.
    3. A SQL Cell attempts to join `{df_us}` (`US` session) and `{df_west}` (`us-west3` session).
*   **Then**:
    1. BigFrames detects the target region (`us-west3`) via locationless dry-run, uploads/stages `{pd_lookup}` in the `us-west3` session (preserving named indexes), and executes the join in `us-west3`.
    2. The query anchors to `df_west._session` (`us-west3`) without creating a new session or running a discovery dry-run.
    3. BigFrames fails fast before creating any temporary views, raising a clear error naming the conflicting variables and their BigQuery locations (`US` vs. `us-west3`).

### CUJ 4: Respecting Explicit Regional Anchors and Uniform Notebook Credentials

*   **Given**: Either (a) a user explicitly sets `bpd.options.bigquery.location = "EU"` (or `use_regional_endpoints = True`) before running SQL Cells, or (b) an unanchored SQL Cell has already started a regional session in `us-west3`.
*   **When**:
    1. In case (a), a SQL Cell queries a `US` table (`bigquery-public-data`).
    2. In case (b), a subsequent Python cell attempts to mutate `bpd.options.bigquery.project` or `bpd.options.bigquery.credentials` without calling `bpd.close_session()`.
*   **Then**:
    1. BigFrames respects the explicit `EU` anchor and executes against `EU` (failing with BigQuery's location error rather than silently routing to `US`).
    2. BigFrames rejects the mutation with the standard session-started `ValueError`, preventing mixed billing projects or credentials across SQL Cells until the user calls `bpd.close_session()`.

### CUJ 5: Unified Execution History, Telemetry, and Cleanup Across Regions

*   **Given**: A notebook has executed SQL Cells in both `US` and `us-west3` (producing a mix of jobless inline queries, job-backed queries, DDL jobs, and local Polars operations), with Colab attaching a progress `callback` and `compute.extra_query_labels`.
*   **When**: The user inspects `bigframes.execution_history()` (including `all_cells=False` and HTML display) and later calls `bpd.close_session()`.
*   **Then**:
    *   Colab's `callback` received execution events and BigQuery jobs carried `extra_query_labels` for every region.
    *   `bigframes.execution_history()` displays all executions across both regions in chronological execution order (including Polars and jobless queries, showing location and `query_id` fallback).
    *   `bpd.close_session()` tears down both the primary and auxiliary regional sessions, deletes their temporary resources, stops background executors/threads without aborting on single-session errors, and resets `_session_started = False`.

### CUJ 6: SQL Cell Runs Before Global Session Starts (Lazy Global Session Reuse)

*   **Given**: A fresh notebook with no started global session in a project whose BigQuery default location is `EU`.
*   **When**:
    1. Case A: Cell 1 (SQL Cell) queries an `EU` table (`df_eu_sql`), and Cell 2 (Python) calls `bpd.read_pandas(local_df)` (`df_pd`) followed by `df_eu_sql.merge(df_pd, on="id")`.
    2. Case B: Cell 1 (SQL Cell) runs a launch sample query on `bigquery-public-data` (`US`), and Cell 2 (Python) calls `bpd.read_pandas(local_df)` (`df_pd`).
*   **Then**:
    1. In Case A, Cell 1 creates an `EU` regional session without initializing `_global_session`. When Cell 2 initializes `_global_session`, it detects `EU`, reuses the existing `EU` regional session, and `df_eu_sql.merge(df_pd, on="id")` succeeds.
    2. In Case B, Cell 1 creates a `US` regional session without initializing `_global_session`. When Cell 2 initializes `_global_session`, it detects the project default (`EU`) and creates `_global_session` in `EU` rather than binding Python cells to `US`.

## Technical Plan (Architecture)

### Terminology

*   **BigFrames Session (`bigframes.Session`):** Client-side Python object bound to one project, credentials, and BigQuery location, owning temporary table lifecycle, `ExecutionMetrics`, and `Publisher`. Distinct from BigQuery server-side sessions (`create_session=True`).
*   **Primary (Global) Session:** The session returned by `bpd.get_global_session()`, used by Python BigFrames APIs (`bpd.read_gbq`, `bpd.read_pandas`, etc.).
*   **Auxiliary Regional Session:** An internal `bigframes.Session` created on demand for a BigQuery region queried by a Colab SQL Cell. Unified with the Primary Session whenever both target the same canonical location (`location.casefold()`), and closed together by `bpd.close_session()`.
*   **Unbound Query Execution:** Executing a query through a cached `bigquery.Client` initialized with `location=None` (so BigQuery routes the query from referenced tables or single-statement `CREATE SCHEMA ... OPTIONS(location=...)`), then resolving the owning BigFrames `Session` from the response's actual execution location (`rows.location` or `query_job.location`).
*   **Jobless `jobs.query`:** Calling `jobs.query` with `jobCreationMode=JOB_CREATION_OPTIONAL` via `bq_client._query_and_wait_bigframes`. For small, fast `SELECT` queries, BigQuery returns rows inline without creating a persistent Job (`rows.job_id is None`, `rows.query_id` and top-level `rows.location` populated). DDL, DML, scripts, and large `SELECT` results always create a BigQuery Job (`rows.job_id is not None`).
*   **Anchored vs. Unanchored SQL Cell:** A SQL Cell is **anchored** if its execution location or session is fixed prior to execution by (1) user-explicit `bpd.options.bigquery.location`, (2) `bpd.options.bigquery.use_regional_endpoints = True`, or (3) one or more interpolated BigFrames `DataFrame` variables (`{bf_df}`). Otherwise it is **unanchored**.

---

### High-Level Execution Flow

```mermaid
flowchart TD
    Entry["bpd._read_gbq_colab(query, pyformat_args, dry_run, callback)"] --> Inspect["pyformat.inspect_template_inputs (parse template fields)"]
    Inspect --> Validate{"Conflict check: multi-session bf_df OR explicit location != bf_df location?"}
    Validate -- "Yes" --> Err["Raise ValueError before creating temp views"]
    Validate -- "No" --> AnchorCheck{"Anchored?"}

    AnchorCheck -- "Yes: bf_df" --> BfSess["Delegate to bf_df._session._read_gbq_colab"]
    AnchorCheck -- "Yes: explicit location / REP" --> LocSess["get_session_for_location(explicit_loc)._read_gbq_colab"]

    AnchorCheck -- "No (Unanchored)" --> DryCheck{"dry_run=True?"}
    DryCheck -- "Yes" --> UnboundDry["pyformat(session=None, dry_run=True) -> cached locationless bqclient dry run -> pandas.Series"]

    DryCheck -- "No" --> StageCheck{"has_pd_df OR allow_large_results?"}
    StageCheck -- "Yes" --> Probe["Locationless dry run -> discover dry_run_job.location"]
    Probe --> ProbeSess["get_session_for_location(loc)._read_gbq_colab (reuse dry_run_job if allow_large_results)"]

    StageCheck -- "No (Common 1-RPC Fast Path)" --> Format["pyformat(session=None, dry_run=False)"]
    Format --> Kernel["Shared Stateless Query Kernel on cached locationless bqclient (jobs.query)"]
    Kernel --> Outcome{"Result kind?"}
    Outcome -- "Jobless inline SELECT (rows.job_id is None)" --> OutLocal["session = get_session_for_location(rows.location) -> record metrics -> ReadLocalNode DF"]
    Outcome -- "Job-backed DDL/DML/no results" --> OutStats["get_job() -> session = get_session_for_location(job.location) -> record job metrics -> stats ReadLocalNode DF"]
    Outcome -- "Job-backed table SELECT/SCRIPT" --> OutTable["get_job() -> session = get_session_for_location(job.location) -> record job metrics -> session._loader.read_gbq_table (ReadTableNode DF)"]
```

---

### Component Architecture

#### 1. Explicit vs. Auto-Detected Location Provenance (`bigframes/_config/bigquery_options.py`)

Today, `_set_default_session_location_if_possible_deferred_query` in [api.py](../bigframes/pandas/io/api.py#L717-L732) writes auto-detected locations through the public `options.bigquery.location` setter, erasing the distinction between user-explicit pinning and auto-detection (which breaks Google Cloud Express Mode notebooks right after Data Explorer queries `bigquery-public-data`).

*   Store location and provenance atomically on `BigQueryOptions` via a frozen `_LocationState(value, is_explicit)` dataclass guarded by a module-level `_LOCATION_LOCK` (keeping `BigQueryOptions` `deepcopy`-able) and expose `_location_is_explicit` as a read-only property (rejecting `(None, True)`).
*   Add an internal `_set_auto_location(value: str | None)` method that normalizes `value` via `_normalize_location(value)` (stripping whitespace and normalizing casing without emitting `UnknownLocationWarning` on server-returned/new regions) and atomically writes `_LocationState(normalized, is_explicit=False)` only when the normalized value is non-empty and the option is unset (`None`), not explicit, and not started (no-op otherwise; in PR 2A, relax the `_session_started` check when only auxiliary sessions have started and `not global_session.has_global_session()`).
*   Update `_set_default_session_location_if_possible_deferred_query` to guard on `global_session.has_global_session()` (whether the Primary Session itself has started) instead of `options.bigquery._session_started`, so Python `bpd.read_gbq(...)` can still auto-detect the Primary Session's location even if an unanchored SQL Cell already started an auxiliary regional session and set `_session_started = True`.
*   Preserve `bpd.close_session()` keeping `options.bigquery.location` and `_location_is_explicit` unchanged, maintaining compatibility with existing option tests ([test_pandas_options.py](../tests/system/small/test_pandas_options.py#L85-L92)).
*   **Pass-through regional options:** Do not treat `kms_key_name`, `client_endpoints_override`, or `bq_connection` as location anchors. Pass them through to every regional `Session` and to the cached locationless `bqclient` so user-configured encryption keys, endpoints, and connections apply uniformly everywhere (and BigQuery enforces any region mismatch directly).

#### 2. Unified `_SessionPool` & Lazy Global Session Adoption (`bigframes/core/global_session.py`)

Replace the loose `_global_session` global variable and fragile `threading.local` attribute with an internal `_SessionPool` container, instantiated once for the global scope and once per thread via a `_ThreadLocalSessionState(threading.local)` subclass (fixing worker-thread `AttributeError` when `is_bigquery_thread_local` is active).

Each `_SessionPool` owns:
*   `primary_session: Optional[Session]` — the session returned by `get_global_session()` (preserving backward-compatible attributes for internal tests).
*   `sessions_by_location: dict[str, Session]` — map from `location.casefold()` to `Session`. Keying by `location.casefold()` avoids calling `_get_validated_location()` on server-returned region names (preventing spurious `UnknownLocationWarning` on newly launched BigQuery regions).
    *   **Invariant:** At most one `Session` exists per canonical location per pool. Whenever `primary_session` is set, `sessions_by_location[primary_session._location.casefold()] is primary_session`.
*   `locationless_client_cache: Optional[Tuple[config_fingerprint, ClientsProvider]]` — cached `ClientsProvider(location=None, ...)` whose `bqclient` is reused across unanchored dry runs and unbound executions, avoiding opening a new `AuthorizedSession` / TLS pool on every debounced Colab editor keystroke. Invalidated automatically if `project`, `credentials`, `application_name`, `kms_key_name`, `client_endpoints_override`, or `requests_transport_adapters` change, and closed on `close_session()`.

**Key Lifecycle Behaviors:**

1.  **Auxiliary Session Lookup (`get_session_for_location(location, *, enable_polars=False)`):**
    *   Look up `sessions_by_location.get(location.casefold())` under the pool lock.
    *   On miss, build a cloned `BigQueryOptions` snapshot outside the lock with `location=location` (preserving project, credentials, `kms_key_name`, `client_endpoints_override`, `bq_connection`, `use_regional_endpoints`, `application_name`, `ordering_mode`, `requests_transport_adapters`, and enabling `enable_polars_execution=True` when `enable_polars=True` and Polars is installed, suppressing `PreviewWarning` with a scoped `warnings.catch_warnings()` block).
    *   Construct `Session(context=regional_options)` outside the lock (0 RPCs once Phase 3 removes eager `self._clock.sync()`).
    *   Re-acquire the pool lock to insert into `sessions_by_location` (if another thread raced and populated the same location first, close the redundant session outside the lock and return the winner) and set `config.options.bigquery._session_started = True` without writing `config.options.bigquery.location` or `primary_session`.
    *   Because `config.options.bigquery._session_started` becomes `True` as soon as *any* primary or auxiliary session starts, subsequent attempts to mutate `project` or `credentials` fail with the standard session-started `ValueError` until `close_session()` runs.
2.  **Primary Session Initialization with Lazy Adoption (`get_global_session()`):**
    *   If `primary_session is not None`, return it immediately.
    *   If `sessions_by_location` is empty, construct `Session(config.options.bigquery)` outside the lock (identical to current behavior) and register it in both `primary_session` and `sessions_by_location[session._location.casefold()]`.
    *   If `sessions_by_location` is non-empty (an unanchored SQL Cell ran before any Python API):
        *   Determine the target location outside the lock: use `config.options.bigquery.location` if set (user-explicit or auto-detected by `bpd.read_gbq*`); otherwise query BigQuery's project-level default location (`SELECT 1` dry run via the cached locationless `bqclient` -> `job.location or "US"`), emitting `DefaultLocationWarning` as `Session.__init__` does today.
        *   Under the pool lock, check `existing = sessions_by_location.get(target_location.casefold())`. If present, adopt `primary_session = existing` and return it. Otherwise construct a new `Session` for `target_location`, set `primary_session`, and register it in `sessions_by_location`.
3.  **Atomic Multi-Session Teardown (`close_session()`):**
    *   Under the pool lock, snapshot and clear `primary_session`, `sessions_by_location`, and `locationless_client_cache`.
    *   Outside the lock, iterate unique sessions (deduplicated by object identity) and close each via `_try_close_session(session)` wrapped to catch `(google.auth.exceptions.RefreshError, google.api_core.exceptions.GoogleAPICallError)` with `CleanupFailedWarning`, ensuring one failing region never aborts teardown of remaining sessions. Close the cached locationless `ClientsProvider` as well.
    *   Always reset `config.options.bigquery._session_started = False` in a `finally` block (preserving `options.bigquery.location` and `_location_is_explicit`).
    *   Avoid emitting N+1 redundant `"Session <id> closed."` HTML messages in notebooks when closing multiple auxiliary sessions (emit only for the primary session or suppress auxiliary `SessionClosed` UI banners).
4.  **Test Context Isolation (`_GlobalSessionContext`):**
    *   Swap the entire global `_SessionPool` inside `_GlobalSessionContext.__enter__` / `__exit__` so tests injecting a mock session never observe or mutate auxiliary regional sessions from outside the context.
5.  **Lock Ordering:**
    *   Never hold `_global_session_lock` or `_default_location_lock` across BigQuery network RPCs, preventing AB-BA deadlocks and editor keystroke stalls during concurrent validation and execution.

#### 3. Template Inspection & Conflict Pre-Validation (`bigframes/core/pyformat.py`)

Both Colab's SQL cell wrapper (`google.colab.sql.bigquery`) and `%%bqsql` ([_magics.py](../bigframes/_magics.py#L47)) pass the entire `ipython.user_ns` dictionary as `pyformat_args`. Scanning `pyformat_args.values()` directly would pick up unrelated DataFrames in notebook memory.

*   Add `inspect_template_inputs(sql_template: str, pyformat_args: Mapping[str, Any]) -> TemplateInputs` that calls `_parse_fields(sql_template)` first and inspects only variables actually referenced in the query:
    *   `bigframes_dfs: list[Tuple[str, bigframes.dataframe.DataFrame]]` (includes BigLake/Iceberg DataFrames).
    *   `has_pandas_df: bool` (whether any referenced variable is a `pandas.DataFrame`).
*   **Fail-fast conflict validation** (runs before creating any temp views or issuing any BigQuery RPCs):
    *   If `bigframes_dfs` contains variables from more than one distinct `Session` instance (checked by `is not`, even when two explicit sessions share the same location), raise `ValueError` listing the conflicting variable names and their BigQuery locations.
    *   If `options.bigquery._location_is_explicit` or `options.bigquery.use_regional_endpoints` is `True` and a referenced `{bf_df}` belongs to a session whose location differs (case-insensitive) from `options.bigquery.location`, raise `ValueError` naming the variable, its location, and the explicit configured location.

#### 4. Adaptive 5-Path Dispatch (`bigframes/session/colab.py`, facade in `bigframes/pandas/io/api.py`)

Keep `bigframes.pandas.io.api._read_gbq_colab` as a thin public-facing facade that delegates to a dedicated coordinator module `bigframes/session/colab.py`. The routing decision table is deterministic across all inputs:

| Path | Condition (`dry_run`, anchor, inputs) | Execution Mechanism | Extra Discovery RPCs | Owning Session of Output |
| :--- | :--- | :--- | :--- | :--- |
| **1. `{bf_df}` Anchored** | Referenced `{bf_df}` present (`dry_run=True` or `False`) | Delegate to `bf_df._session._read_gbq_colab(...)` | 0 | `bf_df._session` |
| **2. Explicit Location / REP Anchored** | No `{bf_df}`, and `_location_is_explicit=True` or `use_regional_endpoints=True` (`dry_run=True` or `False`) | Delegate to `get_session_for_location(options.bigquery.location, enable_polars=True)._read_gbq_colab(...)` (raises `LOCATION_NEEDED_FOR_REP_MESSAGE` if REP set without location) | 0 | Regional session for explicit location |
| **3. Unanchored Dry Run** | Unanchored, `dry_run=True` | `pyformat(..., session=None, dry_run=True)` -> cached locationless `bqclient.query(dry_run=True)` -> `dry_runs.get_query_stats_with_inferred_dtypes` | 0 (is the dry run) | None (starts no session, leaves `_session_started` unchanged) |
| **4. Unanchored Staged Execution** | Unanchored, `dry_run=False`, and (`has_pandas_df` or `options._allow_large_results`) | Locationless dry run (`pyformat(..., session=None, dry_run=True)`) -> `loc = dry_run_job.location` -> delegate to `get_session_for_location(loc, enable_polars=True)._read_gbq_colab(..., _dry_run_job=dry_run_job)` | +1 for `{pd_df}`; **0 net** for `allow_large_results` (reuses `dry_run_job` inside `_query_to_destination`) | Regional session for `dry_run_job.location` |
| **5. Unanchored Fast Path (Common Case)** | Unanchored, `dry_run=False`, no `{pd_df}`, `allow_large_results=False` | `pyformat(..., session=None, dry_run=False)` -> Shared Stateless Query Kernel on cached locationless `bqclient` (`jobs.query` with `JOB_CREATION_OPTIONAL`) | **0 (1 RPC total)** | Regional session for `rows.location` (jobless) or `query_job.location` (job-backed) |

Note on `enable_polars_execution`: When no session has started yet (`not options.bigquery._session_started`), Path 2, Path 4, and Path 5 preserve existing behavior of enabling `options.bigquery.enable_polars_execution = True` (ignoring `PreviewWarning`, no-op if Polars is not installed) so `test_read_gbq_colab_does_not_leak_warning_filter` and fresh SQL Cell sessions remain hybrid. When a non-Polars primary session already exists (e.g., started by Data Explorer), auxiliary regional sessions created by `_read_gbq_colab` still enable Polars on their cloned regional options so Colab `TableWidget` operations remain fast.

#### 5. Shared Stateless Query Execution Kernel (`bigframes/session/_io/bigquery/read_gbq_query.py`)

Rather than duplicating `GbqDataLoader.read_gbq_query` ([loader.py](../bigframes/session/loader.py#L1242-L1366)) inside `colab.py`, extract the query execution and 3-outcome result-wrapping logic into a shared helper `execute_and_wrap_query(...)` in [read_gbq_query.py](../bigframes/session/_io/bigquery/read_gbq_query.py), parameterized by:
*   `bqclient: bigquery.Client` (session's `bqclient` for `GbqDataLoader`, or cached locationless `bqclient` for Path 5)
*   `publisher: bigframes.core.events.Publisher` (session's `_publisher` for `GbqDataLoader`, or a lightweight per-call scoped `Publisher` with default progress callback + caller `callback` for Path 5, avoiding cross-thread subscriber bleed per b/448176657)
*   `session_resolver: Callable[[Optional[str]], Session]` (`lambda _loc: self._session` for `GbqDataLoader`, or `lambda loc: global_session.get_session_for_location(loc, enable_polars=True)` for Path 5)

The kernel handles all three BigQuery execution outcomes identically for both callers:
1.  **Jobless inline `SELECT` (`rows.job_id is None`):** Resolve `session = session_resolver(rows.location)`. Record stats via `session._metrics.count_job_stats(row_iterator=rows)`. Wrap via `create_dataframe_from_row_iterator(rows, session=session, ...)`.
2.  **Job-backed DDL, DML, or no-result `SELECT` (`rows.job_id is not None` and (`destination is None` or `not should_return_query_results(query_job)`)):** Fetch `query_job = bqclient.get_job(rows.job_id, project=rows.project, location=rows.location)`. Resolve `session = session_resolver(query_job.location)`. Record stats from `query_job` (never `_EmptyRowIterator`, which omits `created`/`started`/`ended`) into `session._metrics`. Wrap via `create_dataframe_from_query_job_stats(query_job, session=session)`.
3.  **Job-backed `SELECT` / `SCRIPT` with destination table:** Fetch `query_job`. Resolve `session = session_resolver(query_job.location)`. Record stats from `query_job` into `session._metrics`. Return `session._loader.read_gbq_table(f"{destination.project}.{destination.dataset_id}.{destination.table_id}", ..., n_rows=rows.total_rows, publish_execution=False)`.

For `allow_large_results=True`, extend `GbqDataLoader._query_to_destination` to accept an optional `dry_run_job: Optional[bigquery.QueryJob] = None` so Path 4 passes its discovery dry-run job directly and avoids running a second dry run.

#### 6. Unified `bigframes.execution_history()` & Telemetry (`bigframes/session/metrics.py`, `bigframes/core/global_session.py`)

*   Add a module-level thread-safe monotonic counter (`_execution_seq = itertools.count(1)`) stamped onto every `JobMetadata._sequence_id` (private field stripped before building the public DataFrame in `_ExecutionHistory`).
*   Update `bigframes.core.global_session.execution_history(...)` to aggregate `JobMetadata` across all unique sessions currently in the active `_SessionPool` (`primary_session` and `sessions_by_location.values()`), sorted by `_sequence_id`.
    *   Does **not** eagerly call `get_global_session()`: if no sessions have started yet, returns an empty `_ExecutionHistory([])`.
    *   Because Polars executions have `creation_time = None`, `_sequence_id` preserves exact chronological ordering across BigQuery jobs, jobless queries, and Polars jobs across all regions.
    *   Individual `df._session._metrics.execution_count` stays exact (no double counting).
*   Update `JobMetadata.from_row_iterator` to populate `project` using `getattr(row_iterator, "project", None) or getattr(row_iterator, "_billing_project", None)` (since `_QueryResults.project` is `None` in jobless mode).
*   Update `_ExecutionHistory._repr_html_()` ([session/\_\_init\_\_.py](../bigframes/session/__init__.py#L134-L163)) to include `location` and fall back to `query_id` when `job_id` is `None`.
*   Ensure Path 3 (unanchored dry run) still logs to disk when `BIGFRAMES_PERFORMANCE_LOG_NAME` is set, and Path 5 applies `compute.maximum_bytes_billed`, `compute.extra_query_labels`, and `bigframes-api` labels (`read_gbq_colab`).

#### 7. Multi-Phase Rollout Strategy (Small, Independently Reviewable PRs)

To avoid reviewing all seven subsystems in one large change, the architecture above splits into four incremental phases. The core idea—a `dict[str, Session]` pool for Colab SQL Cells—lands in **Phases 0–1 (~260–320 LoC across 3–4 small PRs)** and unblocks Google Cloud Express Mode (b/595513975) and the planned launch sample notebooks. Multi-cell Python interop polish and pre-existing bug fixes follow in **Phases 2–3**.

| Phase | Purpose | PR Breakdown (Est. Prod LoC) | Can Land Before MVP? |
| :--- | :--- | :--- | :--- |
| **Phase 0: Mandatory Pre-MVP** | Prevent regressions and separate explicit vs. auto-detected location | **PR 0A (~15 LoC, Done):** Fix `_pandas_df_to_sql_dry_run` named-index/MultiIndex parity.<br>**PR 0B (~25 LoC, Done):** Add `BigQueryOptions._location_is_explicit` + `_set_auto_location`. | Required first |
| **Phase 1: SQL-Cell Pool MVP** | Minimal `dict[str, Session]` pool + multi-region `_read_gbq_colab` | **PR 1A (~70 LoC):** Minimal `_SessionPool` (`sessions_by_location` keyed by `location.casefold()`, returning `primary_session` when locations match, setting `_session_started = True`, safe `close_session()` catching `RefreshError`/`GoogleAPICallError` in `try/finally`, `_ThreadLocalSessionState`, `_GlobalSessionContext` swap).<br>**PR 1B (~180–220 LoC):** `pyformat.inspect_template_inputs` conflict pre-validation, factored `execute_and_wrap_query` kernel, and 5-path `_read_gbq_colab` dispatch (using an uncached locationless client helper in `bigframes/session/clients.py` or `bigframes/core/global_session.py` rather than importing back from `bigframes/pandas/io/api.py`, without client caching or `dry_run_job` reuse yet). | Core MVP (unblocks b/595513975) |
| **Phase 2: Multi-Cell Friction Cleanup** | Smooth SQL-Cell-first Python interop, history, and error UX | **PR 2A (~55 LoC):** Lazy global session adoption in `get_global_session()`, `has_global_session()` guard in `_set_default_session_location_if_possible_deferred_query`, actionable `BigFrameNode.session` error text, and deduplicated `SessionClosed` banners.<br>**PR 2B (~45 LoC):** Unified `bigframes.execution_history()` merging across the pool via monotonic `_sequence_id` (without eagerly starting `_global_session`), `rows._billing_project` fallback, and `location` + `query_id` in `_ExecutionHistory._repr_html_()`. | Follow-up after Phase 1 |
| **Phase 3: Pre-Existing Bugs & Efficiency** | Eliminate latency overhead, leaks, and already-broken telemetry | **PR 3A (~45 LoC):** Remove eager `self._clock.sync()` from `GbqDataLoader.__init__`, cache locationless `ClientsProvider`/`bqclient`, reuse `dry_run_job` in `_query_to_destination`.<br>**PR 3B (~15 LoC):** Fix `extra_query_labels` propagation in `loader._prepare_job_config` and `add_and_trim_labels`.<br>**PR 3C (~60 LoC):** Fix nested `option_context.__exit__` teardown in `config.py`, make `Publisher._executor` lazy, and add `close()` cleanup on `Publisher`, `GbqDataLoader`, and `ClientsProvider`. | Independent (before, during, or after Phase 1) |

**Why `_pandas_df_to_sql_dry_run` stays in Phase 0 (not Phase 3):** Today, its named-index drop is masked once `_session_started` becomes `True` because `dry_run=True` falls back to the session-backed path. Making `dry_run=True` permanently unanchored in Phase 1B without PR 0A would immediately regress existing notebooks that filter on a named index of `{pd_df}` in SQL Cells. By contrast, every Phase 3 bug is already present today and causes no new regression if deferred past Phase 1.

**Explicit interim limitations if Phase 1 is released before Phase 2–3:**
*   `bigframes.execution_history()` shows only the primary session until PR 2B lands (auxiliary-region jobs are still recorded on `df._session._metrics` and forwarded to Colab's `callback`).
*   When an unanchored SQL Cell runs *before* any Python BigFrames cell, `get_global_session()` does not yet adopt a matching auxiliary session (and `bpd.read_gbq(...)` does not auto-detect the primary session's location once `_session_started = True`) until PR 2A lands. Same-region merges still work whenever the primary session started first (the Data Explorer -> SQL Cell order in b/595513975).
*   `BigFrameNode.session` retains its existing error wording, and `close_session()` emits one `"Session <id> closed."` banner per closed session until PR 2A lands.
*   Each new auxiliary regional session fires one extra `SELECT CURRENT_TIMESTAMP()` RPC, post-session dry runs create a fresh HTTP session per call (credentials remain cached), and `allow_large_results=True` runs an extra dry run until PR 3A lands.

#### 8. Summary of Pre-Existing Codebase Defects Addressed

For traceability, the six pre-existing defects discovered during codebase audit map into the rollout phases above as follows:

1.  **Dry-run `{pd_df}` named-index parity — PR 0A (Done; [pyformat.py](../bigframes/core/pyformat.py#L52-L68)):** Align `_pandas_df_to_sql_dry_run` with `DataFrame._to_placeholder_table()` via `DataFrame._should_sql_have_index()` ([dataframe.py](../bigframes/dataframe.py#L480-L485)), `Block.from_local()` ([blocks.py](../bigframes/core/blocks.py#L238-L240)), and `Block._array_value_for_output()` ([blocks.py](../bigframes/core/blocks.py#L2680-L2707)) by resetting named single indexes and MultiIndexes into columns before building `ManagedArrowTable.from_pandas`, and handling 0-column DataFrames cleanly.
2.  **Actionable cross-session error message — PR 2A ([bigframe_node.py](../bigframes/core/bigframe_node.py#L84-L94)):** Fix the typo in `"Cannot use combine sources from multiple sessions."` and include the conflicting sessions' BigQuery locations plus guidance (e.g., converting small results via `.to_pandas()` if cross-region combination is intended).
3.  **Lazy clock sync — PR 3A ([loader.py](../bigframes/session/loader.py#L306-L307)):** Remove the eager `self._clock.sync()` call from `GbqDataLoader.__init__` because `BigQuerySyncedClock.get_time()` ([time.py](../bigframes/session/time.py#L36-L43)) already lazy-syncs on first use.
4.  **`extra_query_labels` propagation — PR 3B ([loader.py](../bigframes/session/loader.py#L1432-L1444), [_io/bigquery/\_\_init\_\_.py](../bigframes/session/_io/bigquery/__init__.py#L253-L269)):** Propagate `bigframes.options.compute.extra_query_labels` inside `GbqDataLoader._prepare_job_config` and honor the `extra_query_labels` argument in `add_and_trim_labels` so Colab's `{'bigframes-connector': 'sql-cell'}` label reaches BigQuery jobs.
5.  **Nested `option_context` teardown fix — PR 3C ([config.py](../third_party/bigframes_vendored/pandas/_config/config.py#L50-L67)):** Track whether *this* `option_context` instance entered thread-local `bigquery.*` mode (`self._owns_bigquery_thread_local`), so exiting an inner non-`bigquery.*` context (such as Colab's `option_context('display.progress_bar', None)`) does not prematurely close an outer thread-local BigQuery session.
6.  **Resource cleanup & lazy `Publisher._executor` — PR 3C ([events.py](../bigframes/core/events.py#L81-L122), [clients.py](../bigframes/session/clients.py), [session/\_\_init\_\_.py](../bigframes/session/__init__.py#L559-L581)):** Initialize `Publisher._executor` lazily on first `publish_async()` call, add `close()` methods to `Publisher`, `GbqDataLoader` (shutting down `_threadpool`), and `ClientsProvider` (closing initialized `bqclient` HTTP sessions and gRPC channels), and invoke them from `Session.close()`.

## Alternatives Considered

### Comparison Overview

| Approach | Solves b/595513975? | Multi-Region SQL Cells? | Extra RPCs on Common Path | Est. Scope (Prod LoC) | Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Selected: Unbound `jobs.query` + all outputs to `rows.location` session** | Yes (single-statement DDL and queries) | Yes (including `%%bqsql`) | 0 (+1 for `{pd_df}`; 0 net for `allow_large_results` after PR 3A) | ~260–320 MVP; ~480–540 full (Phases 0–3) | **Selected** |
| **Alternative 1: Defer + actionable reset error message** | Workaround only (resets prior cells) | No | 0 | ~30–60 | Rejected by author |
| **Alternative 2: Unbound `jobs.query`, `ReadLocalNode` to primary global session** | Partially (breaks later same-region joins) | Broken across inline-to-table boundary | 0 (+1 for `{pd_df}`) | ~480–540 | Rejected by author |
| **Alternative 3: Always dry-run before executing to pick a regional session** | Unverified for `CREATE SCHEMA` dry runs | Yes (including `%%bqsql`) | +1 dry-run RPC on every unanchored cell | ~250–400 | Rejected by author |
| **Alternative 4: Optimistic current session + error-path dry-run fallback** | Only if dry run infers DDL location on retry | Yes (including `%%bqsql`) | 0 on single-region; +1 on cross-region or 400/404 errors | ~250–400 | Rejected by author |
| **Alternative 5: Colab-managed per-location sessions** | Partially | Colab only (breaks `%%bqsql`) | +1 dry run or unbound probe | 2 repos (Colab + BigFrames) | Rejected |
| **Alternative 6: Defer location binding in `Session` creation** | No (Data Explorer binds `US` first) | No (locks on first temp table/view) | 0 until first temp resource | 9+ subsystems (~700–1200+) | Rejected |

---

### Alternative 1: Defer & Improve Error Messages (Actionable Reset Workaround)

Detect location-mismatch errors (such as 404 responses on a query) and print a message telling users to run:

```python
import bigframes.pandas as bpd
bpd.close_session()
bpd.options.bigquery.location = None
```

Optionally pair this with asking Colab Data Explorer to run previews in an isolated session.

*   **Pros:** Minimal change in BigFrames (~30–60 LoC); no multi-session state or lifecycle complexity.
*   **Cons:** Closing the global session invalidates every BigFrames `DataFrame` created in earlier cells. Forcing SQL Cell users into a Python cell to reset state interrupts exploratory workflows.
*   **Reason for Rejection:** Rejected by author: insufficient for planned launch sample notebooks where non-US users query `US` tables and then continue exploring their own regional datasets in the same notebook without losing earlier DataFrames.

### Alternative 2: Attach Inline `ReadLocalNode` Outputs to the Primary Global Session

Run `jobs.query` unbound (same as the selected design), but attach jobless inline results (`ReadLocalNode`) to the primary global session (e.g., `US`) regardless of where BigQuery ran the query, using an auxiliary regional session only when results spill to a destination table (`ReadTableNode`).

*   **Pros:** Would allow small inline results from a non-US query to join with `US` DataFrames in Python without calling `.to_pandas()`.
*   **Cons:**
    *   Because BigQuery decides whether a result fits inline based on response size and latency, two SQL Cells querying the *same* `us-west3` dataset can end up on different sessions (`US` vs. `us-west3`) and fail to join with `ValueError`. A working notebook can break once a table grows past BigQuery's inline cutoff.
    *   Interpolating a small `us-west3` `{bf_df}` into a subsequent `us-west3` SQL Cell anchors the query to `US` and fails with 404.
    *   Operations that materialize to BigQuery (such as `to_gbq("us_west3_ds.out")` or non-Polars operations on results above `MAX_INLINE_BYTES = 5000`) upload data into `US` instead of `us-west3`.
    *   BigQuery already populates top-level `QueryResponse.location` (`RowIterator.location`) on jobless responses, so the actual region is available without guessing.
*   **Reason for Rejection:** Rejected by author (and unanimous design review): creates non-deterministic, size-dependent failures when joining or chaining two cells in the same region.

### Alternative 3: Always Dry-Run Before Executing to Pick a Per-Location Session

Run a locationless dry run before every unanchored `_read_gbq_colab(..., dry_run=False)` call, inspect `dry_run_job.location`, and delegate execution to `get_session_for_location(location)._read_gbq_colab(...)`.

*   **Pros:** Avoids factoring `GbqDataLoader.read_gbq_query` into a stateless kernel; handles `{pd_df}` and `allow_large_results=True` uniformly in one code path.
*   **Cons:**
    *   Adds an extra dry-run RPC round trip to *every* unanchored SQL Cell, including single-region notebooks (the common case). Colab's interactive editor `validate()` call does not pass its dry-run result to `run()`, and "Run all" executes cells without calling `validate()` first.
    *   Relies on BigQuery's dry-run endpoint returning the intended location for `CREATE SCHEMA ... OPTIONS(location=...)` (unverified compared to actual execution).
    *   Still requires `_location_is_explicit`, the `_SessionPool`, `execution_history()` merging, and the Phase 0 named-index fix.
*   **Reason for Rejection:** Rejected by author in favor of unbound `jobs.query`: imposes a permanent extra dry-run latency penalty on all unanchored SQL Cells when `jobs.query` already reports `rows.location` in a single RPC.

### Alternative 4: Optimistic Execution on Current Session with Error-Path Dry-Run Fallback

Run unanchored `_read_gbq_colab` optimistically on the current session first; if BigQuery returns a 404 or 400 error indicating a location mismatch, run a locationless dry run (or unbound retry) to locate the right regional session and re-execute.

*   **Pros:** Zero extra RPCs on single-region notebooks and avoids factoring `GbqDataLoader.read_gbq_query`.
*   **Cons:**
    *   Distinguishing a location-mismatch error from a genuine 404 (missing table) or 400 (syntax/permission error) from BigQuery's error payloads is fragile and can break when server error messages change.
    *   Adds an extra dry-run round trip on genuine SQL typos/missing-table errors.
    *   If a query embeds a large `{pd_df}` (> 5 KB) targeting another region, the first optimistic attempt wastes time uploading `{pd_df}` into the wrong region before failing and retrying.
*   **Reason for Rejection:** Rejected by author: error-based detection of whether a failure occurred due to a location mismatch is too brittle.

### Alternative 5: Colab-Managed Per-Location Sessions (Session-Based `_read_gbq_colab`)

Move back to session-based `_read_gbq_colab` and have Colab's SQL Cell wrapper create and cache one `bigframes.Session` per BigQuery location.

*   **Pros:** Keeps `bigframes.core.global_session` strictly single-session.
*   **Cons:**
    *   Breaks `bpd.close_session()`, `bigframes.execution_history()`, and `bpd.option_context()` because BigFrames no longer tracks the active SQL Cell sessions.
    *   Breaks same-region joins between Colab SQL Cells and Data Explorer / Python `bpd.read_gbq(...)` DataFrames (which live on BigFrames' global session).
    *   Leaves BigFrames' own `%%bqsql` magic single-region and requires Colab to duplicate `pyformat` field parsing and unbound dry-run orchestration across two repositories.
*   **Reason for Rejection:** Rejected during design review (and noted in the author's original draft): fragments session lifecycle, cleanup, and observability outside BigFrames and complicates the Colab integration.

### Alternative 6: Defer Location Binding in `Session` Creation

Stop binding a BigFrames `Session` to a location inside `Session.__init__`; delay location binding until the session actually creates a temporary resource (table or view) in BigQuery.

*   **Pros:** Preserves the single-`Session` abstraction for workflows that only return small inline results.
*   **Cons:**
    *   Still fails b/595513975 once Data Explorer or any prior operation (such as a large query or temp view) binds the session to `US`, and cannot support two large tables from different regions in the same notebook.
    *   Requires sweeping changes across 9+ subsystems (`Session`, `ClientsProvider`, `GbqDataLoader`, `FunctionSession`, anonymous dataset / session resource managers, and executors) because they all assume an immutable `self._location`.
*   **Reason for Rejection:** Rejected during design review: wide surface area (~700–1200+ LoC across 9+ subsystems) while still failing to solve the core multi-region SQL Cell use case.

### Alternative 7: Globally Unbound `ReadLocalNode` (`session=None`) and Local-Only `{bf_df}` Unwrapping

Although `BigFrameNode.session` already skips child nodes with `session is None`, `ReadLocalNode.session` is currently typed as non-optional. Two related sub-options were evaluated to allow small in-memory query results to join across regions without calling `.to_pandas()`: (a) making `ReadLocalNode.session` optional (`None`) across the DataFrame API, blocks, and compiler so a local node inherits whichever `ReadTableNode` session it is joined with; or (b) keeping `ReadLocalNode.session` non-`None` but unwrapping purely local `{bf_df}` objects inside `pyformat.py` and treating them like `{pd_df}` during SQL Cell interpolation.

*   **Pros:** Lets users combine small `US` query outputs with non-US tables without explicitly calling `.to_pandas()`.
*   **Cons:**
    *   Making `ReadLocalNode.session` optional cascades into broad changes across `ReadLocalNode`, `Block`, `DataFrame`, executors, and the compiler where `node.session` is assumed non-`None`.
    *   Local-only `{bf_df}` unwrapping adds complexity to `pyformat.py` (including handling transformed local plans and Polars materialization) for a feature that falls outside the scope of this work.
*   **Reason for Rejection:** Rejected by author: cross-region joins are out of scope for this change, and making `ReadLocalNode` unbound cascades into too many DataFrame API and compiler changes. Users who need to combine small results across regions can explicitly convert with `.to_pandas()`.

### Alternative 8: Eager First-Cell Promotion to `_global_session` and Anchoring Regional Resource Options

Two narrow sub-alternatives within the selected design were evaluated during drafting:
*   **Eager first-cell promotion:** When a fresh notebook runs an unanchored SQL Cell first, promote its session directly to `_global_session` (while keeping `_location_is_explicit = False`) instead of keeping `_global_session` separate with lazy adoption.
*   **Anchoring `kms_key_name`, `client_endpoints_override`, and `bq_connection`:** Treat those three options as explicit location anchors alongside `location` and `use_regional_endpoints` (or strip them on secondary regions).

*   **Pros:** Eager promotion preserves `df_sql.merge(bpd.read_pandas(...))` when a `US`-default project starts with a non-US SQL Cell; anchoring `kms_key_name` fails before sending a query to BigQuery.
*   **Cons:** Eager promotion causes a `US` launch sample SQL Cell in Cell 1 to hijack `_global_session` for a user whose project-level BigQuery default is non-US (e.g., `EU`), breaking subsequent Python cells that expect the project default. Stripping regional resource options silently violates user configuration, while parsing KMS key ARNs adds BigFrames-side logic that duplicates BigQuery's own enforcement.
*   **Reason for Rejection:** Rejected by author: keeping `_global_session` separate (with lazy adoption if its detected location matches an existing auxiliary session) protects non-US project defaults, and passing `kms_key_name`, `client_endpoints_override`, and `bq_connection` through uniformly ensures user settings are respected everywhere (region-specific configs can be explored later if requested).

--------------------------------------------------------------------------------

## Non-Functional Requirements

### Security, Privacy & Data Residency

*   **Explicit location compliance:** When a user explicitly sets `bpd.options.bigquery.location` or `bpd.options.bigquery.use_regional_endpoints = True`, `_location_is_explicit` remains `True` and SQL Cells never route outside that location. Only BigFrames-inferred locations (set via `_set_auto_location`) allow unbound multi-region routing.
*   **Uniform credentials and billing project:** Starting any primary or auxiliary session sets `options.bigquery._session_started = True` until `bpd.close_session()` / `bpd.reset_session()`. A notebook cannot silently mix credentials or billing projects across SQL Cells.
*   **CMEK and endpoint integrity:** `kms_key_name`, `client_endpoints_override`, and `bq_connection` are forwarded unchanged to every auxiliary regional `Session` and to the locationless `bigquery.Client`. BigFrames never strips encryption keys or endpoint overrides; if a user configures a regional CMEK key and queries another region, BigQuery rejects the request directly (and `google-cloud-bigquery` automatically falls back from `jobs.query` to `jobs.insert` when `destination_encryption_configuration` is set).
*   **Locationless DDL behavior:** When `location` is *not* explicitly configured, a locationless statement such as `CREATE SCHEMA my_ds;` routes to BigQuery's project-level default location rather than the region of the notebook's first query.

### Performance, Latency & Resource Usage

*   **Common-path latency:** Unanchored SQL Cells without `{pd_df}` and with `allow_large_results=False` execute in a single `jobs.query` RPC (0 discovery dry runs).
*   **Staged-path latency:** Unanchored SQL Cells referencing `{pd_df}` pay one locationless dry-run RPC before uploading/staging `{pd_df}` in the target region. Unanchored SQL Cells with `allow_large_results=True` pay one locationless dry-run RPC in Phase 1B, and **0 net extra RPCs** after PR 3A passes the discovery `dry_run_job` into `_query_to_destination` (which already runs a dry run).
*   **Auxiliary session overhead & lifecycle:**
    *   In Phase 1, each newly created auxiliary regional session incurs one `SELECT CURRENT_TIMESTAMP()` RPC from `GbqDataLoader.__init__`, removed in PR 3A.
    *   In Phase 1, post-session unanchored dry runs instantiate a `bigquery.Client` per call (reusing cached OAuth credentials from `bigframes._config.auth`); PR 3A caches the locationless `ClientsProvider` to reuse TCP/TLS connections across debounced editor keystrokes.
    *   PR 3C eliminates idle `ThreadPoolExecutor` creation on synchronous/scoped `Publisher` instances and closes `GbqDataLoader._threadpool`, `Publisher._executor`, and `ClientsProvider` HTTP/gRPC clients during `Session.close()`.
    *   Creating temporary tables in an auxiliary session only starts a `RecurringTaskDaemon` background thread when temp storage is actually allocated (not for read-only jobless queries).
*   **Concurrency:** `_global_session_lock` and `_default_location_lock` are never held across BigQuery RPCs, preventing lock-inversion deadlocks and editor validation stalls while another cell is running.

### Rollout, Backward Compatibility & Rollback

*   **No release gate:** Per author decision, multi-region SQL Cell routing ships enabled by default without a `bigframes.options.experiments` feature flag or kill-switch. If regressions are found after release, both Colab and Colab Enterprise can pin to a specific earlier `bigframes` version while a fix is prepared.
*   **Pre-release notebook validation:** Because Colab pins `bigframes>=2.19.0, <3.0.0`, every `bigframes` release affects Colab SQL Cell users upon runtime update. Before releasing, validate the change against the planned launch sample notebooks and a dedicated multi-region SQL Cell notebook in both `US`-default and non-`US` / Google Cloud Express Mode projects.
*   **Backward compatibility:**
    *   0-argument `bpd.get_global_session()`, `bpd.close_session()`, `bpd.reset_session()`, `bigframes.execution_history()`, `bpd.get_default_session_id()`, and `options.bigquery.location` preservation across `close_session()` remain intact.
    *   `bigframes.core.global_session._global_session` stays synchronized (or updated in `bigframes/testing/mocks.py` alongside a pool-backed shim) so existing tests monkeypatching `_global_session` keep working.
    *   `bigframes.Session.close()` retains its existing 0-argument signature.
*   **Rollback:** Revert PR 1B to restore single-session `_read_gbq_colab` dispatch (PR 0A, PR 0B, PR 1A, and Phase 3 fixes are independently safe to keep), or pin Colab and Colab Enterprise to a specific earlier `bigframes` version if a regression is discovered after release.

--------------------------------------------------------------------------------

### Future Improvements

*   **Region-scoped session options:** If customers request per-region `kms_key_name`, `bq_connection`, or `client_endpoints_override` configurations, add a mapping-based option layer on top of `_SessionPool` rather than altering the default pass-through contract.
*   **Colab Data Explorer session isolation:** Running Data Explorer public-dataset previews in an isolated session (instead of BigFrames' global session) would also protect Python-only BigFrames cells in Google Cloud Express Mode notebooks, complementing this SQL Cell change.
*   **Cross-region small-result joins:** If user demand emerges for joining small in-memory SQL Cell results across regions without `.to_pandas()`, revisit either local-only `{bf_df}` unwrapping in `pyformat.py` or making `ReadLocalNode.session` optional across the compiler and DataFrame API.
*   **Multi-statement DDL location routing:** If BigQuery Router adds support for inferring `OPTIONS(location=...)` across multi-statement `CREATE SCHEMA` scripts without `SET @@location`, unbound execution will benefit automatically with no BigFrames changes.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

All changes below are grouped into one unified file list, tagged with the PR in which each change lands (**PR 0A/0B** -> **PR 1A/1B** -> **PR 2A/2B** -> **PR 3A/3B/3C**). No production implementation code is included here; only API signatures, state shapes, and behavioral contracts are specified.

### Target Files to Create/Modify

#### 1. `bigframes/core/pyformat.py` (Modify — PR 0A, PR 1B)

*   **Type / Scope:** Core SQL template formatting module.
*   **Proposed Changes:**
    *   **PR 0A (`_pandas_df_to_sql_dry_run`, Done):** Match `DataFrame._to_placeholder_table()` (`DataFrame._should_sql_have_index()`, `Block.from_local()`, and `Block._array_value_for_output()`). Include the index when `len(pd_df.index.names) > 1 or any(name is not None for name in pd_df.index.names)` (checking `.index.names` rather than `.index.name` so a single-level named `MultiIndex`, whose `.name` is `None` in pandas, is also included). Standardize `(new_col_labels, new_idx_labels)` via `utils.get_standardized_ids(pd_df.columns, pd_df.index.names if include_index else ())` with the default `strict=False` (not `strict=True`, which `GbqDataLoader.read_pandas` uses only for internal storage IDs while `Block._array_value_for_output()` preserves flexible column names such as spaces; passing `()` when omitting the index avoids renaming a column literally named `bigframes_unnamed_index`). Call `pd_df.set_axis(new_col_labels, axis="columns")` before `pd_copy.reset_index(drop=False, names=new_idx_labels)` (matching `Block.from_local()` so index/column name collisions and `MultiIndex` columns do not raise `ValueError` and `pd_df` is not mutated), then pass the result to `ManagedArrowTable.from_pandas`. Handles 0-column DataFrames (with unnamed index, named index, or `MultiIndex`) without raising a schema error.
    *   **PR 1B (`TemplateInputs` and `inspect_template_inputs`):** Add a frozen dataclass `TemplateInputs(bigframes_dfs: tuple[tuple[str, DataFrame], ...], has_pandas_df: bool)` and helper `inspect_template_inputs(sql_template: str, pyformat_args: Mapping[str, Any]) -> TemplateInputs`. Parse field names using existing `_parse_fields(sql_template)` (so unrelated objects in `ipython.user_ns` are ignored), skip missing keys (letting `pyformat()` raise its existing formatted `ValueError` with line/column context), and collect referenced `bigframes.dataframe.DataFrame` instances (including BigLake/Iceberg DataFrames) plus whether any referenced value is a `pandas.DataFrame`.

#### 2. `bigframes/_config/bigquery_options.py` (Modify — PR 0B)

*   **Type / Scope:** Global/thread-local BigQuery configuration options.
*   **Proposed Changes:**
    *   **PR 0B (Done):** Store location and explicitness atomically in a frozen `_LocationState(value, is_explicit)` dataclass guarded by a module-level `_LOCATION_LOCK` (keeping `BigQueryOptions` `deepcopy`-able) and expose `_location_is_explicit` as a read-only property. Reject the invalid `(None, True)` state in `_LocationState.__post_init__`. Set `is_explicit=True` in `__init__` and `location.setter` when assigned a non-`None` value (`False` when assigned `None`).
    *   **PR 0B (Done):** Split location normalization and warning into `_normalize_location(value: str | None)` (which strips surrounding whitespace and normalizes known regions/multiregions) and `_warn_if_unknown_location(location: str | None)` (using `sorted(ALL_BIGQUERY_LOCATIONS)` for deterministic tie-breaking). In `location.setter`, normalize first and fast-fail if `_session_started` with a different location so no `UnknownLocationWarning` is emitted for rejected changes. Add internal `_set_auto_location(self, value: str | None) -> None` that normalizes `value` via `_normalize_location(value)` (avoiding spurious `UnknownLocationWarning` on server-returned/new regions, consistent with the pool design above) and atomically writes `_LocationState(normalized, is_explicit=False)` only when the normalized value is non-empty and `_session_started` is `False`, `_location_is_explicit` is `False`, and `location is None` (no-op otherwise).
    *   **PR 0B (Done):** Also sync `us-central2` and `us-east7` into `bigframes.constants.BIGQUERY_REGIONS` (matching `REP_ENABLED_BIGQUERY_LOCATIONS`), fix the `bigframaes` typo in `LOCATION_NEEDED_FOR_REP_MESSAGE`, and strip `location` (treating `""` / whitespace-only as missing) in `ClientsProvider.__init__` when `use_regional_endpoints=True`. Confirm `copy.deepcopy` preserves `_location_is_explicit` (including auto-detected `("US", False)`) in `Options._init_bigquery_thread_local()`.
    *   **PR 2A:** Relax `_set_auto_location`'s `_session_started` guard when `not global_session.has_global_session()` (e.g., via `_primary_session_started` or an explicit internal flag) so auto-detection can still populate the primary session's location after an auxiliary session starts, while continuing to refuse overwrites of explicit or already-set locations.

#### 3. `bigframes/core/global_session.py` (Modify — PR 1A, PR 2A, PR 2B, PR 3A)

*   **Type / Scope:** Global and thread-local session registry.
*   **Proposed Changes:**
    *   **PR 1A (`_SessionPool` and `_ThreadLocalSessionState`):**
        *   Add `_SessionPool` holding `primary_session: Optional[Session] = None`, `sessions_by_location: dict[str, Session]`, and (added in PR 3A) `locationless_client_cache`.
        *   Replace bare `threading.local()` with `_ThreadLocalSessionState(threading.local)` whose `__init__` initializes `pool = _SessionPool()`, fixing worker-thread `AttributeError` when `is_bigquery_thread_local` is `True`.
        *   Maintain backward compatibility with `_global_session` and `_global_session_state.thread_local_session` (updating `get_global_session()` / `_GlobalSessionContext` so tests monkeypatching `_global_session` remain consistent).
        *   Add `has_global_session() -> bool` returning whether the active pool's `primary_session is not None`.
        *   Add `get_session_for_location(location: str, *, enable_polars: bool = False) -> Session`:
            1.  Check `pool.sessions_by_location.get(location.casefold())` (and if `pool.primary_session` exists with matching `casefold()` location, return it) under the pool lock.
            2.  On miss, clone `config.options.bigquery` outside the lock (`copy.deepcopy`), reset `_session_started = False`, set `location = location` (bypassing `UnknownLocationWarning` on server-returned locations when needed), keep all other options (`project`, `credentials`, `kms_key_name`, `client_endpoints_override`, `bq_connection`, `use_regional_endpoints`, `application_name`, `ordering_mode`, `requests_transport_adapters`) unchanged, and if `enable_polars` and `bigframes._importing.import_polars()` succeeds, set `enable_polars_execution = True` inside `warnings.catch_warnings()` ignoring `PreviewWarning`.
            3.  Construct `Session(context=cloned_options)` outside the lock.
            4.  Re-acquire the lock; if another thread already inserted `location.casefold()`, keep the existing session and close the redundant session outside the lock. Otherwise store the new session in `pool.sessions_by_location[location.casefold()]` and set `config.options.bigquery._session_started = True` (without modifying `primary_session` or `config.options.bigquery.location`).
        *   Update `close_session()`: under the pool lock, snapshot and clear `primary_session` and `sessions_by_location`. Outside the lock, deduplicate sessions by `id(session)` and call `_try_close_session(s)` for each, expanding `_try_close_session` to catch `(google.auth.exceptions.RefreshError, google.api_core.exceptions.GoogleAPICallError)` and emit `CleanupFailedWarning`. Wrap the teardown in `try/finally` so `config.options.bigquery._session_started = False` always executes (preserving `location` and `_location_is_explicit`).
        *   Update `_GlobalSessionContext` to save and swap the entire global `_SessionPool` (placing the injected session as `primary_session` and in `sessions_by_location` if its `_location` is set).
    *   **PR 2A (Lazy global session adoption & quiet auxiliary close):**
        *   Update `get_global_session()`: when `primary_session is None` and `sessions_by_location` is non-empty, resolve `target_location` outside the lock (`config.options.bigquery.location` if set; otherwise run a `SELECT 1` dry run via the locationless `bqclient` -> `job.location or "US"`, emitting `DefaultLocationWarning`). Under the lock, if `target_location.casefold()` is in `sessions_by_location`, assign `primary_session` to that existing session and return it; otherwise construct a new `Session` for `target_location` outside the lock and install it as both `primary_session` and `sessions_by_location[target_location.casefold()]`.
        *   In `close_session()`, pass `publish_event=(session is primary)` when calling `session._close(...)` so closing auxiliary sessions does not emit duplicate `"Session <id> closed."` HTML banners.
    *   **PR 2B (`execution_history`):**
        *   Update `execution_history(events=None, job_ids=None, all_cells=True) -> _ExecutionHistory` to inspect the active `_SessionPool` *without* calling `get_global_session()`. If the pool has no sessions, return `_ExecutionHistory([])`. Otherwise collect `JobMetadata` across all unique sessions in `primary_session` and `sessions_by_location.values()`, sort by `_sequence_id`, strip `_sequence_id` when converting to dicts, and apply the existing `events`, `job_ids`, and `all_cells` filtering via a shared helper on `_ExecutionHistory`.
    *   **PR 3A (Cached locationless `ClientsProvider`):**
        *   Add `get_locationless_bqclient_and_project() -> tuple[bigquery.Client, str]` backed by `pool.locationless_client_cache`, keyed by a fingerprint tuple of `(project, id(credentials), application_name, kms_key_name, tuple(sorted(client_endpoints_override.items())), tuple(requests_transport_adapters))`. Close and replace the provider if the fingerprint changes, and close it inside `close_session()`.

#### 4. `bigframes/session/_io/bigquery/read_gbq_query.py` (Modify — PR 1B)

*   **Type / Scope:** Shared BigQuery query execution and DataFrame-wrapping helper.
*   **Proposed Changes:**
    *   **PR 1B:** Extract `execute_and_wrap_query(...)` from `GbqDataLoader.read_gbq_query`, taking `(bqclient, query, *, job_config, publisher, session_resolver, index_col, columns, use_cache, force_total_order, session_for_labels=None) -> dataframe.DataFrame`.
    *   Publish `ExecutionStarted()` before calling `bf_io_bigquery.start_query_job_optional(...)` and `ExecutionFinished()` in all return paths.
    *   Handle all three outcomes identically:
        1.  If `rows.job_id is None` (jobless inline `SELECT`): resolve `session = session_resolver(rows.location)`, call `session._metrics.count_job_stats(row_iterator=rows)` if `session._metrics` is set, return `create_dataframe_from_row_iterator(rows, session=session, index_col=index_col, columns=columns)`.
        2.  Else fetch `query_job = bqclient.get_job(rows.job_id, project=rows.project, location=rows.location)`, resolve `session = session_resolver(query_job.location)`, and call `session._metrics.count_job_stats(query_job=query_job, row_iterator=rows)` (recording timestamps from `query_job`, not `_EmptyRowIterator`).
        3.  If `query_job.destination is None` or `not should_return_query_results(query_job)`: return `create_dataframe_from_query_job_stats(query_job, session=session)`.
        4.  Else call `session._loader.read_gbq_table(f"{dst.project}.{dst.dataset_id}.{dst.table_id}", index_col=index_col, columns=columns, use_cache=use_cache, force_total_order=force_total_order, n_rows=rows.total_rows, publish_execution=False)`.
    *   Raise a clear `RuntimeError` if `session_resolver` is invoked with `location is None` (defensive guard against malformed responses or unconfigured mocks).

#### 5. `bigframes/session/loader.py` (Modify — PR 1B, PR 3A, PR 3B, PR 3C)

*   **Type / Scope:** Session data loader.
*   **Proposed Changes:**
    *   **PR 1B:** Delegate the `not allow_large_results` and `not dry_run` branch of `GbqDataLoader.read_gbq_query` to `bf_read_gbq_query.execute_and_wrap_query(...)` passing `bqclient=self._bqclient`, `publisher=self._publisher`, `session_resolver=lambda _loc: self._session`, and `session_for_labels=self._session`.
    *   **PR 1B:** Extract `prepare_query_job_config(configuration)` as a module-level (or reusable) helper so `bigframes/session/colab.py` applies the exact same `maximum_bytes_billed` and `extra_query_labels` logic without duplicating `_prepare_job_config`.
    *   **PR 3A:** Remove `self._clock.sync()` from `GbqDataLoader.__init__` (line 307); `BigQuerySyncedClock.get_time()` already lazy-syncs on first call.
    *   **PR 3A:** Add optional `dry_run_job: Optional[bigquery.QueryJob] = None` parameter to `read_gbq_query` and `_query_to_destination`; when supplied, skip the redundant dry run inside `_query_to_destination` and reuse `dry_run_job.statement_type` and `dry_run_job.schema`.
    *   **PR 3B:** In `_prepare_job_config` (and the shared helper), merge `bigframes.options.compute.extra_query_labels` into `job_config.labels` when present (without mutating the user's dict).
    *   **PR 3C:** Add `close(self) -> None` on `GbqDataLoader` calling `self._threadpool.shutdown(wait=False)`.

#### 6. `bigframes/session/colab.py` (Create — PR 1B, updated PR 3A)

*   **Type / Scope:** Coordinator module for `bpd._read_gbq_colab` multi-region dispatch.
*   **Proposed Changes:**
    *   **PR 1B:** Implement `read_gbq_colab(query_or_table, *, callback=None, pyformat_args=None, dry_run=False) -> DataFrame | pandas.Series` (and overloaded type signatures):
        1.  Call `pyformat.inspect_template_inputs(query_or_table, pyformat_args)`.
        2.  Validate anchor conflicts before issuing any RPC or creating temp views:
            *   If referenced `bigframes_dfs` contain more than one distinct `Session` (by object identity `is not`), raise `ValueError` listing variable names and `session._location` values.
            *   If `(options.bigquery._location_is_explicit or options.bigquery.use_regional_endpoints)` and any referenced `{bf_df}` has a session whose location differs (case-insensitive) from `options.bigquery.location` (when non-`None`), raise `ValueError` naming the variable, its session location, and the explicit configured location.
        3.  **Path 1 (`{bf_df}` anchored):** Call `anchor_session._read_gbq_colab(query_or_table, callback=callback, pyformat_args=pyformat_args, dry_run=dry_run)`.
        4.  **Path 2 (explicit `location` or `use_regional_endpoints` anchored):** When `not dry_run`, enable `options.bigquery.enable_polars_execution = True` if `not options.bigquery._session_started` and Polars is installed (ignoring `PreviewWarning`). Resolve `session = global_session.get_session_for_location(options.bigquery.location, enable_polars=True)` (raising `LOCATION_NEEDED_FOR_REP_MESSAGE` if `use_regional_endpoints` is set without `location`) and delegate to `session._read_gbq_colab(...)`.
        5.  **Path 3 (unanchored, `dry_run=True`):** Format via `pyformat.pyformat(query_or_table, pyformat_args=pyformat_args, dry_run=True)`, run `bqclient.query(formatted, job_config=dry_run_config)` on the locationless `bqclient` (never holding locks across the RPC), log benchmark stats if `BIGFRAMES_PERFORMANCE_LOG_NAME` is set, and return `dry_runs.get_query_stats_with_inferred_dtypes(job, (), ())`.
        6.  **Path 4 (unanchored, `dry_run=False`, `has_pandas_df or options._allow_large_results`):** Enable `options.bigquery.enable_polars_execution = True` if `not options.bigquery._session_started` and Polars is installed. Run the locationless dry run (same as Path 3) to obtain `dry_run_job`, resolve `session = global_session.get_session_for_location(dry_run_job.location, enable_polars=True)`, and delegate to `session._read_gbq_colab(...)`.
        7.  **Path 5 (unanchored, `dry_run=False`, no `{pd_df}`, `not options._allow_large_results`):** Enable `options.bigquery.enable_polars_execution = True` if `not options.bigquery._session_started` and Polars is installed. Format via `pyformat.pyformat(query_or_table, pyformat_args=pyformat_args, session=None, dry_run=False)`. Record `bigframes-api` label `"read_gbq_colab"`, build `job_config` with `useQueryCache=True` via the shared `prepare_query_job_config` helper, construct a per-call scoped `Publisher` subscribed to `formatting_helpers.create_progress_callback()` (plus `callback` in a `with` block if supplied), and invoke `execute_and_wrap_query(...)` on the locationless `bqclient` with `session_resolver=lambda loc: global_session.get_session_for_location(loc, enable_polars=True)`, `index_col=DefaultIndexKind.NULL`, `force_total_order=False`.
    *   **PR 1B note on locationless client:** Construct the uncached locationless `ClientsProvider`/`bqclient` via a small helper in `bigframes/session/clients.py` or `bigframes/core/global_session.py` (rather than adding a `location=` override to `api._get_bqclient_and_project`, which would invert the `pandas.io.api` -> `session.colab` dependency). Guard against calling it when `use_regional_endpoints=True` so callers never receive the misleading `LOCATION_NEEDED_FOR_REP_MESSAGE` when `options.bigquery.location` is set.
    *   **PR 3A:** Replace that uncached locationless client helper with cached `global_session.get_locationless_bqclient_and_project()`, and pass `dry_run_job` through in Path 4 when `options._allow_large_results` is `True`.

#### 7. `bigframes/pandas/io/api.py` (Modify — PR 0B, PR 1B, PR 2A)

*   **Type / Scope:** Public `bigframes.pandas` I/O entry points.
*   **Proposed Changes:**
    *   **PR 0B (Done):** In `_set_default_session_location_if_possible_deferred_query`, snapshot `bq_options = config.options.bigquery`, guard on `location is not None` and `_location_is_explicit` (avoiding truthiness bugs on `""`), and call `bq_options._set_auto_location(...)` instead of assigning `config.options.bigquery.location = ...`. In `_get_bqclient_and_project`, drop the redundant local `clients` import and snapshot `config.options.bigquery` fields before calling `resolve_credentials_and_project` (keeping its 0-argument signature; no `location=` override).
    *   **PR 1B:** Replace `_read_gbq_colab` body with a thin delegation to `bigframes.session.colab.read_gbq_colab(...)`, keeping the existing `@overload` signatures and docstring. Keep `_run_read_gbq_colab_sessionless_dry_run` as a thin compatibility wrapper (used directly by `tests/system/small/pandas/test_read_gbq_colab.py:325`).
    *   **PR 2A:** Change the early-return guard in `_set_default_session_location_if_possible_deferred_query` from `config.options.bigquery._session_started` to `global_session.has_global_session()`, and move the BigQuery dry-run / `get_table` RPC outside `_default_location_lock` (re-checking `has_global_session()` and `location` under the lock before writing `_set_auto_location`).

#### 8. `bigframes/session/__init__.py` (Modify — PR 2A, PR 2B, PR 3A, PR 3C)

*   **Type / Scope:** `Session` class and `_ExecutionHistory` helper.
*   **Proposed Changes:**
    *   **PR 2A:** Factor `Session.close(self)` to delegate to `self._close(publish_event=True)` so `global_session.close_session()` can close auxiliary sessions with `publish_event=False` without changing the public `Session.close()` signature.
    *   **PR 2B:** Factor the filtering logic (`events`, `job_ids`, `all_cells`) out of `Session.execution_history` into `_ExecutionHistory.from_jobs(jobs, *, events=None, job_ids=None, all_cells=True)` so `global_session.execution_history()` and `Session.execution_history()` share one implementation. Update `_ExecutionHistory._repr_html_()` to include `"location"` in `cols` and display `query_id` when `job_id` is `None`.
    *   **PR 3A:** Accept optional `_dry_run_job: Optional[bigquery.QueryJob] = None` in `Session._read_gbq_colab` and forward it to `self._loader.read_gbq_query(...)`.
    *   **PR 3C:** In `Session._close`, shut down `self._loader.close()`, `self._clients_provider.close()`, and `self._publisher.close()` (after publishing `SessionClosed` when `publish_event=True`), guarded with `getattr` for mock/partial sessions.

#### 9. `bigframes/core/bigframe_node.py` (Modify — PR 2A)

*   **Type / Scope:** Expression tree node base class.
*   **Proposed Changes:**
    *   **PR 2A:** In `BigFrameNode.session` (lines 90–91), fix the typo in `"Cannot use combine sources from multiple sessions."` to `"Cannot combine sources from multiple sessions..."`, listing the unique BigQuery locations (e.g., `sorted({getattr(s, "_location", "unknown") for s in sessions})`) and noting that cross-region combinations require converting small results via `.to_pandas()`.

#### 10. `bigframes/session/metrics.py` (Modify — PR 2B)

*   **Type / Scope:** Execution metrics and job metadata dataclasses.
*   **Proposed Changes:**
    *   **PR 2B:** Add a thread-safe module-level monotonic counter (`_sequence_counter = itertools.count(1)`) and a private field `_sequence_id: int` (default factory pulling the next counter value) on `JobMetadata`. Provide `to_dict()` (omitting `_sequence_id`) for `_ExecutionHistory`.
    *   **PR 2B:** In `JobMetadata.from_row_iterator`, resolve `project` via `getattr(row_iterator, "project", None) or getattr(row_iterator, "_billing_project", None)` so jobless queries populate `project` instead of `None`.

#### 11. `bigframes/session/_io/bigquery/__init__.py` (Modify — PR 3B)

*   **Type / Scope:** Low-level BigQuery I/O helpers.
*   **Proposed Changes:**
    *   **PR 3B:** In `add_and_trim_labels` (lines 253–269), merge `extra_query_labels` (when provided) into `job_config.labels` before calling `create_job_configs_labels` so the parameter is no longer silently ignored.

#### 12. `third_party/bigframes_vendored/pandas/_config/config.py` (Modify — PR 3C)

*   **Type / Scope:** Vendored `option_context` context manager.
*   **Proposed Changes:**
    *   **PR 3C:** Record `self._owns_bigquery_thread_local: bool` in `__enter__` (set to `True` only when this context transitions `options.is_bigquery_thread_local` from `False` to `True` via a `bigquery.*` option). In `__exit__`, call `close_session()` and clear `_local.bigquery_options = None` only when `self._owns_bigquery_thread_local` is `True`, preventing inner non-`bigquery.*` contexts (such as `option_context('display.progress_bar', None)`) from closing an outer thread-local BigQuery session.

#### 13. `bigframes/core/events.py` (Modify — PR 3C)

*   **Type / Scope:** Event publisher for progress and telemetry callbacks.
*   **Proposed Changes:**
    *   **PR 3C:** Change `Publisher._executor` from eager instantiation in `__init__` to `Optional[concurrent.futures.Executor] = None`, creating `ThreadPoolExecutor()` lazily under `self._subscribers_lock` on the first `publish_async()` call. Add `Publisher.close(self) -> None` to shut down `_executor` with `wait=False` if it was created.

#### 14. `bigframes/session/clients.py` (Modify — PR 3C)

*   **Type / Scope:** Lazy Google Cloud client factory.
*   **Proposed Changes:**
    *   **PR 3C:** Add `ClientsProvider.close(self) -> None` to close any already-initialized clients (`_bqclient.close()`, gRPC transport `close()` on initialized storage/connection/functions/resource-manager clients, and `_storageclient.close()`), without triggering lazy initialization of untouched clients.

#### 15. `bigframes/testing/mocks.py` (Modify — PR 1A, PR 1B)

*   **Type / Scope:** Shared unit-test session/DataFrame mock helper.
*   **Proposed Changes:**
    *   **PR 1A:** Update `create_dataframe` (line 185) to register the mock `session` in the active `_SessionPool` (as well as `_global_session` if kept for compatibility) so tests calling `create_dataframe` and `_read_gbq_colab` observe consistent pool state.
    *   **PR 1B:** Configure `type(rows).location = mock.PropertyMock(return_value=location)` and `type(query_job).location = mock.PropertyMock(return_value=location)` inside `create_bigquery_session`, and allow configuring whether `query_and_wait_mock` simulates a jobless response (`job_id=None`) or job-backed response (`job_id="test-job"`).

#### 16. `tests/unit/core/test_pyformat.py` (Modify — PR 0A, PR 1B)

*   **Type / Scope:** Unit tests for SQL template formatting.
*   **Proposed Changes:**
    *   **PR 0A (Done):** Add tests for `_pandas_df_to_sql_dry_run` with unnamed `RangeIndex` (omitted), named single `Index` (including spaces and column-name collision), unnamed index alongside a `bigframes_unnamed_index` column, `MultiIndex` (named, partially unnamed, all unnamed, and single-level named), 0-column DataFrames (unnamed, named, and `MultiIndex`), and `MultiIndex` columns (with named single `Index` and `MultiIndex` row indexes), plus non-mutation assertions and a schema-parity test against `session.read_pandas(..., write_engine="_deferred")`.
    *   **PR 1B:** Add tests for `inspect_template_inputs` verifying unreferenced DataFrames in `pyformat_args` are ignored, BigLake/Iceberg and regular `{bf_df}` are detected, `{pd_df}` sets `has_pandas_df=True`, and missing keys defer to `pyformat()`.

#### 17. `tests/unit/_config/test_bigquery_options.py` (Modify — PR 0B)

*   **Type / Scope:** Unit tests for `BigQueryOptions`.
*   **Proposed Changes:**
    *   **PR 0B (Done):** Verify `_location_is_explicit` is `False` by default and read-only, `True` when passed to `__init__` or assigned via `options.location = "EU"`, `False` when reset to `None`, unchanged (`False`) after `_set_auto_location("us")`, rejects invalid `_LocationState(None, True)`, no-ops in `_set_auto_location` when already explicit/set/started/empty/`None`, supports case-insensitive explicit promotion while started, emits no `UnknownLocationWarning` for unknown server-returned regions in `_set_auto_location`, asserts `REP_ENABLED_BIGQUERY_LOCATIONS <= BIGQUERY_REGIONS`, and preserves `location` + `_location_is_explicit` (including auto-detected `("US", False)`) across `copy.deepcopy` and `Options._init_bigquery_thread_local()`.

#### 18. `tests/unit/core/test_global_session.py` (Create — PR 1A, PR 2A, PR 2B, PR 3A)

*   **Type / Scope:** Unit tests for `_SessionPool` and `global_session` helpers (currently uncovered by direct unit tests).
*   **Proposed Changes:**
    *   **PR 1A:** Case-insensitive pooling (`"US"` vs. `"us"`), single-session invariant with `primary_session`, `_session_started = True` on auxiliary session creation without setting `primary_session` or `options.location`, pass-through of `kms_key_name` / `client_endpoints_override` / `bq_connection`, concurrent thread creation race (redundant session closed), worker-thread `is_bigquery_thread_local` without `AttributeError`, `_GlobalSessionContext` isolation, and `close_session()` closing all remaining sessions and resetting `_session_started = False` when one session raises `GoogleAPICallError`.
    *   **PR 2A:** Lazy adoption in `get_global_session()` when `sessions_by_location` matches vs. differs from explicit/project-default location, and suppressed `SessionClosed` event on auxiliary teardown.
    *   **PR 2B:** `execution_history()` returns empty without booting `_global_session`, merges across primary + auxiliary + Polars (`creation_time=None`) in `_sequence_id` order, and preserves per-session `_metrics.execution_count`.
    *   **PR 3A:** Cached locationless `bqclient` reuse and invalidation on option/credential fingerprint change, plus closure on `close_session()`.

#### 19. `tests/unit/session/test_colab.py` (Create — PR 1B, PR 3A)

*   **Type / Scope:** Unit tests for 5-path adaptive dispatch in `bigframes/session/colab.py`.
*   **Proposed Changes:**
    *   **PR 1B:** Cover all 5 dispatch paths (Path 1 `{bf_df}`, Path 2 explicit `location` and REP-without-location error, Path 3 unanchored `dry_run=True` after session start, Path 4 `{pd_df}` and `allow_large_results=True` dry-run probe, Path 5 1-RPC fast path with jobless inline, job-backed DDL/DML, and job-backed spilled table outcomes). Verify fail-fast `ValueError` before temp-view creation for multi-session `{bf_df}` (including two sessions in the *same* location) and explicit-`location` vs. `{bf_df}` mismatch. Verify `callback` events, `bigframes-api=read_gbq_colab` label, and `maximum_bytes_billed` on Path 5.
    *   **PR 3A:** Verify Path 4 forwards `dry_run_job` to `Session._read_gbq_colab` when `allow_large_results=True` so only one dry run executes.

#### 20. `tests/unit/pandas/io/test_api.py` (Modify — PR 0B, PR 1B, PR 2A)

*   **Type / Scope:** Unit tests for `bigframes.pandas.io.api`.
*   **Proposed Changes:**
    *   **PR 0B (Done):** Assert `_set_default_session_location_if_possible` leaves `options.bigquery._location_is_explicit is False` (across query, `INFORMATION_SCHEMA`, table, and 4-part lakehouse table paths), handles `job.location is None`, and does not overwrite explicit `location = ""` (using `option_context` to avoid leaking global state in new tests).
    *   **PR 1B:** Update `test_read_gbq_colab_calls_set_location` and `test_read_gbq_colab_dry_run_doesnt_call_set_location` (which currently leaves `_get_bqclient_and_project` / auth unmocked and fails standalone when `_session_started` is `False`) to verify delegation to `bigframes.session.colab.read_gbq_colab` (without eagerly binding `options.bigquery.location`), while keeping `test_read_gbq_colab_does_not_leak_warning_filter` and `test_read_gbq_colab_dry_run_doesnt_authenticate_multiple_times` passing.
    *   **PR 2A:** Verify `_set_default_session_location_if_possible` still runs when an auxiliary session set `_session_started = True` while `has_global_session()` is `False`.

#### 21. `tests/unit/session/test_read_gbq_colab.py` (Modify), `tests/unit/session/test_metrics.py` (Modify), `tests/unit/core/test_events.py` (Create) (PR 2A, PR 2B, PR 3B, PR 3C)

*   **Type / Scope:** Targeted unit tests for metrics, error messages, labels, and lazy publisher teardown.
*   **Proposed Changes:**
    *   **PR 2A:** Update/add assertions for `BigFrameNode.session` multi-session error message wording and locations.
    *   **PR 2B:** Test `JobMetadata.from_row_iterator` `_billing_project` fallback, monotonic `_sequence_id` ordering (with Polars `creation_time=None`), and `_ExecutionHistory._repr_html_()` rendering `location` and `query_id` fallback.
    *   **PR 3B:** Assert `compute.extra_query_labels` (e.g., `{'bigframes-connector': 'sql-cell'}`) is attached to `QueryJobConfig.labels` in `GbqDataLoader` and `add_and_trim_labels`.
    *   **PR 3C:** Assert `Publisher._executor` stays `None` for synchronous `publish()` calls, is created on `publish_async()`, and shuts down on `close()`.

#### 22. `tests/system/small/pandas/test_read_gbq_colab.py` & `tests/system/small/session/test_read_gbq_colab.py` & `tests/system/small/test_pandas_options.py` (Modify — PR 0A, PR 1B, PR 2A, PR 2B, PR 3C)

*   **Type / Scope:** Live BigQuery system tests (reusing existing `US` and `asia-northeast1` test datasets in `tests/system/conftest.py` and `us-west3` DDL cleanup; no new GCP infrastructure required).
*   **Proposed Changes:**
    *   **PR 0A (Done):** Add a separate `test_read_gbq_colab_sessionless_dry_run_includes_named_index` test covering named-index and `MultiIndex` DataFrames and asserting the returned `columnDtypes` keys match the expected column order (keeping `test_read_gbq_colab_sessionless_dry_run_generates_valid_sql_for_local_dataframe` focused on BigQuery data types).
    *   **PR 1B:** Add multi-region system tests covering CUJ 1 (query `US` -> `dry_run=True` + `dry_run=False` single-statement `CREATE SCHEMA ... OPTIONS(location='us-west3')` and query `asia-northeast1`, verifying `df_us` stays valid), CUJ 2 (same-region inline + spilled join), CUJ 3 (`{pd_df}` <= 5 KB and > 5 KB with named index joined in `asia-northeast1`, `{bf_df}` anchoring, multi-session conflict error), and CUJ 4 (explicit `location="EU"` rejects `US` query; mutating `project`/`credentials` fails after auxiliary session starts until `close_session()`).
    *   **PR 2A / PR 2B:** Add system tests covering CUJ 6 (SQL Cell runs first, then `get_global_session()` adopts matching session) and CUJ 5 (`bigframes.execution_history()` merges `US` and `asia-northeast1` queries with `location` and `query_id`, and `close_session()` cleans up all sessions).
    *   **PR 3C:** Add regression test in `test_pandas_options.py` for nested `option_context("bigquery.location", None)` wrapping `option_context("display.progress_bar", None)`.

---

### Verification Plan

*   **Unit Tests (run per PR):**
    *   `pytest tests/unit/core/test_pyformat.py tests/unit/core/test_global_session.py tests/unit/core/test_events.py tests/unit/_config/ tests/unit/session/test_colab.py tests/unit/session/test_read_gbq_colab.py tests/unit/pandas/io/test_api.py`
    *   Full unit suite before merging PR 1B and PR 2A: `nox -s unit` (or `pytest tests/unit`).
*   **Static Analysis & Linting (run per PR):**
    *   Repository standard checks via `nox -r -s format lint lint_setup_py` (`ruff` formatting and linting) and `nox -r -s pyrefly` (static typing on overloaded `_read_gbq_colab` signatures and `_SessionPool`).
*   **System / Integration Tests (run per PR touching BigQuery I/O):**
    *   `pytest tests/system/small/pandas/test_read_gbq_colab.py tests/system/small/session/test_read_gbq_colab.py tests/system/small/test_pandas_options.py tests/system/large/test_location.py`
*   **Pre-Release Notebook Validation (required — no release gate):**
    *   Execute all planned launch sample notebooks end-to-end in Colab against a pre-release `bigframes` wheel in:
        1.  A `US`-default project, and
        2.  A non-`US`-default / Google Cloud Express Mode project restricted by `gcp.resourceLocations` (e.g., `us-west3` / `europe-west1`), verifying both editor dry-run cost estimation and execution of follow-up regional SQL Cells.
    *   Execute a manual/automated multi-region notebook exercising CUJ 1–6 (including `%%bqsql`, Data Explorer `bpd.read_gbq` -> SQL Cell DDL, inline + spilled merge, `{pd_df}` with named index, `bigframes.execution_history()`, and `bpd.close_session()`).
    *   Inspect BigQuery job history and `tests/benchmark/read_gbq_colab/` latency benchmarks to confirm 1-RPC behavior on unanchored SQL Cells without `{pd_df}` and zero `bigframes-loader` / `Publisher` thread growth after repeated `close_session()` cycles (post-PR 3C).

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
