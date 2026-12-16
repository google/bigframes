# Design Documents & Specifications

Living architecture, policy, and feature specifications for `bigframes`. These files live outside `docs/` so Sphinx documentation builds and PyPI source distributions exclude them.

| Document | Status | Date | Author | Scope |
| :--- | :--- | :--- | :--- | :--- |
| [`2026-12-16-multi-region-sql-cells.md`](./2026-12-16-multi-region-sql-cells.md) | Draft | 2026-12-16 | Tim Swena | Multi-region execution for Colab SQL Cells (`bpd._read_gbq_colab`) via a per-location session pool, unbound `jobs.query` dispatch, lazy global session reuse, unified `bigframes.execution_history()`, and 4-phase rollout |
| [`bigframes-bigquery-generator.md`](./bigframes-bigquery-generator.md) | Active | — | — | Code generation workflow for `bigframes.bigquery` submodules and unit tests from YAML definitions |
| [`bigframes-bigquery-contributing.md`](./bigframes-bigquery-contributing.md) | Active | — | — | Input/output type mapping policies between GoogleSQL functions/operations and `bigframes.bigquery` Python APIs |
| [`2025-08-11-anywidget-align-text.md`](./2025-08-11-anywidget-align-text.md) | Active | 2025-08-11 | — | Left-aligning text and right-aligning numeric values in anywidget HTML table rendering |
| [`2025-08-04-geoseries-scalars.md`](./2025-08-04-geoseries-scalars.md) | Draft | 2025-08-04 | — | Checklist specification for implementing `GeoSeries` scalar operators and BigQuery `GEOGRAPHY` functions |
| [`TEMPLATE.md`](./TEMPLATE.md) | Active | — | — | Starting template for new feature and bug specifications |

## Conventions

*   **Living documents:** Update active designs in the same PR when repository behavior changes, and reconcile drift with the `/egm-drift` skill ([Elephant-Goldfish Model](https://github.com/google/elephant-goldfish-model)).
*   **Statuses:** Use `Draft`, `Approved`, `Active`, or `Superseded`. Every design except `Superseded` designs is maintained as a living document.
*   **Superseded designs:** Stop syncing once replaced, set status to `Superseded`, and link directly to the replacement design document in both the document header and the table above.
*   **Links:** Use relative Markdown links in `.md` files (`./`, `../`, `../../`) and absolute `https://github.com/googleapis/google-cloud-python/blob/main/packages/bigframes/...` anonymous links (`__`) when referencing these files from Sphinx `.rst` docs.
