# store

The SQLite database: one file with everything the daemon knows. The rest of the code uses one
object, `JobStore`.

The SQL is in one class per table. Each class builds on the ones whose methods it needs
(`PodTable` on `JobTable`, all of them on `Database`), and `JobStore` inherits from all.

| File | What it does |
|---|---|
| `job_store.py` | `JobStore`, and creating a job, which needs two tables |
| `database.py` | Where the file is, opening connections, how times are written |
| `db_schema.py` | The tables, as an ordered list of migrations |
| `jobs.py` | Table `jobs`: finding jobs, parents and children |
| `job_changes.py` | Table `jobs`: status, progress, limits, requeueing, archiving |
| `pods.py` | Table `pods`: the pods that serve models, and which agent is on which |
| `contexts.py` | Table `ml_contexts`: each agent's conversation |
| `artifacts.py` | Table `artifacts`: recorded inputs, outputs and logs |
| `notifications.py` | Table `notifications`: every event, and who was told |
| `meta.py` | Table `meta`: settings and the schema version |
| `errors.py` | What the store raises |

The table `cpu_runs` is the ledger. Its code is in [`money/ledger.py`](../money/README.md).

## Rules

- Every method opens its own connection and commits its own transaction. So threads and processes
  can share a store, and a kill leaves each change done or not done. Two calls are two
  transactions: order them so that stopping in between is harmless.
- The daemon isn't the only writer. `cloudctl` changes the same file, and `update_status` raises if
  someone else moved the job in the meantime.
- Outside this folder, change a status with `OrchestratorApp._transition`, not `update_status`.
- To change the schema, append a migration to `db_schema.py`, never edit an older one, and add a test
  that opens a database of the previous version (`test_migrations.py`). A database from a newer
  version is refused.
- A conversation is stored as one JSON text and rewritten on each change. `version` counts the
  changes. Only the thread that runs the agent should write it while the agent runs.

Tests: `test_store.py`, `test_migrations.py`.
