# Engineering backlog

Only current, verified follow-ups belong here. Historical Day 1 items are removed.

- Type checking: reduce remaining legacy inference findings without weakening checks; add stubs only where packages publish them.
- Concurrency: test `spawn` versus `fork` multiprocessing start method before changing ingestion; current tests report fork deprecation on multi-threaded processes.
- Database: full backend independence needs SQL-dialect work + canonical-table loading + a second tested backend. `core.storage` currently isolates DuckDB connections + scans; it is not proof of multi-database SQL portability.
- Packaging: decide repo-root-only operation versus standalone wheel. Standalone packaging needs relocated `config`, `profiles`, and runtime resource discovery. App static + catalog data are included.
- Performance: profile feature-building repeated per horizon + query before adding caches; preserve point-in-time + label guards.
- Research outputs: separate generated artifacts from source only after retention + regeneration commands are agreed; no outputs are removed.
