# ADR-0004 — Bounded Python dataset factory

**Status** Accepted for Phase 02.

Use explicit source allowlists and Git pins, standard-library Python parsing, a temporary SQLite catalog, and deterministic JSONL shards. These choices fit the target Windows machine and the existing dependency set. The catalog spills source rows, provenance, duplicate candidates and connectivity to disk. The streaming reader keeps one record plus shard metadata in memory.

Enforce source, byte, time and disk limits before publication. Stage a complete dataset next to its final destination, verify the artifacts, then publish with a same-volume directory rename. A process can restart by rebuilding the version from its pinned inputs. Concurrent builders may reuse the first published output when the fingerprints match. Keep volatile telemetry outside the fingerprint and retain full provenance for alias rows.

Use approximate MinHash candidate discovery and exact Jaccard scoring for qualifying token sets. Keep each connected source component intact. The first pilot deliberately uses a small reviewed set. A larger pilot can add reviewed sources under the same policy and benchmark scaling before introducing a columnar export.
