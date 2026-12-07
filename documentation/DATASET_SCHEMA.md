# Dataset schema 1.0.0

Each UTF-8 JSONL line is one Python record. Files are ordered by record ID within each split, then partitioned into consecutively numbered shards. A new schema revision is required for incompatible fields.

| Fields | Meaning |
| --- | --- |
| `schema_version`, `language`, `record_id` | Format version, `python`, deterministic SHA-256 of source ID, repository, revision, path, and raw content hash |
| `source_id`, `source_family`, `repository`, `source_url`, `source_revision`, `original_path` | Immutable source provenance and source-family grouping |
| `license_id`, `license_evidence`, `attribution_ref` | Verified source policy identifier, notice file, and corresponding attribution record |
| `raw_sha256`, `normalized_sha256`, `byte_length`, `code` | Original SHA-256 and byte length, and normalized UTF-8 code with its separate SHA-256 |
| `quality` | Line, character, lexical-token, function, class and docstring counts |
| `duplicate_group`, `split_group`, `split` | Duplicate representative ID, connected source group and assigned partition |

`attribution.jsonl` preserves every accepted occurrence before deduplication, including source and license evidence for removed aliases. `rejections.jsonl` contains hashed candidate IDs, source IDs, disposition and reasons. `LICENSE_NOTICES/` contains reviewed notice bytes. `statistics.json` contains stable aggregate counts. `measurements.json` records elapsed time, throughput and sampled process RSS outside the content identity.

`manifest.json` records file hashes, record counts, source revisions and notices, split counts, parser version, complete byte total and a hash of deterministic configuration. The fingerprint is SHA-256 over the canonical manifest with its fingerprint field omitted. This binds the exact ordered shards and indexed artifacts. A trusted expected fingerprint is the reference for detecting a rewritten, self-consistent manifest.
