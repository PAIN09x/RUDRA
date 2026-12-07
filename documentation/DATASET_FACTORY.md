# RUDRA Python Dataset Factory

Phase 02 turns explicitly reviewed Python files into verified JSONL shards. The factory reads source as bytes, parses and compiles Python for static validation, screens it, groups duplicates, and exports whole repository/family groups to splits.

## Run on the Windows workstation

```powershell
.\scripts\start_dataset_factory.ps1
.\scripts\run_phase02_tests.ps1
```

The launcher builds `python_pilot_v001`, verifies it, and generates the offline HTML and PNGs. On the founder's machine it uses the private reference directory when present. For a fixture-only exercise, copy the config outside version control, remove the GitHub source, and select a new `dataset_id`.

```powershell
.\.venv\Scripts\rudra.exe dataset sources
.\.venv\Scripts\rudra.exe dataset build --config configs/dataset_phase02.json --private-reference-dir datasets/evaluation_private/phase02/solutions
.\.venv\Scripts\rudra.exe dataset inspect --dataset-id python_pilot_v001
.\.venv\Scripts\rudra.exe dataset stats --dataset-id python_pilot_v001
.\.venv\Scripts\rudra.exe dataset verify --dataset-id python_pilot_v001
.\.venv\Scripts\rudra.exe dataset sample --dataset-id python_pilot_v001 --split train --limit 5
.\.venv\Scripts\rudra.exe dataset report --dataset-id python_pilot_v001
```

Omit `--private-reference-dir` on a checkout without private files. A different configuration or source revision requires a new dataset ID or a separate `--store`. Rebuilding the same version and fingerprint can reuse a fully verified output directory. An interrupted build can restart with the same command. It ignores abandoned staging directories from forced process termination.

The default ceilings are 256 KiB per source file, 250 MiB of input bytes, 5,000 indexed records, 15,000 allowlisted paths and 900 seconds. The limits apply before publishing. The JSON configuration also controls free disk, working disk, network timeout, retry and lexical-token limits. GitHub downloads use public, pinned file URLs. Local Git sources use pinned blob IDs from a reviewed repository. Both use explicitly listed paths. Repository source and notice contents stay in ignored local dataset storage.

`DatasetReader` validates the manifest and streams raw records from a selected split. Persist the returned `Cursor` to resume at the next record. The cursor carries the dataset fingerprint, split, shard index, and record offset. `dataset verify --fingerprint HASH` checks against a separately recorded trusted identity.
