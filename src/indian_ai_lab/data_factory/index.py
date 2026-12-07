"""Disk-backed exact and approximate duplicate indexing and split assignment."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from indian_ai_lab.data_factory.config import SPLITS, FactoryConfig, digest
from indian_ai_lab.data_factory.filtering import band_keys
from indian_ai_lab.data_factory.sources import Rejected


class DatasetIndex:
    def __init__(self, path: Path, config: FactoryConfig) -> None:
        self.db = sqlite3.connect(path)
        self.config = config
        self.db.executescript("""
            PRAGMA cache_size = -4096;
            PRAGMA temp_store = FILE;
            CREATE TABLE records (
                id TEXT PRIMARY KEY, hash TEXT, family TEXT, repository TEXT, payload TEXT,
                shingles TEXT, private INTEGER, duplicate_group TEXT, split_group TEXT
            );
            CREATE INDEX record_hash ON records(hash, private, id);
            CREATE TABLE bands (band TEXT, id TEXT, PRIMARY KEY (band, id)) WITHOUT ROWID;
            CREATE TABLE links (id TEXT PRIMARY KEY, parent TEXT) WITHOUT ROWID;
            CREATE TABLE splits (id TEXT PRIMARY KEY, split TEXT) WITHOUT ROWID;
        """)

    def close(self) -> None:
        self.db.close()

    def root(self, key: str) -> str:
        seen = []
        while True:
            row = self.db.execute("SELECT parent FROM links WHERE id=?", (key,)).fetchone()
            if row is None:
                break
            seen.append(key)
            key = row[0]
        self.db.executemany("UPDATE links SET parent=? WHERE id=?", ((key, item) for item in seen))
        return key

    def _union(self, left: str, right: str) -> None:
        first, second = sorted((self.root(left), self.root(right)))
        if first != second:
            self.db.execute("INSERT INTO links VALUES (?, ?)", (second, first))

    def _similar(self, shingles: set[int], bands: list[str]) -> list[tuple[str, int]]:
        if not bands:
            return []
        placeholders = ",".join("?" for _ in bands)
        candidates = self.db.execute(
            f"SELECT DISTINCT id FROM bands WHERE band IN ({placeholders}) ORDER BY id LIMIT ?",
            (*bands, self.config.limits.near_candidates + 1),
        ).fetchall()
        if len(candidates) > self.config.limits.near_candidates:
            raise Rejected("near_candidate_limit", True)
        similar = []
        for (candidate,) in candidates:
            serialized, private = self.db.execute(
                "SELECT shingles, private FROM records WHERE id=?", (candidate,),
            ).fetchone()
            other = set(json.loads(serialized))
            if 100 * len(shingles & other) >= self.config.near_threshold_percent * len(shingles | other):
                similar.append((candidate, private))
        return similar

    def add(self, payload: dict[str, Any], shingles: set[int], *, private: bool = False) -> tuple[int, int]:
        identity = payload["record_id"]
        normalized_hash = payload["normalized_sha256"]
        exact = self.db.execute(
            "SELECT id, private FROM records WHERE hash=? ORDER BY private DESC, id LIMIT 1", (normalized_hash,),
        ).fetchone()
        if exact and exact[1] and not private:
            raise Rejected("private_reference_overlap", True)
        bands = band_keys(shingles)
        # Exact copies share the first copy's bands and neighbors.
        similar = [] if exact else self._similar(shingles, bands)
        if not private and any(is_private for _, is_private in similar):
            raise Rejected("private_reference_overlap", True)
        self.db.execute(
            "INSERT INTO records VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
            (identity, normalized_hash, payload.get("source_family"), payload.get("repository"),
             None if private else json.dumps(payload, ensure_ascii=False), json.dumps(sorted(shingles)), int(private)),
        )
        if not exact:
            self.db.executemany("INSERT INTO bands VALUES (?, ?)", ((band, identity) for band in bands))
        merged_groups = 0
        if not private:
            matches = [(exact[0], 0)] if exact else similar
            if exact is None:
                merged_groups = len({self.root(f"d/{neighbor}") for neighbor, _ in matches})
            for neighbor, _ in matches:
                self._union(f"d/{identity}", f"d/{neighbor}")
        self.db.commit()
        return int(exact is not None), merged_groups

    def assign(self) -> dict[str, int]:
        rows = self.db.execute("SELECT id, family, repository FROM records WHERE private=0 ORDER BY id")
        for identity, family, repository in rows:
            duplicate = self.root(f"d/{identity}")[2:]
            self.db.execute("UPDATE records SET duplicate_group=? WHERE id=?", (duplicate, identity))
            self._union(f"s/duplicate/{duplicate}", f"s/family/{family}")
            self._union(f"s/family/{family}", f"s/repository/{repository}")

        for identity, duplicate in self.db.execute("SELECT id, duplicate_group FROM records WHERE private=0"):
            group = digest(self.root(f"s/duplicate/{duplicate}"))
            self.db.execute("UPDATE records SET split_group=? WHERE id=?", (group, identity))

        groups = self.db.execute("""
            SELECT split_group, COUNT(*) FROM records
            WHERE id=duplicate_group GROUP BY split_group
        """).fetchall()
        total = sum(count for _, count in groups)
        targets = dict(zip(SPLITS, (total * 0.8, total * 0.1, total * 0.1), strict=True))
        records = dict.fromkeys(SPLITS, 0)
        counts = dict.fromkeys(SPLITS, 0)
        ordered = sorted(groups, key=lambda group: (-group[1], digest([self.config.split_seed, group[0]])))
        for position, (group, count) in enumerate(ordered):
            unused = [split for split in SPLITS if counts[split] == 0]
            if len(groups) < 3 or position == 0:
                split = "train"
            elif len(groups) - position == len(unused):
                split = unused[0]
            else:
                split = max(SPLITS, key=lambda key: (targets[key] - records[key]) / max(1, targets[key]))
            records[split] += count
            counts[split] += 1
            self.db.execute("INSERT INTO splits VALUES (?, ?)", (group, split))
        self.db.commit()
        return counts

    def duplication_counts(self) -> tuple[int, int]:
        total, exact_groups, near_groups = self.db.execute("""
            SELECT COUNT(*), COUNT(DISTINCT hash), COUNT(DISTINCT duplicate_group)
            FROM records WHERE private=0
        """).fetchone()
        return total - exact_groups, exact_groups - near_groups

    def rows(self, *, representatives: bool = False, split: str | None = None) -> Iterator[dict[str, Any]]:
        query = """SELECT payload, duplicate_group, split_group, splits.split FROM records
            JOIN splits ON splits.id=records.split_group WHERE private=0"""
        if representatives:
            query += " AND records.id=records.duplicate_group"
        if split is not None:
            query += " AND splits.split=?"
        for payload, group, split_group, assigned in self.db.execute(
            query + " ORDER BY records.id", () if split is None else (split,),
        ):
            record = json.loads(payload)
            record.update(duplicate_group=group, split_group=split_group, split=assigned)
            yield record
