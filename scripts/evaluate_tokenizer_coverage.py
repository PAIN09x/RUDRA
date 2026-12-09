"""Compare existing byte BPE tokenizers on a fixed multilingual diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from indian_ai_lab.tokenizer import ByteBPE
from indian_ai_lab.utils.validation import atomic_write_json

PROBES = {
    "english": ("The night bus stopped beside the quiet canal.", "We compared both results before writing the report."),
    "gujarati": ("સાંજની બસ નહેર પાસે ઊભી રહી.", "અહેવાલ લખતાં પહેલાં અમે બંને પરિણામોની સરખામણી કરી."),
    "hindi": ("शाम की बस नहर के पास रुकी।", "रिपोर्ट लिखने से पहले हमने दोनों परिणामों की तुलना की।"),
    "code": ("def running_total(values):\n    return sum(values, start=0)\n", "const ok = records.every(({id}) => id > 0);"),
    "math": ("Calculate (17 × 23) − 91.", "If x² = 49 and x < 0, determine x."),
}


def evaluate(tokenizer: ByteBPE) -> dict:
    coverage = {}
    for label, samples in PROBES.items():
        groups = [tokenizer.encode(sample) for sample in samples]
        totals = [len(ids) for ids in groups]
        count = sum(totals)
        size_bytes = sum(len(sample.encode("utf-8")) for sample in samples)
        fields = sum(len(sample.split()) for sample in samples)
        round_trip = all(tokenizer.decode(ids) == sample for ids, sample in zip(groups, samples, strict=True))
        if not round_trip:
            raise ValueError(f"Tokenizer failed round-trip preservation for {label}")
        coverage[label] = {"tokens_per_sample": totals, "utf8_bytes": size_bytes, "tokens_per_utf8_byte": count / size_bytes,
                           "tokens_per_whitespace_field": count / fields,
                           "single_byte_token_count": sum(token < 256 for ids in groups for token in ids),
                           "round_trip_exact": round_trip}
    return {"identity": asdict(tokenizer.identity), "coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizers", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    atomic_write_json(args.output, {"schema_version": 1, "probe_samples": PROBES,
                                   "results": [evaluate(ByteBPE.load(path)) for path in args.tokenizers]})


if __name__ == "__main__":
    main()
