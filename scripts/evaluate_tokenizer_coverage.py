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
MULTILINGUAL_EXTENSION = {
    "english": ("Please record the measured temperature at sunrise.", "After a short delay, both files arrived intact.",
                "Rain fell on the library steps throughout the afternoon."),
    "gujarati": ("સૂર્યોદય સમયે માપેલું તાપમાન નોંધો.", "થોડા વિલંબ પછી બંને ફાઇલો સુરક્ષિત રીતે પહોંચી.",
                 "બપોર દરમિયાન પુસ્તકાલયની બહાર વરસાદ પડ્યો."),
    "hindi": ("सूर्योदय के समय मापा गया तापमान दर्ज करें।", "थोड़ी देर बाद दोनों फ़ाइलें सुरक्षित पहुँचीं।",
              "दोपहर भर पुस्तकालय की सीढ़ियों पर बारिश होती रही।"),
    "bengali": ("সূর্যোদয়ের সময় মাপা তাপমাত্রা লিখে রাখুন।", "কিছুটা দেরির পর দুটি ফাইলই অক্ষত অবস্থায় পৌঁছেছে।",
                "বিকেল জুড়ে গ্রন্থাগারের সিঁড়িতে বৃষ্টি পড়ছিল।"),
    "tamil": ("சூரிய உதயத்தில் அளந்த வெப்பநிலையைப் பதிவு செய்யுங்கள்.", "சிறிது தாமதத்துக்குப் பின் இரண்டு கோப்புகளும் சேதமின்றி வந்தன.",
              "பிற்பகல் முழுவதும் நூலகப் படிகளில் மழை பெய்தது."),
    "mixed_script": ("વાંચો: temperature = 21.5°C", "हस्ताक्षर सत्यापित करें: hash_digest", "বাংলা ১২৩, தமிழ் ௪௫௬, English 789"),
}


def evaluate(tokenizer: ByteBPE, probes: dict[str, tuple[str, ...]]) -> dict:
    coverage = {}
    for label, samples in probes.items():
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
    parser.add_argument("--extended", action="store_true", help="Evaluate the multilingual version 2 probe suite")
    args = parser.parse_args()
    probes = {key: PROBES.get(key, ()) + samples for key, samples in MULTILINGUAL_EXTENSION.items()} if args.extended else {}
    probes = {**PROBES, **probes}
    atomic_write_json(args.output, {"schema_version": 2 if args.extended else 1, "probe_samples": probes,
                                   "results": [evaluate(ByteBPE.load(path), probes) for path in args.tokenizers]})


if __name__ == "__main__":
    main()
