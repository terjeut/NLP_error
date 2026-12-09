import json
import random
from pathlib import Path
from collections import defaultdict

RAW_DIR = Path("estonian_gec/data/raw")
OUT_DIR = Path("estonian_gec/data/processed")

DEV_FILES = [
    "dev_A2.jsonl",
    "dev_B1.jsonl",
    "dev_B2.jsonl",
    "dev_C1.jsonl",
]

TEST_FILES = [
    "test_A2.jsonl",
    "test_B1.jsonl",
    "test_B2.jsonl",
    "test_C1.jsonl",
]

SEED = 42
VALIDATION_RATIO = 0.10


def load_files(files):
    records = []

    for filename in files:
        path = RAW_DIR / filename

        with path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue

                record = json.loads(line)

                if "input" not in record or "target" not in record:
                    raise ValueError(
                        f"Missing input/target: {filename}:{line_number}"
                    )

                records.append(record)

    return records


dev_records = load_files(DEV_FILES)
test_records = load_files(TEST_FILES)

# Group all development references by their original source sentence.
groups = defaultdict(list)

for record in dev_records:
    source = record["input"]

    if not source or not source.strip():
        continue

    if record["target"] is None or not record["target"].strip():
        continue

    groups[source].append({
        "input": source,
        "target": record["target"],
    })

# Identify source sentences shared with the official test set.
test_sources = {
    r["input"]
    for r in test_records
    if r["input"] and r["input"].strip()
}

overlap = set(groups) & test_sources

print("Development/test source overlap:", len(overlap))

if overlap:
    print("Excluding overlapping development sources to prevent leakage.")
    for source in overlap:
        del groups[source]

# Deterministic split by unique source sentence.
sources = list(groups.keys())
random.Random(SEED).shuffle(sources)

n_val = max(1, round(len(sources) * VALIDATION_RATIO))
val_sources = set(sources[:n_val])
train_sources = set(sources[n_val:])

train_records = [
    record
    for source in train_sources
    for record in groups[source]
]

val_records = [
    record
    for source in val_sources
    for record in groups[source]
]

# Shuffle individual pairs while preserving source grouping in the split.
random.Random(SEED).shuffle(train_records)
random.Random(SEED).shuffle(val_records)

OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_jsonl(records, filename):
    path = OUT_DIR / filename

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return path


train_path = save_jsonl(train_records, "train.jsonl")
val_path = save_jsonl(val_records, "validation.jsonl")

print("\n=== DATASET SUMMARY ===")
print("Original development pairs:", len(dev_records))
print("Usable development source groups:", len(groups))
print("Training source groups:", len(train_sources))
print("Validation source groups:", len(val_sources))
print("Training pairs:", len(train_records))
print("Validation pairs:", len(val_records))
print("Training file:", train_path)
print("Validation file:", val_path)

# Verify that no source occurs in both subsets.
assert train_sources.isdisjoint(val_sources)

# Verify that no test source occurs in either subset.
assert not (train_sources | val_sources) & test_sources

print("\nSUCCESS: No source-sentence leakage between train, validation and test.")
