
import json
from pathlib import Path

BASELINE = Path(
    "estonian_gec/evaluation/baseline_predictions.jsonl"
)

V3 = Path(
    "estonian_gec/evaluation/finetuned_v3_predictions.jsonl"
)

TEST_DIR = Path("estonian_gec/data/raw")

LEVELS = ["A2", "B1", "B2", "C1"]


def load_predictions(path):
    results = {}

    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            key = (row["level"], row["input"])
            results[key] = row["prediction"].strip()

    return results


def load_references():
    references = {}

    for level in LEVELS:
        path = TEST_DIR / f"test_{level}.jsonl"

        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)

                key = (level, row["input"].strip())
                target = row["target"].strip()

                references.setdefault(key, [])

                if target not in references[key]:
                    references[key].append(target)

    return references


baseline = load_predictions(BASELINE)
v3 = load_predictions(V3)
references = load_references()

categories = {
    "both_correct": [],
    "v3_improved": [],
    "v3_regressed": [],
    "both_incorrect": [],
}

for key, refs in references.items():

    if key not in baseline or key not in v3:
        continue

    baseline_correct = baseline[key] in refs
    v3_correct = v3[key] in refs

    record = {
        "level": key[0],
        "source": key[1],
        "references": refs,
        "baseline": baseline[key],
        "v3": v3[key],
    }

    if baseline_correct and v3_correct:
        categories["both_correct"].append(record)

    elif not baseline_correct and v3_correct:
        categories["v3_improved"].append(record)

    elif baseline_correct and not v3_correct:
        categories["v3_regressed"].append(record)

    else:
        categories["both_incorrect"].append(record)


print("=" * 70)
print("BASELINE VS V3: SENTENCE-LEVEL COMPARISON")
print("=" * 70)

total = sum(len(x) for x in categories.values())

for name, records in categories.items():

    percentage = 100 * len(records) / total

    print(
        f"{name:20s}: "
        f"{len(records):4d} ({percentage:.2f}%)"
    )


print("\n" + "=" * 70)
print("IMPROVEMENTS BY LEVEL")
print("=" * 70)

for level in LEVELS:

    improved = sum(
        x["level"] == level
        for x in categories["v3_improved"]
    )

    regressed = sum(
        x["level"] == level
        for x in categories["v3_regressed"]
    )

    print(
        f"{level}: improved={improved}, "
        f"regressed={regressed}, "
        f"net={improved-regressed}"
    )


for category in ["v3_improved", "v3_regressed"]:

    records = categories[category]

    print("\n" + "=" * 70)
    print(category.upper())
    print("=" * 70)

    for record in records[:10]:

        print("\nLEVEL:", record["level"])
        print("SOURCE:", record["source"])
        print("REFERENCES:", record["references"])
        print("BASELINE:", record["baseline"])
        print("V3:", record["v3"])


# Save all comparison results for further analysis.

output_path = Path(
    "estonian_gec/evaluation/v3_comparison.json"
)

with output_path.open("w", encoding="utf-8") as f:
    json.dump(
        categories,
        f,
        ensure_ascii=False,
        indent=2,
    )

print("\nFull comparison saved to:", output_path)
