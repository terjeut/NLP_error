import os
import json
from pathlib import Path
from collections import defaultdict

import torch
import sacrebleu
from tqdm import tqdm

from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma3ForConditionalGeneration,
)

from peft import PeftModel


# ============================================================
# 1. Configuration
# ============================================================

MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"

ADAPTER_DIR = (
    "estonian_gec/outputs/omnigec_estonian_v2"
)

TEST_DIR = Path("estonian_gec/data/raw")
OUTPUT_DIR = Path("estonian_gec/evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LEVELS = ["A2", "B1", "B2", "C1"]

BATCH_SIZE = 4
MAX_INPUT_LENGTH = 512
MAX_NEW_TOKENS = 256

SEED = 42

BASELINE_FILE = OUTPUT_DIR / "baseline_predictions.jsonl"
FINETUNED_FILE = OUTPUT_DIR / "finetuned_v2_fixed_predictions.jsonl"

# ============================================================
# 2. Reproducibility
# ============================================================

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True


# ============================================================
# 3. Original OmniGEC Estonian instruction
# ============================================================

ESTONIAN_INSTRUCTION = """Parandage kõik vead järgmises tekstis: õigekirja-, kirjavahemärgistus-, stiili-, grammatika-, leksika- ja süntaksivigad.
Kui vigu ei ole, korrake lihtsalt originaalteksti.
Esitage oma vastuses ainult parandatud tekst ilma täiendavate selgituste või kommentaarideta.

"""


def make_prompt(source):
    return (
        "<start_of_turn>user\n"
        "<LANG_ET>"
        + ESTONIAN_INSTRUCTION
        + source
        + "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


# ============================================================
# 4. Load and group test data
# ============================================================

def load_test_data():
    examples = []

    for level in LEVELS:
        path = TEST_DIR / f"test_{level}.jsonl"

        groups = defaultdict(list)

        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)

                source = row["input"].strip()
                target = row["target"].strip()

                if source and target:
                    if target not in groups[source]:
                        groups[source].append(target)

        for source, references in groups.items():
            examples.append({
                "level": level,
                "input": source,
                "references": references,
            })

        print(
            f"{level}: {len(groups)} unique sources, "
            f"{sum(len(x) for x in groups.values())} references"
        )

    print("\nTotal unique level/source examples:", len(examples))
    print(
        "Total references:",
        sum(len(x["references"]) for x in examples)
    )

    return examples


# ============================================================
# 5. Resume support for prediction files
# ============================================================

def read_existing_predictions(path):
    predictions = {}

    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                key = (row["level"], row["input"])
                predictions[key] = row["prediction"]

    return predictions


# ============================================================
# 6. Generate predictions
# ============================================================

def generate_predictions(
    model,
    tokenizer,
    examples,
    output_path,
    model_label,
):
    existing = read_existing_predictions(output_path)

    remaining = [
        example for example in examples
        if (example["level"], example["input"]) not in existing
    ]

    print(f"\n{model_label}")
    print("Already completed:", len(existing))
    print("Remaining:", len(remaining))

    if not remaining:
        print("All predictions already exist.")
        return

    device = model.get_input_embeddings().weight.device

    with output_path.open("a", encoding="utf-8") as output_file:

        for start in tqdm(
            range(0, len(remaining), BATCH_SIZE),
            desc=model_label,
        ):
            batch = remaining[start:start + BATCH_SIZE]

            prompts = [
                make_prompt(example["input"])
                for example in batch
            ]

            encoded = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_LENGTH,
            )

            encoded = {
                key: value.to(device)
                for key, value in encoded.items()
            }

            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    num_beams=1,
                    eos_token_id=[
                        tokenizer.convert_tokens_to_ids(
                            "<end_of_turn>"
                        ),
                        tokenizer.eos_token_id,
                    ],
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )

            # Remove the input prompt from the generated sequences.
            generated_tokens = generated[
                :, encoded["input_ids"].shape[1]:
            ]

            decoded = tokenizer.batch_decode(
                generated_tokens,
                skip_special_tokens=True,
            )

            for example, prediction in zip(batch, decoded):
                prediction = prediction.strip()

                row = {
                    "level": example["level"],
                    "input": example["input"],
                    "prediction": prediction,
                }

                output_file.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

            output_file.flush()

    print("Predictions saved:", output_path)


# ============================================================
# 7. Evaluate predictions
# ============================================================

def calculate_metrics(examples, predictions, label):

    missing = [
        (x["level"], x["input"])
        for x in examples
        if (x["level"], x["input"]) not in predictions
    ]

    if missing:
        raise RuntimeError(
            f"{label}: Missing {len(missing)} predictions."
        )

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)

    for level in LEVELS + ["ALL"]:

        subset = [
            x for x in examples
            if level == "ALL" or x["level"] == level
        ]

        if not subset:
            continue

        hypotheses = [
            predictions[(x["level"], x["input"])]
            for x in subset
        ]

        references = [
            x["references"]
            for x in subset
        ]

        # Exact match: a prediction matches at least one reference.
        exact_matches = sum(
            hypothesis in refs
            for hypothesis, refs in zip(hypotheses, references)
        )

        exact_match = 100 * exact_matches / len(subset)

        # SacreBLEU expects reference streams with equal lengths.
        # Missing reference positions are filled with the first
        # available reference for that source.
        max_references = max(len(refs) for refs in references)

        reference_streams = []

        for ref_index in range(max_references):
            stream = []

            for refs in references:
                if ref_index < len(refs):
                    stream.append(refs[ref_index])
                else:
                    stream.append(refs[0])

            reference_streams.append(stream)

        bleu = sacrebleu.corpus_bleu(
            hypotheses,
            reference_streams,
        ).score

        chrf = sacrebleu.corpus_chrf(
            hypotheses,
            reference_streams,
            word_order=2,
        ).score

        print(f"\n{level}")
        print("Examples:", len(subset))
        print(f"Exact match: {exact_match:.2f}%")
        print(f"BLEU:        {bleu:.2f}")
        print(f"chrF++:      {chrf:.2f}")


# ============================================================
# 8. Main evaluation
# ============================================================

def main():

    print("Loading test data...")
    examples = load_test_data()

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

    tokenizer.padding_side = "left"

    assert tokenizer.convert_tokens_to_ids(
        "<LANG_ET>"
    ) == 262147

    # Load the original base model.
    print("\nLoading original OmniGEC model...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )

    # Recreate the expanded vocabulary used during training.
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))

    model.config.use_cache = True

    if hasattr(model, "language_model"):
        model.language_model.config.use_cache = True

    model.eval()

    print("Base model ready.")

    # --------------------------------------------------------
    # Baseline predictions
    # --------------------------------------------------------

    if BASELINE_FILE.exists():
        print("\nExisting baseline predictions found. Reusing them.")
    else:
        generate_predictions(
            model=model,
            tokenizer=tokenizer,
            examples=examples,
            output_path=BASELINE_FILE,
            model_label="Original OmniGEC",
        )

    # --------------------------------------------------------
    # Load fine-tuned adapter
    # --------------------------------------------------------

    print("\nLoading fine-tuned adapter...")

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_DIR,
        is_trainable=False,
    )

    model.eval()

    print("Fine-tuned model ready.")

    # --------------------------------------------------------
    # Fine-tuned predictions
    # --------------------------------------------------------

    generate_predictions(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        output_path=FINETUNED_FILE,
        model_label="Fine-tuned OmniGEC V2",
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    baseline_predictions = read_existing_predictions(
        BASELINE_FILE
    )

    finetuned_predictions = read_existing_predictions(
        FINETUNED_FILE
    )

    calculate_metrics(
        examples,
        baseline_predictions,
        "ORIGINAL OMNIGEC",
    )

    calculate_metrics(
        examples,
        finetuned_predictions,
        "FINETUNED OMNIGEC",
    )

    print("\nEvaluation completed.")

    print("Baseline predictions:", BASELINE_FILE)
    print("V2 fine-tuned predictions:", FINETUNED_FILE)


if __name__ == "__main__":
    main()
