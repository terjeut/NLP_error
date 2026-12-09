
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

from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3TextScaledWordEmbedding,
)

from peft import PeftModel
from peft.tuners.trainable_tokens import TrainableTokensLayer


# ============================================================
# 1. Configuration
# ============================================================

MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"

ADAPTER_DIR = (
    "estonian_gec/outputs/omnigec_estonian_v4"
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

FINETUNED_FILE = (
    OUTPUT_DIR / "finetuned_v4_predictions.jsonl"
)

# First run: test 5 sentences from each level.
# After inspecting the results, change this to False
# to evaluate the complete test set.
SMOKE_TEST = False

SMOKE_TEST_PER_LEVEL = 5


# ============================================================
# 2. Reproducibility
# ============================================================

torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True


# ============================================================
# 3. Gemma 3 / PEFT embedding compatibility patch
# ============================================================

# PEFT 0.15.2's TrainableTokensLayer can use F.embedding
# directly on Gemma3TextScaledWordEmbedding.
#
# This bypasses Gemma 3's embed_scale multiplication.
# Restore that multiplication for the active, unmerged
# trainable-token adapter path.

original_forward_adapters = (
    TrainableTokensLayer.forward_adapters
)


def scaled_forward_adapters(
    self,
    x,
    active_adapters,
    *args,
    **kwargs,
):

    result = original_forward_adapters(
        self,
        x,
        active_adapters,
        *args,
        **kwargs,
    )

    if (
        isinstance(
            self.base_layer,
            Gemma3TextScaledWordEmbedding,
        )
        and not self.disable_adapters
        and active_adapters
        and not self.merged
    ):
        result = result * self.base_layer.embed_scale.to(
            result.dtype
        )

    return result


TrainableTokensLayer.forward_adapters = (
    scaled_forward_adapters
)

print("Gemma 3 embedding compatibility patch applied.")


# ============================================================
# 4. Original OmniGEC Estonian instruction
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
# 5. Load and group test data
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

    print(
        "\nTotal unique level/source examples:",
        len(examples),
    )

    print(
        "Total references:",
        sum(len(x["references"]) for x in examples),
    )

    return examples


# ============================================================
# 6. Select smoke-test examples
# ============================================================

def select_smoke_test_examples(examples):

    selected = []

    for level in LEVELS:

        level_examples = [
            x for x in examples
            if x["level"] == level
        ]

        selected.extend(
            level_examples[:SMOKE_TEST_PER_LEVEL]
        )

    return selected


# ============================================================
# 7. Resume support for prediction files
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
# 8. Generate predictions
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
        if (
            example["level"],
            example["input"],
        ) not in existing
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

            generated_tokens = generated[
                :,
                encoded["input_ids"].shape[1]:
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
# 9. Print smoke-test predictions
# ============================================================

def print_smoke_test_results(examples):

    baseline = read_existing_predictions(BASELINE_FILE)
    finetuned = read_existing_predictions(FINETUNED_FILE)

    print("\n" + "=" * 75)
    print("V4 SMOKE TEST: PREDICTION EXAMPLES")
    print("=" * 75)

    for example in examples:

        key = (example["level"], example["input"])

        print("\n" + "-" * 75)
        print("LEVEL:", example["level"])
        print("SOURCE:", example["input"])

        print("REFERENCE:", example["references"])

        if key in baseline:
            print("BASELINE:", baseline[key])

        if key in finetuned:
            print("V4:", finetuned[key])


# ============================================================
# 10. GEC metrics: exact match, BLEU, chrF++, edit P/R/F0.5, GLEU
# ============================================================

import re


def tokenize_for_gec(text):
    """
    Simple, deterministic Estonian-friendly tokenization.
    Words/numbers and punctuation are separate tokens.
    Case is preserved because capitalization is part of correction.
    """
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def extract_edits(source_tokens, target_tokens):
    """
    Extract minimal Levenshtein edits from source to target.
    Adjacent non-equal operations are grouped into one edit.
    Each edit is represented by source span and replacement tokens:
        (source_start, source_end, source_segment, target_segment)

    This is a transparent token-level edit metric, not ERRANT/M2.
    """
    n, m = len(source_tokens), len(target_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if source_tokens[i - 1] == target_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # match/substitution
            )

    # Backtrace. Tie-breaking is deterministic: match, substitution,
    # deletion, insertion.
    operations = []
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0 and j > 0
            and source_tokens[i - 1] == target_tokens[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            operations.append(("equal", source_tokens[i - 1], target_tokens[j - 1]))
            i -= 1
            j -= 1
        elif (
            i > 0 and j > 0
            and dp[i][j] == dp[i - 1][j - 1] + 1
        ):
            operations.append(("change", source_tokens[i - 1], target_tokens[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            operations.append(("change", source_tokens[i - 1], None))
            i -= 1
        else:
            operations.append(("change", None, target_tokens[j - 1]))
            j -= 1

    operations.reverse()

    edits = []
    src_pos = 0
    tgt_pos = 0
    active = None

    def finish_active():
        if active is not None:
            edits.append((
                active["src_start"],
                src_pos,
                tuple(active["src_tokens"]),
                tuple(active["tgt_tokens"]),
            ))

    for op, src_tok, tgt_tok in operations:
        if op == "equal":
            finish_active()
            active = None
            src_pos += 1
            tgt_pos += 1
        else:
            if active is None:
                active = {
                    "src_start": src_pos,
                    "src_tokens": [],
                    "tgt_tokens": [],
                }
            if src_tok is not None:
                active["src_tokens"].append(src_tok)
                src_pos += 1
            if tgt_tok is not None:
                active["tgt_tokens"].append(tgt_tok)
                tgt_pos += 1

    finish_active()
    return set(edits)


def sentence_edit_counts(source, hypothesis, reference):
    source_tokens = tokenize_for_gec(source)
    hyp_edits = extract_edits(source_tokens, tokenize_for_gec(hypothesis))
    ref_edits = extract_edits(source_tokens, tokenize_for_gec(reference))

    tp = len(hyp_edits & ref_edits)
    fp = len(hyp_edits - ref_edits)
    fn = len(ref_edits - hyp_edits)
    return tp, fp, fn


def f_score(precision, recall, beta=0.5):
    beta2 = beta * beta
    denominator = beta2 * precision + recall
    if denominator == 0:
        return 0.0
    return (1 + beta2) * precision * recall / denominator


def best_reference_edit_counts(source, hypothesis, references):
    """
    For multiple references, choose the single reference that gives the
    highest sentence-level F0.5. This avoids treating mutually exclusive
    alternative corrections as if all had to be applied.

    This is a transparent best-reference token-edit approximation.
    It is not the ERRANT/M2 scorer and results should be labelled accordingly.
    """
    candidates = []
    for reference in references:
        tp, fp, fn = sentence_edit_counts(source, hypothesis, reference)

        if tp + fp == 0:
            precision = 1.0 if tp + fn == 0 else 0.0
        else:
            precision = tp / (tp + fp)

        if tp + fn == 0:
            recall = 1.0 if tp + fp == 0 else 0.0
        else:
            recall = tp / (tp + fn)

        score = f_score(precision, recall, beta=0.5)
        candidates.append((score, tp, fp, fn))

    # Highest F0.5, then highest TP, then fewer FN/FP for deterministic ties.
    _, tp, fp, fn = max(
        candidates,
        key=lambda x: (x[0], x[1], -x[3], -x[2])
    )
    return tp, fp, fn


def calculate_metrics(examples, predictions, label):
    try:
        from nltk.translate.gleu_score import corpus_gleu
    except ImportError as exc:
        raise ImportError(
            "GLEU requires NLTK. Install it in this environment with: "
            "pip install nltk"
        ) from exc

    missing = [
        (x["level"], x["input"])
        for x in examples
        if (x["level"], x["input"]) not in predictions
    ]

    if missing:
        raise RuntimeError(
            f"{label}: Missing {len(missing)} predictions."
        )

    print("\n" + "=" * 75)
    print(label)
    print("=" * 75)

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
        references = [x["references"] for x in subset]

        exact_matches = sum(
            hypothesis in refs
            for hypothesis, refs in zip(hypotheses, references)
        )
        exact_match = 100 * exact_matches / len(subset)

        # SacreBLEU expects one reference stream per reference index.
        # If a sentence has fewer references, repeat its first reference
        # only to fill the rectangular structure. This does not invent a
        # new correction or change the set of unique references.
        max_references = max(len(refs) for refs in references)
        reference_streams = []
        for ref_index in range(max_references):
            reference_streams.append([
                refs[ref_index] if ref_index < len(refs) else refs[0]
                for refs in references
            ])

        bleu = sacrebleu.corpus_bleu(
            hypotheses, reference_streams
        ).score
        chrf = sacrebleu.corpus_chrf(
            hypotheses, reference_streams, word_order=2
        ).score

        # NLTK corpus GLEU supports multiple references per hypothesis.
        gleu_references = [
            [tokenize_for_gec(ref) for ref in refs]
            for refs in references
        ]
        gleu_hypotheses = [
            tokenize_for_gec(hypothesis)
            for hypothesis in hypotheses
        ]
        gleu = 100 * corpus_gleu(
            gleu_references,
            gleu_hypotheses,
            min_len=1,
            max_len=4,
        )

        total_tp = total_fp = total_fn = 0
        for example, hypothesis in zip(subset, hypotheses):
            tp, fp, fn = best_reference_edit_counts(
                example["input"],
                hypothesis,
                example["references"],
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

        precision = (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp > 0
            else (1.0 if total_fn == 0 else 0.0)
        )
        recall = (
            total_tp / (total_tp + total_fn)
            if total_tp + total_fn > 0
            else (1.0 if total_fp == 0 else 0.0)
        )
        f05 = f_score(precision, recall, beta=0.5)

        print(f"\n{level}")
        print("Examples:       ", len(subset))
        print(f"Exact match:     {exact_match:.2f}%")
        print(f"BLEU:            {bleu:.2f}")
        print(f"chrF++:          {chrf:.2f}")
        print(f"GLEU:            {gleu:.2f}")
        print(f"Edit precision:  {100 * precision:.2f}%")
        print(f"Edit recall:     {100 * recall:.2f}%")
        print(f"Edit F0.5:       {100 * f05:.2f}%")
        print(
            f"Edit counts:     TP={total_tp}, "
            f"FP={total_fp}, FN={total_fn}"
        )


# ============================================================
# 11. Main evaluation
# ============================================================

def main():

    print("Loading test data...")

    examples = load_test_data()

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_DIR
    )

    tokenizer.padding_side = "left"

    assert tokenizer.convert_tokens_to_ids(
        "<LANG_ET>"
    ) == 262147

    # --------------------------------------------------------
    # Select evaluation examples
    # --------------------------------------------------------

    if SMOKE_TEST:

        run_examples = select_smoke_test_examples(
            examples
        )

        print(
            f"\nSMOKE TEST ENABLED: "
            f"{len(run_examples)} examples"
        )

    else:

        run_examples = examples

        print(
            f"\nFULL EVALUATION ENABLED: "
            f"{len(run_examples)} examples"
        )

    # --------------------------------------------------------
    # Load original base model
    # --------------------------------------------------------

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

    if (
        model.get_input_embeddings().num_embeddings
        != len(tokenizer)
    ):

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

        print(
            "\nExisting baseline predictions found. "
            "Reusing them."
        )

    else:

        generate_predictions(
            model=model,
            tokenizer=tokenizer,
            examples=examples,
            output_path=BASELINE_FILE,
            model_label="Original OmniGEC",
        )

    # --------------------------------------------------------
    # Load V4 adapter
    # --------------------------------------------------------

    print("\nLoading V4 fine-tuned adapter...")

    # IMPORTANT:
    # The compatibility patch was applied before this step.

    model = PeftModel.from_pretrained(
        model,
        ADAPTER_DIR,
        is_trainable=False,
    )

    model.eval()

    print("V4 fine-tuned model ready.")

    # --------------------------------------------------------
    # Generate v4 predictions
    # --------------------------------------------------------

    generate_predictions(
        model=model,
        tokenizer=tokenizer,
        examples=run_examples,
        output_path=FINETUNED_FILE,
        model_label="Fine-tuned OmniGEC V4",
    )

    # --------------------------------------------------------
    # Smoke test: print examples and stop
    # --------------------------------------------------------

    if SMOKE_TEST:

        print_smoke_test_results(run_examples)

        print("\nSmoke test completed.")
        print("V4 predictions:", FINETUNED_FILE)
        print(
            "\nInspect the predictions before enabling "
            "the full evaluation."
        )

        return

    # --------------------------------------------------------
    # Full evaluation metrics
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
        "FINETUNED OMNIGEC V4",
    )

    print("\nEvaluation completed.")

    print("Baseline predictions:", BASELINE_FILE)
    print("V4 predictions:", FINETUNED_FILE)


if __name__ == "__main__":
    main()