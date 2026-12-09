#!/usr/bin/env python
"""
Estonian GEC V4: QLoRA fine-tuning of OmniGEC Minimal 12B.

Starting checkpoint:
    lang-uk/OmniGEC-Minimal-12B

This script preserves the V3 Estonian prompt, language-token handling,
Gemma 3 embedding-scaling compatibility patch, and source/target JSONL format.

V4 changes:
    - QLoRA NF4, BF16 compute
    - LoRA rank 64 / alpha 128
    - all text-language-model linear layers are targeted (vision tower excluded)
    - batch size 4 x gradient accumulation 8
    - 7 epochs maximum, cosine schedule, 3% warmup
    - evaluation and checkpoint saving every 25 optimizer steps
    - early stopping after 5 evaluations without improvement

Run from the project root:
    python estonian_gec/scripts/train_omnigec_estonian_v4.py
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import bitsandbytes as bnb

from datasets import Dataset
from transformers import (
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    Gemma3ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from peft.tuners.trainable_tokens import TrainableTokensLayer
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3TextScaledWordEmbedding,
)


# ============================================================
# 1. Configuration
# ============================================================

MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"

TRAIN_FILE = Path("estonian_gec/data/processed/train.jsonl")
VALIDATION_FILE = Path("estonian_gec/data/processed/validation.jsonl")

OUTPUT_DIR = Path("estonian_gec/outputs/omnigec_estonian_v4")

MAX_LENGTH = 512

NUM_EPOCHS = 7
TRAIN_BATCH_SIZE = 4
EVAL_BATCH_SIZE = 2
GRADIENT_ACCUMULATION = 8

LEARNING_RATE = 1e-5
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.0

LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05

EVAL_STEPS = 25
SAVE_STEPS = 25
LOGGING_STEPS = 10
EARLY_STOPPING_PATIENCE = 5

SEED = 42

LANGUAGE_TOKENS = [
    "<LANG_CS>",
    "<LANG_EN>",
    "<LANG_ET>",
    "<LANG_DE>",
    "<LANG_EL>",
    "<LANG_IS>",
    "<LANG_IT>",
    "<LANG_LV>",
    "<LANG_SL>",
    "<LANG_SV>",
    "<LANG_UK>",
]

ESTONIAN_INSTRUCTION = """Parandage kõik vead järgmises tekstis: õigekirja-, kirjavahemärgistus-, stiili-, grammatika-, leksika- ja süntaksivigad.
Kui vigu ei ole, korrake lihtsalt originaalteksti.
Esitage oma vastuses ainult parandatud tekst ilma täiendavate selgituste või kommentaarideta.

"""


# ============================================================
# 2. Safety checks and reproducibility
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. V4 requires an NVIDIA GPU.")

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

if not VALIDATION_FILE.exists():
    raise FileNotFoundError(f"Validation file not found: {VALIDATION_FILE}")

# Never overwrite V3 or an earlier V4 run.
if OUTPUT_DIR.exists():
    raise FileExistsError(
        f"Output directory already exists: {OUTPUT_DIR}\n"
        "Choose a new output directory or inspect the existing run. "
        "The script will not overwrite it."
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

gpu = torch.cuda.get_device_properties(0)
print("=" * 72)
print("ESTONIAN OMNIGEC V4 — QLoRA")
print("=" * 72)
print(f"GPU: {gpu.name}")
print(f"VRAM: {gpu.total_memory / (1024**3):.1f} GiB")
print(f"Base model: {MODEL_NAME}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Effective batch size: {TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION}")
print("=" * 72)


# ============================================================
# 3. Load dataset
# ============================================================

def load_jsonl(path: Path):
    rows = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            row = json.loads(line)

            if "input" not in row or "target" not in row:
                raise KeyError(
                    f"{path}:{line_number} must contain 'input' and 'target'."
                )

            source = str(row["input"]).strip()
            target = str(row["target"]).strip()

            if source and target:
                rows.append({"input": source, "target": target})

    if not rows:
        raise ValueError(f"No usable input/target pairs found in {path}")

    return rows


train_rows = load_jsonl(TRAIN_FILE)
validation_rows = load_jsonl(VALIDATION_FILE)

print(f"Training pairs: {len(train_rows)}")
print(f"Validation pairs: {len(validation_rows)}")


# ============================================================
# 4. Load tokenizer and register OmniGEC language tokens
# ============================================================

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True,
)

added_tokens = tokenizer.add_tokens(
    LANGUAGE_TOKENS,
    special_tokens=True,
)

if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

et_token_id = tokenizer.convert_tokens_to_ids("<LANG_ET>")

if tokenizer.convert_ids_to_tokens(et_token_id) != "<LANG_ET>":
    raise ValueError("The <LANG_ET> token was not registered correctly.")

end_of_turn_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")

if end_of_turn_id == tokenizer.unk_token_id:
    raise ValueError("Tokenizer does not recognize Gemma's <end_of_turn> token.")

print(f"New language tokens added: {added_tokens}")
print(f"Tokenizer vocabulary size: {len(tokenizer)}")
print(f"<LANG_ET> token ID: {et_token_id}")


# ============================================================
# 5. Load the base model in 4-bit NF4
# ============================================================

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("\nLoading OmniGEC Minimal 12B in 4-bit NF4...")

model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    torch_dtype=torch.bfloat16,
    device_map={"": torch.cuda.current_device()},
    low_cpu_mem_usage=True,
    attn_implementation="eager",
)

# Match the tokenizer vocabulary after registering language tokens.
if model.get_input_embeddings().num_embeddings != len(tokenizer):
    model.resize_token_embeddings(len(tokenizer))

model.config.use_cache = False

if hasattr(model, "language_model"):
    model.language_model.config.use_cache = False

print("Model loaded.")
print(
    "Input embedding shape:",
    tuple(model.get_input_embeddings().weight.shape),
)


# ============================================================
# 6. Prepare model for QLoRA
# ============================================================

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
)


# ============================================================
# 7. Preserve Gemma 3 embedding scaling for trainable tokens
# ============================================================

# This is the same compatibility fix used in V3. PEFT's
# TrainableTokensLayer can call F.embedding directly, bypassing
# Gemma3TextScaledWordEmbedding.forward() and its embed_scale.

original_forward_adapters = TrainableTokensLayer.forward_adapters


def scaled_forward_adapters(self, x, active_adapters, *args, **kwargs):
    result = original_forward_adapters(
        self,
        x,
        active_adapters,
        *args,
        **kwargs,
    )

    if (
        isinstance(self.base_layer, Gemma3TextScaledWordEmbedding)
        and not self.disable_adapters
        and active_adapters
        and not self.merged
    ):
        result = result * self.base_layer.embed_scale.to(result.dtype)

    return result


TrainableTokensLayer.forward_adapters = scaled_forward_adapters

print("Gemma 3 / PEFT embedding-scaling compatibility patch applied.")


# ============================================================
# 8. Select all text-model linear layers for LoRA
# ============================================================

# The OmniGEC notebook uses target_modules="all-linear".
# Here we apply that intent to the text language model only.
# Gemma 3 is multimodal, so this deliberately excludes the
# vision tower and the separate output head.

text_linear_module_names = []

for module_name, module in model.named_modules():
    in_language_model = (
        module_name.startswith("language_model.")
        or ".language_model." in module_name
    )

    is_quantized_linear = isinstance(module, bnb.nn.Linear4bit)
    is_regular_linear = isinstance(module, torch.nn.Linear)

    is_output_head = (
        module_name == "lm_head"
        or module_name.endswith(".lm_head")
    )

    if (
        in_language_model
        and (is_quantized_linear or is_regular_linear)
        and not is_output_head
    ):
        text_linear_module_names.append(module_name)

if not text_linear_module_names:
    raise RuntimeError(
        "Could not identify text-model linear layers for LoRA. "
        "Inspect model.named_modules() for this Transformers version."
    )

print(
    f"Selected {len(text_linear_module_names)} text-model linear "
    "modules for LoRA."
)
print("Example target modules:")
for name in text_linear_module_names[:12]:
    print("  ", name)


# ============================================================
# 9. Configure LoRA + Estonian language-token adaptation
# ============================================================

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias="none",
    task_type="CAUSAL_LM",

    # Exact module names: all selected linear layers in the text
    # language model, excluding the vision tower and lm_head.
    target_modules=text_linear_module_names,

    # Preserve the V3 strategy: train only the Estonian language
    # token embedding row instead of saving/training the full
    # embedding matrix.
    trainable_token_indices={
        "language_model.model.embed_tokens": [et_token_id]
    },
)

model = get_peft_model(model, lora_config)


# ============================================================
# 10. Verify Estonian token gradient flow
# ============================================================

print("\nChecking Estonian token gradient flow...")

embedding = model.get_input_embeddings()

if not hasattr(embedding, "token_adapter"):
    raise RuntimeError(
        "The expected PEFT trainable-token adapter was not attached "
        "to the input embedding layer."
    )

adapter_name = embedding.token_adapter.active_adapters[0]
token_delta = embedding.token_adapter.trainable_tokens_delta[adapter_name]
embedding_device = embedding.token_adapter.base_layer.weight.device

test_ids = torch.tensor([[et_token_id]], device=embedding_device)

model.zero_grad(set_to_none=True)

test_output = embedding(test_ids)
test_loss = test_output.float().sum()
test_loss.backward()

gradient = token_delta.grad

print("Requires grad:", token_delta.requires_grad)
print("Gradient exists:", gradient is not None)

if gradient is not None:
    print("Gradient norm:", gradient.norm().item())
    print("Gradient finite:", torch.isfinite(gradient).all().item())

if (
    not token_delta.requires_grad
    or gradient is None
    or not torch.isfinite(gradient).all()
    or gradient.norm().item() <= 0
):
    raise RuntimeError("Estonian language-token gradient check FAILED.")

model.zero_grad(set_to_none=True)
print("Estonian token gradient check PASSED.")

print("\nTrainable parameters:")
model.print_trainable_parameters()


# ============================================================
# 11. Build Estonian GEC prompts
# ============================================================

def make_prompt(source: str) -> str:
    return (
        "<start_of_turn>user\n"
        "<LANG_ET>"
        + ESTONIAN_INSTRUCTION
        + source
        + "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


# ============================================================
# 12. Tokenize and mask prompt labels
# ============================================================

def tokenize_example(example):
    prompt = make_prompt(example["input"])
    target = example["target"] + "<end_of_turn>\n"

    prompt_ids = tokenizer(
        prompt,
        add_special_tokens=False,
    )["input_ids"]

    target_ids = tokenizer(
        target,
        add_special_tokens=False,
    )["input_ids"]

    # If a target is exceptionally long, truncate it but preserve
    # the closing turn token.
    if len(target_ids) >= MAX_LENGTH:
        target_ids = target_ids[: MAX_LENGTH - 1] + [end_of_turn_id]

    # Preserve the full target whenever possible; truncate the
    # prompt first if the combined sequence exceeds MAX_LENGTH.
    available_prompt_length = MAX_LENGTH - len(target_ids)

    if available_prompt_length < 1:
        raise ValueError(
            "No room for the prompt after target truncation. "
            "Check MAX_LENGTH and the dataset."
        )

    if len(prompt_ids) > available_prompt_length:
        prompt_ids = prompt_ids[:available_prompt_length]

    input_ids = prompt_ids + target_ids
    labels = ([-100] * len(prompt_ids)) + target_ids

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


print("\nTokenizing datasets...")

train_dataset = Dataset.from_list(train_rows)
validation_dataset = Dataset.from_list(validation_rows)

train_dataset = train_dataset.map(
    tokenize_example,
    remove_columns=train_dataset.column_names,
    desc="Tokenizing training data",
)

validation_dataset = validation_dataset.map(
    tokenize_example,
    remove_columns=validation_dataset.column_names,
    desc="Tokenizing validation data",
)


# ============================================================
# 13. Inspect tokenized datasets
# ============================================================

train_lengths = [len(ids) for ids in train_dataset["input_ids"]]
validation_lengths = [len(ids) for ids in validation_dataset["input_ids"]]

print("\nTokenized sequence lengths:")
print(
    f"Train: max={max(train_lengths)}, "
    f"mean={sum(train_lengths) / len(train_lengths):.1f}, "
    f"at_limit={sum(x == MAX_LENGTH for x in train_lengths)}"
)
print(
    f"Validation: max={max(validation_lengths)}, "
    f"mean={sum(validation_lengths) / len(validation_lengths):.1f}, "
    f"at_limit={sum(x == MAX_LENGTH for x in validation_lengths)}"
)

for split_name, dataset in (
    ("train", train_dataset),
    ("validation", validation_dataset),
):
    for index, row in enumerate(dataset):
        if len(row["input_ids"]) == 0:
            raise ValueError(f"Empty tokenized sequence in {split_name}: {index}")
        if not any(label != -100 for label in row["labels"]):
            raise ValueError(
                f"No target tokens available for loss in {split_name}: {index}"
            )

print("Dataset tokenization checks passed.")


# ============================================================
# 14. Dynamic padding collator
# ============================================================

class GECDataCollator:
    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_token_id = pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_length = max(len(item["input_ids"]) for item in features)

        if self.pad_to_multiple_of:
            multiple = self.pad_to_multiple_of
            max_length = (
                (max_length + multiple - 1) // multiple
            ) * multiple

        input_ids = []
        attention_masks = []
        labels = []

        for item in features:
            padding_length = max_length - len(item["input_ids"])

            input_ids.append(
                item["input_ids"] + [self.pad_token_id] * padding_length
            )
            attention_masks.append(
                item["attention_mask"] + [0] * padding_length
            )
            labels.append(
                item["labels"] + [-100] * padding_length
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_masks,
                dtype=torch.long,
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


data_collator = GECDataCollator(tokenizer.pad_token_id)


# ============================================================
# 15. Training arguments
# ============================================================

training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),

    num_train_epochs=NUM_EPOCHS,

    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",

    bf16=True,
    fp16=False,

    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},

    optim="adamw_torch_fused",
    max_grad_norm=1.0,

    eval_strategy="steps",
    eval_steps=EVAL_STEPS,

    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=2,

    logging_steps=LOGGING_STEPS,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    report_to="none",

    seed=SEED,
    data_seed=SEED,

    dataloader_num_workers=0,
    dataloader_pin_memory=True,

    remove_unused_columns=False,
)


# ============================================================
# 16. Initialize Trainer with early stopping
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
            early_stopping_threshold=0.0,
        )
    ],
)


# ============================================================
# 17. Train V4
# ============================================================

print("\nStarting Estonian GEC V4 fine-tuning...")
print(f"Maximum epochs: {NUM_EPOCHS}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"LoRA rank / alpha: {LORA_R} / {LORA_ALPHA}")
print(
    "Per-device batch x accumulation: "
    f"{TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION}"
)
print(f"Evaluation / saving interval: {EVAL_STEPS} steps")
print(f"Early-stopping patience: {EARLY_STOPPING_PATIENCE} evaluations")
print(f"Output directory: {OUTPUT_DIR}")

# This is a new V4 run from the released OmniGEC checkpoint,
# not a continuation from the V3 adapter.
train_result = trainer.train()

print("\nTraining result:")
print(train_result)


# ============================================================
# 18. Save best V4 adapter and tokenizer
# ============================================================

print("\nSaving best V4 adapter...")

trainer.save_model(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

# Save a compact run configuration alongside the adapter.
run_config = {
    "base_model": MODEL_NAME,
    "train_file": str(TRAIN_FILE),
    "validation_file": str(VALIDATION_FILE),
    "max_length": MAX_LENGTH,
    "num_train_epochs": NUM_EPOCHS,
    "per_device_train_batch_size": TRAIN_BATCH_SIZE,
    "per_device_eval_batch_size": EVAL_BATCH_SIZE,
    "gradient_accumulation_steps": GRADIENT_ACCUMULATION,
    "effective_batch_size": TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION,
    "learning_rate": LEARNING_RATE,
    "warmup_ratio": WARMUP_RATIO,
    "weight_decay": WEIGHT_DECAY,
    "lora_r": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "lora_dropout": LORA_DROPOUT,
    "target_linear_modules": len(text_linear_module_names),
    "eval_steps": EVAL_STEPS,
    "save_steps": SAVE_STEPS,
    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
    "seed": SEED,
}

with (OUTPUT_DIR / "v4_run_config.json").open("w", encoding="utf-8") as file:
    json.dump(run_config, file, ensure_ascii=False, indent=2)

print("\nV4 training completed.")
print(f"Best checkpoint saved to: {OUTPUT_DIR}")
print("V3 adapter was not modified.")
