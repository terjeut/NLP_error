
import os
import json
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma3ForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from transformers.models.gemma3.modeling_gemma3 import (
    Gemma3TextScaledWordEmbedding,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from peft.tuners.trainable_tokens import TrainableTokensLayer


# ============================================================
# 1. Configuration
# ============================================================

MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"

TRAIN_FILE = "estonian_gec/data/processed/train.jsonl"
VALIDATION_FILE = "estonian_gec/data/processed/validation.jsonl"

OUTPUT_DIR = "estonian_gec/outputs/omnigec_estonian_v3"

MAX_LENGTH = 512

NUM_EPOCHS = 3
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8

LEARNING_RATE = 1e-5

SEED = 42

# Prevent accidental overwriting of an existing experiment.
if os.path.exists(OUTPUT_DIR):
    raise FileExistsError(
        f"Output directory already exists: {OUTPUT_DIR}. "
        "Choose a new directory or inspect the existing run."
    )

os.makedirs(OUTPUT_DIR)

torch.manual_seed(SEED)


# ============================================================
# 2. Load dataset
# ============================================================

def load_jsonl(path):
    rows = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)

            source = row["input"].strip()
            target = row["target"].strip()

            if source and target:
                rows.append({
                    "input": source,
                    "target": target,
                })

    return rows


train_rows = load_jsonl(TRAIN_FILE)
validation_rows = load_jsonl(VALIDATION_FILE)

print(f"Training examples: {len(train_rows)}")
print(f"Validation examples: {len(validation_rows)}")


# ============================================================
# 3. Load tokenizer and add language tokens
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

language_tokens = [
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

tokenizer.add_tokens(language_tokens, special_tokens=True)

print("Tokenizer vocabulary size:", len(tokenizer))

et_token_id = tokenizer.convert_tokens_to_ids("<LANG_ET>")

print("Estonian token ID:", et_token_id)

assert tokenizer.convert_ids_to_tokens(et_token_id) == "<LANG_ET>"


# ============================================================
# 4. Load model in 4-bit NF4
# ============================================================

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Loading base model...")

model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
    attn_implementation="eager",
)

# Expand embeddings to accommodate the new language tokens.
if model.get_input_embeddings().num_embeddings != len(tokenizer):
    model.resize_token_embeddings(len(tokenizer))

model.config.use_cache = False

print("Model loaded.")
print(
    "Input embedding shape:",
    tuple(model.get_input_embeddings().weight.shape),
)


# ============================================================
# 5. Prepare model for quantized training
# ============================================================

model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
)


# ============================================================
# 6. Patch PEFT to preserve Gemma 3 embedding scaling
# ============================================================

original_forward_adapters = TrainableTokensLayer.forward_adapters


def scaled_forward_adapters(self, x, active_adapters, *args, **kwargs):

    result = original_forward_adapters(
        self, x, active_adapters, *args, **kwargs
    )

    # PEFT uses F.embedding() for active, unmerged adapters.
    # This bypasses Gemma3TextScaledWordEmbedding.forward().
    # Restore Gemma 3's original embedding scaling.
    if (
        isinstance(self.base_layer, Gemma3TextScaledWordEmbedding)
        and not self.disable_adapters
        and active_adapters
        and not self.merged
    ):
        result = result * self.base_layer.embed_scale.to(result.dtype)

    return result


TrainableTokensLayer.forward_adapters = scaled_forward_adapters

print("PEFT Gemma 3 embedding scaling patch applied.")


# ============================================================
# 7. Configure LoRA and selective token training
# ============================================================

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",

    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],

    # Train only the Estonian language-token embedding row.
    trainable_token_indices={
        "language_model.model.embed_tokens": [et_token_id]
    },
)

model = get_peft_model(model, lora_config)


# ============================================================
# 8. Verify Estonian token gradient flow
# ============================================================

print("\nChecking Estonian token gradient flow...")

embedding = model.get_input_embeddings()

adapter_name = embedding.token_adapter.active_adapters[0]

token_delta = (
    embedding.token_adapter.trainable_tokens_delta[adapter_name]
)

device = embedding.token_adapter.base_layer.weight.device

test_ids = torch.tensor(
    [[et_token_id]],
    device=device,
)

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

assert token_delta.requires_grad
assert gradient is not None
assert torch.isfinite(gradient).all()
assert gradient.norm().item() > 0

model.zero_grad(set_to_none=True)

print("Estonian token gradient check PASSED.")

print("\nTrainable parameters:")
model.print_trainable_parameters()


# ============================================================
# 9. Original OmniGEC Estonian instruction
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
# 10. Tokenize examples and mask prompt labels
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

    # Preserve the target wherever possible.
    if len(prompt_ids) + len(target_ids) > MAX_LENGTH:
        available_prompt_length = MAX_LENGTH - len(target_ids)

        if available_prompt_length < 1:
            target_ids = target_ids[:MAX_LENGTH - 1]
            available_prompt_length = 1

        prompt_ids = prompt_ids[:available_prompt_length]

    input_ids = prompt_ids + target_ids

    labels = (
        [-100] * len(prompt_ids)
        + target_ids
    )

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
)

validation_dataset = validation_dataset.map(
    tokenize_example,
    remove_columns=validation_dataset.column_names,
)


# ============================================================
# 11. Inspect tokenized sequence lengths
# ============================================================

train_lengths = [len(x) for x in train_dataset["input_ids"]]

print("\nTokenized training sequence lengths:")
print("Maximum:", max(train_lengths))
print("Average:", sum(train_lengths) / len(train_lengths))
print("At maximum length:", sum(x == MAX_LENGTH for x in train_lengths))

assert all(len(x) > 1 for x in train_dataset["input_ids"])

assert all(
    any(label != -100 for label in labels)
    for labels in train_dataset["labels"]
)

print("Dataset tokenization checks passed.")


# ============================================================
# 12. Custom padding collator
# ============================================================

class GECDataCollator:

    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.pad_token_id = tokenizer.pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        max_length = max(len(x["input_ids"]) for x in features)

        if self.pad_to_multiple_of:
            multiple = self.pad_to_multiple_of
            max_length = (
                (max_length + multiple - 1) // multiple
            ) * multiple

        input_ids = []
        attention_masks = []
        labels = []

        for feature in features:
            padding_length = max_length - len(feature["input_ids"])

            input_ids.append(
                feature["input_ids"]
                + [self.pad_token_id] * padding_length
            )

            attention_masks.append(
                feature["attention_mask"]
                + [0] * padding_length
            )

            labels.append(
                feature["labels"]
                + [-100] * padding_length
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_masks, dtype=torch.long
            ),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


data_collator = GECDataCollator(tokenizer)


# ============================================================
# 13. Training configuration
# ============================================================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    num_train_epochs=NUM_EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,

    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",

    bf16=True,
    fp16=False,

    gradient_checkpointing=True,

    optim="adamw_torch",
    max_grad_norm=1.0,

    eval_strategy="epoch",
    save_strategy="epoch",

    logging_steps=10,

    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    save_total_limit=2,

    report_to="none",

    seed=SEED,
    data_seed=SEED,

    dataloader_num_workers=0,
)


# ============================================================
# 14. Initialize trainer
# ============================================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=validation_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,
)


# ============================================================
# 15. Train from scratch
# ============================================================

print("\nStarting Estonian GEC V3 fine-tuning...")
print("Output directory:", OUTPUT_DIR)
print("Learning rate:", LEARNING_RATE)
print("Epochs:", NUM_EPOCHS)

# Do not resume from V1 or V2 checkpoints.
trainer.train()


# ============================================================
# 16. Save best model and tokenizer
# ============================================================

print("\nSaving best model...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\nV3 training completed.")
print("Saved model to:", OUTPUT_DIR)
