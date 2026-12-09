
import torch
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma3ForConditionalGeneration,
)
from peft import prepare_model_for_kbit_training

MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"
SEED = 42

# Match the training script's random seed.
torch.manual_seed(SEED)

# Load tokenizer and add language tokens.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

language_tokens = [
    "<LANG_CS>", "<LANG_EN>", "<LANG_ET>", "<LANG_DE>",
    "<LANG_EL>", "<LANG_IS>", "<LANG_IT>", "<LANG_LV>",
    "<LANG_SL>", "<LANG_SV>", "<LANG_UK>",
]

tokenizer.add_tokens(language_tokens, special_tokens=True)

et_id = tokenizer.convert_tokens_to_ids("<LANG_ET>")

# Configure 4-bit NF4 quantization.
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# Load the original base model.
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

# Match the training script's quantized-model preparation.
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
)

# Inspect the Estonian language-token embedding.
embedding = (
    model.get_input_embeddings()
    .weight[et_id]
    .detach()
    .float()
    .cpu()
)

print("Tokenizer length:", len(tokenizer))
print("Estonian token ID:", et_id)
print("Embedding shape:", tuple(embedding.shape))
print("Embedding norm:", embedding.norm().item())
print("Embedding mean:", embedding.mean().item())
print("Embedding std:", embedding.std().item())
print("First 20 values:", embedding[:20].tolist())
