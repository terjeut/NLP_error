
import torch
from transformers import (
    AutoTokenizer,
    BitsAndBytesConfig,
    Gemma3ForConditionalGeneration,
)
from peft import PeftModel

MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"
ADAPTER_DIR = "estonian_gec/outputs/omnigec_estonian_v2"

torch.manual_seed(42)

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

et_id = tokenizer.convert_tokens_to_ids("<LANG_ET>")
ordinary_id = tokenizer.encode("Tere", add_special_tokens=False)[0]

print("Estonian token ID:", et_id)
print("Ordinary token ID:", ordinary_id)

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

if model.get_input_embeddings().num_embeddings != len(tokenizer):
    model.resize_token_embeddings(len(tokenizer))

def inspect_embedding(module, token_id):
    device = module.weight.device
    ids = torch.tensor([[token_id]], device=device)

    with torch.no_grad():
        output = module(ids).float().cpu()

    return output.norm().item(), output[0, 0, :10].tolist()

base_layer = model.get_input_embeddings()

print("\nBASE EMBEDDING MODULE:", type(base_layer))

for name, token_id in [
    ("Estonian", et_id),
    ("Ordinary", ordinary_id),
]:
    norm, values = inspect_embedding(base_layer, token_id)
    print(f"BASE {name} norm:", norm)
    print(f"BASE {name} first 10:", values)

print("\nLoading adapter...")

model = PeftModel.from_pretrained(
    model,
    ADAPTER_DIR,
    is_trainable=False,
)

adapted_layer = model.get_input_embeddings()

print("\nADAPTED EMBEDDING MODULE:", type(adapted_layer))

for name, token_id in [
    ("Estonian", et_id),
    ("Ordinary", ordinary_id),
]:
    norm, values = inspect_embedding(adapted_layer, token_id)
    print(f"ADAPTED {name} norm:", norm)
    print(f"ADAPTED {name} first 10:", values)
