import torch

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


MODEL_NAME = "lang-uk/OmniGEC-Minimal-12B"
ADAPTER_DIR = "estonian_gec/outputs/omnigec_estonian_v2"

torch.manual_seed(42)


# ============================================================
# 1. Patch PEFT to preserve Gemma 3 embedding scaling
# ============================================================

original_forward_adapters = TrainableTokensLayer.forward_adapters


def scaled_forward_adapters(self, x, active_adapters, *args, **kwargs):
    result = original_forward_adapters(
        self, x, active_adapters, *args, **kwargs
    )

    # PEFT uses F.embedding() for active, unmerged adapters.
    # This bypasses Gemma3TextScaledWordEmbedding.forward(),
    # which normally multiplies embeddings by sqrt(hidden_size).
    if (
        isinstance(self.base_layer, Gemma3TextScaledWordEmbedding)
        and not self.disable_adapters
        and active_adapters
        and not self.merged
    ):
        result = result * self.base_layer.embed_scale.to(result.dtype)

    return result


TrainableTokensLayer.forward_adapters = scaled_forward_adapters


# ============================================================
# 2. Load tokenizer and base model
# ============================================================

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

et_id = tokenizer.convert_tokens_to_ids("<LANG_ET>")
ordinary_id = tokenizer.encode("Tere", add_special_tokens=False)[0]

assert et_id != tokenizer.unk_token_id, "Estonian token was not found!"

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


# ============================================================
# 3. Load V2 adapter with scaling patch active
# ============================================================

print("\nLoading adapter with scaling patch active...")

model = PeftModel.from_pretrained(
    model,
    ADAPTER_DIR,
    is_trainable=False,
)

embedding = model.get_input_embeddings()

print("\nEmbedding module:", type(embedding))
print("Base layer:", type(embedding.token_adapter.base_layer))


# ============================================================
# 4. Check embedding output magnitudes
# ============================================================

def inspect(module, token_id):
    device = module.token_adapter.base_layer.weight.device
    ids = torch.tensor([[token_id]], device=device)

    with torch.no_grad():
        output = module(ids).float().cpu()

    return output.norm().item(), output[0, 0, :10].tolist()


results = {}

for name, token_id in [
    ("Estonian", et_id),
    ("Ordinary", ordinary_id),
]:
    norm, values = inspect(embedding, token_id)
    results[name] = norm

    print(f"\n{name} token norm: {norm}")
    print(f"{name} first 10 values: {values}")


# ============================================================
# 5. Verify embedding scaling
# ============================================================

print("\nEXPECTED APPROXIMATE NORMS")
print("Estonian: around 7.8")
print("Ordinary: around 58.7")

assert 6.0 < results["Estonian"] < 10.0, (
    "Estonian embedding scaling check failed!"
)

assert 45.0 < results["Ordinary"] < 70.0, (
    "Ordinary embedding scaling check failed!"
)

print("\nEmbedding scaling check PASSED.")


# ============================================================
# 6. Verify trainable Estonian token gradient flow
# ============================================================

print("\nChecking Estonian token gradient flow...")

adapter_name = embedding.token_adapter.active_adapters[0]

token_delta = (
    embedding.token_adapter.trainable_tokens_delta[adapter_name]
)

# The adapter was loaded with is_trainable=False.
# Temporarily enable gradients for this diagnostic only.
token_delta.requires_grad_(True)

device = embedding.token_adapter.base_layer.weight.device
test_ids = torch.tensor([[et_id]], device=device)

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

assert gradient is not None, "No gradient reached the Estonian token!"
assert torch.isfinite(gradient).all(), "Gradient contains NaN or Inf!"
assert gradient.norm().item() > 0, "Estonian token gradient is zero!"

# No optimizer step is performed. Restore the diagnostic model state.
model.zero_grad(set_to_none=True)
token_delta.requires_grad_(False)

print("Estonian token gradient check PASSED.")


# ============================================================
# 7. Final result
# ============================================================

print("\n" + "=" * 60)
print("ALL EMBEDDING COMPATIBILITY CHECKS PASSED")
print("=" * 60)
