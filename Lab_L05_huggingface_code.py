# Lab L5 - The Hugging Face stack (tested offline: transformers 5.27, tokenizers, datasets 5.2, PyTorch 2.16)
# Offline trick: we TRAIN a tiny tokenizer and BUILD a tiny GPT-2 from a config (random weights),
# so every API call is real but nothing is downloaded. In Colab, swap in from_pretrained(...).
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, GenerationConfig
from datasets import Dataset
torch.manual_seed(0)
import datasets, transformers
datasets.disable_progress_bars(); transformers.logging.set_verbosity_error()
transformers.utils.logging.disable_progress_bar()

corpus = ["students learn ai", "ai helps students learn", "agents use tools",
          "rag retrieves documents", "students build agents", "models generate text"] * 20

# 1. train a BPE tokenizer (Module 8)
tok = Tokenizer(models.BPE(unk_token="[UNK]"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=60, special_tokens=["[UNK]", "[PAD]", "[EOS]"]))
enc = tok.encode("students build tools")
print("1) tokens:", enc.tokens, "ids:", enc.ids)

# 2. wrap it for transformers
hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]")
batch = hf_tok(["ai helps", "students build agents"], padding=True, return_tensors="pt")
print("2) padded batch ids:\n", batch["input_ids"], "\n   attention mask:\n", batch["attention_mask"])

# 3. datasets: map a tokenizer over a dataset
ds = Dataset.from_dict({"text": corpus}).map(lambda b: hf_tok(b["text"]), batched=True)
print("3) dataset:", ds.num_rows, "rows; columns", ds.column_names)

# 4. a tiny GPT-2 from a config (random weights)
cfg = GPT2Config(vocab_size=hf_tok.vocab_size, n_positions=32, n_embd=32, n_layer=2, n_head=2,
                 bos_token_id=hf_tok.eos_token_id, eos_token_id=hf_tok.eos_token_id)
model = GPT2LMHeadModel(cfg)
print("4) parameters:", sum(p.numel() for p in model.parameters()))

# 5. a few training steps: loss goes down (labels = input_ids; the model shifts them)
ids = hf_tok(corpus[:6], padding=True, return_tensors="pt")
labels = ids["input_ids"].masked_fill(ids["attention_mask"] == 0, -100)
opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
for step in range(60):
    out = model(**ids, labels=labels)
    opt.zero_grad(); out.loss.backward(); opt.step()
    if step in (0, 59): print(f"5) step {step:2d} loss {out.loss.item():.3f}")

# 6. generation settings (Module 12)
model.eval()
prompt = hf_tok("students", return_tensors="pt")
greedy = model.generate(**prompt, generation_config=GenerationConfig(max_new_tokens=4, do_sample=False,
                        pad_token_id=hf_tok.pad_token_id))
print("6) greedy:", hf_tok.decode(greedy[0], skip_special_tokens=True))
sampled = model.generate(**prompt, generation_config=GenerationConfig(max_new_tokens=4, do_sample=True,
                         temperature=0.8, top_p=0.9, pad_token_id=hf_tok.pad_token_id))
print("   sampled (T=0.8, top_p=0.9):", hf_tok.decode(sampled[0], skip_special_tokens=True))

# 7. next-token probabilities
with torch.no_grad():
    probs = torch.softmax(model(**prompt).logits[0, -1], -1)
top = torch.topk(probs, 3)
print("7) top-3 next tokens:", [(hf_tok.decode([int(i)]), round(p.item(), 3)) for p, i in zip(top.values, top.indices)])

# 8. save and reload, the same way you'd load a Hub model
model.save_pretrained("lab_l05_tiny_gpt"); hf_tok.save_pretrained("lab_l05_tiny_gpt")
print("8) reloaded:", type(GPT2LMHeadModel.from_pretrained("lab_l05_tiny_gpt")).__name__)
# In Colab:  from transformers import pipeline
#            gen = pipeline("text-generation", model="HuggingFaceTB/SmolLM2-135M-Instruct")
