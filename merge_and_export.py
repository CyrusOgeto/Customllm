# merge_and_export.py - Run this on Lightning AI

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained(
    "microsoft/Phi-3.5-mini-instruct",
    device_map="cpu",
    trust_remote_code=True
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base, "./kalro-lora-adapter")

print("Merging...")
merged = model.merge_and_unload()

print("Saving merged model...")
merged.save_pretrained("./kalro-merged-model")
tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-mini-instruct")
tokenizer.save_pretrained("./kalro-merged-model")

print("✅ Merged model saved to ./kalro-merged-model")