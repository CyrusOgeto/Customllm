# test_swahili_v2.py - CORRECTED VERSION

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

print("Loading base model...")
# FIX 1: Use the SAME model that was used for training
base = AutoModelForCausalLM.from_pretrained(
    "Alfaxad/gemma2-2b-swahili-it",  # ← Changed to match training
    device_map="auto",
    torch_dtype=torch.float16
)
tokenizer = AutoTokenizer.from_pretrained("Alfaxad/gemma2-2b-swahili-it")  # ← Changed
tokenizer.pad_token = tokenizer.eos_token

print("Loading your adapter...")
model = PeftModel.from_pretrained(base, "./swahili-lora-adapter")
model.eval()

# FIX 2: Use the GROUNDED prompt that matches training format
def ask(question):
    prompt = f"""### Swali la Kilimo:
{question}

### Jibu la KALRO (kutoka kwenye mafunzo ya KALRO pekee. Usiongeze taarifa mpya. Usitaje maeneo ambayo hayako kwenye mafunzo):

### Kumbuka: Jibu lako lazima litokane moja kwa moja na mafunzo uliyopewa. Usiongeze chochote."""
    
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=150,
            do_sample=False,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

print("\n📋 Testing your Swahili model:\n")
print("=" * 60)

q1 = "Where can I get soil testing services?"
print(f"Q: {q1}")
print(f"A: {ask(q1)}")
print("-" * 60)

q2 = "How to control fall armyworm?"
print(f"Q: {q2}")
print(f"A: {ask(q2)}")
print("-" * 60)

q3 = "Where can I get Ruiru 11 coffee seedlings?"
print(f"Q: {q3}")
print(f"A: {ask(q3)}")
print("-" * 60)