# main.py - Using standard Trainer instead of SFTTrainer

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model
import json

# ============================================
# 1. LOAD YOUR FAQS FROM JSONL
# ============================================
print("🌾 Loading agricultural FAQ data from faqs.jsonl...")
print("=" * 50)

data = []
with open('faqs.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            data.append(json.loads(line))

print(f"📊 Total entries loaded: {len(data)}")

seen = set()
unique_data = []
for item in data:
    if item['prompt'] not in seen:
        seen.add(item['prompt'])
        unique_data.append(item)

print(f"✅ After removing duplicates: {len(unique_data)} unique FAQs")

# ============================================
# 2. CREATE PROMPTS AND TOKENIZE
# ============================================
print("\n📝 Creating and tokenizing prompts...")

def format_prompt(item):
    return f"### Question:\n{item['prompt']}\n\n### Answer:\n{item['completion']}"

texts = [format_prompt(item) for item in unique_data]

dataset = Dataset.from_dict({"text": texts})

# Split
split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = split_dataset['train']
val_dataset = split_dataset['test']

print(f"📚 Training examples: {len(train_dataset)}")
print(f"📖 Validation examples: {len(val_dataset)}")

# ============================================
# 3. SETUP MODEL
# ============================================
print("\n🔧 Setting up model...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)

model_name = "microsoft/Phi-3.5-mini-instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ============================================
# 4. TOKENIZE DATASET
# ============================================
print("\n📝 Tokenizing dataset...")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=512,
        return_tensors="pt"
    )

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# ============================================
# 5. APPLY LoRA
# ============================================
print("\n🎯 Applying LoRA adapters...")

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_config)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"📊 Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# ============================================
# 6. TRAIN USING STANDARD TRAINER
# ============================================
print("\n🏃 Starting training...")

training_args = TrainingArguments(
    output_dir="./kalro-model",
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    eval_steps=50,
    save_steps=100,
    eval_strategy="steps",
    save_total_limit=3,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)

# Data collator for language modeling
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
)

trainer.train()

print("\n✅ Training completed!")

# ============================================
# 7. SAVE THE MODEL
# ============================================
print("\n💾 Saving fine-tuned model...")

model.save_pretrained("./kalro-lora-adapter")
tokenizer.save_pretrained("./kalro-lora-adapter")

merged_model = model.merge_and_unload()
merged_model.save_pretrained("./kalro-merged")
tokenizer.save_pretrained("./kalro-merged")

print("✅ Model saved to ./kalro-merged")

# ============================================
# 8. TEST THE MODEL
# ============================================
print("\n🧪 Testing your model...")

def ask_model(question):
    prompt = f"### Question:\n{question}\n\n### Answer:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = merged_model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Answer:" in response:
        response = response.split("### Answer:")[-1].strip()
    return response

test_questions = [
    "Enquiry on where to get soil testing services",
    "How to control pests in maize",
]

for q in test_questions:
    print(f"\n👨‍🌾 Q: {q}")
    print(f"🌱 A: {ask_model(q)[:300]}...")

print("\n" + "=" * 50)
print("🎉 ALL DONE!")
print("=" * 50)