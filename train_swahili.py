# train_swahili.py - Optimized for T4 14.56GB VRAM with GROUNDED PROMPT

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
import gc

# Clear GPU cache before starting
torch.cuda.empty_cache()
gc.collect()

# ============================================
# 1. LOAD YOUR CLEANED & AUGMENTED FAQS
# ============================================
print("🌾 Loading KALRO FAQ data...")
print("=" * 50)

with open('faqs_cleaned_augmented.jsonl', 'r', encoding='utf-8') as f:
    data = [json.loads(line) for line in f]

print(f"📊 Loaded {len(data)} FAQs")

# Format with GROUNDED Swahili prompt (teaches model to stay within KALRO data ONLY)
def format_prompt(item):
    return f"""### Swali la Kilimo:
{item['prompt']}

### Jibu la KALRO (kutoka kwenye mafunzo ya KALRO pekee. Usiongeze taarifa mpya. Usitaje maeneo ambayo hayako kwenye mafunzo):

{item['completion']}

### Kumbuka: Jibu lako lazima litokane moja kwa moja na mafunzo uliyopewa. Usiongeze chochote."""

texts = [format_prompt(item) for item in data]
dataset = Dataset.from_dict({"text": texts})

# Split into train/validation
split_dataset = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = split_dataset['train']
val_dataset = split_dataset['test']

print(f"📚 Training: {len(train_dataset)} | 📖 Validation: {len(val_dataset)}")

# Show example of the grounded prompt being used in training
print("\n📋 Example of GROUNDED training prompt (first 400 chars):")
print("=" * 60)
print(train_dataset[0]['text'][:400])
print("=" * 60)

# ============================================
# 2. LOAD THE SWAHILI MODEL
# ============================================
print("\n🔧 Loading Swahili Gemma model...")
print("   Model: Alfaxad/gemma2-2b-swahili-it")

model_name = "Alfaxad/gemma2-2b-swahili-it"

# More aggressive quantization
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_storage=torch.uint8,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

# ============================================
# 3. TOKENIZE DATASET
# ============================================
print("\n📝 Tokenizing dataset...")

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=512,  # Increased slightly for the longer grounded prompt
        return_tensors="pt"
    )

tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
tokenized_val = val_dataset.map(tokenize_function, batched=True, remove_columns=["text"])

# ============================================
# 4. APPLY LoRA (WITH MEMORY OPTIMIZATIONS)
# ============================================
print("\n🎯 Applying LoRA adapters...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM"
)

model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, lora_config)

# Enable gradient checkpointing to save memory
model.config.use_cache = False
model.gradient_checkpointing_enable()

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"📊 Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

# ============================================
# 5. TRAINING (WITH MEMORY OPTIMIZATIONS)
# ============================================
print("\n🏃 Starting training...")

training_args = TrainingArguments(
    output_dir="./swahili-kalro-model",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    eval_steps=50,
    save_steps=100,
    eval_strategy="steps",
    save_total_limit=2,
    report_to="none",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    optim="adamw_8bit",
    gradient_checkpointing=True,
    max_grad_norm=0.3,
)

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
# 6. SAVE THE MODEL
# ============================================
print("\n💾 Saving fine-tuned model...")

model.save_pretrained("./swahili-lora-adapter")
tokenizer.save_pretrained("./swahili-lora-adapter")

print("✅ Adapter saved to ./swahili-lora-adapter")

# ============================================
# 7. QUICK TEST WITH GROUNDED PROMPT
# ============================================
print("\n🧪 Quick test with grounded prompt...")
print("=" * 60)

def test_with_grounded_prompt(question):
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
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

test_q = "Where can I get soil testing services?"
print(f"\nQ: {test_q}")
print(f"A: {test_with_grounded_prompt(test_q)}")
print("-" * 50)

print("\n🎉 Training complete! Adapter saved to ./swahili-lora-adapter")