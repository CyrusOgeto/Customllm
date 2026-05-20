# transform_to_clean_faqs.py - Transform messy call center data to clean FAQs

import pandas as pd
import re
import json

def clean_question(text):
    """Convert messy question format to clean, natural question"""
    
    text = str(text)
    
    # Remove conversational prefixes
    prefixes = [
        r'^Enquiry on\s+',
        r'^Enquiry about\s+',
        r'^The farmer called to enquire on\s+',
        r'^The farmer called to get to know\s+',
        r'^The farmer called to get more information on\s+',
        r'^The farmer called to ask\s+',
        r'^The farmer called\s+',
        r'^Farmer called to enquire\s+',
        r'^The farmer requested to know\s+',
        r'^The farmer wanted to know\s+',
        r'^Enquiry onwhere\s+',
    ]
    
    for prefix in prefixes:
        text = re.sub(prefix, '', text, flags=re.IGNORECASE)
    
    # Fix specific typos
    text = re.sub(r'onwhere', 'where', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Capitalize first letter
    if text:
        text = text[0].upper() + text[1:]
    
    # Add question mark if it's a question
    question_words = ['Where', 'How', 'What', 'When', 'Why', 'Which', 'Can', 'Do', 'Is', 'Are']
    if any(text.startswith(w) for w in question_words) and text[-1] not in '?.!':
        text = text + '?'
    
    return text

def clean_answer(text):
    """Convert messy call center answer to clean, factual answer"""
    
    text = str(text)
    
    # Remove conversational prefixes
    prefixes = [
        r'^The farmer was informed that\s*',
        r'^The farmer was advised that\s*',
        r'^The farmer was referred to\s*',
        r'^The farmer was refererred to\s*',
        r'^The farmer was enlightened that\s*',
        r'^The farmer was taken through\s*',
        r'^Advised that\s*',
        r'^Enlightened that\s*',
        r'^Informed that\s*',
        r'^Explained that\s*',
        r'^The farmer was\s*',
        r'^Farmer was advised to\s*',
        r'^Farmer was informed that\s*',
    ]
    
    for prefix in prefixes:
        text = re.sub(prefix, '', text, flags=re.IGNORECASE)
    
    # Replace passive verbs with active
    text = re.sub(r'was refererred to', 'available at', text, flags=re.IGNORECASE)
    text = re.sub(r'was referred to', 'available at', text, flags=re.IGNORECASE)
    text = re.sub(r'can be outsourced from', 'available at', text, flags=re.IGNORECASE)
    text = re.sub(r'can be sourced from', 'available at', text, flags=re.IGNORECASE)
    text = re.sub(r'can be obtained from', 'available at', text, flags=re.IGNORECASE)
    
    # Remove callback and conversation patterns
    remove_patterns = [
        r'\.\s*The farmer was therefore.*?\.',
        r'\.\s*The farmer was given.*?\.',
        r'\.\s*The farmer called back.*?\.',
        r'\.\s*Due to proximity.*?\.',
        r'\.\s*The farmer expressed his gratitude.*?\.',
        r'\.\s*The farmer was linked.*?\.',
        r'\.\s*Therefore, the farmer was.*?\.',
        r'\.\s*was referred to.*?centre due to.*?\.',
        r'\.\s*was given the contact.*?\.',
        r'\.\s*was asked to reach out.*?\.',
        r'\s+and therefore the farmer.*?\.',
        r'\s+then the farmer.*?\.',
        r'\.\s*The farmer was advised to.*?\.',
        r'\.\s*The farmer was enlightened.*?\.',
        r'\.\s*The farmer was informed.*?\.',
        r'\.\s*The farmer was taken through.*?\.',
    ]
    
    for pattern in remove_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE | re.DOTALL)
    
    # Remove "was advised to" patterns
    text = re.sub(r',\s*was advised to.*?\.', '.', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+was advised to.*?\.', '.', text, flags=re.IGNORECASE)
    
    # Clean up multiple spaces and punctuation
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\.\.+', '.', text)
    text = re.sub(r'\.\s*\.', '.', text)
    
    # Take only up to first 2 sentences
    sentences = text.split('.')
    if len(sentences) > 2:
        text = '.'.join(sentences[:2]) + '.'
    
    # Remove trailing "and" or "the" at end
    text = re.sub(r'\s+(and|the|a|an)$', '', text)
    
    # Capitalize first letter
    if text:
        text = text[0].upper() + text[1:]
    
    # Add period if missing
    if text and text[-1] not in '.!?':
        text = text + '.'
    
    return text

def is_valid_answer(text):
    """Filter out bad answers"""
    if len(text) < 15:
        return False
    
    bad_patterns = [
        r'called back',
        r'expressed his gratitude',
        r'due to proximity',
        r'linked up with',
        r'refererred to',
        r'was given the',
        r'was asked to',
    ]
    
    for pattern in bad_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return False
    
    return True

# ============================================
# MAIN PROCESSING
# ============================================

print("🌾 Transforming KALRO call center data to clean FAQs...")
print("=" * 60)

# Load from Excel (source data)
df = pd.read_excel('CALL CENTRE CLEANED DATA.xlsx')

print(f"📊 Original rows: {len(df)}")

# Clean the data
df_clean = df.dropna(subset=['ENQUIRY', 'REMARKS'])

# Apply cleaning functions
df_clean['cleaned_question'] = df_clean['ENQUIRY'].apply(clean_question)
df_clean['cleaned_answer'] = df_clean['REMARKS'].apply(clean_answer)

# Filter valid answers
df_clean = df_clean[df_clean['cleaned_answer'].apply(is_valid_answer)]

# Remove duplicates
df_clean = df_clean.drop_duplicates(subset=['cleaned_question'])

print(f"✅ Cleaned rows: {len(df_clean)}")

# Save as JSONL - overwriting your existing file
output_file = 'faqs_cleaned_augmented.jsonl'
with open(output_file, 'w', encoding='utf-8') as f:
    for _, row in df_clean.iterrows():
        record = {
            "prompt": row['cleaned_question'],
            "completion": row['cleaned_answer']
        }
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

print(f"💾 Saved to: {output_file}")

# Display samples
print("\n📋 FIRST 10 CLEANED SAMPLES:")
print("=" * 60)

for i, (_, row) in enumerate(df_clean.head(10).iterrows()):
    print(f"\n{i+1}. Q: {row['cleaned_question']}")
    print(f"   A: {row['cleaned_answer']}")
    print("-" * 40)