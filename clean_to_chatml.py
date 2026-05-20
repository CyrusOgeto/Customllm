# clean_to_chatml.py - Convert FAQ data to ChatML format with variations

import json
import re
from typing import List, Dict, Any
from collections import defaultdict
import random

# ============================================
# CONFIGURATION
# ============================================
INPUT_FILE = 'faqs_cleaned_augmented.jsonl'
OUTPUT_FILE = 'faqs_chatml.jsonl'
VARIATIONS_PER_FAQ = 3  # Generate 3 different question phrasings per FAQ

# Crop types for context-specific system prompts
CROP_TYPES = {
    'coffee': 'Coffee farming (arabica, robusta, Ruiru 11, Batian)',
    'maize': 'Maize/corn cultivation, pest control, storage',
    'beans': 'Bean farming, nitrogen fixation, varieties',
    'potato': 'Irish potato and sweet potato farming',
    'dairy': 'Dairy farming, cattle health, milk production',
    'poultry': 'Poultry farming, chicken health, egg production',
    'general': 'General agriculture'
}

# ============================================
# ENTITY EXTRACTION FUNCTIONS
# ============================================

def detect_crop(text: str) -> str:
    """Detect which crop/variety the question is about"""
    text_lower = text.lower()
    
    crop_keywords = {
        'coffee': ['coffee', 'kahawa', 'ruiru', 'batian', 'arabica', 'robusta'],
        'maize': ['maize', 'corn', 'mahindi', 'stover'],
        'beans': ['bean', 'maharagwe', 'legume'],
        'potato': ['potato', 'viazi', 'sweet potato', 'ngwaci'],
        'dairy': ['dairy', 'milk', 'ng\'ombe', 'cattle', 'cow'],
        'poultry': ['poultry', 'chicken', 'kuku', 'egg', 'layers', 'broilers']
    }
    
    for crop, keywords in crop_keywords.items():
        if any(keyword in text_lower for keyword in keywords):
            return crop
    return 'general'

def extract_entities(text: str) -> Dict[str, List[str]]:
    """Extract key entities like varieties, locations, actions"""
    entities = {
        'varieties': [],
        'locations': [],
        'actions': [],
        'organizations': ['KALRO']  # Default organization
    }
    
    text_lower = text.lower()
    
    # Known coffee varieties
    coffee_varieties = ['ruiru 11', 'batian', 'sl28', 'sl34', 'k7', 'blue mountain']
    for variety in coffee_varieties:
        if variety in text_lower:
            entities['varieties'].append(variety.title())
    
    # Common locations (Kenyan counties/regions)
    locations = ['kiambu', 'muranga', 'kiambu', 'nairobi', 'nakuru', 'eldoret', 'kisumu', 'meru', 'nyeri', 'kirinyaga', 'machakos']
    for loc in locations:
        if loc in text_lower:
            entities['locations'].append(loc.title())
    
    # Action verbs
    actions = ['buy', 'get', 'find', 'purchase', 'acquire', 'access', 'obtain']
    for action in actions:
        if action in text_lower:
            entities['actions'].append(action)
    
    return entities

# ============================================
# QUESTION VARIATION GENERATORS
# ============================================

def generate_question_variations(original_question: str, entities: Dict) -> List[str]:
    """Generate 3 different phrasings of the same question"""
    variations = []
    
    # Extract key info
    crop = detect_crop(original_question)
    has_variety = len(entities.get('varieties', [])) > 0
    variety = entities['varieties'][0] if has_variety else None
    
    # Variation 1: Direct, formal question
    direct_q = original_question
    
    # Variation 2: Natural, conversational (farmer perspective)
    natural_q = original_question
    if has_variety:
        natural_q = natural_q.replace(variety, f"the {variety} variety")
    natural_q = natural_q.replace("get", "find").replace("Where can I", "I'm looking for a place where I can")
    if "KALRO" in original_question:
        natural_q = natural_q.replace("KALRO", "the agricultural research center")
    
    # Variation 3: Technical/formal question
    technical_q = original_question
    if crop == 'coffee':
        technical_q = technical_q.replace("get", "access certified")
        if variety:
            technical_q = f"What are the official distribution channels for {variety} coffee planting materials?"
    elif crop == 'maize':
        technical_q = technical_q.replace("get", "procure")
    
    variations = [direct_q, natural_q, technical_q]
    
    # Ensure we have exactly 3 unique variations
    variations = list(dict.fromkeys(variations))  # Remove duplicates
    while len(variations) < 3:
        variations.append(direct_q)  # Pad with original if needed
    
    return variations[:3]

def standardize_answer(answer: str) -> str:
    """Standardize answer to include full organization names"""
    # Expand KALRO acronym
    if 'KALRO' in answer and 'Kenya Agricultural and Livestock Research Organization' not in answer:
        answer = answer.replace('KALRO', 'Kenya Agricultural and Livestock Research Organization (KALRO)')
    
    # Ensure proper formatting
    answer = answer.strip()
    if not answer.endswith(('.', '!', '?')):
        answer += '.'
    
    return answer

# ============================================
# SYSTEM PROMPT GENERATION
# ============================================

def get_system_prompt(crop: str) -> str:
    """Generate crop-specific system prompt"""
    crop_descriptions = {
        'coffee': "You are a technical agricultural expert specializing in Kenyan coffee farming, including varieties (Ruiru 11, Batian, SL28, SL34), nursery management, pest control, and harvesting.",
        'maize': "You are a technical agricultural expert specializing in Kenyan maize cultivation, including varieties, planting techniques, pest management (fall armyworm), post-harvest storage, and milling.",
        'beans': "You are a technical agricultural expert specializing in Kenyan bean farming, including nitrogen fixation, intercropping, varieties, and storage.",
        'potato': "You are a technical agricultural expert specializing in Kenyan potato farming, including seed certification, disease management (late blight), and storage.",
        'dairy': "You are a technical agricultural expert specializing in Kenyan dairy farming, including cattle breeds, feed management, milk hygiene, and common diseases.",
        'poultry': "You are a technical agricultural expert specializing in Kenyan poultry farming, including layer and broiler management, vaccination schedules, and housing.",
        'general': "You are a technical agricultural expert from the Kenya Agricultural and Livestock Research Organization (KALRO), providing accurate, research-backed answers to Kenyan farmers."
    }
    
    return crop_descriptions.get(crop, crop_descriptions['general'])

# ============================================
# MAIN CONVERSION FUNCTION
# ============================================

def convert_to_chatml(original_prompt: str, original_completion: str) -> List[Dict]:
    """Convert a single FAQ entry into ChatML format with variations"""
    
    # Extract entities and crop
    entities = extract_entities(original_prompt)
    crop = detect_crop(original_prompt)
    
    # Generate question variations
    variations = generate_question_variations(original_prompt, entities)
    
    # Standardize the answer
    standardized_answer = standardize_answer(original_completion)
    
    # Get system prompt
    system_prompt = get_system_prompt(crop)
    
    # Create ChatML entries for each variation
    chatml_entries = []
    
    for variation in variations:
        chatml_entry = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": variation},
                {"role": "assistant", "content": standardized_answer}
            ]
        }
        chatml_entries.append(chatml_entry)
    
    return chatml_entries

# ============================================
# BATCH PROCESSING
# ============================================

def process_file():
    """Main processing function"""
    print("🌾 Converting FAQs to ChatML format...")
    print("=" * 60)
    
    # Load original data
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        original_data = [json.loads(line) for line in f]
    
    print(f"📊 Loaded {len(original_data)} original FAQs")
    print(f"🔄 Generating {VARIATIONS_PER_FAQ} variations per FAQ")
    
    # Process each FAQ
    all_chatml = []
    stats = defaultdict(int)
    
    for i, item in enumerate(original_data):
        prompt = item.get('prompt', '')
        completion = item.get('completion', '')
        
        if not prompt or not completion:
            print(f"⚠️ Skipping entry {i}: missing prompt or completion")
            continue
        
        # Convert to ChatML
        chatml_entries = convert_to_chatml(prompt, completion)
        all_chatml.extend(chatml_entries)
        
        # Track crop statistics
        crop = detect_crop(prompt)
        stats[crop] += 1
        
        # Progress indicator
        if (i + 1) % 50 == 0:
            print(f"   Processed {i + 1}/{len(original_data)} FAQs...")
    
    # Save to file
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for entry in all_chatml:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    # Print statistics
    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE!")
    print("=" * 60)
    print(f"📁 Output saved to: {OUTPUT_FILE}")
    print(f"📈 Generated {len(all_chatml)} ChatML entries")
    print(f"   (from {len(original_data)} original FAQs × {VARIATIONS_PER_FAQ} variations)")
    print("\n📊 Crop distribution:")
    for crop, count in sorted(stats.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {crop.title()}: {count} FAQs")
    
    # Show example
    print("\n📋 Example output (first entry):")
    print("=" * 60)
    print(json.dumps(all_chatml[0], indent=2, ensure_ascii=False))
    print("=" * 60)

# ============================================
# OPTIONAL: VALIDATION FUNCTION
# ============================================

def validate_output(file_path: str):
    """Quick validation to ensure output is properly formatted"""
    print("\n🔍 Validating output format...")
    
    with open(file_path, 'r', encoding='utf-8') as f:
        entries = [json.loads(line) for line in f]
    
    required_roles = {'system', 'user', 'assistant'}
    errors = []
    
    for i, entry in enumerate(entries):
        messages = entry.get('messages', [])
        roles = {msg['role'] for msg in messages}
        
        if roles != required_roles:
            errors.append(f"Entry {i}: Missing roles. Found {roles}")
        
        # Check for KALRO expansion
        assistant_msg = next((msg['content'] for msg in messages if msg['role'] == 'assistant'), '')
        if 'KALRO' in assistant_msg and 'Kenya Agricultural and Livestock Research Organization' not in assistant_msg:
            errors.append(f"Entry {i}: KALRO not expanded in assistant response")
    
    if errors:
        print(f"⚠️ Found {len(errors)} validation issues:")
        for err in errors[:5]:  # Show first 5 errors
            print(f"   {err}")
    else:
        print("✅ All entries pass validation!")
    
    return len(errors) == 0

# ============================================
# RUN THE SCRIPT
# ============================================

if __name__ == "__main__":
    random.seed(42)  # For reproducible variations
    
    try:
        process_file()
        validate_output(OUTPUT_FILE)
        
        print("\n🎉 Next steps:")
        print("1. Use this ChatML format with Hugging Face's transformers")
        print("2. Train using the 'messages' column directly")
        print("3. The model will learn the association between KALRO and its full name")
        
    except FileNotFoundError:
        print(f"❌ Error: Could not find {INPUT_FILE}")
        print("   Make sure the file exists in the current directory")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()