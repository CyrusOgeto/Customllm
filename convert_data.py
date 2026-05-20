# convert_data.py - Run this first to convert your Excel to JSONL

import pandas as pd
import json

# Load your Excel file
# Make sure to upload your .xlsx file to the Studio first
df = pd.read_excel('CALL CENTRE CLEANED DATA.xlsx')  # Change to your actual filename

# Display the first few rows to verify
print("First 5 rows of your data:")
print(df.head())

# Clean the data - remove rows with missing values
df_clean = df.dropna(subset=['ENQUIRY', 'REMARKS'])
print(f"\nOriginal rows: {len(df)}")
print(f"Clean rows: {len(df_clean)}")

# Convert to JSONL format
output_file = 'faqs.jsonl'
with open(output_file, 'w', encoding='utf-8') as f:
    for idx, row in df_clean.iterrows():
        # Clean up the text (remove extra spaces, newlines)
        enquiry = str(row['ENQUIRY']).strip()
        remarks = str(row['REMARKS']).strip()
        
        # Create the JSON object
        faq_pair = {
            "prompt": enquiry,
            "completion": remarks
        }
        
        # Write as JSON line
        f.write(json.dumps(faq_pair, ensure_ascii=False) + '\n')

print(f"\n✅ Converted {len(df_clean)} FAQs to {output_file}")

# Show a sample of what was created
print("\n📝 Sample of your formatted data:")
with open(output_file, 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i < 3:  # Show first 3 examples
            print(json.loads(line))
        else:
            break