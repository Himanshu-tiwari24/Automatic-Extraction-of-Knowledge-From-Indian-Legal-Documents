import pandas as pd
import re

# Input and output file paths
input_csv = 'balanced_samples.csv'
output_csv = 'cleaned_balanced_samples.csv'

# Load the CSV file
df = pd.read_csv(input_csv)

# Function to clean the text column
def clean_text(text):
    if not isinstance(text, str):
        return text

    # Strip leading/trailing spaces
    text = text.strip()
    
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    
    # Replace multiple spaces with a single space
    text = re.sub(r'\s+', ' ', text)
    
    # Remove page numbers or numbering patterns (e.g., "Page 1", "(1)", "1.")
    text = re.sub(r'(page\s*\d+|\(\d+\)|^\d+\.\s*)', '', text, flags=re.IGNORECASE)
    
    # Add more unwanted pattern removals here if needed
    
    return text.strip()

# Apply text cleaning to the 'text' column
df['text'] = df['text'].apply(clean_text)

# Clean up extra spaces in column headers and string columns
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].str.strip()

# 🔀 Shuffle all rows randomly to mix all cases
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save the cleaned and shuffled dataset
df.to_csv(output_csv, index=False, encoding='utf-8')

print(f"✅ Cleaned and shuffled CSV saved as {output_csv}")
