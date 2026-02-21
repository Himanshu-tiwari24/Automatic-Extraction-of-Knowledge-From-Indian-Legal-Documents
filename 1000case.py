import pandas as pd

input_csv = 'folder_pdf_texts.csv'  
output_csv = 'balanced_samples.csv'

df = pd.read_csv(input_csv)

def get_outcome(text):
    text = str(text).lower()
    if 'acquittal' in text or 'acquitted' in text:
        return 'acquittal'
    elif 'dismissed' in text or 'case dismissed' in text or 'petition dismissed' in text:
        return 'dismissed'
    elif 'convicted' in text or 'conviction' in text or 'found guilty' in text or 'death sentence' in text:
        return 'conviction'
    else:
        return 'unknown'

df['label'] = df['text'].apply(get_outcome)

# Unknown labels hatao
df = df[df['label'] != 'unknown']

# Balanced sampling
samples_per_label = 350
final_samples = []
labels = df['label'].unique()

for label in labels:
    label_df = df[df['label'] == label]
    if len(label_df) < samples_per_label:
        print(f"Warning: Sirf {len(label_df)} samples available hain for label '{label}'")
    sampled = label_df.sample(n=min(samples_per_label, len(label_df)), random_state=42)
    final_samples.append(sampled)

balanced_df = pd.concat(final_samples)

balanced_df.to_csv(output_csv, index=False)

print(f"Balanced samples saved in '{output_csv}' with total {len(balanced_df)} samples")
