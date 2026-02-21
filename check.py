import pandas as pd

df = pd.read_csv('balanced_samples.csv')  

print("Sample counts per label:")
print(df['label'].value_counts())