
import os
import fitz  
import csv
folder_path = r"C:\Users\i\OneDrive\Desktop\himanshu\dataset"  
output_csv = "folder_pdf_texts.csv"

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['filename', 'text'])  # Headers

    for filename in os.listdir(folder_path):
        if filename.lower().endswith('.pdf'):
            file_path = os.path.join(folder_path, filename)
            try:
                text = extract_text_from_pdf(file_path)
                writer.writerow([filename, text])
                print(f"Processed {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

print(f"All PDF texts saved in {output_csv}")