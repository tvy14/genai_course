# main.py
import pandas as pd
import google.generativeai as genai
import os
import time

# Configure API (Replace with your actual API key)
GENAI_API_KEY = os.getenv('GEMINI_API_KEY')
genai.configure(api_key=GENAI_API_KEY)
model = genai.GenerativeModel('gemini-pro')

def build_prompt(row):
    """Construct few-shot prompt with chain-of-thought reasoning"""
    return f"""
Analyze this {row['task']} question and options carefully. 
Explain your reasoning step-by-step, then provide the final answer as a single letter.

Example 1:
Question: {mmlu_sample.iloc[0]['input']}
Options: A) {mmlu_sample.iloc[0]['A']} B) {mmlu_sample.iloc[0]['B']}
         C) {mmlu_sample.iloc[0]['C']} D) {mmlu_sample.iloc[0]['D']}
Reasoning: {mmlu_sample.iloc[0]['target']} is correct because... [sample reasoning]
Answer: {mmlu_sample.iloc[0]['target']}

Current Question: {row['input']}
Options:
A) {row['A']}
B) {row['B']}
C) {row['C']}
D) {row['D']}
Reasoning:"""

def parse_response(response):
    """Extract answer letter from model response"""
    for line in reversed(response.text.split('\n')):
        if 'answer:' in line.lower():
            return line[-1].upper()
    return None

def generate_predictions(df, trial_number):
    results = []
    for idx, row in df.iterrows():
        try:
            prompt = build_prompt(row)
            response = model.generate_content(prompt)
            answer = parse_response(response) or 'A'  # Fallback
            results.append({'ID': idx, 'target': answer})
            time.sleep(1)  # Rate limit handling
        except Exception as e:
            print(f"Error on row {idx}: {str(e)}")
            results.append({'ID': idx, 'target': 'A'})
    
    output_df = pd.DataFrame(results)
    output_df.to_csv(f'submit_format_trial-{trial_number}.csv', index=False)
    return output_df

if __name__ == "__main__":
    # Load data
    mmlu_sample = pd.read_csv('mmlu_sample.csv')
    mmlu_submit = pd.read_csv('mmlu_submit.csv')
    submit_format = pd.read_csv('submit_format.csv')
    
    # Generate predictions with distribution fallback
    trial_number = "001"  # Increment for each submission
    final_df = generate_predictions(mmlu_submit, trial_number)
    
    # Validate distribution
    sample_dist = mmlu_sample['target'].value_counts(normalize=True)
    final_dist = final_df['target'].value_counts(normalize=True)
    print(f"Sample Distribution:\n{sample_dist}\nFinal Distribution:\n{final_dist}")
