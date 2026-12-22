import pandas as pd
import google.generativeai as genai
import re

# Replace with your actual API key
gemini_api_key = "YOUR_GEMINI_API_KEY"
genai.configure(api_key=gemini_api_key)

def call_llm(prompt, model_name="gemini-pro"):
    """
    Sends a prompt to the Gemini LLM and returns the response.
    """
    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt)
        llm_response = response.text
        return llm_response
    except Exception as e:
        print(f"Error calling LLM: {e}")
        return "Error: Could not retrieve answer."

def process_data(input_file, output_file_submit, output_file_format, prompt):
    """
    Reads the input CSV, generates predictions using LLM,
    and saves the results to two output CSV files:
    - mmlu_submit.csv (with full LLM output)
    - submit_format.csv (with only Question ID and Target)
    """
    df = pd.read_csv(input_file)
    predictions = # Initialize as an empty list
    full_responses = # Initialize as an empty list

    for index, row in df.iterrows():
        question = row['Input']  # Assuming 'Input' is the correct column name
        llm_response = call_llm(prompt + question)
        predicted_answer = extract_answer(llm_response)
        predictions.append(predicted_answer)
        full_responses.append(llm_response)

    # Create mmlu_submit.csv
    df['predicted'] = full_responses
    df.to_csv(output_file_submit, index=False)

    # Create submit_format.csv
    submission_df = pd.DataFrame({'Question ID': df['Question ID'], 'Target': predictions})
    submission_df.to_csv(output_file_format, index=False)

def extract_answer(llm_response):
    """
    Extracts the answer (A, B, C, or D) from the LLM's response string,
    specifically after "Final Answer: ".
    Uses regular expressions for more robust parsing.
    """
    match = re.search(r"Final Answer:\s*([A-D])", llm_response, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    else:
        print(f"Warning: Could not extract answer from LLM response: {llm_response}")
        return "A"  # Default answer

def design_prompt():
    prompt = """
Here are some multiple-choice questions from various subjects. Your task is to select the correct answer (A, B, C, or D) for each question.
You should explain your reasoning step-by-step and then provide the final answer.

Question: This question refers to the following information.
The following quote is from Voltaire in response to the 1755 Lisbon earthquake.
My dear sir, nature is very cruel. One would find it hard to imagine how the laws of movement cause such frightful disasters in the best of possible worlds. A hundred thousand ants, our fellows, crushed all at once in our ant-hill, and half of them perishing, no doubt in unspeakable agony, beneath the wreckage from which they cannot be drawn. Families ruined all over Europe, the fortune of a hundred businessmen, your compatriots, swallowed up in the ruins of Lisbon. What a wretched gamble is the game of human life! What will the preachers say, especially if the palace of the Inquisition is still standing? I flatter myself that at least the reverend father inquisitors have been crushed like others. That ought to teach men not to persecute each other, for while a few holy scoundrels burn a few fanatics, the earth swallows up one and all.
—Voltaire, in a letter, 1755
The ideas expressed by Voltaire, above, best illustrate which of the following characteristics of Enlightenment intellectuals?
A. Many were accomplished scientists, who added important pieces to human understanding of the universe.
B. They utilized new methods of communicating their ideas, such as salons and inexpensive printed pamphlets.
C. Most rejected religion altogether and adopted atheism as the only credo of a rational man.
D. Many believed that the new scientific discoveries justified a more tolerant and objective approach to social and cultural issues.
Reasoning: Voltaire expresses doubt about the "best of all possible worlds" and highlights human suffering. This aligns with the Enlightenment's emphasis on reason and questioning traditional views.
Final Answer: D

Question: This question refers to the following information.
The assumption by a government of the office of Reliever-general to the poor is necessarily forbidden by the principle that a government cannot rightly do anything more than protect.
In demanding from a citizen contributions for the mitigation of distress … the state is … reversing its function.
… To enforce the fundamental law—to take care that every man has freedom to do all that he wills, provided he infringes not the equal freedom of any other man.
… [But that] is quite a separate thing from insuring him satisfaction.
…
The poverty of the incapable, the distresses that come upon the imprudent, the starvation of the idle, and those shoulderings aside of the weak by the strong … are the decrees of a large, farseeing benevolence.
… When regarded not separately, but in connection with the interests of universal humanity, these harsh fatalities are seen to be full of the highest beneficence.
Herbert Spencer, Social Statistics: Survival of the Fittest Applied to Humankind, 1851
From the passage, one may infer that Spencer advocated which social philosophy?
A. Utopian socialism
B. Social conservatism
C. Romanticism
D. Social Darwinism
Reasoning: The passage discusses "survival of the fittest" applied to humankind, a core tenet of Social Darwinism.
Final Answer: D

Question: """
    return prompt

#  Main execution flow
if __name__ == "__main__":
    input_csv = "mmlu_submit.csv"  # Or a smaller test file
    output_csv_submit = "mmlu_submit.csv"  # Output for full responses
    output_csv_format = "submit_format.csv"  # Output for submission format
    prompt = design_prompt()

    process_data(input_csv, output_csv_submit, output_csv_format, prompt)
    print("Predictions saved to", output_csv_submit)
    print("Predictions saved to", output_csv_format)