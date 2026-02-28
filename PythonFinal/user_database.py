"""
user_database.py
Handles storage of quiz results by generating a random user number and
writing a detailed text file for each attempt. Ensures the user number is unique.
"""

from datetime import datetime
import os
import random

# Directory where per‑user result files will be stored
OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"

def get_unique_user_number():
    """
    Generate a random 6‑digit number and check that no file
    named user_<number>.txt already exists in OUTPUT_DIR.
    Returns the number as a string.
    """
    max_attempts = 100  # safety: avoid infinite loop
    for _ in range(max_attempts):
        num = str(random.randint(100000, 999999))
        filepath = os.path.join(OUTPUT_DIR, f"user_{num}.txt")
        if not os.path.exists(filepath):
            return num
    # If we somehow exhaust attempts, fallback to a timestamp-based number
    fallback = datetime.now().strftime("%y%m%d%H%M%S")
    print(f"Warning: Could not find unique random number after {max_attempts} tries. Using fallback {fallback}.")
    return fallback

def store_results(user_answers, questions_data, accuracy):
    """
    Generates a unique random user number, creates a file named user_<number>.txt
    in OUTPUT_DIR, and writes the quiz details into it.
    """
    # Ensure the output directory exists
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Get a unique user number
    user_num = get_unique_user_number()
    filename = f"user_{user_num}.txt"
    filepath = os.path.join(OUTPUT_DIR, filename)

    # Prepare data for writing
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    correct_answers = [q["answer"] for q in questions_data]

    # Build the content
    lines = []
    lines.append("=" * 50)
    lines.append(f"Quiz Results for User #{user_num}")
    lines.append(f"Timestamp: {timestamp}")
    lines.append("=" * 50)
    lines.append("")

    for i, (q_data, user_ans) in enumerate(zip(questions_data, user_answers), start=1):
        q_text = q_data["text"]
        correct = q_data["answer"]
        lines.append(f"Question {i}: {q_text}")
        lines.append(f"  Your answer   : {user_ans}")
        lines.append(f"  Correct answer: {correct}")
        # Mark correct/incorrect
        if user_ans is not None and user_ans.strip().lower() == correct:
            lines.append("  Result: CORRECT")
        else:
            lines.append("  Result: INCORRECT")
        lines.append("")

    lines.append("-" * 30)
    lines.append(f"Overall accuracy: {accuracy:.1f}%")
    lines.append("=" * 50)

    # Write to file
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Results saved to {filepath}")