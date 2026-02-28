"""
academic_profile.py
Academic quiz module with categorized questions (Math, English, Science).
"""

from tkinter import Tk, simpledialog
import os
from datetime import datetime
from sql_emulator import fetch_questions, fetch_all_categories, evaluate_answers


def run_with_id(user_id, output_dir):
    """Run categorized quiz, return structured data with per-category breakdown."""
    
    # Get all available categories
    all_categories = fetch_all_categories()
    
    # Filter to only math, english, science (exclude general for this flow)
    target_categories = ["math", "english", "science"]
    target_categories = [c for c in target_categories if c in all_categories]
    
    all_answers = []
    all_questions_data = []
    category_breakdown = {}
    
    root = Tk()
    root.withdraw()
    
    print(f"\n=== ACADEMIC ASSESSMENT FOR USER {user_id} ===")
    print(f"Categories: {', '.join(target_categories).upper()}\n")
    
    # Ask questions category by category
    for category in target_categories:
        questions_data = fetch_questions(category)
        print(f"--- {category.upper()} ({len(questions_data)} questions) ---")
        
        category_answers = []
        
        for i, q in enumerate(questions_data, 1):
            ans = simpledialog.askstring(f"User {user_id} - {category.upper()} Q{i}", q["text"])
            answer = ans if ans else "No answer"
            category_answers.append(answer)
            all_answers.append(answer)
        
        all_questions_data.extend(questions_data)
        category_breakdown[category] = {
            "questions": questions_data,
            "answers": category_answers
        }
        
        print(f"Completed {category.upper()}: {len(questions_data)} questions")
    
    root.destroy()
    
    # Evaluate all answers together
    result = evaluate_answers(all_answers, all_questions_data)
    correct = result["correct_count"]
    total = result["total"]
    accuracy = result["accuracy"]
    by_category = result["by_category"]
    
    # Overall tier
    if accuracy >= 80:
        tier = "High"
    elif accuracy >= 60:
        tier = "Medium"
    else:
        tier = "Low"
    
    # Save detailed text file
    filename = os.path.join(output_dir, f"user_{user_id}_academic.txt")
    with open(filename, "w", encoding="utf-8") as f:
        f.write(f"User {user_id} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Overall Score: {correct}/{total} ({accuracy:.1f}%) - Tier: {tier}\n")
        f.write("=" * 50 + "\n\n")
        
        # Per-category breakdown
        f.write("PER-CATEGORY BREAKDOWN:\n")
        f.write("-" * 30 + "\n")
        for cat, stats in by_category.items():
            cat_acc = stats["accuracy"]
            cat_correct = stats["correct"]
            cat_total = stats["total"]
            f.write(f"{cat.upper()}: {cat_correct}/{cat_total} ({cat_acc:.1f}%)\n")
        f.write("\n" + "=" * 50 + "\n\n")
        
        # Detailed question list
        f.write("DETAILED RESULTS:\n")
        f.write("-" * 30 + "\n")
        for i, category, q_text, user_ans, correct_ans, correctness in result["results"]:
            f.write(f"Q{i} [{category.upper()}]: {q_text}\n")
            f.write(f"  Your answer: {user_ans} | Correct: {correct_ans} | {correctness}\n\n")
    
    print(f"\nOverall: {correct}/{total} ({accuracy:.1f}%) - Tier: {tier}")
    print(f"Results saved to {filename}")
    
    # Return enhanced data structure
    return {
        "total": total,
        "correct_count": correct,
        "accuracy": accuracy,
        "tier": tier,
        "by_category": by_category,
        "output_file": filename
    }


if __name__ == "__main__":
    run_with_id("test", r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results")