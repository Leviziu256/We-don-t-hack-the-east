"""
sql_emulator.py
Simulates a database that stores categorized questions and correct answers.
Provides functions to retrieve questions by category and to evaluate user answers.
"""

# Simulated "database table" with categories
_questions_table = [
    # Original 10 General Knowledge Questions (Category: "general")
    {"id": 1, "category": "general", "text": "Is the sky blue? (a) Yes  (b) No", "answer": "a"},
    {"id": 2, "category": "general", "text": "Is water wet? (a) Yes  (b) No", "answer": "a"},
    {"id": 3, "category": "general", "text": "Do dogs meow? (a) Yes  (b) No", "answer": "b"},
    {"id": 4, "category": "general", "text": "Is 2+2 equal to 4? (a) Yes  (b) No", "answer": "a"},
    {"id": 5, "category": "general", "text": "Is the earth flat? (a) Yes  (b) No", "answer": "b"},
    {"id": 6, "category": "general", "text": "Does the sun rise in the east? (a) Yes  (b) No", "answer": "a"},
    {"id": 7, "category": "general", "text": "Can humans breathe underwater? (a) Yes  (b) No", "answer": "b"},
    {"id": 8, "category": "general", "text": "Is ice hot? (a) Yes  (b) No", "answer": "b"},
    {"id": 9, "category": "general", "text": "Do birds fly? (a) Yes  (b) No", "answer": "a"},
    {"id": 10, "category": "general", "text": "Is the moon made of cheese? (a) Yes  (b) No", "answer": "b"},
    
    # Math Questions (10 questions)
    {"id": 11, "category": "math", "text": "Is 5 + 3 equal to 8? (a) Yes  (b) No", "answer": "a"},
    {"id": 12, "category": "math", "text": "Is 10 - 4 equal to 5? (a) Yes  (b) No", "answer": "b"},
    {"id": 13, "category": "math", "text": "Is 6 × 2 equal to 12? (a) Yes  (b) No", "answer": "a"},
    {"id": 14, "category": "math", "text": "Is 15 ÷ 3 equal to 4? (a) Yes  (b) No", "answer": "b"},
    {"id": 15, "category": "math", "text": "Is 7 + 6 equal to 13? (a) Yes  (b) No", "answer": "a"},
    {"id": 16, "category": "math", "text": "Is 9 - 5 equal to 3? (a) Yes  (b) No", "answer": "b"},
    {"id": 17, "category": "math", "text": "Is 4 × 5 equal to 20? (a) Yes  (b) No", "answer": "a"},
    {"id": 18, "category": "math", "text": "Is 18 ÷ 2 equal to 10? (a) Yes  (b) No", "answer": "b"},
    {"id": 19, "category": "math", "text": "Is 11 + 9 equal to 20? (a) Yes  (b) No", "answer": "a"},
    {"id": 20, "category": "math", "text": "Is 8 × 3 equal to 25? (a) Yes  (b) No", "answer": "b"},
    
    # English Questions (10 questions)
    {"id": 21, "category": "english", "text": "Is 'cat' spelled C-A-T? (a) Yes  (b) No", "answer": "a"},
    {"id": 22, "category": "english", "text": "Is 'receive' spelled R-E-C-E-I-V-E? (a) Yes  (b) No", "answer": "a"},
    {"id": 23, "category": "english", "text": "Is 'their' a possessive pronoun? (a) Yes  (b) No", "answer": "a"},
    {"id": 24, "category": "english", "text": "Is 'running' a noun? (a) Yes  (b) No", "answer": "b"},
    {"id": 25, "category": "english", "text": "Does a sentence need a verb? (a) Yes  (b) No", "answer": "a"},
    {"id": 26, "category": "english", "text": "Is 'beautifully' an adjective? (a) Yes  (b) No", "answer": "b"},
    {"id": 27, "category": "english", "text": "Is 'I' always capitalized in English? (a) Yes  (b) No", "answer": "a"},
    {"id": 28, "category": "english", "text": "Does 'apple' start with a vowel sound? (a) Yes  (b) No", "answer": "a"},
    {"id": 29, "category": "english", "text": "Is 'goed' the correct past tense of 'go'? (a) Yes  (b) No", "answer": "b"},
    {"id": 30, "category": "english", "text": "Is 'happier' the comparative form of 'happy'? (a) Yes  (b) No", "answer": "a"},
    
    # Science Questions (10 questions)
    {"id": 31, "category": "science", "text": "Is H2O the chemical formula for water? (a) Yes  (b) No", "answer": "a"},
    {"id": 32, "category": "science", "text": "Is the heart a muscle? (a) Yes  (b) No", "answer": "a"},
    {"id": 33, "category": "science", "text": "Do plants need sunlight for photosynthesis? (a) Yes  (b) No", "answer": "a"},
    {"id": 34, "category": "science", "text": "Is the speed of light faster than sound? (a) Yes  (b) No", "answer": "a"},
    {"id": 35, "category": "science", "text": "Is the atom the largest unit of matter? (a) Yes  (b) No", "answer": "b"},
    {"id": 36, "category": "science", "text": "Does sound travel in a vacuum? (a) Yes  (b) No", "answer": "b"},
    {"id": 37, "category": "science", "text": "Is DNA found in all living organisms? (a) Yes  (b) No", "answer": "a"},
    {"id": 38, "category": "science", "text": "Is gravity weaker on the Moon than Earth? (a) Yes  (b) No", "answer": "a"},
    {"id": 39, "category": "science", "text": "Is the boiling point of water 50 degrees Celsius? (a) Yes  (b) No", "answer": "b"},
    {"id": 40, "category": "science", "text": "Are electrons positively charged? (a) Yes  (b) No", "answer": "b"},
]


def fetch_questions(category=None):
    """
    Emulates: SELECT id, category, text, answer FROM questions
    If category is specified, filters by that category.
    Returns a list of dictionaries.
    """
    if category:
        return [row.copy() for row in _questions_table if row["category"] == category]
    return [row.copy() for row in _questions_table]


def fetch_all_categories():
    """
    Returns a list of all unique categories available.
    """
    return list(set(row["category"] for row in _questions_table))


def evaluate_answers(user_answers, questions_data):
    """
    Compares user answers against the provided questions_data.
    Returns a dictionary with:
        - correct_count: number of correct answers
        - total: total number of questions
        - accuracy: percentage (float)
        - results: list of tuples (question_num, category, question_text, user_answer, correct_answer, correctness)
        - by_category: dict with per-category stats
    """
    total = len(questions_data)
    correct_count = 0
    results = []
    by_category = {}

    for i, (user_ans, q_data) in enumerate(zip(user_answers, questions_data), start=1):
        correct_ans = q_data["answer"]
        q_text = q_data["text"]
        category = q_data["category"]
        
        if user_ans is not None and user_ans.strip().lower() == correct_ans:
            correct_count += 1
            correctness = "Correct"
        else:
            correctness = "Incorrect"
        
        results.append((i, category, q_text, user_ans, correct_ans, correctness))
        
        # Track per-category stats
        if category not in by_category:
            by_category[category] = {"correct": 0, "total": 0}
        by_category[category]["total"] += 1
        if correctness == "Correct":
            by_category[category]["correct"] += 1

    # Calculate per-category accuracy
    for cat in by_category:
        cat_total = by_category[cat]["total"]
        cat_correct = by_category[cat]["correct"]
        by_category[cat]["accuracy"] = (cat_correct / cat_total) * 100 if cat_total > 0 else 0

    accuracy = (correct_count / total) * 100 if total > 0 else 0
    
    return {
        "correct_count": correct_count,
        "total": total,
        "accuracy": accuracy,
        "results": results,
        "by_category": by_category
    }