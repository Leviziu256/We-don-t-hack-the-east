"""
gate.py
GUI-based orchestrator with dark theme (same as rag.py). Handles:
- Unique user ID generation
- Live vision capture (3 photos) with age estimation
- Academic quiz (Math, English, Science) with multiple-choice radio buttons
- Merging results into master CSV
- Optional cluster integration
"""

import os
import random
import csv
import glob
import threading
import tkinter as tk
from tkinter import messagebox
from datetime import datetime
import cv2
import numpy as np
from PIL import Image, ImageTk

# Import core logic from existing modules
import vision
import sql_emulator
import integrate_user

OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----- Utility functions (originally from old gate.py) -----
def generate_unique_id():
    """Generate unique 6-digit user ID."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for _ in range(100):
        user_id = str(random.randint(100000, 999999))
        if not glob.glob(os.path.join(OUTPUT_DIR, f"user_{user_id}*")):
            return user_id
    return datetime.now().strftime("%y%m%d%H%M%S")

def create_master_csv(user_id, vision_data, academic_data):
    """Create unified CSV master file for cluster analysis."""
    master_file = os.path.join(OUTPUT_DIR, "ALL_USERS_MASTER.csv")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    by_category = academic_data.get("by_category", {})
    math_acc = round(by_category.get("math", {}).get("accuracy", 0), 2) if "math" in by_category else 0
    english_acc = round(by_category.get("english", {}).get("accuracy", 0), 2) if "english" in by_category else 0
    science_acc = round(by_category.get("science", {}).get("accuracy", 0), 2) if "science" in by_category else 0
    
    row = {
        "user_id": user_id,
        "timestamp": timestamp,
        "vision_mode": vision_data.get("mode"),
        "vision_samples": vision_data.get("sample_count", 0),
        "dominant_age_class": vision_data.get("dominant_class"),
        "child_adult_flag": vision_data.get("child_adult_flag"),
        "avg_confidence": vision_data.get("avg_confidence"),
        "academic_total": academic_data.get("total", 0),
        "academic_correct": academic_data.get("correct_count", 0),
        "accuracy_percent": round(academic_data.get("accuracy", 0), 2),
        "math_accuracy": math_acc,
        "english_accuracy": english_acc,
        "science_accuracy": science_acc,
        "performance_tier": academic_data.get("tier"),
        "vision_file": vision_data.get("output_file"),
        "academic_file": academic_data.get("output_file")
    }
    
    file_exists = os.path.isfile(master_file)
    try:
        with open(master_file, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except PermissionError:
        messagebox.showerror(
            "File Access Error",
            f"Cannot write to {master_file}\n\n"
            "Please close the file if it is open in another program (e.g., Excel) and try again."
        )
        raise  # Re-raise to stop further processing
    return master_file
# ----------------------------------------------------------

class GateApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("User Profiling System")
        self.root.geometry("900x700")
        self.root.configure(bg='#2b2b2b')

        # Fonts
        self.font_normal = ('Segoe UI', 10)
        self.font_bold = ('Segoe UI', 10, 'bold')
        self.font_small = ('Segoe UI', 8)

        # User data
        self.user_id = generate_unique_id()
        self.vision_data = None
        self.academic_data = None
        self.current_step = 0
        self.steps = ["Welcome", "Vision Capture", "Quiz", "Summary"]
        self.quiz_questions = []          # list of all questions (category order)
        self.quiz_answers = []             # user answers in order
        self.current_q_index = 0
        self.video_capture = None
        self.after_id = None

        # Build UI
        self.create_widgets()
        self.show_step(0)

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def create_widgets(self):
        # Header with user ID
        header = tk.Frame(self.root, bg='#2b2b2b')
        header.pack(fill=tk.X, padx=10, pady=5)
        tk.Label(header, text=f"User ID: {self.user_id}", font=self.font_bold,
                 bg='#2b2b2b', fg='#64b5f6').pack(side=tk.LEFT)

        # Main content area (changes per step)
        self.content_frame = tk.Frame(self.root, bg='#2b2b2b')
        self.content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Bottom status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                              bg='#2b2b2b', fg='#aaaaaa', font=self.font_small,
                              anchor='w', padx=10)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Navigation buttons
        nav_frame = tk.Frame(self.root, bg='#2b2b2b')
        nav_frame.pack(fill=tk.X, padx=10, pady=5)

        self.back_btn = tk.Button(nav_frame, text="← Back", command=self.prev_step,
                                  bg='#3c3c3c', fg='white', activebackground='#555',
                                  activeforeground='white', relief='flat', font=self.font_bold,
                                  padx=15, pady=4, state=tk.DISABLED)
        self.back_btn.pack(side=tk.LEFT, padx=5)

        self.next_btn = tk.Button(nav_frame, text="Next →", command=self.next_step,
                                  bg='#0d7377', fg='white', activebackground='#14a085',
                                  activeforeground='white', relief='flat', font=self.font_bold,
                                  padx=15, pady=4)
        self.next_btn.pack(side=tk.RIGHT, padx=5)

        # Cancel/Exit button
        self.exit_btn = tk.Button(nav_frame, text="Exit", command=self.on_closing,
                                  bg='#c0392b', fg='white', activebackground='#e74c3c',
                                  activeforeground='white', relief='flat', font=self.font_bold,
                                  padx=15, pady=4)
        self.exit_btn.pack(side=tk.RIGHT, padx=5)

    def clear_content(self):
        for widget in self.content_frame.winfo_children():
            widget.destroy()

    def show_step(self, step):
        self.clear_content()
        if step == 0:
            self.show_welcome()
        elif step == 1:
            self.show_vision()
        elif step == 2:
            self.show_quiz()
        elif step == 3:
            self.show_summary()

        # Update navigation buttons
        self.back_btn.config(state=tk.NORMAL if step > 0 else tk.DISABLED)
        if step == len(self.steps) - 1:
            self.next_btn.config(text="Finish", command=self.finish)
        else:
            self.next_btn.config(text="Next →", command=self.next_step)

    def next_step(self):
        if self.current_step < len(self.steps) - 1:
            # Validate current step before moving
            if self.current_step == 1 and not self.vision_data:
                messagebox.showwarning("Incomplete", "Please capture all 3 photos or skip vision.")
                return
            if self.current_step == 2 and len(self.quiz_answers) < len(self.quiz_questions):
                messagebox.showwarning("Incomplete", "Please answer all questions.")
                return
            self.current_step += 1
            self.show_step(self.current_step)

    def prev_step(self):
        if self.current_step > 0:
            self.current_step -= 1
            self.show_step(self.current_step)

    def finish(self):
        # All steps completed, save data and run integration
        self.save_and_integrate()

    # --- Step 0: Welcome ---
    def show_welcome(self):
        frame = tk.Frame(self.content_frame, bg='#2b2b2b')
        frame.pack(fill=tk.BOTH, expand=True)

        text = (
            "Welcome to the User Profiling System.\n\n"
            "This process consists of three steps:\n"
            "1. Vision Capture – we will take 3 photos to estimate your age.\n"
            "2. Academic Quiz – answer 30 multiple-choice questions (Math, English, Science).\n"
            "3. Summary – view your results and save them.\n\n"
            "Click 'Next' to begin."
        )
        label = tk.Label(frame, text=text, bg='#2b2b2b', fg='white',
                         font=self.font_normal, justify=tk.LEFT)
        label.pack(pady=20)

    # --- Step 1: Vision Capture ---
    def show_vision(self):
        frame = tk.Frame(self.content_frame, bg='#2b2b2b')
        frame.pack(fill=tk.BOTH, expand=True)

        # Video feed label
        self.video_label = tk.Label(frame, bg='black')
        self.video_label.pack(pady=10)

        # Capture button and counter
        control_frame = tk.Frame(frame, bg='#2b2b2b')
        control_frame.pack()

        self.capture_btn = tk.Button(control_frame, text="Capture Photo",
                                     command=self.capture_photo,
                                     bg='#0d7377', fg='white', activebackground='#14a085',
                                     activeforeground='white', relief='flat',
                                     font=self.font_bold, padx=15, pady=4)
        self.capture_btn.pack(side=tk.LEFT, padx=5)

        # --- SKIP VISION BUTTON (NEW) ---
        self.skip_btn = tk.Button(control_frame, text="Skip Vision", command=self.skip_vision,
                                  bg='#3c3c3c', fg='white', activebackground='#555',
                                  activeforeground='white', relief='flat', font=self.font_bold,
                                  padx=15, pady=4)
        self.skip_btn.pack(side=tk.LEFT, padx=5)
        # ---------------------------------

        self.photo_count_label = tk.Label(control_frame, text="Captured: 0/3",
                                          bg='#2b2b2b', fg='#aaaaaa', font=self.font_normal)
        self.photo_count_label.pack(side=tk.LEFT, padx=5)

        # Store predictions
        self.vision_predictions = []
        self.captured_count = 0

        # Start video capture in a separate thread
        self.video_capture = cv2.VideoCapture(0)
        self.update_video_feed()

    def update_video_feed(self):
        if self.video_capture and self.video_capture.isOpened():
            ret, frame = self.video_capture.read()
            if ret:
                # Convert frame to RGB for Tkinter
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
            self.after_id = self.root.after(30, self.update_video_feed)

    def capture_photo(self):
        if self.captured_count >= 3:
            messagebox.showinfo("Info", "You have already captured 3 photos.")
            return

        if self.video_capture:
            ret, frame = self.video_capture.read()
            if ret:
                # Save photo to disk
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                images_dir = os.path.join(OUTPUT_DIR, "images")
                os.makedirs(images_dir, exist_ok=True)
                photo_path = os.path.join(images_dir, f"user_{self.user_id}_{timestamp}.jpg")
                cv2.imwrite(photo_path, frame)

                # Run age prediction
                label, child_adult, conf = vision.ensemble_predict(frame)
                self.vision_predictions.append({
                    "label": label,
                    "child_adult": child_adult,
                    "conf": conf
                })
                self.captured_count += 1
                self.photo_count_label.config(text=f"Captured: {self.captured_count}/3")

                if self.captured_count == 3:
                    self.capture_btn.config(state=tk.DISABLED)
                    # Aggregate results
                    labels = [p["label"] for p in self.vision_predictions]
                    dominant = max(set(labels), key=labels.count)
                    ca_flag = "Child" if "Child" in dominant or "Teenager" in dominant else "Adult"
                    avg_conf = round(np.mean([p["conf"] for p in self.vision_predictions]), 3)

                    self.vision_data = {
                        "mode": "live",
                        "sample_count": 3,
                        "dominant_class": dominant,
                        "child_adult_flag": ca_flag,
                        "avg_confidence": avg_conf,
                        "output_file": os.path.join(OUTPUT_DIR, f"user_{self.user_id}_vision.csv")
                    }
                    # Save detail CSV
                    with open(self.vision_data["output_file"], 'w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow(["label", "child_adult", "confidence"])
                        for p in self.vision_predictions:
                            writer.writerow([p["label"], p["child_adult"], p["conf"]])

                    messagebox.showinfo("Success", "All 3 photos captured. You may proceed.")
            else:
                messagebox.showerror("Error", "Failed to capture photo.")

    # --- NEW METHOD: Skip Vision ---
    def skip_vision(self):
        """Skip the vision capture step and proceed to quiz."""
        if self.video_capture:
            self.video_capture.release()
            self.video_capture = None
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None

        self.vision_data = {
            "mode": "skipped",
            "sample_count": 0,
            "dominant_class": None,
            "child_adult_flag": None,
            "avg_confidence": 0.0,
            "output_file": None
        }

        # Disable the capture and skip buttons to prevent further clicks
        self.capture_btn.config(state=tk.DISABLED)
        self.skip_btn.config(state=tk.DISABLED)
        self.photo_count_label.config(text="Skipped")

        # Automatically move to the next step (quiz)
        self.next_step()
    # ---------------------------------

    # --- Step 2: Quiz ---
    def show_quiz(self):
        # Load questions from sql_emulator (Math, English, Science only)
        all_categories = sql_emulator.fetch_all_categories()
        target = ["math", "english", "science"]
        categories = [c for c in target if c in all_categories]

        self.quiz_questions = []
        for cat in categories:
            self.quiz_questions.extend(sql_emulator.fetch_questions(cat))

        self.quiz_answers = [None] * len(self.quiz_questions)
        self.current_q_index = 0

        self.display_question()

    def display_question(self):
        self.clear_content()
        frame = tk.Frame(self.content_frame, bg='#2b2b2b')
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        q = self.quiz_questions[self.current_q_index]
        q_num = self.current_q_index + 1
        total = len(self.quiz_questions)

        # Question text
        tk.Label(frame, text=f"Question {q_num}/{total}", font=self.font_bold,
                 bg='#2b2b2b', fg='#64b5f6').pack(anchor='w')
        tk.Label(frame, text=q["text"], wraplength=600, justify=tk.LEFT,
                 bg='#2b2b2b', fg='white', font=self.font_normal).pack(anchor='w', pady=10)

        # Answer options (radio buttons)
        self.answer_var = tk.StringVar(value=self.quiz_answers[self.current_q_index] or "")
        options = [("a) Yes", "a"), ("b) No", "b")]  # Adjust based on question format
        for text, val in options:
            rb = tk.Radiobutton(frame, text=text, variable=self.answer_var, value=val,
                                bg='#2b2b2b', fg='white', selectcolor='#2b2b2b',
                                activebackground='#3c3c3c', activeforeground='white',
                                font=self.font_normal)
            rb.pack(anchor='w', pady=2)

        # Navigation within quiz
        nav_frame = tk.Frame(frame, bg='#2b2b2b')
        nav_frame.pack(fill=tk.X, pady=20)

        if self.current_q_index > 0:
            prev_btn = tk.Button(nav_frame, text="Previous", command=self.prev_question,
                                 bg='#3c3c3c', fg='white', activebackground='#555',
                                 activeforeground='white', relief='flat', font=self.font_bold,
                                 padx=10)
            prev_btn.pack(side=tk.LEFT, padx=5)

        if self.current_q_index < total - 1:
            next_btn = tk.Button(nav_frame, text="Next", command=self.next_question,
                                 bg='#0d7377', fg='white', activebackground='#14a085',
                                 activeforeground='white', relief='flat', font=self.font_bold,
                                 padx=10)
            next_btn.pack(side=tk.RIGHT, padx=5)
        else:
            finish_btn = tk.Button(nav_frame, text="Finish Quiz", command=self.finish_quiz,
                                   bg='#0d7377', fg='white', activebackground='#14a085',
                                   activeforeground='white', relief='flat', font=self.font_bold,
                                   padx=10)
            finish_btn.pack(side=tk.RIGHT, padx=5)

    def prev_question(self):
        # Save current answer
        self.quiz_answers[self.current_q_index] = self.answer_var.get()
        self.current_q_index -= 1
        self.display_question()

    def next_question(self):
        # Save current answer
        self.quiz_answers[self.current_q_index] = self.answer_var.get()
        if self.quiz_answers[self.current_q_index] is None:
            messagebox.showwarning("No answer", "Please select an answer before proceeding.")
            return
        self.current_q_index += 1
        self.display_question()

    def finish_quiz(self):
        # Save last answer
        self.quiz_answers[self.current_q_index] = self.answer_var.get()
        if None in self.quiz_answers:
            messagebox.showwarning("Incomplete", "Please answer all questions.")
            return

        # Evaluate answers
        result = sql_emulator.evaluate_answers(self.quiz_answers, self.quiz_questions)
        correct = result["correct_count"]
        total = result["total"]
        accuracy = result["accuracy"]
        by_category = result["by_category"]

        # Determine tier
        if accuracy >= 80:
            tier = "High"
        elif accuracy >= 60:
            tier = "Medium"
        else:
            tier = "Low"

        # Save academic file
        filename = os.path.join(OUTPUT_DIR, f"user_{self.user_id}_academic.txt")
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"User {self.user_id} - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Overall Score: {correct}/{total} ({accuracy:.1f}%) - Tier: {tier}\n")
            f.write("=" * 50 + "\n\n")
            f.write("PER-CATEGORY BREAKDOWN:\n")
            for cat, stats in by_category.items():
                f.write(f"{cat.upper()}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.1f}%)\n")
            f.write("\n" + "=" * 50 + "\n\n")
            f.write("DETAILED RESULTS:\n")
            for i, (cat, q_text, user_ans, correct_ans, correctness) in enumerate(
                    [(r[1], r[2], r[3], r[4], r[5]) for r in result["results"]], 1):
                f.write(f"Q{i} [{cat.upper()}]: {q_text}\n")
                f.write(f"  Your answer: {user_ans} | Correct: {correct_ans} | {correctness}\n\n")

        self.academic_data = {
            "total": total,
            "correct_count": correct,
            "accuracy": accuracy,
            "tier": tier,
            "by_category": by_category,
            "output_file": filename
        }

        # Move to next step (summary)
        self.current_step += 1
        self.show_step(self.current_step)

    # --- Step 3: Summary ---
    def show_summary(self):
        frame = tk.Frame(self.content_frame, bg='#2b2b2b')
        frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        if self.vision_data and self.academic_data:
            # Handle skipped vision gracefully
            vision_line = f"  Dominant Age Class: {self.vision_data['dominant_class'] or 'N/A'}\n"
            ca_line = f"  Child/Adult: {self.vision_data['child_adult_flag'] or 'N/A'}\n"
            conf_line = f"  Average Confidence: {self.vision_data['avg_confidence']:.3f}\n"

            text = (
                f"User ID: {self.user_id}\n\n"
                f"Vision Analysis:\n"
                f"{vision_line}{ca_line}{conf_line}\n"
                f"Academic Performance:\n"
                f"  Overall Accuracy: {self.academic_data['accuracy']:.1f}%\n"
                f"  Tier: {self.academic_data['tier']}\n"
            )
            for cat, stats in self.academic_data['by_category'].items():
                text += f"  {cat.capitalize()}: {stats['accuracy']:.1f}%\n"
        else:
            text = "No data available."

        label = tk.Label(frame, text=text, bg='#2b2b2b', fg='white',
                         font=self.font_normal, justify=tk.LEFT)
        label.pack(pady=10)

    # --- Save and integrate ---
    def save_and_integrate(self):
        # Create master CSV entry
        master_file = create_master_csv(self.user_id, self.vision_data, self.academic_data)
        self.status_var.set("Data saved. Running cluster integration...")
        self.next_btn.config(state=tk.DISABLED)
        self.back_btn.config(state=tk.DISABLED)

        # Run integration in background
        threading.Thread(target=self.integrate_thread, daemon=True).start()

    def integrate_thread(self):
        try:
            integrate_user.run_integration(self.user_id, num_synthetic=1000)
            self.root.after(0, self.integration_done, True, None)
        except Exception as e:
            self.root.after(0, self.integration_done, False, str(e))

    def integration_done(self, success, error):
        if success:
            messagebox.showinfo("Success", "User successfully integrated into clusters.")
        else:
            messagebox.showerror("Integration Error", f"Failed: {error}")
        self.status_var.set("Done. You may close the application.")
        self.next_btn.config(state=tk.NORMAL, text="Exit", command=self.on_closing)

    def on_closing(self):
        if self.video_capture:
            self.video_capture.release()
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.root.quit()
        self.root.destroy()


if __name__ == "__main__":
    app = GateApp()
    app.root.mainloop()