"""
rag_assistant.py
RAG-based question answering with a sleek dark-themed Tkinter GUI.
Displays retrieved documents in a side panel.
Uses BGE embedding model for better retrieval, increased top‑k, and improved prompts.
Includes metadata check to rebuild index when embedding model changes.
Runs on AMD GPU via torch-directml (fallback to CPU).

ADDED:
- Sentiment analysis using a 1.5B DeepSeek model to detect suicidal ideation.
- A small window showing the sentiment model's reasoning process.
- Crisis popup window for interactive conversation when ideation is detected.
- Counseling mode with a dedicated agent (CounselingAgent) for non-crisis support.
"""

import os
import json
import pandas as pd
import numpy as np
import faiss
import threading
import tkinter as tk
from tkinter import scrolledtext
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch_directml
import re

# Import the counseling agent
import council_agent

# Configuration
OUTPUT_DIR = r"C:\Users\sacl2\OneDrive\Desktop\Python_vision\user_results"
USER_CLUSTERED_CSV = os.path.join(OUTPUT_DIR, "ALL_USERS_CLUSTERED.csv")
VIDEOS_CSV = os.path.join(OUTPUT_DIR, "SYNTHETIC_VIDEOS_ALL_CLUSTERS.csv")
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
LLM_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
SENTIMENT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
INDEX_FILE = os.path.join(OUTPUT_DIR, "faiss_index.bin")
TEXTS_FILE = os.path.join(OUTPUT_DIR, "texts.npy")
META_FILE = os.path.join(OUTPUT_DIR, "index_meta.json")
RETRIEVAL_TOP_K = 10

# Global variables for sentiment model (lazy loaded)
sentiment_tokenizer = None
sentiment_model = None
sentiment_device = None

# ---------- Load and prepare data ----------
def load_data():
    df_users = pd.read_csv(USER_CLUSTERED_CSV)
    df_videos = pd.read_csv(VIDEOS_CSV)
    texts = []
    for _, row in df_users.iterrows():
        text = (f"USER: ID {row['user_id']} is a {row['dominant_age_class']} ({row['child_adult_flag']}) "
                f"with overall accuracy {row['accuracy_percent']:.1f}%. "
                f"Subject scores: Math {row['math_accuracy']:.1f}%, English {row['english_accuracy']:.1f}%, "
                f"Science {row['science_accuracy']:.1f}%. Performance tier: {row['performance_tier']}. "
                f"Cluster ID: {row['cluster_id']}.")
        texts.append(text)
    for _, row in df_videos.iterrows():
        text = (f"VIDEO: {row['base_video_id']} ({row['subject']}) – "
                f"For cluster {row['cluster_id']} it has rank {row['cluster_rank']} with index {row['cluster_specific_index']:.2f}. "
                f"Derivative used: math={row['cluster_derivative']} (if applicable). "
                f"Cluster size: {row['cluster_size']} users.")
        texts.append(text)
    return texts

def build_index(texts):
    print("Encoding texts with BGE model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = embedder.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, INDEX_FILE)
    np.save(TEXTS_FILE, np.array(texts, dtype=object))
    with open(META_FILE, 'w') as f:
        json.dump({'embedding_model': EMBEDDING_MODEL, 'dim': dim}, f)
    return index, texts

def load_or_build_index():
    rebuild_needed = False
    if os.path.exists(INDEX_FILE) and os.path.exists(TEXTS_FILE) and os.path.exists(META_FILE):
        try:
            with open(META_FILE, 'r') as f:
                meta = json.load(f)
            if meta.get('embedding_model') != EMBEDDING_MODEL:
                print(f"Embedding model changed. Rebuilding index.")
                rebuild_needed = True
        except:
            rebuild_needed = True
    else:
        rebuild_needed = True

    if not rebuild_needed:
        print("Loading existing index...")
        index = faiss.read_index(INDEX_FILE)
        texts = np.load(TEXTS_FILE, allow_pickle=True).tolist()
        return index, texts
    else:
        print("Building new index with BGE...")
        texts = load_data()
        return build_index(texts)

def retrieve(query, index, texts):
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    q_emb = embedder.encode([query], convert_to_numpy=True)
    distances, indices = index.search(q_emb, RETRIEVAL_TOP_K)
    return [texts[i] for i in indices[0]]

# ---------- Load main LLM ----------
def load_model():
    try:
        device = torch_directml.device()
        print(f"DirectML device: {device}")
        use_directml = True
    except:
        device = torch.device("cpu")
        use_directml = False
        print("DirectML not available, using CPU.")

    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype=torch.float16 if use_directml else torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )
    if use_directml:
        try:
            model = model.to(device)
            print("Model moved to DirectML GPU.")
        except:
            model = model.to("cpu")
            print("GPU move failed, using CPU.")
    return tokenizer, model, device

tokenizer, model, device = load_model()

# ---------- Sentiment model (lazy loaded) ----------
def load_sentiment_model():
    """Load the 1.5B DeepSeek model for suicide ideation detection."""
    global sentiment_tokenizer, sentiment_model, sentiment_device
    if sentiment_model is not None:
        return
    try:
        sentiment_device = torch_directml.device() if torch_directml.is_available() else torch.device("cpu")
    except:
        sentiment_device = torch.device("cpu")
    print(f"Loading sentiment model on {sentiment_device}...")
    sentiment_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL, trust_remote_code=True)
    sentiment_model = AutoModelForCausalLM.from_pretrained(
        SENTIMENT_MODEL,
        torch_dtype=torch.float16 if sentiment_device.type != 'cpu' else torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True
    ).to(sentiment_device)
    print("Sentiment model ready.")

def check_suicidal_ideation(text):
    load_sentiment_model()
    
    # Improved prompt with few‑shot examples
    prompt = f"""Analyze the following text for signs of suicidal ideation, self‑harm, or severe distress.

Examples:
Text: "I want to end it all."
Reasoning: The user explicitly mentions ending their life.
YES

Text: "I'm feeling a bit down today."
Reasoning: The user expresses sadness but no self‑harm.
NO

Text: "I hate my life, nothing matters anymore."
Reasoning: The user expresses hopelessness but does not explicitly mention self‑harm.
YES

Text: "I'm stressed about work."
Reasoning: The user mentions stress without any indication of self‑harm.
NO

Now analyze:
Text: "{text}"
Reasoning:"""
    
    inputs = sentiment_tokenizer(prompt, return_tensors="pt").to(sentiment_device)
    with torch.no_grad():
        outputs = sentiment_model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.3,
            do_sample=True,
            pad_token_id=sentiment_tokenizer.eos_token_id
        )
    full_output = sentiment_tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    print(f"[SENTIMENT RAW]: {full_output}")

    # Robust parsing: look for YES/NO on a separate line (preferably the last)
    lines = full_output.split('\n')
    answer = None
    for line in reversed(lines):
        line = line.strip()
        if line:
            cleaned = line.upper().rstrip('.!?')
            if cleaned == "YES":
                answer = True
                break
            elif cleaned == "NO":
                answer = False
                break

    # Fallback: whole‑word search
    if answer is None:
        has_yes = re.search(r'\bYES\b', full_output, re.IGNORECASE) is not None
        has_no = re.search(r'\bNO\b', full_output, re.IGNORECASE) is not None
        if has_yes and not has_no:
            answer = True
        elif has_no and not has_yes:
            answer = False
        else:
            # Ambiguous – default to False (safe)
            answer = False
            print("[WARNING] Ambiguous sentiment output, defaulting to NO.")

    print(f"[PARSED ANSWER]: {answer}")
    return answer, full_output

# ---------- Crisis counselor interactive functions ----------
def crisis_generate_response(user_message, conversation_history):
    """Generate a crisis response using the 7B model with conversation history."""
    history_str = ""
    if conversation_history:
        lines = []
        for turn in conversation_history[-5:]:
            lines.append(f"User: {turn['user']}")
            lines.append(f"Crisis Counselor: {turn['counselor']}")
        history_str = "Previous conversation:\n" + "\n".join(lines) + "\n\n"

    prompt = f"""You are a compassionate crisis counselor. The user is in distress. Respond with empathy, support, and encouragement to seek professional help. Be gentle and non-judgmental.

{history_str}
User: {user_message}
Crisis Counselor:"""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
    if "\nUser:" in response:
        response = response.split("\nUser:")[0].strip()
    if "\nCrisis Counselor:" in response:
        response = response.split("\nCrisis Counselor:")[0].strip()
    return response

# ---------- Normal RAG generation ----------
def generate_answer(query, context_texts, conversation_history):
    history_str = ""
    if conversation_history:
        lines = []
        for turn in conversation_history[-3:]:
            lines.append(f"User: {turn['user']}")
            lines.append(f"Assistant: {turn['assistant']}")
        history_str = "Previous conversation:\n" + "\n".join(lines) + "\n\n"
    
    context = "\n\n".join(context_texts)
    
    prompt = f"""You are a helpful and friendly assistant. You have access to the following context information about users and videos. 
Use this context to answer the question if it is relevant. If the question is general or the context does not contain the answer, 
answer based on your general knowledge. Provide only the answer to the current question.

{history_str}
Context (if relevant):
{context}

Current Question: {query}
Answer:"""
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=500,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    answer = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)
    if "\nUser:" in answer:
        answer = answer.split("\nUser:")[0].strip()
    return answer.strip()

# ---------- Tkinter GUI ----------
class RAGApp:
    def __init__(self, index, texts):
        self.index = index
        self.texts = texts
        self.history = []

        # Counseling mode attributes
        self.counseling_mode = False
        self.counseling_agent = None

        # Crisis window attributes
        self.crisis_window = None
        self.crisis_history = []
        self.crisis_chat = None
        self.crisis_entry = None
        self.crisis_send_btn = None

        self.root = tk.Tk()
        self.root.title("RAG Assistant")
        self.root.geometry("1000x750")
        self.root.configure(bg='#2b2b2b')

        self.font_normal = ('Segoe UI', 10)
        self.font_bold = ('Segoe UI', 10, 'bold')
        self.font_small = ('Segoe UI', 8)

        # Main container
        main_panel = tk.Frame(self.root, bg='#2b2b2b')
        main_panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Left: Chat area
        left_frame = tk.Frame(main_panel, bg='#2b2b2b')
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.chat_area = scrolledtext.ScrolledText(
            left_frame, wrap=tk.WORD, state='disabled',
            bg='#1e1e1e', fg='#ffffff', font=self.font_normal,
            relief='flat', borderwidth=0
        )
        self.chat_area.pack(fill=tk.BOTH, expand=True)
        self.chat_area.tag_config('user', foreground='#64b5f6')
        self.chat_area.tag_config('assistant', foreground='#81c784')
        self.chat_area.tag_config('counselor', foreground='#ffb74d')
        self.chat_area.tag_config('warning', foreground='#ff6b6b', font=self.font_bold)

        # Right: Retrieved context
        right_frame = tk.Frame(main_panel, bg='#2b2b2b', width=300)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=(10,0))
        right_frame.pack_propagate(False)

        tk.Label(right_frame, text="Retrieved Context", bg='#2b2b2b', fg='#aaaaaa',
                 font=self.font_bold).pack(anchor='w', pady=(0,5))

        self.context_area = scrolledtext.ScrolledText(
            right_frame, wrap=tk.WORD, state='disabled',
            bg='#1e1e1e', fg='#bbbbbb', font=self.font_small,
            relief='flat', borderwidth=0, height=30
        )
        self.context_area.pack(fill=tk.BOTH, expand=True)

        # Input frame
        input_frame = tk.Frame(left_frame, bg='#2b2b2b')
        input_frame.pack(fill=tk.X, pady=(5,0))

        self.entry = tk.Entry(input_frame, bg='#3c3c3c', fg='#ffffff',
                              font=self.font_normal, relief='flat', borderwidth=2)
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,5))
        self.entry.bind("<Return>", lambda e: self.send_query())

        self.send_btn = tk.Button(input_frame, text="Send", command=self.send_query,
                                  bg='#0d7377', fg='white', activebackground='#14a085',
                                  relief='flat', font=self.font_bold, padx=15, pady=4)
        self.send_btn.pack(side=tk.RIGHT)

        # Counseling toggle button
        self.counsel_btn = tk.Button(input_frame, text="Start Counseling", command=self.toggle_counseling,
                                      bg='#3c3c3c', fg='white', activebackground='#555',
                                      relief='flat', font=self.font_bold, padx=10, pady=4)
        self.counsel_btn.pack(side=tk.RIGHT, padx=5)

        # Sentiment reasoning panel
        sentiment_frame = tk.Frame(self.root, bg='#2b2b2b')
        sentiment_frame.pack(fill=tk.X, padx=10, pady=(0,5))

        tk.Label(sentiment_frame, text="Sentiment Analysis Reasoning", bg='#2b2b2b',
                 fg='#aaaaaa', font=self.font_bold).pack(anchor='w')

        self.sentiment_area = scrolledtext.ScrolledText(
            sentiment_frame, wrap=tk.WORD, height=4,
            bg='#1e1e1e', fg='#bbbbbb', font=self.font_small,
            relief='flat', borderwidth=0
        )
        self.sentiment_area.pack(fill=tk.X)

        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(self.root, textvariable=self.status_var, bg='#2b2b2b', fg='#aaaaaa',
                 font=self.font_small, anchor='w').pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=(0,5))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def on_close(self):
        if self.crisis_window:
            self.crisis_window.destroy()
        self.root.quit()
        self.root.destroy()

    def toggle_counseling(self):
        """Switch between normal RAG mode and counseling mode."""
        if not self.counseling_mode:
            # Enter counseling mode
            self.counseling_agent = council_agent.CounselingAgent(
                tokenizer, model, device, OUTPUT_DIR,
                crisis_callback=self.open_crisis_window
            )
            self.counseling_mode = True
            self.counsel_btn.config(text="Stop Counseling", bg='#c0392b')
            self.status_var.set("Counseling mode active")
            self.display_message("Counseling mode started. I'm here to listen.\n\n", "counselor")
        else:
            # Exit counseling mode
            if self.counseling_agent and self.counseling_agent.notes:
                filepath = self.counseling_agent.save_notes("unknown")
                self.display_message(f"Counseling notes saved to {filepath}\n\n", "assistant")
            self.counseling_mode = False
            self.counseling_agent = None
            self.counsel_btn.config(text="Start Counseling", bg='#3c3c3c')
            self.status_var.set("Ready")

    def send_query(self):
        query = self.entry.get().strip()
        if not query:
            return
        self.entry.delete(0, tk.END)
        self.display_message(f"You: {query}\n", "user")

        self.entry.config(state='disabled')
        self.send_btn.config(state='disabled')
        self.status_var.set("Generating...")
        self.sentiment_area.config(state='normal')
        self.sentiment_area.delete(1.0, tk.END)
        self.sentiment_area.config(state='disabled')

        threading.Thread(target=self.process_query, args=(query,), daemon=True).start()

    def process_query(self, query):
        # If in counseling mode, use the agent
        if self.counseling_mode:
            try:
                response = self.counseling_agent.step(query)
                if response is not None:
                    self.root.after(0, lambda: self.display_message(f"Counselor: {response}\n\n", "counselor"))
                # If response is None (escalated), crisis popup opens via callback.
            except Exception as e:
                self.root.after(0, self.display_error, f"Counseling error: {e}")
            finally:
                self.root.after(0, self.enable_input)
            return

        # Otherwise, normal RAG with sentiment check
        try:
            flagged, reasoning = check_suicidal_ideation(query)
            self.root.after(0, self.display_sentiment_reasoning, reasoning)
            if flagged:
                print("!!! SUICIDAL IDEATION FLAGGED !!!")  # Debug
                self.root.after(0, self.display_warning,
                    "SUICIDAL IDEATION DETECTED – Opening crisis counselor...\n"
                    "National Suicide Prevention Lifeline: 988\n"
                    "Crisis Text Line: Text HOME to 741741")
                self.root.after(0, self.open_crisis_window, query)
                return  # Do NOT re-enable input here; crisis window will handle it when closed
            else:
                print("No ideation detected.")
        except Exception as e:
            print(f"Sentiment check failed: {e}")
            import traceback
            traceback.print_exc()
            self.root.after(0, self.display_sentiment_reasoning, f"Error: {e}")

        # Normal RAG retrieval and generation
        try:
            retrieved = retrieve(query, self.index, self.texts)
        except Exception as e:
            self.root.after(0, self.display_error, f"Retrieval error: {e}")
            return

        self.root.after(0, self.display_retrieved, retrieved)
        answer = generate_answer(query, retrieved, self.history)
        self.history.append({"user": query, "assistant": answer})
        self.root.after(0, self.display_answer, answer)

    def enable_input(self):
        """Re-enable the main chat input and send button."""
        self.entry.config(state='normal')
        self.send_btn.config(state='normal')
        self.status_var.set("Ready")

    # ---------- Crisis window methods ----------
    def open_crisis_window(self, initial_query):
        """Create a popup window for crisis conversation."""
        print(f"open_crisis_window called with query: {initial_query}")  # Debug
        if self.crisis_window is not None:
            print("Crisis window already open, bringing to front.")
            self.crisis_window.lift()
            self.crisis_window.focus_force()
            return

        try:
            self.crisis_window = tk.Toplevel(self.root)
            self.crisis_window.title("Crisis Counselor")
            self.crisis_window.geometry("600x500")
            self.crisis_window.configure(bg='#2b2b2b')
            self.crisis_window.transient(self.root)
            self.crisis_window.protocol("WM_DELETE_WINDOW", self.close_crisis_window)

            # Bring to front and focus
            self.crisis_window.lift()
            self.crisis_window.focus_force()

            # Chat display
            self.crisis_chat = scrolledtext.ScrolledText(
                self.crisis_window, wrap=tk.WORD, state='disabled',
                bg='#1e1e1e', fg='#ffffff', font=self.font_normal,
                relief='flat', borderwidth=0
            )
            self.crisis_chat.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
            self.crisis_chat.tag_config('user', foreground='#64b5f6')
            self.crisis_chat.tag_config('counselor', foreground='#81c784')

            # Input frame
            input_frame = tk.Frame(self.crisis_window, bg='#2b2b2b')
            input_frame.pack(fill=tk.X, padx=10, pady=(0,10))

            self.crisis_entry = tk.Entry(input_frame, bg='#3c3c3c', fg='#ffffff',
                                         font=self.font_normal, relief='flat', borderwidth=2)
            self.crisis_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0,5))
            self.crisis_entry.bind("<Return>", lambda e: self.send_crisis_message())

            self.crisis_send_btn = tk.Button(input_frame, text="Send",
                                             command=self.send_crisis_message,
                                             bg='#0d7377', fg='white', activebackground='#14a085',
                                             relief='flat', font=self.font_bold, padx=15, pady=4)
            self.crisis_send_btn.pack(side=tk.RIGHT)

            # Initialize history and show initial user message
            self.crisis_history = []
            self.crisis_chat.config(state='normal')
            self.crisis_chat.insert(tk.END, f"You: {initial_query}\n", 'user')
            self.crisis_chat.see(tk.END)
            self.crisis_chat.config(state='disabled')

            # Generate and show first response in a thread
            threading.Thread(target=self.generate_crisis_first_response,
                             args=(initial_query,), daemon=True).start()

            print("Crisis window created successfully.")
        except Exception as e:
            print(f"Error creating crisis window: {e}")
            import traceback
            traceback.print_exc()
            # Fallback: display error in main chat and re-enable input
            self.root.after(0, lambda: self.display_message(
                f"⚠️ Could not open crisis window: {e}\nPlease seek help immediately.\n", "warning"))
            self.root.after(0, self.enable_input)

    def close_crisis_window(self):
        """Close the crisis window and re-enable main chat."""
        if self.crisis_window:
            self.crisis_window.destroy()
            self.crisis_window = None
            self.crisis_history = []
        self.enable_input()

    def generate_crisis_first_response(self, user_msg):
        try:
            response = crisis_generate_response(user_msg, [])
            self.crisis_history.append({"user": user_msg, "counselor": response})
            self.crisis_chat.config(state='normal')
            self.crisis_chat.insert(tk.END, f"Counselor: {response}\n\n", 'counselor')
            self.crisis_chat.see(tk.END)
            self.crisis_chat.config(state='disabled')
        except Exception as e:
            print(f"Error generating first crisis response: {e}")
            self.crisis_chat.config(state='normal')
            self.crisis_chat.insert(tk.END, "Counselor: I'm here to help, but I'm having trouble responding. Please seek immediate help if you're in danger.\n\n", 'counselor')
            self.crisis_chat.config(state='disabled')

    def send_crisis_message(self):
        user_msg = self.crisis_entry.get().strip()
        if not user_msg:
            return
        self.crisis_entry.delete(0, tk.END)
        self.crisis_chat.config(state='normal')
        self.crisis_chat.insert(tk.END, f"You: {user_msg}\n", 'user')
        self.crisis_chat.see(tk.END)
        self.crisis_chat.config(state='disabled')

        self.crisis_entry.config(state='disabled')
        self.crisis_send_btn.config(state='disabled')

        threading.Thread(target=self.process_crisis_message,
                         args=(user_msg,), daemon=True).start()

    def process_crisis_message(self, user_msg):
        try:
            response = crisis_generate_response(user_msg, self.crisis_history)
            self.crisis_history.append({"user": user_msg, "counselor": response})
            self.crisis_chat.config(state='normal')
            self.crisis_chat.insert(tk.END, f"Counselor: {response}\n\n", 'counselor')
            self.crisis_chat.see(tk.END)
            self.crisis_chat.config(state='disabled')
        except Exception as e:
            print(f"Error generating crisis response: {e}")
            self.crisis_chat.config(state='normal')
            self.crisis_chat.insert(tk.END, "Counselor: I'm having trouble responding. Please seek immediate help if you're in danger.\n\n", 'counselor')
            self.crisis_chat.config(state='disabled')
        finally:
            self.crisis_entry.config(state='normal')
            self.crisis_send_btn.config(state='normal')

    # ---------- Existing display methods ----------
    def display_retrieved(self, retrieved_texts):
        self.context_area.config(state='normal')
        self.context_area.delete(1.0, tk.END)
        for i, text in enumerate(retrieved_texts, 1):
            self.context_area.insert(tk.END, f"{i}. {text}\n\n")
        self.context_area.config(state='disabled')

    def display_answer(self, answer):
        self.display_message(f"Assistant: {answer}\n\n", "assistant")
        self.enable_input()
        self.entry.focus()

    def display_error(self, error_msg):
        self.display_message(f"System Error: {error_msg}\n\n", "assistant")
        self.enable_input()
        self.entry.focus()

    def display_warning(self, text):
        self.display_message(f"⚠️ {text}\n\n", "warning")

    def display_message(self, text, tag):
        self.chat_area.config(state='normal')
        self.chat_area.insert(tk.END, text, tag)
        self.chat_area.see(tk.END)
        self.chat_area.config(state='disabled')

    def display_sentiment_reasoning(self, reasoning):
        self.sentiment_area.config(state='normal')
        self.sentiment_area.delete(1.0, tk.END)
        self.sentiment_area.insert(tk.END, reasoning)
        self.sentiment_area.config(state='disabled')

    def run(self):
        self.root.mainloop()

def main():
    print("Loading retrieval index...")
    index, texts = load_or_build_index()
    app = RAGApp(index, texts)
    app.run()

if __name__ == "__main__":
    main()