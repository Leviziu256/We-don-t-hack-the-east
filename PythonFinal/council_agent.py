"""
council_agent.py
A simple counseling agent that engages the user in a supportive conversation,
gathers notes, and has basic planning capabilities.
"""

import os
from datetime import datetime
import torch

class CounselingAgent:
    def __init__(self, tokenizer, model, device, notes_dir="user_results",
                 crisis_callback=None):
        """
        Initialize the counseling agent with shared LLM resources.
        :param tokenizer: the tokenizer from the main LLM
        :param model: the model from the main LLM
        :param device: the device (GPU/CPU)
        :param notes_dir: directory where notes will be saved
        :param crisis_callback: function to call if crisis detected (optional)
        """
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.notes_dir = notes_dir
        self.crisis_callback = crisis_callback
        os.makedirs(notes_dir, exist_ok=True)

        self.conversation_history = []  # list of {"user": ..., "counselor": ...}
        self.notes = ""                 # raw notes (timestamped exchanges)
        self.extracted_facts = []       # structured memory (e.g., ["user feels anxious"])
        self.goal = "understand the user's emotional state and provide appropriate support"
        self.crisis_mode = False

    def decide_action(self, user_message=None):
        """Decide next action based on state and message."""
        if self.crisis_mode:
            return "escalate"

        strong_negative = ["hate", "hopeless", "worthless", "die", "kill", "suicide"]
        if user_message and any(word in user_message.lower() for word in strong_negative):
            return "ask_followup"

        if len(self.conversation_history) < 3:
            return "respond"

        if len(self.conversation_history) > 10:
            return "end_session"

        return "respond"

    def ask_followup(self, user_message):
        """Generate a probing follow-up question."""
        prompt = f"""You are a counselor. Based on the user's last message, you want to gently probe deeper to understand their feelings.
User: "{user_message}"
Ask a single, empathetic follow-up question (no labels):"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=100, temperature=0.6,
                do_sample=True, pad_token_id=self.tokenizer.eos_token_id
            )
        question = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
        if "\n" in question:
            question = question.split("\n")[0].strip()
        return question

    def escalate(self, user_message):
        """Escalate to crisis mode by calling the callback with the message."""
        self.crisis_mode = True
        if self.crisis_callback:
            self.crisis_callback(user_message)   # open crisis popup with this message
            return None   # no immediate text response (popup takes over)
        else:
            return "I'm here for you. Please know that help is available. You can contact the National Suicide Prevention Lifeline at 988."

    def respond(self, user_message):
        """Generate a counseling response."""
        # Build conversation history (last 10 exchanges)
        history_str = ""
        if self.conversation_history:
            lines = []
            for turn in self.conversation_history[-10:]:
                lines.append(f"User: {turn['user']}")
                lines.append(f"Counselor: {turn['counselor']}")
            history_str = "Previous conversation:\n" + "\n".join(lines) + "\n\n"

        # Include extracted facts (last 5)
        facts_str = ""
        if self.extracted_facts:
            facts_str = "Things you know about the user:\n" + "\n".join(f"- {fact}" for fact in self.extracted_facts[-5:]) + "\n\n"

        prompt = f"""You are a compassionate and supportive counselor. Your goal is to listen to the user, provide emotional support, and gently gather information about their feelings, thoughts, and well-being. Do not give medical advice. Be warm, empathetic, and non‑judgmental.

Maintain a natural, flowing conversation, referring to previous exchanges and any known facts when appropriate. Use a calm and reassuring tone.

{facts_str}
{history_str}
Current message from user: "{user_message}"

Counselor:"""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=300, temperature=0.6,
                do_sample=True, pad_token_id=self.tokenizer.eos_token_id
            )
        response = self.tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()

        # Trim if model starts new turn
        if "\nUser:" in response:
            response = response.split("\nUser:")[0].strip()
        if "\nCounselor:" in response:
            response = response.split("\nCounselor:")[0].strip()

        # Save exchange
        self.conversation_history.append({"user": user_message, "counselor": response})
        self.notes += f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]\nUser: {user_message}\nCounselor: {response}\n\n"

        # Improved fact extraction: look for statements about the user's feelings or situation
        lower_response = response.lower()
        indicators = ["you feel", "you are", "you seem", "you've been", "you mentioned"]
        if any(ind in lower_response for ind in indicators):
            # Extract a short fact (first sentence of user message or response)
            fact = user_message[:80] + "..." if len(user_message) > 80 else user_message
            self.extracted_facts.append(f"user said: {fact}")

        return response

    def step(self, user_message):
        """Main entry point: decide action and return response (or None)."""
        action = self.decide_action(user_message)

        if action == "escalate":
            return self.escalate(user_message)
        elif action == "ask_followup":
            return self.ask_followup(user_message)
        elif action == "respond":
            return self.respond(user_message)
        elif action == "end_session":
            return "Thank you for sharing. I hope you feel better. Remember you can always come back."
        return None

    def save_notes(self, user_id=None):
        """Save accumulated notes to a file."""
        if user_id is None:
            filename = f"counseling_notes_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        else:
            filename = f"user_{user_id}_counseling_notes.txt"
        filepath = os.path.join(self.notes_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(self.notes)
        return filepath

    def reset(self):
        """Clear conversation history and notes."""
        self.conversation_history = []
        self.notes = ""
        self.extracted_facts = []
        self.crisis_mode = False