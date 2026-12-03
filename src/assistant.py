"""Multimodal HPC assistant: answers text questions and interprets terminal screenshots."""

import json
import random
from pathlib import Path

import joblib
import torch

from src.preprocessing import preprocess
from src.vision import load_classifier, predict_image

TEXT_THRESHOLD = 0.3   # below this, the text intent is not trusted
IMAGE_THRESHOLD = 0.6  # below this, the screenshot class is not trusted

# Each screenshot class corresponds to an intent of the conversational component
IMAGE_TO_INTENT = {
    "ssh_error": "connect_to_cluster",
    "sbatch_error": "job_submission_error",
    "module_not_found": "module_load",
    "squeue_output": "check_job_status",
    "out_of_memory": "out_of_memory",
}
IMAGE_DESCRIPTIONS = {
    "ssh_error": "Your screenshot shows an SSH connection error.",
    "sbatch_error": "Your screenshot shows sbatch rejecting your job.",
    "module_not_found": "Your screenshot shows that a module or program could not be found.",
    "squeue_output": "Your screenshot shows your job queue (squeue).",
    "out_of_memory": "Your screenshot shows a job that ran out of memory.",
}
# Intents that are part of the conversation but don't describe a cluster problem
CONVERSATIONAL_INTENTS = {"greeting", "goodbye", "thanks", "get_help", "out_of_scope"}
FALLBACK = "Sorry, I didn't understand that. Can you please rephrase?"


class HPCAssistant:
    def __init__(self, root=".", device=None, seed=None):
        root = Path(root)
        with open(root / "data" / "intents.json", encoding="utf-8") as f:
            self.responses = {i["tag"]: i["responses"] for i in json.load(f)["intents"]}
        self.text_model = joblib.load(root / "models" / "text_classifier.joblib")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.image_model, self.image_classes = load_classifier(root / "models" / "image_classifier.pt", self.device)
        self.rng = random.Random(seed)

    def classify_text(self, text):
        """Return (intent, confidence). The intent is None for empty text or low confidence."""
        if not text or not preprocess(text):
            return None, 0.0
        probabilities = self.text_model.predict_proba([text])[0]
        best = probabilities.argmax()
        confidence = float(probabilities[best])
        return (self.text_model.classes_[best] if confidence >= TEXT_THRESHOLD else None), confidence

    def classify_image_ranking(self, image):
        """Return [(screenshot class, probability), ...] from most to least likely, for a path or PIL image."""
        return predict_image(self.image_model, self.image_classes, image, self.device)

    def classify_image(self, image):
        """Return (screenshot class, confidence) for a path or PIL image."""
        return self.classify_image_ranking(image)[0]

    def answer(self, intent):
        return self.rng.choice(self.responses[intent])

    def respond(self, text=None, image=None):
        """Answer a message with text, a screenshot, or both.

        Decision rules:
        1. A screenshot classified with enough confidence decides the answer: the assistant says what it
           shows and gives the solution of the matching intent.
        2. Otherwise, a text message about a cluster problem decides the answer.
        3. Otherwise, conversational intents (greeting, thanks...) are answered normally, and if a
           screenshot couldn't be identified the assistant asks the user to describe the problem.

        Returns a dict with the reply and the information used to choose it.
        """
        text_intent, text_confidence = self.classify_text(text)
        image_class, image_confidence = self.classify_image(image) if image is not None else (None, None)
        result = {"text_intent": text_intent, "text_confidence": text_confidence,
                  "image_class": image_class, "image_confidence": image_confidence}

        if image_class and image_confidence >= IMAGE_THRESHOLD:
            intent = IMAGE_TO_INTENT[image_class]
            reply, source = f"{IMAGE_DESCRIPTIONS[image_class]} {self.answer(intent)}", "image"
        elif text_intent and text_intent not in CONVERSATIONAL_INTENTS:
            intent, source = text_intent, "text"
            reply = self.answer(intent)
            if image is not None:
                reply = f"I couldn't identify your screenshot with confidence, but based on your message: {reply}"
        elif image is not None:
            intent, source = None, "fallback"
            reply = (f"I couldn't identify what your screenshot shows (it may be {image_class}, "
                     f"{image_confidence:.0%} confidence). Could you describe the problem or paste the error message?")
        elif text_intent:
            intent, source = text_intent, "text"
            reply = self.answer(intent)
        else:
            intent, source, reply = None, "fallback", FALLBACK

        return {"reply": reply, "intent": intent, "source": source, **result}
