"""Hybrid intelligent agent that coordinates the chatbot and the screenshot classifier.

Reactive layer: HPCAssistant turns one message (text and/or screenshot) into a candidate answer
using the confidence rules of the classifiers.

Deliberative layer: the agent keeps the state of the conversation (current problem, failed
attempts, messages it couldn't understand) and decides the next action:
    ANSWER             give the solution or a conversational reply
    ASK_CLARIFICATION  ask the user to describe the problem
    ESCALATE           hand the case to human support with a ticket summary
    CLOSE              end the conversation
"""

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from src.assistant import CONVERSATIONAL_INTENTS, HPCAssistant

ANSWER, ASK_CLARIFICATION, ESCALATE, CLOSE = "ANSWER", "ASK_CLARIFICATION", "ESCALATE", "CLOSE"

MAX_ATTEMPTS = 2       # solutions given for the same problem before escalating
MAX_MISUNDERSTOOD = 2  # consecutive messages not understood before escalating

# Feedback after a solution, and requests for a person
SOLVED = re.compile(r"^\s*(yes|yeah|yep|it worked|works now|solved|fixed|that worked)\b", re.IGNORECASE)
NO = re.compile(r"^\s*(no|nope|not really)\b", re.IGNORECASE)
NOT_SOLVED = re.compile(r"\b(still (not|doesn'?t|don'?t|can'?t|fail\w*|broken|get\w*|have|the same)|"
                        r"not work\w*|didn'?t (work|help|fix)|did not (work|help)|doesn'?t (work|help)|"
                        r"same (error|problem|issue)|no luck|keeps? (failing|happening))", re.IGNORECASE)
WANTS_HUMAN = re.compile(r"\b(human|person|someone|admin|administrator|sysadmin|ticket)\b", re.IGNORECASE)


@dataclass
class Conversation:
    """State the deliberative layer keeps for one user session."""
    problem: str | None = None        # intent of the problem being solved
    attempts: int = 0                 # solutions given for that problem
    misunderstood: int = 0            # consecutive messages not understood
    awaiting_feedback: bool = False   # the agent just asked "Did that solve your problem?"
    last_solution: str = ""           # last solution given for the problem
    escalated: bool = False
    history: list = field(default_factory=list)

    def summary(self):
        return {"problem": self.problem, "attempts": self.attempts, "misunderstood": self.misunderstood,
                "awaiting_feedback": self.awaiting_feedback, "escalated": self.escalated,
                "turns": len(self.history)}


class HPCAgent:
    def __init__(self, assistant=None, **assistant_options):
        self.assistant = assistant or HPCAssistant(**assistant_options)

    def handle(self, conversation, text=None, image=None):
        """Process one user message and return the agent's decision.

        The returned dict has the action, the reply, the classifier details from the reactive
        layer, the conversation state and, when escalating, a support ticket.
        """
        # 1. Perceive: the reactive layer classifies the message and proposes an answer
        result = self.assistant.respond(text=text, image=image)
        intent, action, reply, ticket = result["intent"], ANSWER, result["reply"], None

        # 2. Deliberate: decide the action using the conversation state
        text_only = bool(text) and image is None
        solved = text_only and conversation.awaiting_feedback and SOLVED.match(text)
        not_solved = text_only and conversation.problem and (
            NOT_SOLVED.search(text) or (conversation.awaiting_feedback and NO.match(text)))
        conversation.awaiting_feedback = False

        if text and WANTS_HUMAN.search(text) and result["text_intent"] in ("get_help", None):
            action = ESCALATE
        elif solved:
            intent, reply = "thanks", "Great, I'm glad it's solved! Is there anything else I can help you with?"
            conversation.problem, conversation.attempts = None, 0
        elif not_solved:
            intent = conversation.problem
            if conversation.attempts >= MAX_ATTEMPTS:
                action = ESCALATE
            else:
                conversation.attempts += 1
                conversation.awaiting_feedback = True
                reply = (f"Sorry that didn't solve it. {self._retry(conversation, intent)} "
                         "If it still fails, I can pass your case to the support team.")
        elif result["source"] == "fallback":
            conversation.misunderstood += 1
            action = ESCALATE if conversation.misunderstood >= MAX_MISUNDERSTOOD else ASK_CLARIFICATION
        elif intent == "goodbye":
            action = CLOSE
        elif intent and intent not in CONVERSATIONAL_INTENTS:
            if intent != conversation.problem:
                conversation.problem, conversation.attempts = intent, 0
            conversation.attempts += 1
            conversation.awaiting_feedback = True
            conversation.last_solution = reply
            reply = f"{reply.rstrip('.')}. Did that solve your problem?"
        elif intent == "thanks":
            conversation.problem, conversation.attempts = None, 0

        if action != ASK_CLARIFICATION and action != ESCALATE:
            conversation.misunderstood = 0

        # 3. Act
        if action == ESCALATE:
            ticket = self._ticket(conversation, text, result)
            conversation.escalated = True
            conversation.misunderstood = 0
            reply = (f"I'll pass your case to the HPC support team. I prepared ticket {ticket['id']} with a summary "
                     "of our conversation. Email support@hpc.edu with this ticket ID and a person will follow up.")

        conversation.history.append({"has_text": bool(text), "has_image": image is not None, "action": action,
                                     "intent": intent, "image_class": result["image_class"]})
        return {**result, "intent": intent, "action": action, "reply": reply, "ticket": ticket,
                "state": conversation.summary()}

    def _retry(self, conversation, intent):
        """Offer a different solution for the same problem, or repeat the only one with emphasis."""
        options = [r for r in self.assistant.responses[intent] if r not in conversation.last_solution]
        if options:
            conversation.last_solution = options[0]
            return f"Let's try another way: {options[0].rstrip('.')}."
        return f"Please double-check these steps: {self.assistant.responses[intent][0].rstrip('.')}."

    @staticmethod
    def _ticket(conversation, text, result):
        """Summary for human support. It keeps intents and classes, not the screenshots themselves."""
        return {
            "id": uuid.uuid4().hex[:8].upper(),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "problem": conversation.problem or result["text_intent"] or result["image_class"],
            "attempts": conversation.attempts,
            "last_message": (text or "")[:300],
            "screenshot_class": result["image_class"],
            "history": [{"intent": h["intent"], "action": h["action"], "image_class": h["image_class"]}
                        for h in conversation.history[-5:]],
        }
