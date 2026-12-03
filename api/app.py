"""REST API (Flask) for the HPC assistant's inference services.

Endpoints
    GET  /api/health          service and model status
    POST /api/chat            the intelligent agent: text and/or screenshot, within a session
    POST /api/predict/text    intent classifier only
    POST /api/predict/image   screenshot classifier only
    GET  /api/metrics         monitoring counters

Requests are JSON ({"text": ..., "session_id": ...}) or multipart forms when a screenshot is sent
(fields: text, session_id, image). If the HPC_API_KEY environment variable is set, every endpoint
except /api/health requires the header X-API-Key.

Run with: python api/app.py   (PORT environment variable, default 5000)
"""

import logging
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict
from io import BytesIO
from logging.handlers import RotatingFileHandler
from pathlib import Path

from flask import Flask, g, jsonify, request
from PIL import Image
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.agent import Conversation, HPCAgent  # noqa: E402
from src.monitoring import Metrics  # noqa: E402

VERSION = "1.0.0"
MAX_TEXT_LENGTH = 1000
MAX_IMAGE_MB = 5
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_SESSIONS = 1000


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message, self.status = message, status


def setup_logging():
    logger = logging.getLogger("hpc_api")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        (ROOT / "logs").mkdir(exist_ok=True)
        file_handler = RotatingFileHandler(ROOT / "logs" / "api.log", maxBytes=1_000_000, backupCount=3,
                                           encoding="utf-8")
        console_handler = logging.StreamHandler()
        for handler in (file_handler, console_handler):
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger


def create_app(agent=None, api_key=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_MB * 1024 * 1024
    logger = setup_logging()
    agent = agent or HPCAgent(root=ROOT)
    metrics = Metrics()
    api_key = api_key if api_key is not None else os.environ.get("HPC_API_KEY")
    sessions, sessions_lock = OrderedDict(), threading.Lock()  # session id -> Conversation

    # Warm-up: the first inference is slow (lazy initialization), so it happens before any user arrives
    agent.assistant.classify_text("hello")
    agent.assistant.classify_image(Image.new("RGB", (384, 256)))
    logger.info("API ready (version %s, models on %s)", VERSION, agent.assistant.device)

    # --- request helpers -----------------------------------------------------------------------

    def get_text(required=False):
        data = request.get_json(silent=True) or {}
        text = (request.form.get("text") or data.get("text") or "").strip()
        if required and not text:
            raise ApiError("The field 'text' is required.")
        if len(text) > MAX_TEXT_LENGTH:
            raise ApiError(f"The text is too long (maximum {MAX_TEXT_LENGTH} characters).")
        return text or None

    def get_image(required=False):
        file = request.files.get("image")
        if file is None or not file.filename:
            if required:
                raise ApiError("An image file is required in the field 'image'.")
            return None
        if Path(file.filename).suffix.lower() not in IMAGE_EXTENSIONS:
            raise ApiError(f"Unsupported file type. Use one of: {', '.join(sorted(IMAGE_EXTENSIONS))}.", 415)
        try:
            image = Image.open(BytesIO(file.read()))
            image.load()
        except Exception:
            raise ApiError("The file is not a valid image.", 415)
        return image.convert("RGB")

    def get_session():
        """Return (session id, Conversation), creating a session when the id is missing or unknown."""
        data = request.get_json(silent=True) or {}
        session_id = request.form.get("session_id") or data.get("session_id")
        with sessions_lock:
            if session_id not in sessions:
                session_id = uuid.uuid4().hex
                sessions[session_id] = Conversation()
                if len(sessions) > MAX_SESSIONS:
                    sessions.popitem(last=False)  # forget the least recently used session
            sessions.move_to_end(session_id)
            return session_id, sessions[session_id]

    # --- monitoring and security ---------------------------------------------------------------

    @app.before_request
    def before():
        g.start = time.perf_counter()
        if api_key and request.path.startswith("/api/") and request.path != "/api/health":
            if request.headers.get("X-API-Key") != api_key:
                raise ApiError("Invalid or missing API key.", 401)

    @app.after_request
    def after(response):
        latency_ms = (time.perf_counter() - g.get("start", time.perf_counter())) * 1000
        metrics.record_request(request.path, response.status_code, latency_ms)
        # Only metadata is logged: never the user's text or screenshots
        logger.info("%s %s -> %s (%.0f ms)", request.method, request.path, response.status_code, latency_ms)
        return response

    @app.errorhandler(ApiError)
    def api_error(error):
        return jsonify(error=error.message), error.status

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error=f"The file is too large (maximum {MAX_IMAGE_MB} MB)."), 413

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    @app.errorhandler(Exception)
    def unexpected_error(error):
        logger.exception("Unexpected error on %s", request.path)
        return jsonify(error="Internal error. Please try again later."), 500

    # --- endpoints -----------------------------------------------------------------------------

    @app.get("/")
    def index():
        return jsonify(service="HPC Assistant API", version=VERSION,
                       endpoints=["/api/health", "/api/chat", "/api/predict/text", "/api/predict/image",
                                  "/api/metrics"])

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", version=VERSION, device=agent.assistant.device,
                       models={"text": "TF-IDF + SVM", "image": "EfficientNet-B0"},
                       uptime_seconds=metrics.snapshot()["uptime_seconds"])

    @app.post("/api/chat")
    def chat():
        text, image = get_text(), get_image()
        if text is None and image is None:
            raise ApiError("Send a message in 'text', a screenshot in 'image', or both.")
        session_id, conversation = get_session()
        result = agent.handle(conversation, text=text, image=image)
        metrics.record_action(result["action"])
        logger.info("agent action=%s intent=%s source=%s", result["action"], result["intent"], result["source"])
        if result["ticket"]:
            logger.warning("escalated: ticket=%s problem=%s", result["ticket"]["id"], result["ticket"]["problem"])
        return jsonify(session_id=session_id, **result)

    @app.post("/api/predict/text")
    def predict_text():
        text = get_text(required=True)
        model = agent.assistant.text_model
        probabilities = model.predict_proba([text])[0]
        ranking = sorted(zip(model.classes_, probabilities), key=lambda pair: -pair[1])[:3]
        intent, confidence = agent.assistant.classify_text(text)
        return jsonify(intent=intent, confidence=round(float(confidence), 4),
                       top=[{"intent": i, "probability": round(float(p), 4)} for i, p in ranking])

    @app.post("/api/predict/image")
    def predict_image():
        image = get_image(required=True)
        ranking = agent.assistant.classify_image_ranking(image)
        return jsonify(image_class=ranking[0][0], confidence=round(ranking[0][1], 4),
                       probabilities=[{"class": c, "probability": round(p, 4)} for c, p in ranking])

    @app.get("/api/metrics")
    def get_metrics():
        with sessions_lock:
            active_sessions = len(sessions)
        return jsonify(active_sessions=active_sessions, **metrics.snapshot())

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), threaded=True)
