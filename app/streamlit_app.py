"""Web interface (Streamlit) for the HPC Cluster Assistant.

The app sends each message to the Flask API (setting API_URL). If the API can't be reached, it
loads the models itself ("local mode"), so the public app keeps working when the API is offline.

Run with: streamlit run app/streamlit_app.py
"""

import logging
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import requests
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # makes `src` importable for local mode
SAMPLES = Path(__file__).resolve().parent / "samples"
TIMEOUT_SECONDS = 30
EXAMPLES = ["How do I connect to the cluster?", "How do I submit a job?", "My job got oom killed",
            "Is my job still pending?", "I want to talk to a person"]
ACTION_LABELS = {"ANSWER": "Answer", "ASK_CLARIFICATION": "Asked for details",
                 "ESCALATE": "Escalated to human support", "CLOSE": "Closed the conversation"}
logger = logging.getLogger("hpc_app")


def setting(name, default=""):
    """Read a value from Streamlit secrets, then from environment variables."""
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:  # no secrets file
        pass
    return os.environ.get(name, default)


API_URL = setting("API_URL", "http://127.0.0.1:5000").rstrip("/")
API_HEADERS = {"X-API-Key": setting("API_KEY")} if setting("API_KEY") else {}


# --- backends ----------------------------------------------------------------------------------

class ApiError(Exception):
    pass


@st.cache_data(ttl=30, show_spinner=False)
def api_is_up():
    try:
        return requests.get(f"{API_URL}/api/health", timeout=3).ok
    except requests.RequestException:
        return False


@st.cache_resource(show_spinner="Loading the models (first time only)...")
def local_agent():
    from src.agent import HPCAgent
    return HPCAgent(root=ROOT)


def ask_api(text, image):
    """Send one message to the API's agent and return its JSON answer."""
    files = {"image": (image["name"], image["bytes"])} if image else None
    data = {"text": text or "", "session_id": st.session_state.get("session_id", "")}
    try:
        response = requests.post(f"{API_URL}/api/chat", data=data, files=files, headers=API_HEADERS,
                                 timeout=TIMEOUT_SECONDS)
    except requests.RequestException as error:
        raise ConnectionError(str(error)) from error
    if response.status_code >= 500:
        raise ConnectionError(f"API error {response.status_code}")
    if not response.ok:
        raise ApiError(response.json().get("error", f"Request failed ({response.status_code})."))
    result = response.json()
    st.session_state.session_id = result["session_id"]
    return result


def ask_local(text, image):
    """Same as ask_api, running the agent inside the app."""
    from src.agent import Conversation
    conversation = st.session_state.setdefault("conversation", Conversation())
    picture = Image.open(BytesIO(image["bytes"])).convert("RGB") if image else None
    return local_agent().handle(conversation, text=text, image=picture)


def ask(text, image):
    """Route the message to the API, falling back to local mode if the API fails."""
    start = time.perf_counter()
    stats = st.session_state.stats
    stats["requests"] += 1
    try:
        if st.session_state.mode == "api":
            try:
                return ask_api(text, image)
            except ConnectionError as error:
                logger.warning("API unavailable, switching to local mode: %s", error)
                api_is_up.clear()
                st.session_state.mode = "local"
                st.toast("The API is not responding. Switched to local mode.")
        return ask_local(text, image)
    except ApiError as error:
        stats["errors"] += 1
        return {"reply": str(error), "action": None}
    except Exception:
        stats["errors"] += 1
        logger.exception("Unexpected error while answering")
        return {"reply": "Something went wrong while answering. Please try again.", "action": None}
    finally:
        stats["latencies"].append((time.perf_counter() - start) * 1000)


# --- page --------------------------------------------------------------------------------------

st.set_page_config(page_title="HPC Cluster Assistant", layout="centered")

if "messages" not in st.session_state:
    st.session_state.update(messages=[], uploader_key=0, stats={"requests": 0, "errors": 0, "latencies": []},
                            mode="api" if api_is_up() else "local")


def reset_conversation():
    for key in ("messages", "session_id", "conversation"):
        st.session_state.pop(key, None)
    st.session_state.messages = []


def send(text, image=None):
    st.session_state.messages.append({"role": "user", "text": text, "image": image})
    result = ask(text, image)
    st.session_state.messages.append({"role": "assistant", "result": result})
    st.session_state.uploader_key += 1  # clear the attached screenshot


def show_details(result):
    with st.expander("How the agent decided"):
        columns = st.columns(2)
        columns[0].markdown(f"**Action:** {ACTION_LABELS.get(result['action'], result['action'])}")
        columns[0].markdown(f"**Answer based on:** {result.get('source', '-')}")
        if result.get("text_intent") or result.get("text_confidence"):
            columns[1].markdown(f"**Text intent:** `{result.get('text_intent')}` "
                                f"({result.get('text_confidence', 0):.0%})")
        if result.get("image_class"):
            columns[1].markdown(f"**Screenshot:** `{result['image_class']}` ({result['image_confidence']:.0%})")
        st.caption(f"Conversation state: {result.get('state')}")


with st.sidebar:
    st.header("HPC Assistant")
    if st.session_state.mode == "api":
        st.success(f"Connected to the API\n\n`{API_URL}`")
    else:
        st.warning("Local mode: the API is offline, so the models run inside this app.")

    st.subheader("Attach a screenshot")
    upload = st.file_uploader("Terminal screenshot (PNG/JPG, max 5 MB)", type=["png", "jpg", "jpeg", "webp"],
                              key=f"upload_{st.session_state.uploader_key}")
    sample = st.selectbox("...or try a sample screenshot", ["(none)"] + sorted(p.stem for p in SAMPLES.glob("*.jpg")),
                          key=f"sample_{st.session_state.uploader_key}")
    attached = None
    if upload is not None:
        attached = {"name": upload.name, "bytes": upload.getvalue()}
    elif sample != "(none)":
        attached = {"name": f"{sample}.jpg", "bytes": (SAMPLES / f"{sample}.jpg").read_bytes()}
    if attached:
        st.image(attached["bytes"], caption="Attached: it will be sent with your next message")
        if st.button("Send screenshot only", width="stretch"):
            send(None, attached)
            st.rerun()

    st.subheader("Try asking")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            send(example)
            st.rerun()

    st.divider()
    if st.button("New conversation", width="stretch"):
        reset_conversation()
        st.rerun()

    with st.expander("Monitoring"):
        stats = st.session_state.stats
        latencies = stats["latencies"]
        st.metric("Messages this session", stats["requests"])
        st.metric("Errors", stats["errors"])
        st.metric("Average response time", f"{sum(latencies) / len(latencies):.0f} ms" if latencies else "-")
        if st.session_state.mode == "api":
            try:
                server = requests.get(f"{API_URL}/api/metrics", headers=API_HEADERS, timeout=3).json()
                st.caption("API server")
                st.json({k: server[k] for k in ("total_requests", "error_rate", "latency_ms", "agent_actions")})
            except (requests.RequestException, ValueError, KeyError):
                st.caption("API metrics unavailable.")

st.title("HPC Cluster Assistant")
st.caption("Ask about connecting to the cluster, SLURM jobs, memory errors and software modules, "
           "or attach a screenshot of the error in your terminal.")
st.info("Academic project. The assistant can make mistakes, and the cluster address and emails are examples. "
        "Don't share passwords or private data in your messages or screenshots.")

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.write("Hi! I'm the HPC cluster assistant. Ask me a question in English, or attach a screenshot "
                 "of your terminal from the sidebar.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            if message["text"]:
                st.write(message["text"])
            if message["image"]:
                st.image(message["image"]["bytes"], width=320)
        else:
            result = message["result"]
            st.write(result["reply"])
            if result.get("ticket"):
                ticket = result["ticket"]
                st.warning(f"**Support ticket {ticket['id']}**  \nProblem: `{ticket['problem']}` · "
                           f"Solutions tried: {ticket['attempts']} · Created: {ticket['created']}")
            if result.get("action"):
                show_details(result)

if prompt := st.chat_input("Ask a question or describe your problem..."):
    send(prompt, attached)
    st.rerun()
