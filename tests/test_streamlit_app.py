"""Headless tests of the Streamlit interface (local mode: no API server is running)."""

import os
import subprocess
import sys
import textwrap

import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

APP = str(ROOT / "app" / "streamlit_app.py")


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("API_URL", "http://127.0.0.1:9")  # nothing listens there: forces local mode
    app = AppTest.from_file(APP, default_timeout=120)
    app.run()
    return app


def assistant_replies(app):
    return [m.markdown[0].value for m in app.chat_message if m.name == "assistant"]


def test_starts_in_local_mode_with_a_welcome_message(app):
    assert not app.exception
    assert "Local mode" in app.sidebar.warning[0].value
    assert "HPC cluster assistant" in assistant_replies(app)[0]


def test_answers_a_typed_question(app):
    app.chat_input[0].set_value("how do I kill a job?").run()
    assert not app.exception
    assert "scancel" in assistant_replies(app)[-1]


def test_example_button_sends_the_question(app):
    next(b for b in app.sidebar.button if b.label == "I want to talk to a person").click().run()
    assert "support team" in assistant_replies(app)[-1]
    assert "Support ticket" in app.warning[0].value


def test_sample_screenshot_is_classified(app):
    app.sidebar.selectbox[0].select("out_of_memory").run()
    next(b for b in app.sidebar.button if b.label == "Send screenshot only").click().run()
    assert "ran out of memory" in assistant_replies(app)[-1]


def test_local_mode_works_outside_the_project(tmp_path):
    """Like on Streamlit Cloud: a fresh process, run from outside the project folder."""
    script = textwrap.dedent(f"""
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file({APP!r}, default_timeout=120)
        app.run()
        app.chat_input[0].set_value("hello").run()
        print([m.markdown[0].value for m in app.chat_message if m.name == "assistant"][-1])
    """)
    result = subprocess.run([sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True,
                            env={**os.environ, "API_URL": "http://127.0.0.1:9"}, timeout=300)
    # The greeting has two possible replies; both mention the cluster, the error message does not
    assert "cluster" in result.stdout and "went wrong" not in result.stdout, result.stderr[-2000:]


def test_new_conversation_clears_the_chat(app):
    app.chat_input[0].set_value("hi").run()
    next(b for b in app.sidebar.button if b.label == "New conversation").click().run()
    assert len(assistant_replies(app)) == 1  # only the welcome message
