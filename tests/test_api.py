from io import BytesIO

import pytest

from api.app import create_app
from conftest import SAMPLES


@pytest.fixture(scope="module")
def client(agent):
    return create_app(agent=agent, api_key="").test_client()


def image_file(name):
    return (BytesIO((SAMPLES / name).read_bytes()), name)


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json["status"] == "ok"


def test_chat_with_text(client):
    response = client.post("/api/chat", json={"text": "how do I kill a job?"})
    assert response.status_code == 200
    assert response.json["intent"] == "cancel_job"
    assert response.json["action"] == "ANSWER"
    assert response.json["session_id"]


def test_chat_with_screenshot(client):
    response = client.post("/api/chat", data={"image": image_file("squeue_output.jpg")},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert response.json["image_class"] == "squeue_output"
    assert response.json["source"] == "image"


def test_session_keeps_the_conversation(client):
    session = client.post("/api/chat", json={"text": "my job ran out of memory"}).json["session_id"]
    client.post("/api/chat", json={"text": "no", "session_id": session})
    response = client.post("/api/chat", json={"text": "it still doesn't work", "session_id": session})
    assert response.json["action"] == "ESCALATE"
    assert response.json["ticket"]["problem"] == "out_of_memory"


def test_predict_text(client):
    response = client.post("/api/predict/text", json={"text": "module load python fails"})
    assert response.status_code == 200
    assert len(response.json["top"]) == 3


def test_predict_image(client):
    response = client.post("/api/predict/image", data={"image": image_file("ssh_error.jpg")},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert response.json["image_class"] == "ssh_error"
    assert abs(sum(p["probability"] for p in response.json["probabilities"]) - 1) < 0.01


@pytest.mark.parametrize("request_kwargs, status", [
    ({"json": {}}, 400),                                                     # no text and no image
    ({"json": {"text": "x" * 1001}}, 400),                                   # text too long
    ({"data": {"image": (BytesIO(b"hello"), "notes.txt")}}, 415),            # not an image extension
    ({"data": {"image": (BytesIO(b"not really a png"), "fake.png")}}, 415),  # corrupt image
    ({"data": {"image": (BytesIO(b"0" * 6 * 1024 * 1024), "big.png")}}, 413),  # over 5 MB
])
def test_invalid_requests_return_clear_errors(client, request_kwargs, status):
    response = client.post("/api/chat", **request_kwargs)
    assert response.status_code == status
    assert "error" in response.json


def test_unknown_route_returns_json(client):
    response = client.get("/api/nothing")
    assert response.status_code == 404
    assert "error" in response.json


def test_metrics_count_requests(client):
    response = client.get("/api/metrics")
    assert response.status_code == 200
    assert response.json["total_requests"] > 0
    assert "ANSWER" in response.json["agent_actions"]


def test_api_key_is_required_when_configured(agent):
    client = create_app(agent=agent, api_key="secret").test_client()
    assert client.get("/api/health").status_code == 200
    assert client.post("/api/chat", json={"text": "hi"}).status_code == 401
    assert client.post("/api/chat", json={"text": "hi"}, headers={"X-API-Key": "secret"}).status_code == 200
