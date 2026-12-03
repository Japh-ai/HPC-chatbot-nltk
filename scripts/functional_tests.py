"""Functional tests of the running API: real HTTP requests, expected vs. obtained results.

Usage: python scripts/functional_tests.py --url http://127.0.0.1:5000 --key YOUR_API_KEY
Writes docs/results/functional_tests.json and docs/results/functional_tests.md.
"""

import argparse
import json
import time
from io import BytesIO
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "app" / "samples"
RESULTS = ROOT / "docs" / "results"


def sample(name):
    return {"image": (name, (SAMPLES / name).read_bytes())}


# id, scenario, list of requests (method, path, kwargs), what to check on the LAST response
SCENARIOS = [
    ("F01", "Service health", [("GET", "/api/health", {})], {"status": 200, "field": ("status", "ok")}),
    ("F02", "Greeting", [("POST", "/api/chat", {"data": {"text": "hi"}})],
     {"status": 200, "action": "ANSWER", "intent": "greeting"}),
    ("F03", "Cluster question (synonym: kill)", [("POST", "/api/chat", {"data": {"text": "how do I kill a job?"}})],
     {"status": 200, "action": "ANSWER", "intent": "cancel_job"}),
    ("F04", "Typo (helo)", [("POST", "/api/chat", {"data": {"text": "helo"}})],
     {"status": 200, "action": "ANSWER", "intent": "greeting"}),
    ("F05", "Out-of-scope question", [("POST", "/api/chat", {"data": {"text": "what is the capital of france?"}})],
     {"status": 200, "action": "ANSWER", "intent": "out_of_scope"}),
    ("F06", "Screenshot only (SSH error)", [("POST", "/api/chat", {"files": sample("ssh_error.jpg")})],
     {"status": 200, "action": "ANSWER", "intent": "connect_to_cluster", "image_class": "ssh_error"}),
    ("F07", "Vague text + screenshot (out of memory)",
     [("POST", "/api/chat", {"data": {"text": "my training stopped, here is the log"},
                             "files": sample("out_of_memory.jpg")})],
     {"status": 200, "action": "ANSWER", "intent": "out_of_memory", "field": ("source", "image")}),
    ("F08", "Problem solved in two turns",
     [("POST", "/api/chat", {"data": {"text": "my job is stuck in pending"}}),
      ("POST", "/api/chat", {"data": {"text": "yes, it worked"}})],
     {"status": 200, "action": "ANSWER", "intent": "thanks"}),
    ("F09", "Two failed solutions, escalation",
     [("POST", "/api/chat", {"data": {"text": "my job ran out of memory"}}),
      ("POST", "/api/chat", {"data": {"text": "no"}}),
      ("POST", "/api/chat", {"data": {"text": "it still doesn't work"}})],
     {"status": 200, "action": "ESCALATE", "ticket": True}),
    ("F10", "User asks for a person", [("POST", "/api/chat", {"data": {"text": "I want to talk to a person"}})],
     {"status": 200, "action": "ESCALATE", "ticket": True}),
    ("F11", "Not understood twice",
     [("POST", "/api/chat", {"data": {"text": "asdf qwer"}}),
      ("POST", "/api/chat", {"data": {"text": "qwert asdfg"}})],
     {"status": 200, "action": "ESCALATE"}),
    ("F12", "Goodbye closes the conversation", [("POST", "/api/chat", {"data": {"text": "bye"}})],
     {"status": 200, "action": "CLOSE"}),
    ("F13", "Empty request", [("POST", "/api/chat", {"data": {}})], {"status": 400}),
    ("F14", "File that is not an image", [("POST", "/api/chat", {"files": {"image": ("notes.txt", b"hello")}})],
     {"status": 415}),
    ("F15", "Corrupt image", [("POST", "/api/chat", {"files": {"image": ("fake.png", b"not a png")}})],
     {"status": 415}),
    ("F16", "Image over 5 MB", [("POST", "/api/chat", {"files": {"image": ("big.png", b"0" * 6 * 1024 * 1024)}})],
     {"status": 413}),
    ("F17", "Request without API key", [("POST", "/api/chat", {"data": {"text": "hi"}, "no_key": True})],
     {"status": 401}),
    ("F18", "Monitoring metrics", [("GET", "/api/metrics", {})], {"status": 200, "field": ("total_requests", None)}),
]


def run(url, key):
    rows = []
    for scenario_id, name, requests_list, expected in SCENARIOS:
        session_id, response, start = "", None, time.perf_counter()
        for method, path, kwargs in requests_list:
            kwargs = dict(kwargs)
            headers = {} if kwargs.pop("no_key", False) or not key else {"X-API-Key": key}
            data = dict(kwargs.pop("data", {}) or {})
            if session_id and path == "/api/chat":
                data["session_id"] = session_id
            response = requests.request(method, url + path, data=data or None, headers=headers, timeout=60,
                                        files=kwargs.get("files"))
            if response.ok and path == "/api/chat":
                session_id = response.json().get("session_id", "")
        latency_ms = (time.perf_counter() - start) * 1000
        body = response.json()

        checks, obtained = [response.status_code == expected["status"]], [f"HTTP {response.status_code}"]
        for field in ("action", "intent", "image_class"):
            if field in expected:
                checks.append(body.get(field) == expected[field])
                obtained.append(f"{field}={body.get(field)}")
        if expected.get("ticket"):
            checks.append(bool(body.get("ticket")))
            obtained.append(f"ticket={body['ticket']['id'] if body.get('ticket') else None}")
        if "field" in expected:
            field, value = expected["field"]
            checks.append(field in body and (value is None or body[field] == value))
            obtained.append(f"{field}={body.get(field)}")
        if "error" in body:
            obtained.append(f"error=\"{body['error']}\"")

        wanted = ", ".join(f"{k}={v}" for k, v in expected.items() if k not in ("field",))
        if "field" in expected:
            wanted += f", {expected['field'][0]}" + (f"={expected['field'][1]}" if expected["field"][1] else "")
        rows.append({"id": scenario_id, "scenario": name, "requests": len(requests_list),
                     "expected": wanted.replace("status=", "HTTP "), "obtained": ", ".join(obtained),
                     "reply": body.get("reply", "")[:160], "latency_ms": round(latency_ms, 1),
                     "passed": all(checks)})
        print(f"{scenario_id} {'PASS' if all(checks) else 'FAIL'}  {name:<42} {', '.join(obtained)}")
    return rows


def save(rows, url):
    RESULTS.mkdir(parents=True, exist_ok=True)
    passed = sum(r["passed"] for r in rows)
    with open(RESULTS / "functional_tests.json", "w", encoding="utf-8") as f:
        json.dump({"url": url, "date": time.strftime("%Y-%m-%d %H:%M"), "passed": passed, "total": len(rows),
                   "scenarios": rows}, f, indent=2)
    lines = [f"# Functional tests ({passed}/{len(rows)} passed, {time.strftime('%Y-%m-%d %H:%M')})", "",
             "| ID | Scenario | Expected | Obtained | Result |", "|---|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['scenario']} | {r['expected']} | {r['obtained']} | "
              f"{'PASS' if r['passed'] else 'FAIL'} |" for r in rows]
    (RESULTS / "functional_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{passed}/{len(rows)} scenarios passed. Saved to {RESULTS}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:5000")
    parser.add_argument("--key", default="")
    args = parser.parse_args()
    save(run(args.url.rstrip("/"), args.key), args.url)
