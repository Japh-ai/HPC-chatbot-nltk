# HPC Cluster Assistant: Intelligent Multimodal Support Agent

**This is an academic project.** The cluster address and emails in the answers are examples.

**Live app:** https://hpc-assistant.streamlit.app

An assistant that answers frequently asked questions from users of a university HPC (High Performance Computing) cluster. It understands questions written in English, **interprets screenshots of terminal errors**, and an **intelligent agent** keeps track of the conversation and escalates to human support when it can't solve the problem.

Built with Python, NLTK, scikit-learn, PyTorch, Flask and Streamlit.

## Problem

New HPC cluster users (students, researchers, professors) keep asking the same basic questions: how to connect, submit a SLURM job, check its status or load software. Often they just send a screenshot of the error in their terminal. They wait hours or days for answers from a small support team, which spends its time on repetitive tickets.

**Objective:** an assistant that answers these questions instantly, from a written question or a screenshot, and hands the case to a person when needed, so users get help 24/7 and the support team can focus on complex problems.

**Scope:** 13 conversational intents (connecting via SSH, submitting, checking and cancelling SLURM jobs, submission and out-of-memory errors, software modules, support) and screenshots of 5 situations (SSH errors, `sbatch` errors, modules not found, the job queue and out-of-memory errors). It does not run commands, access real accounts or jobs, or read the exact text of a screenshot. English only.

## Architecture

![Final architecture](docs/figures/architecture_final.png)

| Component | Where | What it does |
|---|---|---|
| Web interface | `app/streamlit_app.py`, on Streamlit Community Cloud | Chat, screenshot upload or sample screenshots, explanation of each decision, support ticket card, monitoring panel |
| Cloudflare Tunnel | `cloudflared` on the laptop | Public HTTPS address for the API running on the laptop |
| REST API | `api/app.py` (Flask) | Inference services, input validation, API key, error handling, logging and metrics |
| Intelligent agent | `src/agent.py` | Hybrid agent: keeps the conversation state and decides the next action |
| Chatbot / NLP | `src/preprocessing.py`, `models/text_classifier.joblib` | NLTK preprocessing, TF-IDF, SVM intent classifier |
| Computer vision | `src/vision.py`, `models/image_classifier.pt` | EfficientNet-B0 fine-tuned with transfer learning |
| Knowledge base | `data/intents.json` | Intents, training examples and answers |

If the API is offline, the web app runs the agent itself (**local mode**), so the public app keeps working.

### Intelligent agent (hybrid)

![Agent coordination flow](docs/figures/agent_flow.png)

- **Reactive layer:** the classifiers' confidence rules turn one message into a candidate answer. A screenshot classified with confidence ≥ 60% decides the answer; otherwise a text intent with confidence ≥ 30% does.
- **Deliberative layer:** the agent remembers the current problem, how many solutions it has tried and how many messages it didn't understand, and chooses an action:
  - **ANSWER:** gives the solution and asks *"Did that solve your problem?"*;
  - **ASK_CLARIFICATION:** asks the user to describe the problem;
  - **ESCALATE:** after two failed solutions, two messages not understood, or when the user asks for a person, it prepares a ticket for human support;
  - **CLOSE:** ends the conversation.

## REST API

| Method | Endpoint | Input | Output |
|---|---|---|---|
| GET | `/api/health` | – | Service and model status |
| POST | `/api/chat` | `text` and/or `image` (file), optional `session_id` | Agent action, reply, classifier details, conversation state, ticket |
| POST | `/api/predict/text` | `text` | Intent, confidence and top 3 intents |
| POST | `/api/predict/image` | `image` (file) | Screenshot class and the probability of each class |
| GET | `/api/metrics` | – | Requests, error rate, latency (average, p50, p95) and agent actions |

Requests are JSON or multipart forms. When the `HPC_API_KEY` environment variable is set, every endpoint except `/api/health` requires the header `X-API-Key`. Errors return JSON with a clear message: 400 (invalid request), 401 (missing key), 404, 413 (image over 5 MB), 415 (not a valid image) and 500. The log (`logs/api.log`) records only metadata, never the user's text or screenshots.

```bash
curl -X POST https://<tunnel>/api/chat -H "X-API-Key: <key>" -F "text=my training stopped" -F "image=@app/samples/out_of_memory.jpg"
```

## Run it

Requirements: Python 3.10+ and `pip install -r requirements.txt`.

```bash
# 1. API (terminal 1)
export HPC_API_KEY=<your key>            # PowerShell: $env:HPC_API_KEY = "<your key>"
python api/app.py                        # http://127.0.0.1:5000

# 2. Web interface (terminal 2)
streamlit run app/streamlit_app.py

# 3. Optional: command-line assistant
python main.py
```

## Deployment

1. **GitHub:** the code is pushed to this repository.
2. **Cloudflare Tunnel:** with the API running, `cloudflared tunnel --url http://localhost:5000` prints a public `https://….trycloudflare.com` address.
3. **Streamlit Community Cloud:** a new app from this repository, main file `app/streamlit_app.py`, Python 3.12. Under *Secrets*:
   ```toml
   API_URL = "https://….trycloudflare.com"
   API_KEY = "<your key>"
   ```
   The cloud app installs `app/requirements.txt` (CPU-only PyTorch, so local mode also works there).

The quick tunnel's address changes every time `cloudflared` restarts, so `API_URL` has to be updated. The API is only reachable while the laptop is on; otherwise the app uses local mode.

## Tests

```bash
python -m pytest tests -v                                          # 28 automated tests
python scripts/functional_tests.py --url http://127.0.0.1:5000 --key <key>   # 18 HTTP scenarios
python scripts/benchmark_api.py --url http://127.0.0.1:5000 --key <key>      # latency and throughput
```

- **Automated tests** (`tests/`): agent decisions, API endpoints and errors, and the web interface (including local mode). Results: [`docs/results/pytest_results.txt`](docs/results/pytest_results.txt).
- **Functional tests:** 18 scenarios against the running API, 18 passed. Results: [`docs/results/functional_tests.md`](docs/results/functional_tests.md).

## Results

**Text: intent classifier** (390 examples, 13 intents; test set of 78 examples)

| Model | Accuracy | Precision | Recall | F1 | First version's 34 test messages |
|---|---|---|---|---|---|
| Rules (first version) | – | – | – | – | 82% |
| Naive Bayes | 70.5% | 67.3% | 70.5% | 67.8% | 91% |
| **SVM** | **80.8%** | **84.2%** | **80.8%** | **81.0%** | **91%** |

**Images: screenshot classifier** (1,250 synthetic screenshots, 5 classes; test set of 185 images)

| Model | Accuracy | Precision | Recall | F1 | Unseen fonts (accuracy) | Parameters |
|---|---|---|---|---|---|---|
| **EfficientNet-B0** | **98.4%** | **98.4%** | **98.4%** | **98.4%** | **96.5%** | **4.0 M** |
| ResNet-50 | 98.4% | 98.4% | 98.4% | 98.4% | 96.0% | 23.5 M |

**Performance of the API** (laptop with an RTX 5060 GPU, through HTTP)

| Request | Average | p95 |
|---|---|---|
| Text message | 30 ms | 46 ms |
| Screenshot | 78 ms | 97 ms |
| Text, 8 simultaneous users | 166 ms | 206 ms (47.6 requests/s) |

Details: [`docs/results/api_benchmark.json`](docs/results/api_benchmark.json).

## Project structure

```
HPC-chatbot-nltk/
├── app/                    # Streamlit web interface, sample screenshots, cloud requirements
├── api/app.py              # Flask REST API
├── src/
│   ├── agent.py            # hybrid intelligent agent
│   ├── assistant.py        # reactive layer: combines both classifiers
│   ├── preprocessing.py    # NLTK text preprocessing
│   ├── vision.py           # CNN construction and prediction
│   ├── monitoring.py       # API metrics
│   └── screenshots.py      # synthetic screenshot generator
├── data/intents.json       # knowledge base (13 intents x 30 examples)
├── models/                 # trained text and image classifiers
├── notebooks/              # training and evaluation (see below)
├── tests/                  # automated tests
├── scripts/                # functional tests, benchmark, diagrams
├── docs/                   # figures, results and reports
└── main.py                 # command-line assistant
```

| Notebook | Content |
|---|---|
| [`hpc_chatbot`](notebooks/hpc_chatbot.ipynb) | First version: rule-based chatbot |
| [`01_text_classifier`](notebooks/01_text_classifier.ipynb) | Text preprocessing, TF-IDF, Naive Bayes vs SVM |
| [`02_image_dataset`](notebooks/02_image_dataset.ipynb) | Synthetic terminal screenshot dataset |
| [`03_image_classifier`](notebooks/03_image_classifier.ipynb) | CNN with transfer learning: EfficientNet-B0 vs ResNet-50 |
| [`04_multimodal_assistant`](notebooks/04_multimodal_assistant.ipynb) | Integration of both classifiers and end-to-end evaluation |

The screenshot images (`data/images/`) are not stored in the repository: the generator is deterministic, so `02_image_dataset.ipynb` recreates the same 1,250 images in about 30 seconds.

## Ethics and limitations

- **Privacy:** screenshots can show usernames, paths or IP addresses. They are processed in memory and never stored or logged; tickets keep only intents and classes.
- **Transparency:** the app says it is an automated assistant, shows how each decision was made and its confidence, and warns that it can make mistakes.
- **Human in the loop:** the agent escalates to a person instead of insisting when it can't solve the problem.
- **Limits:** the screenshot classifier was trained on synthetic images and assigns any image to one of its 5 classes; the text model has 390 examples and works only in English.

## Future improvements

- Collect real questions and screenshots (from support tickets) to retrain and validate both models.
- Add an "other image" class and read the screenshot text with OCR.
- Use embeddings or a language model to understand unseen synonyms; add Spanish.
- Host the API on a permanent server (with a fixed address) instead of a quick tunnel, and store tickets in a real help-desk system.
