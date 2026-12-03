# HPC Cluster Assistant — Multimodal (NLP + Computer Vision)

**This is an academic project.**

An assistant that answers frequently asked questions from users of a university HPC (High Performance Computing) cluster. It understands questions written in English and **interprets screenshots of terminal errors**, built with Python, NLTK, scikit-learn and PyTorch.

| Notebook | Content | Colab |
|---|---|---|
| [`01_text_classifier`](notebooks/01_text_classifier.ipynb) | Text preprocessing, TF-IDF, Naive Bayes vs SVM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Japh-ai/HPC-chatbot-nltk/blob/main/notebooks/01_text_classifier.ipynb) |
| [`02_image_dataset`](notebooks/02_image_dataset.ipynb) | Synthetic terminal screenshot dataset | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Japh-ai/HPC-chatbot-nltk/blob/main/notebooks/02_image_dataset.ipynb) |
| [`03_image_classifier`](notebooks/03_image_classifier.ipynb) | CNN with transfer learning: EfficientNet-B0 vs ResNet-50 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Japh-ai/HPC-chatbot-nltk/blob/main/notebooks/03_image_classifier.ipynb) |
| [`04_multimodal_assistant`](notebooks/04_multimodal_assistant.ipynb) | Integration of both components, demos and evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Japh-ai/HPC-chatbot-nltk/blob/main/notebooks/04_multimodal_assistant.ipynb) |
| [`hpc_chatbot`](notebooks/hpc_chatbot.ipynb) | First version: rule-based chatbot | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Japh-ai/HPC-chatbot-nltk/blob/main/notebooks/hpc_chatbot.ipynb) |

## Problem

New HPC cluster users (students, researchers, professors) keep asking the same basic questions: how to connect, submit a SLURM job, check its status or load software. Often they just send a screenshot of the error in their terminal. They wait hours or days for answers from a small support team, which spends its time on repetitive tickets.

## Objective

Build an assistant that answers these frequent questions instantly, from a written question or a screenshot, so users get help 24/7 and the support team can focus on complex problems.

## Scope

**Covers:** greetings and goodbyes, connecting to the cluster (SSH), submitting, checking and cancelling SLURM jobs, job submission errors, out-of-memory errors, listing and loading software modules, and contacting support. Screenshots of 5 situations: SSH errors, `sbatch` errors, modules not found, the job queue (`squeue`) and out-of-memory errors.

**Out of scope:** running commands, accessing real user accounts or job data, reading the exact text of a screenshot, and diagnosing complex errors. English only.

## How it works

```mermaid
flowchart TB
    user(["User"])
    ui["Interface<br/>(Colab notebook / main.py)"]
    kb["Knowledge base<br/>data/intents.json"]

    subgraph text["Text component"]
        pre["Preprocessing (NLTK)<br/>tokenize, normalize,<br/>stopwords, lemmatize"]
        tfidf["TF-IDF<br/>words + char n-grams"]
        svm["SVM intent classifier"]
        pre --> tfidf --> svm
    end

    subgraph vision["Visual component"]
        resize["Image preprocessing<br/>resize 256x384, normalize"]
        cnn["EfficientNet-B0<br/>transfer learning"]
        resize --> cnn
    end

    rules["Multimodal integration<br/>decision rules"]

    user -->|"question and/or screenshot"| ui
    ui -->|"text"| pre
    ui -->|"screenshot"| resize
    svm -->|"intent + confidence"| rules
    cnn -->|"class + confidence"| rules
    kb -.->|"responses"| rules
    rules -->|"reply"| ui
    ui --> user

    classDef person fill:#DBEAFE,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef interface fill:#EDE9FE,stroke:#7C3AED,stroke-width:2px,color:#4C1D95
    classDef textmod fill:#DCFCE7,stroke:#16A34A,stroke-width:2px,color:#14532D
    classDef visionmod fill:#FFE4E6,stroke:#E11D48,stroke-width:2px,color:#881337
    classDef data fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef integration fill:#E0F2FE,stroke:#0284C7,stroke-width:2px,color:#0C4A6E

    class user person
    class ui interface
    class pre,tfidf,svm textmod
    class resize,cnn visionmod
    class kb data
    class rules integration
```

1. **Text component.** The message is tokenized, normalized, filtered (stopwords, keeping negations) and lemmatized with NLTK, represented with TF-IDF (words + character n-grams) and classified into one of 13 intents by a calibrated linear SVM.
2. **Visual component.** The screenshot is resized and classified into one of 5 classes by EfficientNet-B0, pretrained on ImageNet and fine-tuned with transfer learning.
3. **Integration.** Each screenshot class maps to an intent, so both components share one knowledge base. A screenshot classified with confidence ≥ 60% decides the answer; otherwise the text does; otherwise the assistant asks the user to describe the problem.

### Knowledge base

Each intent in [`data/intents.json`](data/intents.json) has a **tag** (the intent's name), **patterns** (30 example phrases, used to train the text classifier) and **responses** (what the assistant replies).

## Project structure

```
HPC-chatbot-nltk/
├── data/
│   ├── intents.json        # knowledge base and text training data (13 intents x 30 examples)
│   └── intents_v1.json     # first version's knowledge base
├── notebooks/              # 01–04: second version; hpc_chatbot: first version
├── src/
│   ├── preprocessing.py    # NLTK text preprocessing
│   ├── screenshots.py      # synthetic screenshot generator
│   ├── vision.py           # CNN construction and prediction
│   └── assistant.py        # multimodal assistant
├── models/                 # trained text and image classifiers
├── docs/figures/           # figures and evidence for the report
├── main.py                 # command-line assistant
└── requirements.txt
```

The screenshot images (`data/images/`) are not stored in the repository: the generator is deterministic, so `02_image_dataset.ipynb` recreates the exact same 1,250 images in about 30 seconds.

## Run it

**Google Colab:** open a notebook with its badge above and click *Runtime → Run all*. Use a GPU runtime for `03_image_classifier`.

**Locally** (Python 3.10+):

```bash
pip install -r requirements.txt
python main.py
```

Ask a question, or attach a screenshot with `/image path/to/file.png [question]`. Type `quit` to exit.

```
You: how do I kill a job?
Bot: Cancel one job with scancel job_id, or all your jobs with scancel -u your_username.
You: /image data/images/test/out_of_memory/out_of_memory_0213.jpg my job died
Bot: Your screenshot shows a job that ran out of memory. Your job used more memory than it requested. ...
```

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

**Multimodal assistant:** with screenshots alone, 97.8% of the test screenshots get the right answer (95.5% with fonts never seen in training); the rest mostly get a request to describe the problem.

**Main limitations:** a small, hand-written text dataset; synthetic screenshots not yet validated on real ones; and images that are not terminal screenshots are still assigned to one of the 5 classes. Each notebook ends with a detailed analysis, and the full report is in [`docs/`](docs/).

![Multimodal examples](docs/figures/multimodal_text_and_screenshot.png)
