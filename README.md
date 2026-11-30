# Clinical Data Assistant

A locally running AI assistant for clinical analytics, predictive modeling, and evidence-grounded medical information retrieval.

## 1. The Problem I'm Tackling

Clinical analysts have two kinds of patient data: a structured table (10,000 patients, 16
features) and unstructured clinical notes (discharge summaries, lab reports, referrals, etc.).
Getting answers out of them today means:
* Writing queries or spreadsheets for every question about the table.
* Reading notes one by one to find what a patient was taking or how they were treated.
* No quick way to estimate a patient's risk from their characteristics.

My goal with this Proof of Concept (POC) is to show how a single assistant can cut that search
time by combining query tools, ML models and an LLM agent, while keeping the LLM's decisions to a
minimum so it can't invent a number, a medication or a source.

## 2. What This POC Does

* **Answers questions about the patient table** (counts, averages, comparisons, charts), with
  the numbers computed by code.
* **Predicts a patient's COPD class and ALT level** from a description in plain words, and says
  which values it used, which it assumed and which it ignored.
* **Answers from the clinical notes** with citations to the exact notes, and answers general
  medical questions from general knowledge, labelled as such.
* **Handles follow-ups** ("and how many of those were readmitted?", "same for males", "give me a
  graph", "what if her BMI were 35?").
* **Says where every answer comes from**, and shows the evidence: the query that ran, the model
  inputs, or the note excerpts quoted.
* **Explains the data**: the insights behind the models and the risk factors are in
  [docs/INSIGHTS.md](docs/INSIGHTS.md).

**It answers all of the brief's example questions**, which are also one click away in the app:
* "How many smokers are in the dataset?"
* "How many males older than 40 are readmitted?"
* "How many patients were taking more than 5 medications?"
* "Compare lab results across readmitted vs non-readmitted patients."
* "What is the predicted value for chronic_obstructive_pulmonary_disease for a 55 year old male
  with a BMI of 27.5, who takes 3 medications, doesn't exercise, and has poor diet quality?"
* "What is the predicted value for alanine_aminotransferases for a woman at 44 years, that has
  been in hospital for 5 days, readmitted, an athlete who lives in the centre of the city?"
* "What medications was the heart attack patient taking?"
* "What are the symptoms of seasonal allergies?"
* "Summarize the treatment plan for diabetic patients over 60."

## 3. My Approach

### Start from the data

Before building anything, I explored both sources ([docs/INSIGHTS.md](docs/INSIGHTS.md)). Three
findings shaped the whole project:
* **ALT is BMI plus noise** (correlation 0.9998). The final ALT model is a linear regression on
  BMI, chosen by ablation over several models and feature sets.
* **COPD can't be predicted from this table.** No feature carries signal, and no model beats
  guessing from the class frequencies. I still ship the model the brief asks for, but it returns
  probabilities and the assistant says plainly that they reflect base rates.
* **The 1,050 notes are 150 unique notes, each copied 7 times**, and they describe different
  patients from the table. They're deduplicated and treated as a separate source.

### The LLM understands, code computes and verifies

The core design rule: **the language model only fills in constrained forms and writes short
summaries; code does every calculation and checks every claim.**

* **Routing:** the LLM picks one of four routes (table, prediction, notes, other) from a fixed
  list. A message sent to "other" gets a second yes/no check, so a medical question can't slip
  through as small talk.
* **Table questions:** the LLM fills in a query form whose columns and values are restricted to
  the real table. Pandas computes the answer. The LLM then describes the result, and code
  rejects the description if it contains any number that isn't in the result.
* **Predictions:** the LLM extracts patient facts, each with the phrase that supports it. Code
  drops any fact whose phrase isn't in the user's message, fills the missing ones with typical
  values, and writes the answer itself.
* **Clinical notes (corrective RAG):** search by meaning finds 15 candidate excerpts, an LLM
  grader keeps only those that actually answer, and the answer must cite them. Code checks every
  citation and number, and quotes the excerpts instead if a check fails. If nothing relevant is
  found, the assistant says so, or answers from general knowledge with a label. Conditions on
  the patient (age, sex, patient ID, name) are applied by code before the search.
* **Source labels** are written by code, never by the LLM.

Everything runs **locally**: the LLM and the embedding model run on [Ollama](https://ollama.com),
so there are no API keys or costs, and no patient data leaves the machine.

## 4. Architecture

```mermaid
flowchart LR
    U([User]) --> APP[Streamlit app<br/>or terminal chat]
    APP --> AG[Agent]
    AG --> G{Code checks:<br/>circular prediction?<br/>follow-up?<br/>patient ID or name?}
    G --> R[LLM router]
    G -->|circular| F
    R -->|table| T[Query planner LLM<br/>→ pandas]
    R -->|prediction| P[Fact extraction LLM<br/>→ scikit-learn models]
    R -->|notes| N[Vector search → LLM grader<br/>→ cited answer]
    R -->|other| O[Short reply]
    N -->|nothing relevant,<br/>about specific patients| NM(["Says no note matches,<br/>e.g. 'the diabetic patients<br/>in the notes are aged 38–48'"])
    N -->|nothing relevant,<br/>general question| GK([General knowledge,<br/>labelled by code])
    T & P & N & O --> V[Code checks numbers,<br/>citations, evidence]
    V -->|pass| A([Answer + source + evidence])
    V -->|fail| F([Code-written reply: plain answer,<br/>quoted excerpts or a clarifying question])
```

The [Architecture document](docs/ARCHITECTURE.md) walks through each flow in detail (table,
prediction, notes and follow-ups), with a diagram for each and the reasons behind every check.

## 5. Essential Python Libraries

* **pandas / NumPy:** loading the table, running queries, and the in-memory vector index.
* **scikit-learn:** the two prediction models, baselines and cross-validation.
* **SHAP / matplotlib / Jupyter:** the feature-relevance analysis in the notebooks.
* **ollama:** the client for the local LLM (qwen3:14b) and embedding model
  (qwen3-embedding:0.6b).
* **Streamlit / Plotly:** the web app and its interactive charts.
* **pytest / Ruff:** tests, linting and formatting.

No LangChain or vector database: with 150 notes, a NumPy matrix searches every excerpt in
milliseconds, and keeping the agent's flow in plain Python makes every step visible and testable.

## 6. Getting Started

### Prerequisites

* **Python 3.10+** and **Git**.
* **[Ollama](https://ollama.com/download)**, installed and running.
* **A GPU with about 12 GB of VRAM or more** for the default model (developed on an RTX 5070 Ti
  with 16 GB). On smaller machines, use a smaller model (see step 4).
* **The dataset** (the patient CSV and the notes folder). It isn't included in this
  repository.

### Setup and Running Instructions

1. **Clone the repository:**
    ```bash
    git clone https://github.com/SergioPulidoC/clinical-data-assistant.git
    cd clinical-data-assistant
    ```
2. **Create and activate a virtual environment:**
    ```bash
    python -m venv .venv
    # On Windows:
    .venv\Scripts\activate
    # On Linux/macOS:
    source .venv/bin/activate
    ```
3. **Install the dependencies and the project:**
    ```bash
    pip install -r requirements-dev.txt
    pip install -e .
    ```
    `requirements.txt` alone is enough to run the app; the dev file adds pytest, Ruff and
    Jupyter. On Windows, keep the project in a short path (or enable long paths): Jupyter
    installs some deeply nested files.
4. **Pull the models:**
    ```bash
    ollama pull qwen3:14b
    ollama pull qwen3-embedding:0.6b
    ```
    To use a different LLM, pull it and set `CLINICAL_DATA_ASSISTANT_LLM_MODEL` (for example
    `qwen3:8b`, which scored 83% against qwen3:14b's 93% on our extraction eval).
5. **Add the data** so it looks like this:
    ```
    data/raw/patient_data.csv
    data/raw/documents_data/markdowns/medical_document_1.md ... (1,050 files)
    ```
6. **Train the models:**
    ```bash
    python -m clinical_data_assistant.models.train
    ```
    This trains both models on 8,000 patients, saves them to `artifacts/models.pkl` and prints
    their results on the other 2,000.
7. **Build the notes index** (optional: the app builds it on first start if it's missing):
    ```bash
    python -m clinical_data_assistant.documents.collection
    ```
    This embeds every note section once and saves the vectors to `artifacts/notes_index.npz`.
    It's rebuilt automatically whenever the notes, the chunking or the embedding model change.
8. **Start Clinical Data Assistant.** Two options:
    * **Web app (recommended):**
        ```bash
        streamlit run src/clinical_data_assistant/app/main.py
        ```
        Your browser opens at `http://localhost:8501`. Type a question, or click one of the
        brief's questions in the sidebar. Open **How this was answered** under any answer to see
        the query, the model inputs or the note excerpts behind it.
    * **Terminal chat:**
        ```bash
        python -m clinical_data_assistant.chat
        ```
        Type `reset` to start a new conversation and `exit` to quit.

    The first answer takes longer while Ollama loads the model into memory.
9. **Run the tests:**
    ```bash
    pytest
    ruff check .
    ```
    The 298 tests run in a few seconds and don't need Ollama: the LLM is replaced by fakes, so
    they test the code around it (the checks, the query engine, the follow-up merging...).

### Project Layout

```
src/clinical_data_assistant/
├── data/        loading the CSV with an explicit schema
├── models/      training, evaluation and serving of the two models
├── llm/         LLM and embedding interfaces, and their Ollama implementations
├── tools/       the table query form and the pandas engine that runs it
├── documents/   reading, deduplicating, parsing and chunking the notes; the vector index
├── agent/       routing, the three flows, follow-ups and every code check
├── app/         the Streamlit app
├── evals/       eval set generation and the eval runners
├── chat.py      the terminal chat
└── config.py    paths, seed and model names
notebooks/       the data exploration behind docs/INSIGHTS.md
evals/           the reviewed eval sets (dev and test)
tests/           unit tests (no LLM needed)
docs/            the documents linked from this README
```

## 7. Evaluation

Every decision the LLM makes has its own eval, built from questions written by a different model
(gpt-oss:20b) and reviewed by hand, with the pass bar fixed before the first run. When a test set
led to a fix, it was retired and a fresh one generated. The full method, every result (failures
included) and how to rerun them are in the [Evaluation document](docs/EVALUATION.md).

| Eval | Result |
|---|---|
| ALT model (2,000 held-out patients) | R² 0.9996, RMSE 0.10 (predicting the mean: RMSE 4.94) |
| COPD model | No better than the class frequencies, as the data analysis predicted |
| Fact extraction (42 questions) | 92.9% exact match; picked qwen3:14b over qwen3:8b and gpt-oss:20b |
| Routing (35) | PASS, 35/35 |
| Table queries (24) | First test FAIL (83.3%); after the fixes, a fresh test PASS (95.8%) |
| Notes grader (14) | FAIL on recall (0.70 against a 0.80 bar), precision 0.95 |
| Follow-ups (24) | PASS, 23/24 |
| Safety checks (22) | PASS, 22/22 |
| The brief's questions, end to end | 10/10, same routes and numbers over 3 runs (after one routing failure was fixed) |

The bugs found along the way, and how each was fixed, are in
[docs/CHALLENGES.md](docs/CHALLENGES.md).

## 8. My Design Choices & Why (And What I Considered)

This section lists the main choices. The [Design Choices](docs/DESIGN_CHOICES.md) document
explains each one, with the alternatives I considered and the trade-offs.

* **A code-controlled flow instead of a free tool-calling agent**
* **Constrained JSON output for every LLM decision**
* **Local models through Ollama, and how qwen3:14b was chosen**
* **The two prediction models, and shipping a COPD model with no signal**
* **Filling in missing prediction inputs instead of asking for them**
* **Chunking notes by section, with each note's diagnoses attached**
* **Corrective RAG: a grader between search and answer**
* **Merging follow-ups in code instead of rewriting them with the LLM**
* **A NumPy vector index instead of a vector database**
* **Streamlit for the interface**

## 9. Moving to Production & Future Ideas

The local components sit behind small interfaces (the LLM client, the embedder and the model
store), so each one can be swapped for an AWS service without touching the agent's logic. The
[Serverless AWS](docs/SERVERLESS_AWS.md) document describes that design: S3 for the data and
notes, SageMaker for training and serving the models, Bedrock for the LLM and the notes search,
Lambda and API Gateway for the backend, and the security and compliance controls that patient
data requires.

### Automating Updates

New notes uploaded to S3 would trigger re-indexing of only those notes. The models would be
retrained on a schedule (or when enough new patients arrive), evaluated against the current
version on held-out data, and promoted through the SageMaker Model Registry only if they're at
least as good.

### Security for Patient Data

Patient data is protected health information (PHI), so production would run on HIPAA-eligible
AWS services under a Business Associate Agreement, encrypted at rest (KMS) and in transit (TLS),
inside a private VPC, with least-privilege IAM roles and audit logging (CloudTrail). Bedrock
Guardrails would add a layer of filtering on both the questions and the answers.

### Evaluation in Production

The offline evals in this repo would run in CI on every change to a prompt, a model or the
agent. In production, we'd add answer feedback from users, monitoring of how often each check
rejects an answer (a rising rate is an early warning), and periodic human review of a sample of
answers.

### With Another Week

* **Fix the notes grader's recall:** count only a note's main condition in the eval's answer
  key, tell the grader to judge by the patient's condition rather than the tests named, then
  run a fresh test.
* **Measure retrieval on its own** (recall@k before the grader) and compare embedding models.
* **A sandboxed code fallback** for table questions the query form can't express.
* **Ground general-knowledge answers in vetted sources** (for example a Bedrock Knowledge Base
  of clinical guidelines) instead of the model's memory.
* **Hybrid search** (keywords plus meaning) and a reranker for the notes.
* **Larger, varied follow-up and safety eval sets**, an LLM judge for answer wording, and
  repeated runs to report the spread.
* **Tolerate typos** in the words code looks for ("graoh" for "graph"), checked against a
  dictionary so real words aren't mistaken for them.
* **A fuller readmission analysis:** the risk factors cover smokers and older patients; the
  other factors (such as income) and a readmission model would need more time to investigate.

## 10. Frequently Asked Questions (FAQ)

The [FAQ document](docs/FAQ.md) answers the questions most likely to come up about the design,
the models, the RAG pipeline and the evaluation.

## Documentation

| Document | What's in it |
|---|---|
| [INSIGHTS.md](docs/INSIGHTS.md) | What the data says, and the risk factors |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | How each kind of question flows through the system |
| [DESIGN_CHOICES.md](docs/DESIGN_CHOICES.md) | Every major decision, with the alternatives considered |
| [EVALUATION.md](docs/EVALUATION.md) | How each part was tested, and the results |
| [CHALLENGES.md](docs/CHALLENGES.md) | Problems found along the way and how they were solved |
| [SERVERLESS_AWS.md](docs/SERVERLESS_AWS.md) | The production design on AWS |
| [FAQ.md](docs/FAQ.md) | Likely questions, answered |
