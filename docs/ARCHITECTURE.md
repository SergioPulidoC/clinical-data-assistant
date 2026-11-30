# Architecture

How Clinical Data Assistant turns a message into an answer. The guiding rule throughout: **the LLM
understands, code computes and verifies.** The LLM only fills in forms whose possible answers are
fixed by a JSON schema, or writes short text that code then checks. Every number, every citation
and every source label in an answer is produced or verified by code.

## Overview

```mermaid
flowchart TD
    U([User message]) --> S[ChatSession<br/>keeps the conversation]
    S --> C{Circular prediction?<br/>code}
    C -->|yes| CR([Explain there's nothing to predict])
    C -->|no| F{Builds on the previous<br/>table or prediction answer?<br/>code}
    F -->|yes| FT[Same flow as the previous answer,<br/>merged by code]
    F -->|no| RW[Refers back to earlier messages?<br/>code decides; LLM rewrites]
    RW --> ID{Names a patient ID<br/>or name? code}
    ID -->|yes| N
    ID -->|no| R[Router<br/>LLM, 4 fixed choices]
    R -->|table| T[Table flow]
    R -->|prediction| P[Prediction flow]
    R -->|documents| N[Notes flow]
    R -->|other| O[Short reply: greet, thank,<br/>or explain what it can do]
    T & P & N & O & FT --> A([Answer + source label + evidence])
```

| Layer | Package | Job |
|---|---|---|
| Interface | `app/`, `chat.py` | The Streamlit app and the terminal chat. Both use the same `ChatSession`. |
| Agent | `agent/` | Decides the flow, calls the LLM for each step, and runs every check. |
| Tools | `tools/` | The table query form (`QuerySpec`) and the pandas engine that runs it. |
| Models | `models/` | Training, evaluating, storing and serving the ALT and COPD models. |
| Documents | `documents/` | Reading, deduplicating, parsing and chunking the notes; the vector index. |
| LLM | `llm/` | The `LLMClient` and `Embedder` interfaces and their Ollama implementations. |
| Data | `data/` | Loading the patient CSV with an explicit schema. |

## Startup

The app builds one `Agent` per server (cached by Streamlit) and shares it between browser tabs.
The agent holds no conversation state; each tab has its own `ChatSession`.

```mermaid
flowchart LR
    B[build_agent] --> L1[Ollama LLM client<br/>qwen3:14b, temperature 0, fixed seed]
    B --> L2[Trained models<br/>artifacts/models.pkl]
    B --> L3[Patient table<br/>+ its schema]
    B --> L4[Notes collection]
    L4 --> D1[1,050 files] --> D2[Deduplicate by SHA-256<br/>150 notes] --> D3[Parse sections<br/>and metadata] --> D4[2,223 chunks] --> D5{Saved index<br/>fingerprint matches?}
    D5 -->|yes| D6[Load vectors]
    D5 -->|no| D7[Embed and save]
```

## Before routing: code checks

Three checks run before the router, because getting them wrong is costly and plain code gets
them right:

* **Circular predictions.** "Predict the ALT of a patient whose ALT is 31.5" has nothing to
  predict. Code spots a prediction word plus a stated value for the same target, and explains
  instead of answering. (A real bug: routed to general conversation, the model "predicted" the
  user's own number.)
* **Follow-ups on a table or prediction answer.** If the message refers back ("those", "her",
  "same", "what about") or asks for a chart, and the previous answer was a table or prediction,
  it goes straight back to that flow, and code merges it with the previous query or patient
  (see [Follow-ups](#follow-ups)).
* **Patient IDs and names.** Only the notes have them, so a question naming one (a known ID or
  name, or an ID written after "id" or "patient") goes to the notes flow without the router.

Any other message that refers back is rewritten into a standalone question by the LLM, which
only sees the user's earlier messages, not the assistant's answers. This keeps result numbers out
of the rewritten question. If the rewrite fails twice, the user is asked to restate the
question; the agent never guesses. Messages that don't refer back are used exactly as typed.

## Routing

One LLM call with a schema that allows only `table`, `prediction`, `documents` or `other`. The
prompt describes what each source contains (the table's columns, what the models predict, what
the notes are) and has no example questions, so no prompt wording can leak into the eval sets.

A message routed to `other` gets a second, narrower yes/no call: is it about health or medicine?
If yes, it goes to the notes, which answer general medical questions from general knowledge when
no note covers them. A choice among four is where the router occasionally slipped on a medical
question; a single yes/no is harder to get wrong, and it only costs a call on `other` messages.

## The table flow

```mermaid
flowchart TD
    Q[Question] --> PC[Rewrite symbols like ≥<br/>in plain form, code]
    PC --> PL[Query planner<br/>LLM fills a QuerySpec]
    PL --> V[Validate the spec<br/>code]
    V --> LV{Codes like a COPD class<br/>written in the question?<br/>code}
    LV -->|no| ASK([Ask which value they mean,<br/>listing the real ones])
    LV -->|yes| CH[Chart wanted?<br/>regex on the question, code]
    CH --> RUN[Run the query<br/>pandas]
    RUN --> W[Describe the result<br/>LLM]
    W --> NC{Every number in the text<br/>is in the result?<br/>code}
    NC -->|yes| OK([LLM's description])
    NC -->|no| FB([Plain answer written by code])
```

* **The query form.** A `QuerySpec` holds a metric (count, share, mean, median, min, max),
  filters, up to two groupings and the target columns. Its JSON schema lists the table's real
  columns and, for each one, its allowed values or operators, so the planner can't name a column
  or category that doesn't exist.
* **Ranges are computed by code.** The planner copies ranges as written ("ages 39–51"), and code
  turns them into bin edges. The first test failed because the model did that arithmetic.
* **Literal codes must be in the question.** The schema forces a valid COPD class even when the
  user asked for "class F". Code requires the chosen code to appear in the question; otherwise
  it asks which of the real values they meant.
* **The writer never sees the question.** It only sees the description of what was computed and
  the result table, so it can't repeat a condition from the question that the query didn't
  apply.
* **The interface decides how to show it.** The agent returns the result table and whether a
  chart was asked for. The app draws a bar chart (or a "matching vs all other patients" chart for
  a single count), or shows the table.

## The prediction flow

```mermaid
flowchart TD
    Q[Question] --> TG[Which targets, and are any<br/>already given? code]
    TG --> EX[Extract patient facts<br/>LLM: value + supporting phrase]
    EX --> EV{Phrase is in the message,<br/>and contains the number or code?<br/>code}
    EV -->|no| DROP[Dropped and reported<br/>as not confirmed]
    EV -->|yes| KEEP[Accepted value]
    KEEP --> PR[Predictor<br/>missing inputs = training defaults]
    PR --> ALT[ALT: linear regression on BMI]
    PR --> COPD[COPD: logistic regression,<br/>class probabilities]
    ALT & COPD --> FMT([Answer written by code:<br/>used, assumed, ignored,<br/>out-of-range inputs, caveats])
```

* **Extraction is constrained.** Every feature's value is restricted to its allowed values (or
  none), and every value must come with the phrase from the message that supports it.
* **The evidence check.** Code drops a value if its phrase isn't in the message, if a numeric
  value isn't in the phrase (as digits or words: "five", "seventy-two"), or if a code like `D1`
  isn't written in it. This catches values the model inferred instead of reading, like a sex
  guessed from a job title or an age from "in her 40s".
* **Missing inputs are filled, not asked for.** The predictor fills every missing feature with
  the training median or most common value, and the answer lists them. For ALT, only BMI matters,
  so the answer flags it when BMI is missing.
* **No LLM writes the prediction answer.** The headline, the inputs and the caveats are
  assembled by code from the predictor's own report. The COPD caveat says the probabilities
  reflect base rates, because the data has no signal for COPD.

## The notes flow

### Indexing (once, cached)

```mermaid
flowchart LR
    F[1,050 .md files] --> H[SHA-256 per file<br/>keep first of each]
    H --> PN[150 notes:<br/>sections, type, sex, age]
    PN --> CK[A chunk per section<br/>and ### subsection]
    CK --> CT[Prepend the context line:<br/>note type + diagnoses]
    CT --> EM[qwen3-embedding:0.6b<br/>1,024 numbers per chunk]
    EM --> NZ[(notes_index.npz<br/>vectors + fingerprint)]
```

* **Deduplication.** The 1,050 files are 150 notes, each copied 7 times. Without removing the
  copies, a search would return the same note up to 7 times.
* **A chunk is one section** (or one `###` subsection) of one note. Its `body` is what gets
  quoted; its `text`, what gets embedded, starts with a **context line**: the note's type and up
  to 4 ICD-10 diagnoses from the note itself, e.g. `Discharge summary · Diagnoses: I21.0 STEMI…`.
  Cut out on its own, a "Medications" section is just a drug list that never says "heart
  attack"; the context line lets a question about heart attack medications find it.
* **The cache can't go stale.** The fingerprint hashes the embedding model's name and every
  chunk's id and text. Changing the notes, the parser, the chunker or the model changes the
  fingerprint, and the index is rebuilt.

### Answering

```mermaid
flowchart TD
    Q[Question] --> NF[Age, sex, ID, name conditions<br/>code reads 'over 60', 'women', 'PAT-789012']
    NF --> SE[Search: cosine similarity<br/>top 15 among allowed notes]
    SE --> GR[Grader<br/>LLM: which excerpts answer?<br/>specific patients or general?]
    GR --> D{Relevant excerpts?}
    D -->|yes| WR[Write a cited answer<br/>LLM, from ≤ 6 excerpts]
    WR --> CC{Has citations, cites only the<br/>excerpts given, every number<br/>in them? code}
    CC -->|yes| ANS([Cited answer])
    CC -->|no| QU([Excerpts quoted by code])
    D -->|no, and specific patients<br/>or conditions given| NM([No note matches,<br/>plus who does match])
    D -->|no, general question| GK([General knowledge,<br/>labelled by code])
```

* **Patient conditions are applied by code.** "Diabetic patients over 60" must never be answered
  from a 45-year-old's note, so code reads the age, sex, patient ID and name conditions and the search
  only ranks chunks from notes whose patient qualifies.
* **Patient IDs and names aren't unique.** They're placeholders shared by notes about different
  patients (PAT-789012 by 8 notes, "Jane Doe" by 49). A question about one uses up to all 15
  candidates, not just 6 excerpts, and code says when several notes match and how many the
  answer uses. Their search leaves the ID and name out and lets the matching notes take turns,
  so one note's sections can't crowd out another's. IDs stay out of the embedded text: many
  are long random strings that would blur the search for everything else.
* **Search uses no generative model.** The question is embedded once, with an instruction in
  front ("Given a clinician's question, retrieve sections of clinical notes that answer it"), as
  Qwen3-Embedding was trained to expect for queries; the notes are embedded without it. All
  vectors have length 1, so one matrix product gives the cosine similarity of every chunk.
* **Similar is not relevant.** "What medications was the heart attack patient taking?" pulls up
  the Medications sections of many patients, because drug lists all look alike. The grader sees
  the 15 excerpts labelled `C1`…`C15` and may only answer with those labels (an `enum` in the
  schema). A broken reply keeps nothing, so nothing unchecked reaches the answer.
* **The answer is checked by code.** It must cite every note the grader kept, cite only notes it was
  given, and use only numbers found in the excerpts or the question. Otherwise the user gets the
  relevant excerpts quoted, grouped by note.
* **Three endings, decided by code.** Relevant excerpts give a cited answer. Without them, a
  question about specific patients (or with patient conditions) gets "no note matches"; when the
  conditions were the reason, a second, unfiltered search says who does match ("the diabetic
  patients in the notes are aged 38–48"). A general medical question gets an answer from general
  knowledge, with a label added by code.

## Follow-ups

Code decides how a follow-up builds on the previous answer:

| Message | Kind | What code does |
|---|---|---|
| "same for males", "what about smokers?" | Repeat | The previous query again; the new filter replaces any on the same column |
| "and how many of those were readmitted?" | Narrow | The previous filters plus the new one; the new question decides what to compute |
| "give me a graph" | Chart | The previous query, drawn as a chart |
| "what if her BMI were 35?" | Prediction | The previous patient's facts, with the new ones overriding them |
| "How many patients smoke?" | New question | Nothing carried over |

The planner sees the follow-up with its references removed ("those" becomes "patients"), and code
merges the result with the previous query. The question shown to the user says which earlier
conditions were carried over. Rewriting follow-ups with the LLM was tried first and was too
brittle (it reworded what the user typed); see [CHALLENGES.md](CHALLENGES.md).

## Where each answer's source comes from

Source labels are written by code from the route and the outcome, never by the LLM:

| Outcome | Label |
|---|---|
| Table | "the patient table (computed by code)", plus a description of the query |
| Prediction | "the trained prediction models" |
| Notes, cited | "the clinical notes", plus the ids of the notes used |
| Notes, no match | "the clinical notes (no note matches the question)" |
| General knowledge | "general medical knowledge (the clinical notes don't cover this)" |
| Other | "general conversation (no patient data used)" |

The app also shows the evidence under **How this was answered**: the query and its result table,
each model input and how it was handled, and the note excerpts quoted.

## Every LLM call, and what checks it

| Call | Output form | Checked by code |
|---|---|---|
| Follow-up rewrite | `{question}` | Only called when the message refers back; an unchanged rewrite is retried, then the user is asked |
| Router | One of 4 routes | Schema enum |
| Health check (only after `other`) | `{about_health}` | Schema; broken reply keeps `other` |
| Query planner | `QuerySpec` | Schema (real columns and values), validation, literal codes in the question |
| Table answer | Free text | Every number must be in the result |
| Fact extraction | Value + phrase per feature | Phrase in the message, number or code in the phrase |
| Notes grader | Labels + a boolean | Labels limited to those shown; broken reply keeps nothing |
| Notes answer | Free text with `[note_id]` | Every kept note cited, no unknown note, numbers in the excerpts |
| General answer | Free text | Labelled as general knowledge by code |
| Other reply | Free text | Restricted by the prompt to greetings and what the assistant can do |

## Built to swap for cloud services

The agent only depends on small interfaces, so each local part can be replaced without changing
the agent (see [SERVERLESS_AWS.md](SERVERLESS_AWS.md)):

| Interface | Local implementation | AWS counterpart |
|---|---|---|
| `LLMClient` (`llm/base.py`) | `OllamaClient` | Bedrock |
| `Embedder` (`llm/base.py`) | `OllamaEmbedder` | Bedrock embeddings |
| `ModelStore` (`models/store.py`) | `LocalModelStore` (a pickle file) | SageMaker Model Registry |
| `VectorIndex` (`documents/index.py`) | NumPy matrix | Bedrock Knowledge Bases / OpenSearch Serverless |
