# Design choices

Every major decision in Clinical Data Assistant, what else I considered, and why I chose what I did. The
numbers come from [EVALUATION.md](EVALUATION.md) and [INSIGHTS.md](INSIGHTS.md); how each choice
was reached, mistakes included, is in [CHALLENGES.md](CHALLENGES.md).

One rule runs through all of them: **the LLM understands, code computes and verifies.** In a
medical setting, an invented number or medication is worse than no answer, so the LLM is only
trusted with the parts that need language, and everything else is done or checked by code.

## 1. A code-controlled flow instead of a free tool-calling agent

**Choice.** The agent is a fixed pipeline in plain Python: code checks first (circular
predictions, follow-ups, a named patient ID or name), then one LLM routing call picks the source,
then the tool for that source runs, then code checks the answer.

**Considered.**
- *A free tool-calling loop* (the LLM decides which tools to call, in what order, and when to
  stop). More flexible, but every extra step is a chance to call the wrong tool or loop, and a
  failure is hard to trace.
- *A framework such as LangChain or LangGraph.* Useful for larger graphs, but here it would add a
  dependency and hide the steps this project sets out to show.

**Why.** Every question in the brief needs exactly one source, so one routing decision is enough.
A fixed flow makes every step visible, testable with a fake LLM (the 298 unit tests need no
model), and measurable on its own: routing has its own eval (35/35).

**Trade-off.** A question that needs two sources at once ("compare the table's smokers with the
notes' smokers") gets one of them. That is out of the brief's scope, and the router could be
extended to return several routes.

## 2. Constrained JSON output for every LLM decision

**Choice.** Every LLM decision is returned as JSON that must match a schema, enforced by Ollama
while the model writes: the router picks from a fixed list of routes, the grader names only real
excerpts, the extractor uses each attribute's allowed values, and the query planner fills a
query spec (filters, groupings, aggregation) that code validates against the table schema and
runs with pandas.

**Considered.**
- *Free text parsed afterwards.* Brittle, and a malformed reply is only found at parse time.
- *Letting the LLM write pandas code*, run in a sandbox. That was planned as a stretch fallback
  for questions the query spec can't express, and I didn't build it: generated code is much
  harder to check than a spec, and the spec covered every table question in the evals.

**Why.** An LLM can't return a value that doesn't exist (a COPD class "F", a route "maybe"), and
code always receives something it can validate. Arithmetic never happens in the LLM: the
planner copies the ranges the user wrote, and code turns them into cut points.

**Lessons.** Two schema details mattered more than the prompt: fields that were required but
nullable made models fill in junk, and Ollama's grammar only accepts keys in schema order, which
silently dropped attributes. Changing the extractor's output to a list of
`{attribute, value, evidence}` items raised exact match from 60–73% to 87–97% across all three
models.

## 3. Local models through Ollama, and how qwen3:14b was chosen

**Choice.** The LLM (qwen3:14b) and the embedding model (qwen3-embedding:0.6b) run locally on
Ollama, with temperature 0, a fixed seed and hidden reasoning turned off.

**Considered.** A hosted API (OpenAI, Anthropic, Bedrock). Better models, but it needs keys,
costs money per run, and sends patient data off the machine. For a POC on a 16 GB GPU, local
models are free, private and enough for constrained tasks.

**How qwen3:14b was chosen.** The Berkeley Function Calling Leaderboard gave a shortlist
(single-call accuracy and knowing when *not* to fill something matter most here). The final
choice came from our own extraction eval: 42 reviewed questions, 12 of them traps (facts that
must not be inferred).

| Model | Exact match |
|---|---|
| **qwen3:14b** | **92.9%** |
| qwen3:8b | 83.3% |
| gpt-oss:20b | 83.3% |

Hidden reasoning ("thinking") is turned off: it adds latency to short tasks whose output is
already constrained by a schema.

**The embedding model.** qwen3-embedding:0.6b was chosen from public retrieval benchmarks
(MTEB), where the Qwen3 embedding family leads the models Ollama can run, and for its size: it
needs about 640 MB, so it stays loaded next to the LLM. **I didn't compare embedding models on
our own notes**; the retrieval checks on the brief's questions passed with this one, and a
recall@k comparison is on the "another week" list.

**Trade-off.** Temperature 0 doesn't make replies identical across runs (GPU arithmetic varies
slightly), so a borderline routing choice can flip: the brief's seasonal allergies question was
sent to general conversation on some days. A second yes/no check on "other" messages ("is this
about health?") now catches it. Repeated runs are still needed to report the spread.

## 4. The two prediction models, and shipping a COPD model with no signal

**Choice.** ALT is a linear regression on BMI alone. COPD is a logistic regression on every
feature, shown as class probabilities with a note that they reflect base rates.

**ALT.** The EDA showed ALT is BMI plus noise (r = 0.9998). Under 5-fold cross-validation, BMI
alone matched all features with both linear regression and gradient boosting, and dropping BMI
fell to the baseline. I chose linear regression over gradient boosting because it scored better
(R² 0.9996 vs 0.9991), it's the simplest model that matches the best, and it extrapolates: for
BMI 50 (the training maximum is 43.6), gradient boosting predicts 41.4, while the line predicts
about 50. Inputs outside the training range are flagged in the answer, not blocked.

**COPD.** No feature clears the mutual-information noise floor, and no model beats the class
frequencies (log loss 1.266 vs 1.262, AUC 0.49). I considered dropping the model or tuning until
something looked better, but the brief asks for one, and tuning on noise only overfits. So it
ships, evaluated against honest baselines, and the assistant says what it can and can't do, and
which data would help (spirometry, pack-years, symptoms).

## 5. Filling in missing prediction inputs instead of asking for them

**Choice.** A prediction runs with whatever the question gives. Missing inputs are filled with
typical training values (medians and most common values), and every answer lists what was
**used**, **assumed** and **ignored**, highlighting inputs that matter (BMI for ALT).

**Considered.** Asking for every missing value first. The brief's own ALT example gives no BMI,
and the table has 16 features, so asking first would mean a questionnaire before any answer.

**Why.** The user gets an answer at once, sees exactly what it rests on, and can follow up
("what if her BMI were 35?"), which code merges into the previous patient. Facts are only taken
from the message if the LLM's quoted evidence actually appears in it, so nothing is invented.

## 6. Chunking notes by section, with each note's diagnoses attached

**Choice.** The 1,050 files are deduplicated by content hash to 150 notes, then split by their
sections (Medications, Treatment Plan…), giving 2,223 chunks. Each chunk is embedded with one
line of context in front: the note type and up to four ICD-10 diagnoses, read by code.

**Considered.**
- *Fixed-size chunks* (e.g. 500 tokens). Simpler, but they cut sections in half and mix
  patients' facts, and the notes already have clear sections.
- *Whole notes.* Too coarse: a question about medications would match on the whole note, and
  citations couldn't point to where a fact came from.
- *No context line.* The first version: a Medications section lists drugs but never says why,
  so search for "heart attack patient" returned angina patients' medications. With the
  diagnoses attached, the three heart attack notes moved to the top three.

**What's deliberately left out of the context line:** patient IDs and names. Most IDs are long
random strings that diluted the meaning search relies on (adding them broke "diabetic over 60"),
and they aren't unique anyway (PAT-789012 appears in 8 notes). Questions naming an ID or name are
filtered by code instead, like age and sex.

## 7. Corrective RAG: a grader between search and answer

**Choice.** Search returns 15 candidate excerpts; one LLM grader call keeps only those that
answer the question; the writer must cite every kept note; code checks every citation and every
number, and quotes the excerpts instead if a check fails. With nothing relevant, the answer says
no note matches (and who the notes do cover), or answers from general knowledge with a label
written by code.

**Considered.**
- *Plain RAG* (answer from the top-k excerpts). Search always returns the most similar excerpts,
  relevant or not, so the writer would happily answer "diabetic patients over 60" from 45-year-olds.
- *A similarity threshold.* The angina notes score 0.67–0.70 against 0.72–0.76 for the heart
  attack notes: too close for a fixed cutoff to separate reliably.
- *A reranker model.* Better ranking, but it still doesn't say "none of these answer".

**Why.** The grader turns "most similar" into "actually answers", and is what lets the assistant
say "no note matches" or switch to general knowledge (the seasonal allergies question).

**Trade-off.** The grader errs on the side of leaving notes out: precision 0.95 but recall 0.70
on its second test, a documented **FAIL**. When it keeps an excerpt it's almost always right;
when it's wrong, a relevant patient is missing from the answer.

## 8. Merging follow-ups in code instead of rewriting them with the LLM

**Choice.** For a follow-up ("what about men?", "what if her BMI were 31?", "give me a graph"),
the agent reuses what it computed last time: code merges the new filters into the previous
query, or the new facts into the previous patient, and sends it to the same tool without routing.

**Considered.** Asking the LLM to rewrite the follow-up into a standalone question (the common
approach), so "how many of those are women?" becomes "how many patients with COPD class D are
women?". That was the first version, and it was brittle. It depended on how the first question
was worded:
- After "Give me the number of patients with COPD class D", the rewrite worked.
- After "Give me the number of patients with a COPD of D", the LLM returned the follow-up
  unchanged. The query then counted *all* women (5,072), and the answer still said "5,072 of
  those are women", which was wrong.

**Why.** The previous query and patient are exact, structured objects, so merging them is
deterministic and testable. The LLM rewrite remains only for other follow-ups, and if it fails,
the user gets a clarifying question. The follow-up eval passed 23/24.

## 9. A NumPy vector index instead of a vector database

**Choice.** The 2,223 embeddings sit in one NumPy matrix (9.1 MB). A search is one matrix
product (cosine similarity, since every vector has length 1) and a sort: about 0.1 ms, exact.
The matrix is cached to an `.npz` file with a fingerprint of every chunk's text and the
embedding model, and rebuilt automatically when either changes.

**Considered.** A vector database (Chroma, FAISS, pgvector, OpenSearch). They pay off with
hundreds of thousands to millions of vectors (approximate search), constant updates, or many
users sharing one index. None applies here: the notes are fixed, the app reads only, and
checking every vector is both fast and exact.

**Why.** No extra service or dependency to install, and the search is about
ten lines that can be explained and tested line by line. Filters (age, sex, patient ID, name)
are applied by code as a set of allowed notes. The index sits behind a `VectorIndex` interface,
so moving to OpenSearch Serverless or a Bedrock Knowledge Base doesn't touch the agent
([SERVERLESS_AWS.md](SERVERLESS_AWS.md)).

## 10. Streamlit for the interface

**Choice.** A Streamlit chat app with the brief's questions one click away, Plotly charts inline,
and an expandable panel per answer showing its evidence (the query, the model inputs and
assumptions, or the quoted excerpts). A terminal chat runs the same agent.

**Considered.**
- *A React front end with an API.* The right shape for production, but days of work that show
  nothing about ML.
- *Terminal only.* Fine for development, but a demo needs charts.

**Why.** Pure Python, so the app is a thin layer over the agent, and the same agent runs behind
the terminal chat and the evals. In production, the agent would sit behind an API and the
interface would be replaceable.
