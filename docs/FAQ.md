# Frequently asked questions

Short answers to the questions I expect most about Clinical Data Assistant. Each one links to the document
with the full detail.

## The big picture

### 1. What happens when a user asks a question?

1. **Code checks first:** is it a circular prediction ("predict the ALT of a patient whose ALT is
   31.5")? A follow-up to the previous answer? Does it name a patient ID or name?
2. **An LLM router** picks the source: the patient table, a prediction, the clinical notes, or
   other. It can only answer with one of those four.
3. **The tool for that source runs:**
   - **Table:** an LLM turns the question into a query (filters, groups, aggregation), code
     validates it and pandas runs it. Plotly draws a chart if one was asked for.
   - **Prediction:** an LLM extracts the patient's facts, code fills in what's missing, and the
     ALT model, the COPD model or both predict.
   - **Notes:** a search finds candidate excerpts, a grader keeps the relevant ones, and the
     answer cites them. With nothing relevant, it says no note matches or answers from general
     knowledge, labelled as such.
   - **Other:** a short reply.
4. **Code checks the answer** (numbers, citations, evidence) and adds the source label. If a
   check fails, code writes the reply itself.

More in [ARCHITECTURE.md](ARCHITECTURE.md).

### 2. Why build your own agent flow instead of using LangChain or a tool-calling agent?

A tool-calling agent lets the LLM decide which tools to call, in what order and when to stop.
Every extra decision is another chance to pick the wrong tool or the wrong parameters, and every
question in the brief needs exactly one source, so one routing decision is enough. LangChain
would be an extra dependency for a flow this simple, and it would hide steps I want to see, test
and change. In plain Python, every step is visible and the 298 unit tests run without a model.

### 3. How do you stop the LLM from making things up?

Two layers:
- **Before: the LLM can only answer within a schema.** Ollama enforces it while the model writes,
  so the router can only return one of four routes, the extractor only allowed values, the
  grader only real excerpt labels. The LLM only does what needs language; code does every
  calculation.
- **After: code verifies what the LLM wrote.**
  - An extracted fact is kept only if the phrase the LLM quotes as evidence is really in the
    user's message.
  - Every number in an answer must appear in the data or the excerpts.
  - Every relevant note must be cited, and no unknown note may be cited.
  - If a check fails, code writes the reply instead: a plain answer, the excerpts quoted as they
    are, or a clarifying question.
  - Source labels are written by code, never by the LLM.

## Data and models

### 4. What did the EDA find, and how did it shape the project?

- **ALT is BMI plus noise**, so the ALT model only needs BMI.
- **No feature carries information about COPD.** No model beats guessing from the class
  frequencies, so the choice of features doesn't matter.
- **The 1,050 notes are 150 notes copied 7 times.** I index only the 150 unique ones: it's
  smaller and faster, and otherwise a search would return the same note up to 7 times.

More in [INSIGHTS.md](INSIGHTS.md).

### 5. An R² of 0.9996 for ALT looks suspicious. Why do you trust it, and why linear regression?

I checked it from several angles: BMI's correlation with ALT is 0.9998, SHAP gives BMI 99.4% of
the contribution, and in the ablation a model on BMI alone matched all features, while all
features *except* BMI fell to the baseline. So ALT really is BMI plus noise, and a near-perfect
score is expected. In real medicine that wouldn't hold (ALT is a liver enzyme), so with real data
I'd raise it with the data owners as a possible artifact or leakage.

Linear regression because it matched the best score, it's the simplest model, it's easy to
explain, and it extrapolates: for BMI 50 (the training maximum is 43.6), gradient boosting
predicts 41.4, while the line gives about 50.

### 6. Your COPD model doesn't beat a baseline. Why ship it?

The brief asks for one, so I delivered it, evaluated honestly against baselines. It returns
probabilities, and the assistant says they reflect base rates. In a real project, as soon as the
EDA showed this, I'd tell the client that the data can't predict COPD and ask for data that can
(spirometry, smoking pack-years, symptoms), while I kept building. Because the model sits behind
an interface, a better one can replace it later without changing anything else.

### 7. What actionable insights did you find?

The two requested targets had nothing actionable, so I checked whether *any* outcome was linked
to patient characteristics. The correlation matrix showed that readmission was: smoking
(r ≈ 0.10) and age (r ≈ 0.06), small but above the noise.
- **Smokers come back more often:** 33% vs 23%. Helping smokers quit as part of discharge
  planning is worth testing.
- **Older patients come back more often:** 30% for ages 65–89 vs 23% for 18–34. Follow-up calls
  or visits after discharge could focus on them.

These are associations, not causes.

### 8. What happens when a prediction question doesn't give all the inputs?

It predicts anyway. Missing numeric values are filled with the training median, and categories
with the most common value; these reference values are saved with the models when they're
trained. The answer lists what was **used**, **assumed** and **ignored**, and asks for the inputs
that matter most (BMI for ALT), so the user can follow up with "what if her BMI were 35?".

## The clinical notes

### 9. How does the notes search work, from the files to the answer?

**Indexing (once):**
1. 1,050 files → 150 unique notes, removing duplicates by content hash.
2. Each note is split by its sections (Medications, Treatment Plan…): 2,223 chunks.
3. Each chunk is embedded with one line in front: the note type and its diagnoses, so a
   Medications section "knows" it belongs to a heart attack patient.

**Answering:**
1. **Code filters first.** If the question names an age, sex, patient ID or name, only matching
   notes can be searched. These come from the notes' metadata, not from the chunk text.
2. **Search.** The question is embedded (with an instruction saying we're looking for notes that
   answer it) and compared by cosine similarity against every chunk; the top 15 are candidates.
3. **Grade.** One LLM call says which candidates actually answer the question, and whether the
   question is about specific patients.
4. **Answer:**
   - relevant excerpts → an answer that cites them, checked by code;
   - none, about specific patients → "no note matches", plus who the notes do cover ("the
     diabetic patients in the notes are aged 38–48");
   - none, a general question → general knowledge, labelled by code.

If the grader's reply is broken, it counts as "about specific patients, nothing relevant", so
nothing unchecked reaches the answer.

### 10. Why a NumPy index and not a vector database?

There are only 2,223 vectors (9.1 MB). Comparing the question against all of them is one matrix
product and takes about 0.1 ms, and it's exact search, with no approximation. A vector database
pays off with millions of vectors, constant updates or many users. The index sits behind its own
class, so it can be swapped for one later without touching the agent.

## LLM and evaluation

### 11. Why a local model, and how did you choose qwen3:14b?

- **Privacy:** patient data never leaves the machine.
- **No cost or API keys**, which also makes the project easy for anyone to run.
- **It's enough:** the LLM's tasks are short and constrained by schemas, so a 14B model on a
  16 GB GPU handles them. Both models together take under 10 GB.

To choose, I shortlisted three models from the Berkeley Function Calling Leaderboard and compared
them on my own extraction eval (42 reviewed questions, 12 of them traps). qwen3:14b scored 92.9%
exact match; qwen3:8b and gpt-oss:20b scored 83.3%.

### 12. How did you evaluate the system? How do you know it works?

- **The brief's questions are the gold set.** Others wrote them, and all 10 (the 9 questions plus
  a follow-up) are answered from the right source, with the same numbers over 3 runs. One day
  the seasonal allergies question slipped to small talk; a second check on "other" messages
  fixed it.
- **Every LLM decision has its own eval** (routing, extraction, table queries, the grader,
  follow-ups, safety). The questions are built answer-first: code picks the answer, a different
  model writes a question for it, and I reviewed each one.
- **Pass criteria are fixed before the first run**, and each eval has a dev set to iterate on and
  a test set run once. If a test result leads to a fix, that test set is spent and a fresh one is
  generated.
- **Not everything passed the first time.** Table queries failed their first test (83.3%) and
  passed a fresh one (95.8%); safety's first round hid a false pass; and the grader still fails on
  recall (0.70). I report all of it.
- **The models** are evaluated on 2,000 held-out patients against baselines.

More in [EVALUATION.md](EVALUATION.md).

### 13. How do you handle follow-up questions like "what about men?"

The agent remembers what it computed last time, so code merges the follow-up into it instead of
asking an LLM to rewrite the question:
- **Table:** the LLM reads only the follow-up's filters and groups, and code merges them with the
  previous query; a new filter on the same column replaces the old one, so "what about men?"
  swaps the sex.
- **Prediction:** only the new facts are extracted, and they override the previous patient's
  ("what if her BMI were 31?").

Follow-ups skip the router and go back to the same tool. An LLM rewrite remains only for other
follow-ups, and if it fails, the user gets a clarifying question.

## Hard parts and the future

### 14. What was the hardest problem, and what didn't work?

Finding the relevant notes. The notes are synthetic and look alike, so similar isn't the same as
relevant. Three things helped:
- the context line (note type and diagnoses) in front of each chunk;
- the grader;
- code filters for age, sex, ID and name.

Some things didn't work. Putting patient IDs into the chunk text made search worse, so I took
them out. The grader is still the weak spot: when it keeps an excerpt it's almost always right
(precision 0.95), but it leaves some relevant ones out (recall 0.70). Next, I'd look at what
makes the grader's job easier, try a different grader model, and consider a reranker before it.

More in [CHALLENGES.md](CHALLENGES.md).

### 15. How would you take this to production on AWS, and protect patient data?

- **The agent** runs as one Lambda behind API Gateway, with the same code; the LLM calls go to
  **Bedrock**.
- **Notes search** becomes a **Bedrock Knowledge Base**. I'd only use its search (`Retrieve`),
  so my grader and checks still run.
- **The models** are trained and versioned in **SageMaker** and only promoted if they're at
  least as good as the current version.
- **Data** lives in **S3**, the conversation in **DynamoDB**, Streamlit runs on **Fargate**, and
  **Cognito** handles sign-in.

**Patient data:** only HIPAA-eligible services under a Business Associate Agreement with AWS,
encryption with **KMS**, everything inside a private **VPC**, least-privilege **IAM** roles, and
**CloudTrail** audit logs.

It's serverless in the sense that there are no servers to manage. Two parts have an always-on
cost: the Streamlit container and OpenSearch's minimum capacity.

More in [SERVERLESS_AWS.md](SERVERLESS_AWS.md).

### 16. What are the main limitations, and what would you do with another week?

- **The grader's recall:** investigate its misses, and consider a reranker.
- **Questions the table tools can't express:** an LLM that writes pandas code, run in a sandbox,
  with the code shown to the user.
- **Bigger and more varied evals**, run several times to measure how much the answers vary.
- **Typos** in the words code looks for ("graoh" for "graph").
- **Names that no note contains** aren't recognized as names.
