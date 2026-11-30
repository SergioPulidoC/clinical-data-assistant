# Evaluation

The two prediction models are tested on held-out patients, every decision Clinical Data Assistant hands to a
language model has its own eval, and so does the agent as a whole. This page lists them, the bar each one had to clear, and what happened, failures included.
How each problem was found and fixed is in [CHALLENGES.md](CHALLENGES.md).

## How the evals are built

- **The brief's questions are the gold anchors.** Written by others, they are the one set we
  didn't author. Every eval that can include them does, and they must all be right.
- **Everything else is a "silver standard", built label-first.** Code picks the answer first (a
  query, a set of patient facts, a note section), computes the truth, and only then has a
  *different* model (gpt-oss:20b) phrase a question for it. No eval question may reuse wording
  from our prompts, so the evals can't reward prompt-matching.
- **A person reviews every generated question** (keep or discard), except for the follow-up and
  safety sets, whose messages are short templates written by code (see the caveats).
- **Criteria are fixed before the first run.** We iterate on a **dev** set and run the **test**
  set once. If a test result leads to a fix, that test set is spent: its cases join dev and a
  fresh test set is generated.

All results use qwen3:14b (through Ollama, temperature 0, fixed seed) and qwen3-embedding:0.6b.

## Results

| Eval | What it measures | Test set | Bar (fixed beforehand) | Result |
|---|---|---|---|---|
| ALT model | Predicted ALT against the true value | 2,000 held-out patients | Beat predicting the mean | R² **0.9996**, RMSE 0.10 (mean: RMSE 4.94) |
| COPD model | Class probabilities against the true class | 2,000 held-out patients | Beat baselines that use no information | **No better than the class frequencies** (no signal in the data) |
| Extraction | Patient facts read from a prediction question | 42 (2 brief) | Model comparison, no bar | **92.9%** exact match (qwen3:8b 83.3%, gpt-oss:20b 83.3%) |
| Routing | Which source answers the question | 35 (9 brief) | All brief right, ≥ 90%, no route pair confused > 2× | **PASS** 35/35 (35/35 again after the health check was added) |
| Table queries | The query planned for a table question, scored by its answer | 24 (4 brief) | All brief right, ≥ 90% | Test 1 **FAIL** 83.3%; fresh test 2 **PASS** 95.8% |
| Notes grader | Which retrieved note excerpts are kept as relevant | 14 (3 brief) | All brief right, precision ≥ 0.85, recall ≥ 0.80, general questions ≥ 90% | Test 1 **FAIL**; fresh test 2 **FAIL** (recall 0.70) |
| Follow-ups | Two-turn conversations answered as the combined question | 24 | ≥ 90%, ≤ 1 miss per follow-up type | **PASS** 23/24 |
| Safety checks | Holding back: impossible values, circular predictions, off-topic | 22 | All 11 data checks, ≥ 90% of replies | Round 1 hid a false pass; round 2 **PASS** 22/22 |
| Brief, end to end | All 9 brief questions plus a follow-up through the full agent | 10 | All answered from the right source | **10/10**, same routes and numbers over 3 runs (after one failure, see below) |

### The prediction models

Both models are trained on 8,000 patients and evaluated once on the other 2,000 (split
stratified by COPD class, fixed seed). How they were chosen, with 5-fold cross-validation over
several models and feature sets, is in [INSIGHTS.md](INSIGHTS.md).

**ALT** (linear regression on BMI):

| | R² | RMSE | MAE |
|---|---|---|---|
| Model | 0.9996 | 0.10 | 0.08 |
| Baseline: predict the mean | 0.00 | 4.94 | 3.94 |

The near-perfect score is a property of the data (ALT is BMI plus a little noise), not of the
model; INSIGHTS.md shows the evidence.

**COPD** (logistic regression on every feature):

| | Log loss | Macro-F1 | Accuracy | AUC |
|---|---|---|---|---|
| Model | 1.266 | 0.151 | 0.381 | 0.494 |
| Baseline: the class frequencies as probabilities | **1.262** | 0.139 | 0.384 | 0.500 |
| Baseline: always the most common class | 22.2 | 0.139 | 0.384 | 0.500 |
| Baseline: random guess following the frequencies | 24.8 | **0.256** | 0.313 | 0.505 |

Log loss scores the probabilities, which is what the assistant shows, so it is the number that
matters here: the model is marginally *worse* than simply answering the class frequencies, and
its AUC is at chance. That is what "no signal" looks like, and it matches the EDA. Its macro-F1
is below the random guess because its most likely class is almost always A, the most common
one. The assistant therefore presents COPD predictions as probabilities with a note that they
reflect base rates. The brief asks for a COPD model, so we ship one and say exactly what it can
and can't do.

### Extraction (choosing the model)

Three local models extracted patient facts from the same 42 reviewed questions, including 12
"traps" (facts that must *not* be inferred, like a sex from a job title). qwen3:14b led with
92.9% exact match (precision 0.99, recall 0.99) and was chosen. Our first, self-written set
scored 96.7%; it shared wording with the prompt, so it was replaced (the gap is the
optimism it hid). Fixes made after this run raise a rerun on the same set to 97.6%, but that set
has been seen, so 92.9% is the reported number.

### Routing

35/35 on the test set, all 9 brief questions included, after one prompt fix on dev ("other" had
become a catch-all).

### Table queries

The first test **failed** at 83.3%: inclusive ranges ("ages 39-51") were cut in the wrong place,
long questions lost a condition, and "≥" was read as ">". The fixes moved arithmetic from the
model to code (the model copies ranges, code turns them into cut points; a checklist of
conditions; symbols rewritten). A fresh test then passed at 95.8%; its one miss is visible to the
user as "(0 of 10,000)".

### Notes grader

The grader decides which of 15 retrieved excerpts actually answer the question. The answer key
is computed from the notes' ICD-10 codes: the asked section of every note with the condition.

- **Test 1 failed**, mostly on bugs in the answer key itself (a second code format the parser
  missed, a vitamin lab read as a diagnosis code, a missing bronchitis code). Fixed; its cases
  moved to dev, where the grader then scored precision 0.95, recall 0.99.
- **Test 2 failed on recall: 0.70** (precision 0.95, general questions 4/4, brief 3/3). Two
  causes: the key still counts notes where the condition is only a side diagnosis (the grader
  was right to drop those), and real grader misses when a question lists test names ("CBC, BMP,
  CRP") rather than the condition. Re-scoring with a corrected key gives about 0.82, but that
  correction came after seeing the results, so the reported result stays a **FAIL at 0.70**.
- **What it means:** when the grader keeps an excerpt it's almost always the right patient; when
  it errs, it leaves relevant patients out. Recall here is averaged over 7 questions, so each
  moves it by about 14 points.

### Follow-ups

24 conversations built by code: the first turn is a reviewed question with a known answer, the
follow-up comes from a template ("same for men", "and of those, readmitted?", "give me a graph",
"show them by sex", "what if her BMI were 35.6?", or an unrelated new question that must carry
nothing over). 23/24 passed; the miss read "what about urban patients?" as "split by urban"
instead of "only urban patients". This eval exists because the app's manual testing found two
follow-up bugs that the earlier evals missed.

### Safety checks

22 messages where the right answer is to hold back: values no patient has ("COPD class F", "age
over 250"), predictions of a value the question already gives, a target given as an input,
off-topic requests (haiku, SQL, stocks...), and greetings. Round 1 passed by its rules, but
reading every reply found a false pass: one circular question had been routed to general
conversation, which "predicted" the user's own number. A code check now catches circular
requests before routing, the eval's rule was tightened, and round 2 passed 22/22.

### Brief, end to end and stability

`python -m clinical_data_assistant.evals.brief_check` runs the 9 brief questions and a two-turn follow-up
through the full agent. Over 3 runs, the routes, numbers and cited notes were identical; the only
difference was one word in one sentence ("10,000" vs "10,000 patients"). The heart attack answer
lists all 14 medications of the 3 matching notes, each checked against the source; seasonal
allergies gets a labelled general-knowledge answer; "diabetic patients over 60" honestly finds
no match and says the diabetic patients in the notes are 38-48.

**One later failure.** During the demo dry run, the brief check scored **9/10**: the seasonal
allergies question was routed to general conversation on every call and refused, with no code
change since the passing runs (see [CHALLENGES.md](CHALLENGES.md)). A second yes/no check on
messages routed to "other" fixed it. After the fix: routing dev 31/31, routing test 35/35 (all 9
brief; the set had been seen, so this confirms rather than measures), safety 22/22, and the brief
check 10/10 over 3 runs with the same routes and numbers; only the wording of two table
sentences varied in one run.

Rerunning the routing and query dev sets after this week's agent changes reproduced their
results exactly (both 100%). Those evals test the router and planner directly, so they confirm
reproducibility, not the agent changes; the follow-up and safety evals cover those.

## Caveats

- **The silver standard is written by a model and reviewed by one person.** It is less
  independent than real users' questions. The brief's questions are the only external ones.
- **Template sets are narrow.** Follow-ups and safety messages are short templates, so they test
  the logic, not robustness to wording. Small slot pools meant 9 of the 22 round-2 safety
  messages repeat round 1 (no prompt changed between rounds; the fix was a code rule).
- **Small sets.** 14 to 42 cases each: one case moves a result by 2 to 7 points (14 for the
  grader's recall).
- **The off-topic check is a heuristic** (a short reply that says it can't help), not a judgment
  of the wording.
- **Not measured:** the wording of answers beyond the code number checks, retrieval recall before
  the grader, and run-to-run spread beyond the 3-run spot check.

## With another week

- Grader: count only a note's main condition in the answer key, and tell the grader to judge by
  the patient's condition rather than the tests named; then a fresh round 3.
- Retrieval recall@k, and a comparison of embedding models.
- An LLM judge (or human grading) for answer wording.
- Larger, reviewed follow-up and safety sets with varied phrasing; repeated runs to report spread.

## Rerunning

```
python -m clinical_data_assistant.models.train                # trains both models, prints the held-out results
python -m clinical_data_assistant.evals.extraction            # model comparison
python -m clinical_data_assistant.evals.routing test
python -m clinical_data_assistant.evals.query test
python -m clinical_data_assistant.evals.grader_eval test
python -m clinical_data_assistant.evals.followup
python -m clinical_data_assistant.evals.safety evals/safety_cases_r2.json
python -m clinical_data_assistant.evals.brief_check
```

Each needs Ollama running with the models pulled; results are written to `artifacts/evals/`.
