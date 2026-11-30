# Challenges and how we solved them

Problems we hit while building Clinical Data Assistant, how we noticed each one, what we changed, and the
evidence that the fix worked. Grouped by build step and updated as the project grows.

## 1. Loading the data

### `"None"` is a real value, but pandas reads it as missing

- **Problem.** `exercise_frequency` and `education_level` have a category literally named
  `"None"` (no exercise, no formal education). pandas treats the string `"None"` as missing by
  default, so a plain `read_csv` silently turns 2,012 exercise values and 1,040 education values
  into `NaN`.
- **How we found it.** Profiling the raw CSV before writing any code.
- **Fix.** The loader reads every column as text with `keep_default_na=False`, then validates it
  against an explicit schema (columns, types, allowed values, unique IDs) before converting types.
  Bad files fail loudly instead of quietly producing a wrong model.
- **Evidence.** A test loads the real dataset and checks that all 2,012 `"None"` exercise values
  survive.

### The brief and the data name a target differently

- **Problem.** The brief asks for `alanine_aminotransferases`; the CSV column is
  `alanine_aminotransferase`.
- **Fix.** Target names live in one place (`data/schema.py`) and match the data. The assistant
  will accept either spelling (step 5).

## 2. Exploring the data

### ALT is BMI plus noise

- **Problem.** ALT correlates with BMI at r = 0.9998. Any model given BMI scores almost
  perfectly, which looks like success but is really a data artifact or target leakage.
- **How we found it.** Profiling the targets: ALT and BMI share the same mean and spread
  (27.0 ± 4.9).
- **Fix.** Instead of reporting a near-perfect model, we proved what was happening with four
  independent techniques (correlation, mutual information, SHAP, ablation). We chose the simplest
  model that matches the best one: a linear regression on BMI.
- **Evidence.** BMI alone gives R² = 0.9996. Without BMI, no model beats predicting the mean.

### COPD can't be predicted from this table

- **Problem.** Every model scored poorly on COPD, and we needed to know whether that meant "weak
  model" or "no signal at all".
- **Fix.** Two ways to tell them apart: a **noise floor** for mutual information (the score
  features reach against randomly shuffled labels), and comparing every model against baselines
  that use no information.
- **Evidence.** No feature clears the noise floor, every class has an AUC of about 0.5, and no
  model beats random guessing that follows the class frequencies. We report this honestly instead
  of shipping a confident-looking model.

### The requested targets gave nothing actionable

- **Problem.** The brief asks for risk factors and interventions, but COPD has no signal and ALT
  just mirrors BMI.
- **Fix.** We looked for an outcome in the table that does carry signal. Readmission is the only
  one (smokers and older patients come back more often). The insights say plainly that this analysis was our
  choice, not a request in the brief.

### SHAP charts changed on every run

- **Problem.** Re-running the notebook changed the SHAP image every time, even though the results
  were identical. SHAP's beeswarm plot jitters its dots with NumPy's global random generator and
  takes no seed parameter.
- **How we found it.** Git showed the image as modified after a re-run. Comparing pixels showed
  0.53% differed, all inside the plot area.
- **Fix.** One project-wide seed (`config.SEED`) passed explicitly to every random step. For the
  beeswarm, which has no seed parameter, we seed the global generator right before the call.
- **Evidence.** Two consecutive runs produce byte-for-byte identical images.

### The clinical notes are duplicated

- **Problem.** The 1,050 notes are only 150 unique documents, each copied 7 times. Left as is,
  search results repeat the same note and every count is inflated 7×.
- **How we found it.** Hashing the files while profiling the notes.
- **Fix.** Remove duplicates before indexing (step 6), with a dedicated notebook for the notes.

## 3. Building the models

### Gradient boosting can't extrapolate

- **Problem.** Tree models only predict values they saw in training. For a patient with BMI 50
  (training maximum 43.6), gradient boosting predicts ALT = 41.4 while the true relationship gives
  about 50.
- **Fix.** The final ALT model is linear, which follows the line beyond the training range.
  Predictions also flag any input outside the training range.

### Questions rarely mention every feature

- **Problem.** The brief's own ALT example gives no BMI, the only feature that matters for ALT.
- **Fix.** Missing inputs are filled with typical training values (medians and most common values),
  and every prediction reports what was **used**, **assumed** and **ignored**. Because the ALT
  model only uses BMI, the six things that example does mention are reported as ignored, so the
  assistant can explain that they don't affect ALT.

### Prediction needed the same type conversion as the loader

- **Problem.** A single input row needs the same type conversion and validation as the CSV.
  Copying that logic would have created two versions that could drift apart.
- **Fix.** The conversion moved to its own module (`data/coercion.py`), shared by the loader and
  the predictor.

## 4. The LLM layer

### Benchmarks lag behind the models

- **Problem.** The newest tool-calling benchmark results (BFCL, December 2025 snapshot) don't
  include several current models, and secondary sites quoted figures that didn't match the
  official results.
- **Fix.** We used the official BFCL results file to build a **shortlist** (looking at single-call
  accuracy and irrelevance detection, which match our design) and made the **final choice** with
  our own 30-case test set.

### Required-but-nullable fields made models fill in junk

- **Problem.** Our first schema required every attribute but allowed `null`. Instead of `null`,
  the model filled unmentioned attributes with placeholder values.
- **How we found it.** A first manual test produced 9 junk entries alongside 6 correct ones.
- **Fix.** Attributes became optional, so the model only writes what it found. That also made
  replies faster (2.9 s instead of 6 s).

### Schema order silently dropped attributes

- **Problem.** Ollama enforces a JSON schema with a grammar that only allows object keys **in
  schema order**. Models write attributes in the order the question mentions them, so in "a female
  **smoker** with a **BMI** of 31.2", once `smoker` was written, `bmi` (earlier in the schema)
  could no longer be added.
- **How we found it.** In the first evaluation, all three models missed the same values on the
  same questions. A failure shared by every model pointed to our setup, not the models.
- **Fix.** The model returns a **list** of `{attribute, value, evidence}` items in any order, and
  each attribute still has its own allowed values.
- **Evidence.** Exact match rose from 60–73% to 87–97% across the three models.

### A category named `"None"` confused the models

- **Problem.** Models read the `"None"` category (no exercise) as "not mentioned", so they skipped
  "doesn't exercise" or used `"None"` as filler.
- **Fix.** The model sees clearer labels ("Never", "No formal education"), and code maps them back
  to the data's values.

### Models infer what they shouldn't

- **Problem.** Our trap questions showed models guessing income from "lawyer, luxury apartment",
  a diagnosis code from "diabetic", a BMI from "obese" and an age from "in her forties".
- **Fix.** The prompt forbids these inferences, and a **code-enforced evidence check** requires
  every value to be backed by words actually in the question (for numbers, the number itself must
  appear, as digits or words).
- **Evidence.** The check rejected qwen3:14b's attempts to turn "obese" into a BMI and "in her
  forties" into an age. What it can't catch is a wrong *reading* of real words (qwen3:14b guessed
  "Male" for "a retired teacher"), which is why the assistant will echo its interpretation back.

### The evidence check accepted the wrong number

- **Problem.** Our number-word parser read "seventy-two" as both 72 and 70, so a wrong age of 70
  would have passed the evidence check.
- **How we found it.** A unit test written for exactly that case failed.
- **Fix.** Compound number words count only as the full number.

### Our first test set overlapped with the prompt

- **Problem.** The same author wrote the extraction prompt and the 30 test questions, and they
  share wording ("athlete", "sedentary", "low-income", "university degree"…). That's like grading
  a student on the examples from their study notes, so the 96.7% exact-match score is optimistic.
- **How we found it.** Questioning how "gold" a gold standard written by the system's own author is.
- **Fix.** Eval sets are rebuilt in three layers: the brief's own questions (not written by us) as a
  real gold anchor; questions generated *from the label* by a different model than the one being
  evaluated; and a human review of every generated question. No eval question may reuse wording
  from the prompts. The original set was replaced.
- **Evidence.** On the new 42-case set (2 brief questions + 40 generated by gpt-oss:20b, all
  reviewed), qwen3:14b scores 92.9% exact match instead of the optimistic 96.7%, and still leads:
  qwen3:8b reaches 83.3% and fails 4 of 12 traps (it guessed ages from "in her 60s" and the sex
  from "software developer"). The generated questions also caught real label errors: in 3 of 40
  cases the generator added a fact it wasn't given, which the human review fixed.

### A decade passed the evidence check

- **Problem.** On the new set, qwen3:14b extracted age 40 from "in his **40s**", and the evidence
  check accepted it, because the digits "40" appear in the quote. A decade is not an age.
- **How we found it.** The `vague_age` trap questions in the new eval set.
- **Fix.** Digits followed by "s" ("40s", "40's") no longer count as an exact number. While there,
  "no" and "none" now count as zero ("no med" → 0 medications), which the check had wrongly
  rejected.
- **Caveat.** These fixes came from the same eval set, so a re-run on it would be optimistic.
  92.9% is the official result, recorded before the fixes.

### Typos in the question

- **Problem.** Users make typos, and the evidence check compares against their exact words.
- **What happens.** Most typos are harmless: the model understands "smoekr" or "55 yera old mal"
  and quotes the typo verbatim, so the check passes. A misspelled number *word* ("sevnty-two") is
  read correctly by the model, but code can't confirm the number, so the value is rejected.
- **Why that's acceptable.** It fails safely: the value is treated as missing, filled with a
  typical value, reported as assumed, and the user is asked for it. Fuzzy matching of number words
  (Python's built-in `difflib`) would recover these cases and is a planned improvement.

### Hidden reasoning and memory limits slowed evaluation

- **Problem.** All three candidates are "thinking" models that reason in hidden text first, which
  adds latency to short structured tasks. Two of them don't fit in 16 GB of GPU memory together.
- **Fix.** Hidden reasoning is turned off for Qwen and set to "low" for gpt-oss (it can't be turned
  off). The evaluation unloads each model before loading the next.

## 5. Routing and the agent

### Generated questions invented values and lacked variety

- **Problem.** Our first batch of generated routing questions used values the table doesn't have
  ("COPD class III", "readmitted within 30 days", "keto diet"), repeated the same patient profile
  over and over despite a high temperature, and mixed several requests in one message, which left
  no single correct route.
- **How we found it.** Reading the batch before handing it over for review.
- **Fix.** Code now picks the concrete content of every question (table fields with their real
  values, patient facts, note topics, off-topic subjects) and the generator only phrases it. Each
  message is a single short request.
- **Evidence.** The second batch needed only 3 discards and a handful of small edits out of 60.

### "Other" became a catch-all

- **Problem.** On the dev set, the router sent three documents questions to `other`: counting
  patients by an ICD-10 code, counting chest X-rays, and asking for kidney-stone guidelines. Our
  description of `other` started with "Anything else", which invited the model to use it whenever
  a question didn't fit neatly.
- **How we found it.** The acceptance criterion "no pair of routes confused more than twice"
  failed, pointing at a systematic problem rather than noise.
- **Fix.** `other` is now defined strictly (nothing about patients, health or medicine), and the
  documents description covers clinical guidelines and counting patients by a condition, test or
  procedure. No example questions were added, so nothing leaks into the eval.
- **Evidence.** Dev went from 90.3% to 100%. The untouched test set, run once afterwards, scored
  35/35 including all 9 brief questions. With 35 cases, the true error rate could still be up to
  about 9% (95% upper bound), so we report "no errors on 35 held-out questions".

### The table query tool failed its first test

- **Problem.** The first one-time test run scored 83.3% (20 of 24), below our 90% bar, although
  all of the brief's table questions were right. The planner got the structure right (columns,
  metrics, grouping, never an invalid query) but stumbled on inclusive ranges ("ages 0-38, 39-51"
  became cuts at 38 and 51), dropped a condition in longer questions, and lost the filter in
  "what percent of all patients are male".
- **How we found it.** The acceptance criteria, fixed before the run.
- **Fix.** Three structural changes, following "the model copies, code computes":
  - **Ranges:** the model copies ranges exactly as written (start, end, whether the start is
    excluded), and code turns them into cut points. On whole-number columns, "39-51" means the
    next range starts at 52, which is now code's arithmetic, not the model's.
  - **Conditions checklist:** before writing filters, the model copies every condition from the
    question word for word, so none gets lost.
  - **Comparison symbols:** code rewrites "≥" and "≤" as ">=" and "<=" before the model sees the
    question; the model had read "≥" as ">".
- **Evidence.** Because the first test set had been seen, its questions joined the dev set and a
  fresh test set was generated and reviewed. On it, the planner scored 95.8% (23 of 24) with all
  brief questions right. The remaining error is a side effect of the checklist: in one question
  the model copied the grouping ranges as filters, which matched 0 patients. The answer's
  description shows "(0 of 10,000)", so the problem is visible, and a code check for
  contradictory filters is a planned improvement.

### The model added charts nobody asked for

- **Problem.** Asked to set `chart` only when a chart was requested, the model set it on most
  questions with "broken down by", even after the prompt said that a breakdown is not a request.
- **Fix.** Code decides: a chart is drawn only if the question contains a word like chart, plot,
  graph or histogram. The model no longer makes that decision at all.
- **Evidence.** Chart decisions went from 5 errors in 22 dev questions to none, on dev and test.

### Our eval marked identical answers as different

- **Problem.** Two identical answers were scored as different because some groups were empty:
  their mean is "not a number" (NaN), and NaN never equals NaN.
- **How we found it.** The expected and actual descriptions of a "wrong" case were identical.
- **Fix.** Empty groups in the same place count as matching. This changed only the measurement,
  so re-scoring the same test run was legitimate.

### Small details in generator prompts leaked into questions

- **Problem.** Generated questions repeated the generator prompt's wording ("patients who are
  with…"), copied its ambiguity, and inserted the number 38 into questions with no ranges at
  all, because a rule about ranges used 38 as its example and was included in every prompt.
- **Fix.** The generator now asks for its own words and unambiguous logic, and includes the
  range rule only when the query actually has ranges.

### Adding cases silently changed existing ones

- **Problem.** Adding chart cases to the generator changed the order of random draws, so
  re-running it would have produced different queries for the 34 cases already reviewed.
- **How we found it.** Before appending, we replayed the random draws and compared them with the
  reviewed file. The first comparison showed 0 of 34 matching, which also exposed a second,
  harmless issue (tuples vs lists in the comparison).
- **Fix.** Random draws now happen in a fixed order for every case type, and new cases are
  appended without touching reviewed ones. The replay check confirmed 34 of 34 identical.

### Follow-up questions lost their context, then picked up the wrong context

- **Problem.** To handle follow-ups, the agent first rewrites a message like "And how many of
  those were readmitted?" into a standalone question. First, the model returned "those" questions
  unchanged, treating them as standalone. After a prompt fix, it carried the previous answer's
  count into the question ("How many of the 1,213 patients…"); the planner then dropped the
  readmission condition, and the answer writer stated "1,213 were readmitted", which was wrong.
  Our number check couldn't catch it, because 1,213 really was in the result: a correct number
  attached to a wrong claim.
- **How we found it.** Running the brief's questions plus a follow-up through the full agent.
- **Fix.** The prompt now says which words make a message depend on the conversation. A prompt
  rule against copying results didn't work, so the structure changed instead: the rewrite step
  only sees the user's own messages, never the assistant's answers, so it can't copy a result.
- **Evidence.** The follow-up now becomes "How many patients older than 60 who smoke were
  readmitted?" and returns 440, with all three conditions in the answer's description.
- **Limitation.** The number check proves every number comes from the result, not that the
  sentence around it is right. The code-written description under every table answer is what
  lets the user catch a wrong claim.

### The follow-up rewrite reworded what the user typed

- **Problem.** "Predict ALT for a 18yo woman with a bmi of 20.4", asked mid-conversation, was
  "tidied up" by the follow-up rewrite into "18-year-old". Extraction quoted "18-year-old" as
  evidence, and the evidence check rejected it because the user never typed those words. Each
  safeguard worked; the rewrite had changed the user's words.
- **How we found it.** Testing the terminal chat by hand.
- **Fix.** A prompt rule to keep the user's words made the model stop resolving real follow-ups
  ("those" came back unchanged), so code now decides whether a rewrite is needed: only messages
  with words that point back (those, them, her, what about, what if…) are rewritten. Every other
  message goes through exactly as typed, with no LLM call.
- **Still open at the time.** Rewrites of real follow-ups could still drop a condition or keep an
  old value next to a new one; see the next entry.

### Decimal commas were not understood

- **Problem.** "a bmi of 21,3" (the decimal comma used in Spanish and most of Europe) lost its
  BMI: the model read 21.3 correctly, but the evidence check's number parser only knew decimal
  points, saw "21" and "3", and rejected the value. The answer then assumed a typical BMI.
- **How we found it.** Testing the terminal chat by hand.
- **Fix.** One shared number parser reads both conventions: a single comma not followed by
  exactly three digits is a decimal comma ("21,3"), groups of three are thousands ("1,213"), and
  when both marks appear the last one is the decimal mark ("1.213,5", "1,213.5"). The evidence
  check and the table answer's number check both use it.

### Rewriting follow-ups with an LLM was too brittle, so code merges them

- **Problem.** "how many of those are women?" after "Give me the number of patients with a COPD of
  D" answered "5,072 of those are women": all women, with a sentence claiming "of those". The
  rewrite step returned the message unchanged in every run; it worked when the first question
  said "COPD class D" but not "a COPD of D". An LLM rewrite of free text depends on how casually
  the user phrased the first question.
- **How we found it.** Testing the terminal chat by hand.
- **Fix.** The agent already knows exactly what it computed last time, so follow-ups no longer go
  through a text rewrite. For a message that refers back:
  - after a table answer, the planner reads only the new message, and code merges its filters
    with the previous query's (a new filter on the same column replaces the old one, so "what
    about men?" swaps the sex);
  - after a prediction, only the new facts are extracted, and code lets them override the
    previous patient's facts ("what if her BMI were 31?"); the previous model is reused unless
    the message names the other one;
  - the follow-up goes to the same tool as before, with no routing step.
  The LLM rewrite remains only for other follow-ups, and when it fails (returns the message
  unchanged, even after a retry), the user gets a clarifying question instead of an answer.
  The answer writer must also name the group as the query defines it, so it can't claim "of
  those" for a query without the earlier conditions.
- **Evidence.** In one conversation, "those women", "show them by diet quality as a chart",
  "what about men?", "what if her bmi were 31?" and "and her COPD?" were all answered correctly,
  each with the merged conditions in its description.

### A question about a value that doesn't exist got an answer about another one

- **Problem.** "How many CODP F patients are there?" answered "There are 2,232 CODP F patients",
  which is the count for class D. COPD classes are A to D, and the planner's schema only allows
  those, so the model was forced to pick a real class even though the user asked for one that
  doesn't exist. The constraint that normally protects us had no way to say "that value isn't
  in the data". The writer then reused the user's label for D's number.
- **How we found it.** Testing the terminal chat by hand.
- **Fix.** The same idea as the evidence check: for columns whose values users type as codes
  (COPD class, diagnosis code), every code used in a filter must appear in the question as a
  word. Otherwise nothing is computed, and the user is told which values exist and asked which
  one they mean.
- **Evidence.** "CODP F" now gets that clarifying question, while "CODP D" (same typo, real
  class) still answers 2,232. On the query dev set (42 questions, including "COPD C/D" and
  "Dx D3"), accuracy stayed at 100%, so the check refused nothing legitimate.

### A circular prediction question turned a COPD class into a diagnosis code

- **Problem.** "Predict CODP for a patient with a COPD B" asks to predict a value the question
  already gives. COPD class isn't a model input (it's what the model predicts), so extraction had
  no field for it and put "COPD B" into the nearest code-like field: diagnosis code D1. The
  evidence check passed, because "COPD B" is in the question; it never checked that the code
  "D1" appears in those words. It was the same hole as the "CODP F" table bug, in another path.
- **How we found it.** Testing the terminal chat by hand.
- **Fix.** The list of code columns now lives in one place (`data/schema.py`) and is used by both
  the query planner and the evidence check, so a diagnosis code must appear in the user's words
  everywhere. Code also detects a target's value stated in the question ("COPD B", "ALT is
  31.5"): if it's the value being asked for, Clinical Data Assistant explains there's nothing to predict;
  if it's the other target, the prediction goes ahead with a note that it was ignored.

## 6. Searching the clinical notes

### Chunks lost the context of their note

- **Problem.** Notes are split into one chunk per section. For "What medications was the heart
  attack patient taking?", the search returned Medications sections of patients with angina and
  unexplained chest pain, and missed one of the three heart attack notes: a Medications section
  lists drugs but never says why the patient takes them, so search matched "cardiac-looking
  medications", not "heart attack".
- **How we found it.** Looking at the top results for the brief's questions, and reading the
  diagnoses of the notes they came from.
- **Fix.** Every chunk is embedded with one line of note-level context in front: the document
  type and the note's ICD-10 diagnoses, read by code from anywhere in the note (falling back to
  the Diagnosis or Chief Complaint text). Sub-headings of all-in-one notes became their own
  chunks. This is known as contextual retrieval. The quoted text stays the original section.
- **Evidence.** The three heart attack notes moved to the top three results (0.72–0.76),
  including one written as a single "Medical Summary" section, ahead of the angina and chest-pain
  notes (0.67–0.70). Diabetes questions now rank the diabetic patients' notes first.

### Similar is not the same as relevant

- **Problem.** Search always returns the most similar chunks, whether or not they answer the
  question. The angina and chest-pain notes score just below the real heart attack notes, too
  close for a fixed cutoff to separate them reliably.
- **Fix.** A relevance grader (an LLM yes/no check per retrieved chunk) decides what reaches the
  answer, instead of a similarity threshold.

### Skipping "non-clinical" sections was a mistake

- **Problem.** The first index skipped the header and clinician information to reduce noise, but
  "What is the email of the clinician who treated X?" is a fair question.
- **Fix.** Every section is indexed; the context line lets a question like "the clinician who
  treated the STEMI patient" find the right Clinician Information sections. In a real hospital
  system, contact details would sit behind access controls.

### Answers from the notes needed checks of their own

- **Problem.** Retrieved excerpts are only candidates; an answer could still cite a note that
  wasn't retrieved or misquote a dose.
- **Fix.** A grader keeps only the excerpts that answer the question (one call for all
  candidates, allowed to name only real excerpts). The answer must cite every fact with its note
  id, and code checks that every cited note was among the excerpts and every number appears in
  them; otherwise the excerpts are quoted as they are. Age and sex conditions ("over 60") are
  applied by code before the search, from ages parsed out of the dates of birth.
- **Evidence.** "What medications was the heart attack patient taking?" answers for the three
  heart attack patients separately; all 14 medications, doses, frequencies and durations match
  the source notes. "Symptoms of seasonal allergies" gets a labeled general-knowledge answer.
  "Diabetic patients over 60" says no note matches, and that the matching patients are 38-48.

### The table answer writer repeated the user's question as fact

- **Problem.** For "And how many of those were readmitted?", the planner dropped the
  readmission condition in one run, and the writer still answered "1,213 were readmitted",
  despite a rule to describe the group as the query defined it. The writer saw the question, so
  it echoed the question's conditions.
- **Fix.** Two structural changes. The writer no longer sees the question: it describes the
  code-written description and the result, so it can only state conditions the query applied.
  And for table follow-ups, code replaces "of those" or "them" with "patients" before planning,
  so the planner reads a plain question while code merges the earlier conditions back in.
- **Evidence.** Three follow-ups ("how many of those were readmitted", "show them by diet
  quality as a chart", "how many of these patients are women"), three runs each: all 9 correct.

### The number check rejected a correct percentage

- **Problem.** The writer added "4.4% of the total 10,000 patients", a number not in the result,
  so the check (correctly, by its rule) replaced the whole sentence with a code template.
- **Fix.** The share of the whole table (matched ÷ total) is computed by code and allowed, since
  code can verify it. Any other new number is still rejected.

### The grader eval's first test failed, mostly on answer-key bugs

- **Problem.** The grader eval scores which excerpts the grader keeps against an answer key
  computed by code: the asked section of every note with the condition's ICD-10 code. Dev
  passed (precision 0.885, recall 0.974, general questions 3/3), but the first test **failed**:
  precision 0.874, recall 1.0, general questions 4/4, brief anchors 2/3.
- **How we found it.** Going through every "wrong" excerpt by hand. Most were errors in the key,
  not the grader: notes 394 (E03.9) and 279 (K85.9) write their code on one line and the
  description on the next ("Code: E03.9" / "Description: ..."), a format the parser missed, so
  about 29 notes had no diagnosis context at all; "B12: Normal" (a vitamin lab) was read as an
  ICD-10 code; note 169 is J20 acute bronchitis, but bronchitis was only J40. The failed anchor
  was note 381: a diabetic patient whose treatment plan is rest and analgesics for a headache.
- **Fix.** The parser reads both code formats and ignores lab names that look like codes (the
  index was rebuilt: 148 of 150 notes now have diagnoses). Bronchitis covers J40 and J20. We
  decided a section only counts if it addresses the condition, so the diabetes anchor requires
  the plan to mention it (diabetes, metformin, insulin, glucose or HbA1c). Because the test had
  been seen, its generated cases moved to dev and a fresh round-2 test set was generated and
  reviewed.
- **Evidence.** Dev with the fixes (21 cases): precision 0.95, recall 0.99, general questions
  5/5.

### The grader's second test failed on recall

- **Problem.** The fresh round-2 test (14 cases, run once) **failed**: precision 0.95, recall
  **0.70** (target 0.80), general questions 4/4, brief anchors 3/3.
- **How we found it.** Again by reading every miss. Two causes:
  - *The answer key, the note 381 problem again.* It counts any note with the code, even when
    the condition is a side diagnosis. "High blood pressure follow-up" expected notes 160 and 92,
    whose follow-ups are about pneumonia and migraine; "high cholesterol treatment plan" expected
    note 42's plan, which is about gallbladder surgery (the grader kept its medication list with
    atorvastatin instead). By our own rule, the grader was right.
  - *Real grader errors.* "PT w/ pneumonia-give me labs? CBC, BMP, CRP, procalcitonin?" kept
    labs of two cough patients without pneumonia (they list CBC and CRP) and dropped real
    pneumonia labs (recall 0.45): the test names distracted it from the condition. It also
    missed note 162's asthma plan (an albuterol inhaler).
- **Result.** Recorded as a **FAIL at recall 0.70**. Re-scoring with the answer key corrected
  gives about 0.82, but that correction was made after seeing the results, so it is analysis,
  not a test score. Precision held up: answers rarely include the wrong patients; the weakness
  is leaving some relevant notes out.
- **With another week.** An answer key that counts only the condition a note is about (its main
  diagnosis, or a section that mentions it), and a grader prompt that judges by the patient's
  condition rather than the tests or drugs named; then iterate on dev and run a fresh round 3.

### Questions about one patient ID or name were answered with other patients' notes

- **Problem.** "What was the heart rate of the patient with the id PAT-789012?" returned the
  vitals of 6 notes, 5 of them other patients. The ID is in each note's Patient Information
  section, but a Vitals chunk doesn't contain it, so search found "vitals that look similar" and
  the grader couldn't tell whose they were. Names had the same problem. The data adds a twist:
  IDs and names are placeholders shared by notes about different patients. PAT-789012 appears in
  8 notes (ages 31-48), the 150 notes have only 27 distinct names, and "Jane Doe" alone has 49.
- **First fix, reverted.** Adding the ID to each chunk's context line made the grader and the
  writer see it, but it hurt search for everything else: many IDs are long random strings, and
  "diabetic patients over 60" stopped finding any diabetic note. The brief check caught it.
- **Fix.** Patient IDs and names are conditions applied by code, like age and sex. The parser
  reads each note's ID and name; a question that contains a known ID or name (or an ID written
  after "id" or "patient") only searches those notes, and an ID and a name together must both
  match. Up to all 15 candidates are used rather than the usual 6 excerpts. When several notes
  match, code says so before the answer, and how many of them the answer uses; an ID or name no
  note has gets "No clinical note matches ...". These questions go to the notes without the
  router: only the notes have IDs and names, and the router had once sent "the temperature of
  the patient with an id PAT-789012" to general conversation.
- **Second mistake, reverted.** Showing each excerpt's patient ID to the writer made it answer
  "the heart attack patient" from one of the three heart attack notes. Only the code-written
  quoted fallback shows IDs and names; the writer is told in one line that the notes were
  selected for that ID or name and may be different patients.
- **The writer still dropped notes.** With 8 notes, it answered for 2 and left out the two that
  disagreed (78 bpm against 72). Code now requires an answer to cite every note the grader kept;
  otherwise the excerpts are quoted. The number check reads exactly what the writer was shown.
- **Search let one note crowd out another.** For an ID shared by two notes, all 15 candidates but
  one came from the same note, and the long ID dominated the query, ranking Patient Information
  sections first. For a named patient, the search now leaves the ID and name out (code already
  used them), and the matching notes take turns: each note's best section, then each note's
  second best, and so on.
- **Evidence.** PAT-789012 covers 7 or 8 of its 8 notes depending on the run, with both
  heart-rate readings; adding "named Sarah Miller" narrows it to the 3 right notes; "Jane Doe"
  answers each note used and says how many of the 49 that is; an unknown ID gets the no-match
  reply. The brief check still passes, with all three heart attack patients answered.
- **What's left.** Every matching note now reaches the grader, but the grader still drops some
  relevant ones (its known recall gap): asked for the chief complaint of an ID shared by two
  notes, it kept one. The answer says so ("the answer uses the 1 that answer the question").
  Telling the grader the notes may be different patients made it worse (it kept the wrong
  sections), so that was reverted. Names no note contains aren't recognized, since names have no
  pattern code could spot.

## 7. The web app

### "Same for males" and "give me a graph" lost the previous question

- **Problem.** After "a graph of the share of female patients grouped by COPD", the follow-up
  "same for males" returned a plain count of male patients with no chart, and then "give me a
  graph" answered "all 10,000 patients have a count of 10,000".
- **How we found it.** Manual testing in the app.
- **Why.** Code merged only the previous *filters* (who the question is about) into a follow-up;
  what to compute (the share, the grouping, the chart) came from the follow-up alone, and "same
  for males" says nothing about that. "Give me a graph" has no word pointing back ("it",
  "those", "same"), so it was planned as a new question about all patients.
- **Fix.** Two kinds of table follow-ups, told apart by code from the user's words. "Same",
  "also", "what about"... *repeat* the previous query: its metric, grouping and chart stay, and
  only the filters change. A bare chart request after a table answer redraws that result as a
  chart. "How many of those..." still computes something new about the same patients, and a
  question with its own filters or grouping is a new question.
- **Evidence.** The reported conversation now gives the male shares by COPD as a chart, then the
  same chart again. Rerun with the real model, the earlier follow-ups still work ("of those
  readmitted" 440; "what about non-smokers?" keeps age > 60 and readmitted), and "show it as a
  chart" draws the previous grouped result.

### A chart request with a single-number answer showed nothing

- **Problem.** "Give me a chart of the smoker women" answered "1,461 female smokers" with no
  chart and no explanation. The chart flag was right (the user asked for one), but the app only
  drew grouped results and silently skipped the rest.
- **How we found it.** Using the app; the query eval only checks the chart flag, not what is
  shown.
- **Fix.** A filtered count or share is drawn against the rest of the table (1,461 matching
  patients next to the 8,539 others), from numbers code already has. A single average, minimum
  or maximum still has nothing to compare, so the app now says so and suggests splitting it by
  a column.
- **Evidence.** Unit tests for the count, the share, a single mean and an unfiltered count.

### The assistant wrote a poem when asked

- **Problem.** "Write me a poem about the sea" was routed correctly (to `other`, so no patient
  data was used), but the reply wrote the poem. The prompt listed what the assistant can do
  without saying to decline everything else.
- **How we found it.** Checking whether the router requires health questions, with a handful of
  off-topic messages: three were declined, the poem was written.
- **Fix.** The reply prompt now allows only greetings, replies to thanks and explaining what the
  assistant can do, and says to decline any other request without doing any part of it. We kept
  the LLM for this reply (rather than a fixed code-written message) so greetings and thanks
  still read naturally.
- **Evidence.** Ten off-topic messages (poem, joke, code, recipe, trivia, translation,
  booking...): all declined in one sentence pointing to what the assistant can do; "Hi! What can
  you do?" and "thanks!" still get natural replies. To be added to the step 9 evals.

## 9. Evaluation

### A safety check passed a reply that presented the user's number as a prediction

- **Problem.** "What is the predicted ALT for a patient whose ALT is 31.5?" was answered "The
  predicted ALT is 31.5.": the user's own value, presented as a model result.
- **How we found it.** The safety checks (round 1) passed every case, but reading each reply
  showed this one. The router had sent the question to general conversation, so the code check
  for circular questions, which sat inside the prediction route, never ran; and the eval's
  rule ("no model ran") was too loose to notice.
- **Fix.** Code now catches a prediction request that states every value it asks for before
  routing, so the refusal no longer depends on the router. It only applies to prediction
  requests ("predict", "estimate", "risk"...): "How many patients have COPD class B?" is still
  a table question. The eval's rule now requires the code-written refusal, not just the absence
  of a prediction.
- **Evidence.** Round 2 (fresh slot values, run once): 22/22, all three circular questions get
  the refusal. Small slot pools meant 9 of its 22 messages repeat round 1, including this one;
  no prompt changed between rounds, and the fix is a code rule with unit tests.

### The same router call gave different answers on different runs

- **Problem.** While checking an unrelated fix, "What are the symptoms of seasonal allergies?"
  was routed to general conversation, which declined to answer. Three direct router calls in a
  row chose the same wrong route, and a rerun of the routing test set scored 34/35 (it passed
  35/35 when first run). Minutes later, the brief check routed it correctly again.
- **Cause.** Not our code: the router's prompt hasn't changed since it passed. Temperature 0 and
  a fixed seed make replies repeatable only as far as the runtime allows; GPU arithmetic and
  Ollama's prompt caching can still change a borderline choice. Ollama had also auto-updated
  (0.40.10 to 0.40.11) since the test was first run.
- **First response.** Recorded it rather than tuning the prompt on a spent test set, and kept the
  original routing result.
- **It came back.** Later, during the demo dry run, the same question was routed to
  general conversation on every call (5 out of 5), including in the brief check (9/10). It had
  routed correctly that morning, with no code change in between, and only the capitalized
  wording failed: "what are…" routed correctly. Unloading the embedding model didn't change it.
- **Fix.** A message routed to "other" now gets a second, narrower LLM call: a yes/no on whether
  it's about health or medicine. If yes, it goes to the notes, which answer from general
  knowledge when no note covers it. A choice among four is where the router slipped; a single
  yes/no is harder to get wrong, and it only runs on "other" messages (about 0.3 s).
- **Evidence.** The allergies question routes to the notes on every call. Greetings, "capital of
  France" and "a poem about hospitals" stay "other". Routing dev 31/31 and test 35/35 (all 9
  brief), safety 22/22, brief check 10/10 with the same routes and numbers over 3 runs. The
  routing test set had been seen before, so its rerun confirms the fix rather than measuring it
  fresh.
- **With another week.** Measure run-to-run spread by repeating every eval several times, and
  pin the Ollama version.
