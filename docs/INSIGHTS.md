# Data insights

What the two data sources say, and what it means for Data Doctor. All numbers come from
[`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) (the patient table) and
[`notebooks/02_documents_eda.ipynb`](../notebooks/02_documents_eda.ipynb) (the clinical notes),
which reproduce every figure and table here.

## TL;DR

| Finding | Evidence | What we do about it |
|---|---|---|
| **ALT is BMI plus noise** | r = 0.9998; BMI-only linear regression R² = 0.9996; without BMI R² < 0 | Final ALT model is a linear regression on BMI. The assistant flags BMI as the key input. |
| **COPD can't be predicted from this table** | No feature's mutual information clears the noise floor; AUC ≈ 0.50 for every class; no model beats random guessing | The COPD model is evaluated honestly against baselines and returns probabilities. The assistant says the prediction reflects base rates. |
| **Readmission has real risk factors** | Smokers 33% vs 23%; ages 65–89 30% vs 23% for 18–34; high income 30% vs 25% | Material for the risk-factor and intervention insights. |
| **Features are almost independent of each other** | All correlations ≤ 0.03 for pairs not involving readmission | No multicollinearity, and no hidden structure. A sign of synthetic data. |
| **`"None"` is a real category** | 2,012 exercise and 1,040 education values | The loader keeps it. pandas' default parsing would silently turn them into missing values. |

## The dataset

10,000 patients, 16 features and 2 targets, with no missing values and no impossible values. The
numeric features look like clean synthetic draws (uniform age 18–89, bell-shaped BMI and glucose,
uniform albumin/globulin ratio).

![Numeric feature distributions](images/eda_numeric_distributions.png)

One trap: `exercise_frequency` and `education_level` both have a category literally named `"None"`
(no exercise, no formal education). pandas treats the string `"None"` as missing by default, which
would erase 3,052 real values and bias any model toward the other categories. The loader reads the
CSV with `keep_default_na=False` and validates every column against an explicit schema.

## How we measured feature relevance

Four techniques, from quick screening to conclusive evidence:

1. **Correlation** measures linear association. Fast, but blind to non-linear relationships.
2. **Mutual information (MI)** measures any kind of dependence. Because MI estimates are never
   exactly zero, we compare them against a **noise floor**: the highest MI any feature reaches when
   the target is randomly shuffled. A score below the floor is indistinguishable from noise.
3. **SHAP values** explain a trained model: each prediction is split into one contribution per
   feature. We give a gradient-boosting model *all* the features and look at which ones it uses.
4. **Ablation** retrains the model with different feature sets (all, one, all but one) under
   5-fold cross-validation. This is the evidence the modeling decisions rest on.

## ALT: it's BMI

![ALT vs BMI](images/alt_vs_bmi.png)

- BMI's correlation with ALT is 0.9998, and its MI is ~3.9 nats. Every other feature is at noise level.
- In the gradient-boosting model, **99.4%** of the total SHAP contribution goes to BMI.
- Ablation: 5-fold CV over two models × three feature sets. Within a column only the features
  change, within a row only the model changes, so each comparison changes one thing at a time.
  Baseline (predict the mean): R² = -0.0002, RMSE = 4.90.

| Features | Linear: R² (RMSE) | Gradient boosting: R² (RMSE) |
|---|---|---|
| All features | 0.9996 (0.102) | 0.9991 (0.148) |
| **BMI only** | **0.9996 (0.102)** | 0.9991 (0.146) |
| All but BMI | -0.0018 (4.90) | -0.0340 (4.98) |

With either model, BMI alone matches all features and dropping BMI falls to the baseline, so the
conclusion doesn't depend on the model. Linear also beats gradient boosting when BMI is available:
the true relationship is a straight line, which tree models can only approximate in small steps.

The fitted line is `ALT = 0.9999 · BMI + 0.0023`, with a residual standard deviation of 0.10.

**Decision.** The final ALT model is a linear regression on BMI. It's a learned model (fitted on
training data), it's the simplest one that matches the best performance, and it's trivially explainable.

**Caveat.** In real medicine, ALT is a liver enzyme and is not determined by BMI. This relationship
is an artifact of how the data was generated, or target leakage. With real data, we'd raise it with
the data owners before trusting any model. For the assistant, it means a question that doesn't give
BMI can only get the population average as its ALT prediction.

![ALT SHAP values](images/alt_shap_beeswarm.png)

## COPD: no signal

![COPD mutual information vs noise floor](images/copd_mutual_information.png)

The four COPD classes are imbalanced (A 38%, B 32%, D 22%, C 7.5%), so we use macro-F1 (which
weights every class equally) and one-vs-rest AUC rather than accuracy.

| Model (5-fold CV) | Macro-F1 | Accuracy | AUC (OvR) |
|---|---|---|---|
| Majority class (baseline) | 0.139 | 0.384 | 0.500 |
| **Stratified random (baseline)** | **0.251** | 0.304 | 0.501 |
| Logistic regression, balanced | 0.215 | 0.224 | 0.490 |
| Gradient boosting | 0.180 | 0.369 | 0.504 |
| Gradient boosting, balanced | 0.229 | 0.245 | 0.502 |

No model beats guessing at random in proportion to the class frequencies, and every AUC sits at
0.5. SHAP contributions are tiny and spread across many features: the model is fitting noise.
Whether A–D is an ordered scale doesn't matter when there's no signal to order.

**Decision.** We still deliver a COPD model, as the brief requires. It's evaluated against both
baselines and returns **class probabilities**, which will sit close to the class frequencies. The
assistant says so in its answers. Stating that this data can't predict COPD, and which data would
(spirometry, smoking pack-years, symptoms), is more useful to a clinician than a confident-looking
model that is guessing.

## Readmission: the actionable insights

**Why we looked at readmission.** The brief asks us to point out risk factors and possible
interventions. For the two outcomes we were asked to predict, there is nothing useful to report:
COPD isn't linked to anything in the data, and ALT simply mirrors BMI. So we asked a different
question: is *any* outcome in this table linked to patient characteristics? Readmission (a patient
coming back to hospital after being discharged) is the only one, and it's something hospitals
actively work to reduce. Looking at it was our choice, not a request in the brief.

![Readmission rate by risk factor](images/readmission_risk_factors.png)

About 1 in 4 patients (26%) were readmitted. The small bars on each column show the range the true
rate most likely falls in (95% confidence).

- **Smokers come back more often:** 1 in 3 (33%) vs fewer than 1 in 4 (23%) of non-smokers.
  Helping smokers quit as part of discharge planning is an intervention worth testing.
- **Older patients come back more often:** 30% for ages 65–89 vs 23% for ages 18–34. Follow-up
  calls or visits after discharge could focus on them.
- **Higher-income patients come back more often** (30% vs 25%). That's unexpected and worth
  investigating before acting on it.
- Diet, exercise, sex and living in a city or not make no real difference.
- These factors point to *groups* worth focusing on. They're not strong enough to predict whether a
  specific patient will be readmitted (a model using all of them scores an AUC of 0.56, where 0.5
  is a coin flip).

These are associations, not proof of cause: smoking, for example, may go together with other
things that also lead to readmission.


## Clinical notes

The second source is a folder of 1,050 Markdown clinical notes (discharge summaries, lab reports,
consultations, referrals…). The analysis uses the same loading and parsing code the assistant
uses, so it describes exactly what gets searched.

### Only 150 notes are unique

![Duplicate notes](images/notes_duplicates.png)

Each file's text was reduced to a fingerprint (a SHA-256 hash). The 1,050 files have only 150
distinct fingerprints, and every one appears **exactly 7 times**, under file names scattered
through the folder (note 1's copies are files 1, 80, 285, 497, 599, 822 and 885, byte-for-byte
identical). Without removing duplicates, a search would return the same note up to 7 times and
every count would be inflated 7×, so only the 150 distinct notes are indexed.

### The notes share one structure

![Note types and sections](images/notes_structure.png)

Almost every note has the same named sections (Patient Information, Chief Complaint, Diagnosis,
Medications, Treatment Plan…); a few write them as inline bold labels instead of headers. Notes are
therefore split **by section**: each piece is a meaningful unit, such as one patient's medications,
and answers can cite exactly where a fact came from. Metadata (document type, sex, date of birth,
document date and the resulting age) is read by code from the text, with no LLM involved.

### They describe different patients from the table

![Who the notes are about](images/notes_population.png)

| | Patient table | Clinical notes |
|---|---|---|
| Patients | 10,000 | 150 notes |
| Sex | about 50% women | 149 of 150 women |
| Age | 18–89 | 31–58 |
| Names | none (IDs only) | 27 names for 150 notes, mostly placeholders (Jane Doe ×49) |

The notes look generated from templates and can't be linked to the table; the brief's instructions
confirm the two sources hold different patients. Data Doctor treats them as separate sources and
never joins them.

### What the notes can answer from the brief

![Coverage of the brief's questions](images/notes_brief_coverage.png)

- **"What medications was the heart attack patient taking?"** Three notes mention a heart attack
  (also written "myocardial infarction" or "STEMI"), so "the" patient is ambiguous; the answer
  cites each matching note separately.
- **"What are the symptoms of seasonal allergies?"** 60 notes mention seasonal allergies, but always
  as past history (51 in the Past Medical History section, the rest in combined history sections or
  as "has a history of seasonal allergies"), never as the condition being treated. No note describes
  its symptoms, so the honest answer comes from general medical knowledge, clearly labeled.
- **"Summarize the treatment plan for diabetic patients over 60."** 8 notes mention diabetes, and
  those patients are 36–48 years old. No one matches "over 60", and the correct answer says so
  instead of summarizing younger patients' plans. The age filter is applied by code.

### Why search by meaning

Notes describe one condition in different words. An embedding model scores "heart attack" at 0.88
similarity to "myocardial infarction" and 0.84 to "STEMI", against 0.44–0.65 for unrelated
conditions, although the phrases share no words. Keyword search would miss those notes; embedding
search finds them.
