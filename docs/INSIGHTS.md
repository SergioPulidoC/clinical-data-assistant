# Data insights

What the patient table says, and what it means for Data Doctor. All numbers come from
[`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb), which reproduces every figure and table here.

## TL;DR

| Finding | Evidence | What we do about it |
|---|---|---|
| **ALT is BMI plus noise** | r = 0.9998; BMI-only linear regression R² = 0.9996; without BMI R² < 0 | Final ALT model is a linear regression on BMI. The assistant flags BMI as the key input. |
| **COPD can't be predicted from this table** | No feature's mutual information clears the noise floor; AUC ≈ 0.50 for every class; no model beats random guessing | The COPD model is evaluated honestly against baselines and returns probabilities. The assistant says the prediction reflects base rates. |
| **Readmission has real risk factors** | Smokers 33% vs 23%; ages 65–89 30% vs 23% for 18–34; high income 30% vs 25% | Material for the risk-factor and intervention insights. |
| **Features are almost independent of each other** | \|r\| ≤ 0.03 for every pair not involving readmission | No multicollinearity, and no hidden structure. A sign of synthetic data. |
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

![Readmission rate by risk factor](images/readmission_risk_factors.png)

26% of patients are readmitted. With 95% confidence intervals:

- **Smoking** is the clearest risk factor: 33.3% of smokers are readmitted vs 23.2% of non-smokers.
  *Possible intervention:* smoking-cessation support as part of discharge planning.
- **Age**: the rate climbs from 23.4% (18–34) to 29.5% (65–89). *Possible intervention:*
  prioritize older patients for post-discharge follow-up calls or visits.
- **High income** is associated with a *higher* rate (30.1% vs ~25%). It's counter-intuitive and
  worth investigating (access to care? recording practices?) before acting on it.
- Diet, exercise, sex and urban/rural residence show no meaningful difference.
- Even combined, the features predict readmission only weakly (AUC 0.56). They can help target
  programs at groups, not make decisions about individual patients.

These are associations in observational data, not causal effects.
