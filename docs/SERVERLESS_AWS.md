# Serverless AWS design

How Clinical Data Assistant would run on AWS. This is a design, not a deployment: the POC runs locally, but it
was built so that each local part can be swapped for a managed service without changing the
agent. The reasons behind the local choices are in [DESIGN_CHOICES.md](DESIGN_CHOICES.md).

## What changes and what doesn't

The agent's logic stays exactly as it is: the code checks, the router, the query planner, the
grader, the answer checks and the source labels. What changes is what sits behind each interface.

| Interface (in the code) | Local POC | AWS |
|---|---|---|
| `LLMClient` (`llm/base.py`) | Ollama, qwen3:14b | **Amazon Bedrock** (Converse API) |
| `Embedder` (`llm/base.py`) | Ollama, qwen3-embedding:0.6b | **Bedrock** embedding model (e.g. Amazon Titan Text Embeddings V2) |
| `VectorIndex` (`documents/index.py`) | NumPy matrix in memory | **Bedrock Knowledge Bases** on **OpenSearch Serverless** |
| `ModelStore` (`models/store.py`) | `models.pkl` on disk | **SageMaker Model Registry**, artifacts in **S3** |
| Patient table (`data/`) | CSV loaded into pandas | Parquet in **S3** |
| `ChatSession` (`agent/session.py`) | In memory, per browser tab | **DynamoDB**, one item per conversation |
| Interface (`app/`) | Streamlit on the laptop | Streamlit on **ECS Fargate** behind **API Gateway + Lambda** |

## Architecture

Each box is a job from the POC, with the AWS service that does it.

```mermaid
flowchart LR
    U([Clinician]) --> COG[Sign-in<br/>Cognito]
    COG --> UI[Chat interface<br/>Streamlit on ECS Fargate]
    UI --> APIG[Web API<br/>API Gateway]
    APIG --> AG[Agent: routing, tools<br/>and answer checks<br/>Lambda]
    AG <--> DDB[(Conversation memory<br/>DynamoDB)]
    AG -->|routing, planning, grading,<br/>writing, short replies| BR[LLM<br/>Bedrock]
    AG --> KB[Notes search<br/>Bedrock Knowledge Base]
    AG --> SM[ALT and COPD models<br/>SageMaker Serverless Inference]
    AG --> S3T[(Patient table<br/>S3)]
    KB --> OS[(Note vectors<br/>OpenSearch Serverless)]
    S3N[(Clinical notes<br/>S3)] -->|new notes get indexed| KB
    TR[Retraining<br/>SageMaker Pipelines] --> REG[Model versions<br/>SageMaker Model Registry]
    REG -->|approved version| SM
```

## Each part

### The agent: one Lambda function

The agent runs as a Python Lambda behind API Gateway, with the same code as the POC. It keeps the
flow in code (routing, checks, fallbacks), so I would **not** move it to Bedrock Agents: there, the
LLM decides which tools to call and in what order, which is the free tool-calling loop the POC
deliberately avoids ([DESIGN_CHOICES.md, section 1](DESIGN_CHOICES.md#1-a-code-controlled-flow-instead-of-a-free-tool-calling-agent)).

Lambda is stateless, so the conversation (the previous query or patient that follow-ups merge
into) moves from memory to DynamoDB, keyed by conversation ID. One question makes up to four LLM
calls, so the function needs a timeout of about a minute, and the reply would stream back to the
interface rather than wait behind API Gateway's default response timeout.

### The LLM: Amazon Bedrock

`BedrockClient` implements `LLMClient` with the Converse API. Each LLM decision still returns JSON
that matches a schema: the schema is passed as a tool the model is required to call, and code
validates the result as it does today. A hosted model (for example Claude on Bedrock) would be
stronger than qwen3:14b, but the switch is only made after the evals in this repo pass with it:
routing, extraction, table queries, the grader, follow-ups and safety.

Bedrock doesn't use prompts or answers to train models, and it is HIPAA eligible.

### The notes: Bedrock Knowledge Bases

- **Storage and indexing.** Notes live in S3. A Knowledge Base on OpenSearch Serverless indexes
  them; uploading a note triggers a sync of only the changed files.
- **Chunking stays ours.** Section chunking and the context line (note type and diagnoses) run
  as a custom transformation Lambda during ingestion, so the chunks match the POC's.
- **Filters stay in code.** Each note's age, sex, patient ID and name are stored as metadata, and
  the agent passes them as metadata filters on retrieval, instead of the in-memory mask.
- **Retrieve, not RetrieveAndGenerate.** The agent calls the `Retrieve` API to get the candidates
  and then runs its own grader, citation check and number check. Letting the Knowledge Base write
  the answer would skip those checks.
- **Duplicates.** Deduplication by content hash happens before upload, so the 7 copies of each
  note are stored once.

Changing the embedding model means re-embedding every note and re-running the grader eval, since
the similarity scores change.

### The prediction models: SageMaker

- **Training.** A SageMaker Pipeline runs the same training code (`models/train.py`): load the
  data from S3, train ALT and COPD, evaluate on the held-out split against the baselines.
- **Promotion.** Each run registers a new version in the SageMaker Model Registry. It's approved
  only if it's at least as good as the current version on the same held-out data; the endpoint
  then switches to it.
- **Serving.** A SageMaker Serverless Inference endpoint, which costs nothing when idle. The
  models are tiny (one linear regression and one logistic regression), so loading them inside the
  agent Lambda would also work and saves a network call; the endpoint is worth it once models are
  shared by several applications or retrained often.

The reference values for filling in missing inputs (medians, most common values, training
ranges) are saved with each model version, so a prediction always uses the values of the model
that made it.

### The patient table: S3, then Athena

At 10,000 rows (about 1 MB), the table is read from S3 into pandas when the Lambda starts and
queried exactly as today. When it grows past what fits comfortably in a Lambda's memory, the
query engine would translate the same validated query spec into SQL for **Athena**. The planner
LLM never writes SQL: it still fills the query spec, and code builds the query.

### The interface

Streamlit needs a long-running server, so it runs on ECS Fargate rather than Lambda, and calls
the agent through API Gateway. A production front end would more likely be a static web app
(S3 + CloudFront); since the agent sits behind an API, either works.

## Security for patient data

Patient data and clinical notes are protected health information (PHI).

- **Compliance.** Only HIPAA-eligible services (all of the above are), under a Business Associate
  Agreement with AWS.
- **Encryption.** KMS keys for S3, DynamoDB, OpenSearch Serverless and SageMaker; TLS everywhere.
- **Network.** Lambda, SageMaker and OpenSearch inside a private VPC, reaching S3, Bedrock and
  DynamoDB through VPC endpoints, so traffic never crosses the public internet.
- **Access.** Cognito for users; least-privilege IAM roles per function (the agent can read the
  notes but not write them). No API keys exist: services authenticate with IAM roles.
- **Audit.** CloudTrail for every access to data and models; CloudWatch logs with PHI redacted.
- **Guardrails.** Bedrock Guardrails as an extra filter on questions and answers (off-topic
  requests, personal data in replies). It adds to the code checks; it doesn't replace them.
- **Per-patient access.** In a real hospital, a clinician should only see notes for their own
  patients. That would be one more metadata filter on retrieval, applied by code from the user's
  identity.

## Monitoring and evaluation

- **Offline.** The evals in this repo run in CI on every change to a prompt, a model or the
  agent, against Bedrock instead of Ollama.
- **Online.** CloudWatch metrics on how often each check rejects an answer (a citation, a
  number, the evidence check): a rising rate is an early warning that a model or prompt change
  went wrong. Users can rate answers, and a sample is reviewed by a person every week.
- **Tracing.** X-Ray traces each question through its LLM calls, search and prediction, so a slow
  or wrong answer can be followed step by step.

## Cost

Everything above scales to zero except OpenSearch Serverless and the Fargate task: Lambda,
Bedrock, SageMaker Serverless Inference, DynamoDB and Athena charge per request. For a POC or
pilot, OpenSearch Serverless's minimum capacity is the main fixed cost; with only 150 notes, a
cheaper vector store (Aurora PostgreSQL with pgvector, or S3 Vectors) would serve as well.
