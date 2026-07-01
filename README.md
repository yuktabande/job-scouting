# Intelligent Candidate Discovery & Ranking System

> **Sandbox (Streamlit):**  
> [_Add your deployed Streamlit link here_](https://rankpilot.streamlit.app/)

---

## 🚀 Reproduce Submission

Run the entire ranking pipeline with a single command:

```bash
python rank.py \
  --candidates ./data/candidates.jsonl \
  --jd ./data/job_description.docx \
  --out ./submission.csv
```

The command generates `submission.csv` in the required hackathon format.

---

# Overview

This project implements an intelligent candidate ranking system for the Redrob AI Intelligent Candidate Discovery & Ranking Challenge.

Rather than relying on simple keyword matching, the system combines structured lexical retrieval with semantic reranking to identify candidates whose overall experience best matches the intent of a job description.

The pipeline is fully CPU-compatible, deterministic, reproducible, and runs completely offline.

---

# Architecture

```
                 Job Description
                        │
                        ▼
          Structured Resume Parsing
                        │
        ┌───────────────┼───────────────┐
        ▼               ▼               ▼
 Verified Experience   Summary        Skills
        │               │               │
        └────── TF-IDF Similarity ──────┘
                    Weighted Score
                        │
                Top-300 Retrieval
                        │
                        ▼
        CrossEncoder Semantic Reranking
                        │
                        ▼
            Final Hybrid Ranking Score
                        │
                        ▼
        Candidate-specific Reasoning
                        │
                        ▼
             submission.csv
```

---

# Methodology

The ranking pipeline consists of two stages.

## Stage 1 — Structured TF-IDF Retrieval

Each candidate profile is decomposed into three independent representations:

- Verified Experience
- Professional Summary
- Skills

Separate TF-IDF vectorizers are built for each section.

Similarity scores are computed independently and combined using weighted aggregation:

| Section | Weight |
|---------|--------|
| Verified Experience | 70% |
| Summary | 20% |
| Skills | 10% |

This stage retrieves the Top-300 most relevant candidates from the complete candidate pool.

---

## Stage 2 — Semantic Reranking

The Top-300 candidates are reranked using the CrossEncoder:

```
cross-encoder/ms-marco-MiniLM-L6-v2
```

Unlike bi-encoder embeddings, the CrossEncoder jointly evaluates the Job Description and candidate profile, providing significantly stronger semantic matching.

The final score is computed as:

```
Final Score =
0.80 × TF-IDF Score +
0.20 × CrossEncoder Score
```

This hybrid approach preserves strong lexical precision while improving semantic understanding.

---

# Candidate Reasoning

For every ranked candidate the system generates an explanation containing:

- Current role
- Years of experience
- Company
- Top technical skills
- Recruiter signals
- Availability
- Honest caveats (notice period, relocation, specialization)

Reasoning is generated directly from structured profile data without using an LLM, ensuring deterministic and hallucination-free explanations.

Example:

> Senior AI Engineer with 7.8 years building production search and ranking systems. Currently at Netflix. Core skills include Elasticsearch, Qdrant, Embeddings. Open to work. 45-day notice. 0.76 recruiter response rate. Relocation preference may require discussion.

---

# Repository Structure

```
.
├── app.py                  # Streamlit demo
├── pipeline.py             # Ranking pipeline
├── rank.py                 # CLI entry point
├── requirements.txt
├── README.md
├── submission_metadata.yaml
│
├── data
│   ├── candidates.jsonl
│   └── job_description.docx
│
└── submission.csv
```

---

# Installation

Clone the repository:

```bash
git clone <repository-url>

cd <repository-name>
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it:

### macOS / Linux

```bash
source venv/bin/activate
```

### Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Ranker

Execute:

```bash
python rank.py \
  --candidates ./data/candidates.jsonl \
  --jd ./data/job_description.docx \
  --out ./submission.csv
```

The generated file will contain:

```
candidate_id
rank
score
reasoning
```

---

# Streamlit Demo

Launch locally:

```bash
streamlit run app.py
```

The demo allows users to:

- Upload a candidate dataset (sample)
- Upload a Job Description
- Execute the ranking pipeline
- Download the ranked CSV

The Streamlit demo is intended for small datasets (≤100 candidates) as required by the hackathon.

---

# Dependencies

Major libraries used:

- pandas
- scikit-learn
- sentence-transformers
- python-docx
- tqdm
- psutil
- streamlit

---

# Compute Requirements

- CPU only
- No GPU required
- No external APIs
- Fully offline inference
- Approximately 30–40 seconds on 100,000 candidates (Apple Silicon CPU)

---

# Design Decisions

- Structured resume decomposition instead of a single merged document.
- Hybrid lexical + semantic retrieval.
- Candidate-specific deterministic reasoning.
- CPU-friendly architecture.
- No external services or online inference.
- Fully reproducible from a single command.

---

# Future Improvements

Potential extensions include:

- Dynamic weighting based on job requirements
- Learning-to-Rank (LTR)
- Recruiter feedback integration
- Behavioral signal calibration
- Automatic red-flag detection
- Adaptive weighting for different job domains

---

# License

Created for the **Redrob AI Intelligent Candidate Discovery & Ranking Challenge**.
