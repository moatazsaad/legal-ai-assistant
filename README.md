<h1 align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="Legal AI Assistant: retrieval-augmented question answering over contract clauses. Example: 'Which law governs this agreement?' retrieves two governing-law provisions and one severability provision, and the answer is written only from them. Recall@3 0.95 and MRR@5 0.925 on 20 labeled questions.">
</h1>

<p align="center"><a href="https://github.com/moatazsaad/legal-ai-assistant/actions/workflows/tests.yml"><img src="https://github.com/moatazsaad/legal-ai-assistant/actions/workflows/tests.yml/badge.svg" alt="tests"></a></p>

A retrieval-augmented generation (RAG) system that answers plain-English questions about contract clauses. It shows the clauses it used and is measured with standard retrieval metrics. It's deployed with Docker on AWS EC2 and Google Kubernetes Engine.

## Why retrieval first

Contracts are long and full of boilerplate, and a language model asked about one directly will paraphrase confidently whether or not the clause exists. Here the model only ever sees the **top 3 provisions retrieved for the question**. It's instructed to answer from them or reply *"The context is insufficient."* Users see those provisions next to the answer, so they can check it.

## How it works

```mermaid
flowchart LR
    Q[Question] --> E[Embed<br/>all-MiniLM-L6-v2]
    E --> S[Cosine similarity vs<br/>pre-embedded provisions]
    Q --> K[Section keyword match<br/>e.g. 'jurisdiction' → governing law]
    S --> R[Score = similarity<br/>+ 0.10 if section matches]
    K --> R
    R --> T[Top 3 provisions]
    T --> P[Prompt: answer only<br/>from these provisions]
    P --> L[Small open model<br/>Flan-T5 / Qwen2.5-0.5B]
    L --> A[Answer + supporting clauses]
```

- **Data:** contract provisions labeled by clause type, from the LEDGAR legal dataset, prepared as [`Moataz88Saad/ledgar_qa_retrieval`](https://huggingface.co/datasets/Moataz88Saad/ledgar_qa_retrieval) on Hugging Face with embeddings precomputed.
- **Retrieval:** normalized sentence embeddings, so cosine similarity is a dot product. A small, explicit boost (+0.10) applies when the question names a clause type, for example "court" or "jurisdiction" for governing law.
- **Generation:** small open models that run on CPU. The web API uses Flan-T5-small, and the Streamlit app uses Qwen2.5-0.5B-Instruct.
- **Serving:** FastAPI (HTML form + `/ask`), a Streamlit UI, a Docker image, and Kubernetes `Deployment` + `LoadBalancer` service manifests.

## Evaluation

20 hand-written questions, each labeled with the clause type that answers it, spread across 9 clause types. A question counts as a hit when a provision of the expected type is retrieved.

| Metric | Score | Meaning |
|---|:-:|---|
| **Recall@3** | **0.95** | For 19 of 20 questions, a correct clause is in the top 3 |
| **MRR@5** | **0.925** | The first correct clause is usually ranked #1 |

**The one miss:** *"Does the company indemnify parties for tax penalties?"* is labeled with the `general` clause type, but all top results are `taxes` clauses. That's arguably a labeling question rather than a retrieval error. Either way it's counted as a miss.

**Second-weakest:** *"What legal authority resolves disputes?"* puts a `general` clause first and governing law second (reciprocal rank 0.5).

Both numbers were reproduced in a fresh Python 3.13 environment with the pinned `requirements.txt` (Dec 2026). Keep `transformers==4.54.0`: version 5 removed the `text2text-generation` pipeline this app uses.

**What these numbers don't show:**
- 20 questions is small. One more miss moves Recall@3 by 0.05.
- The section keywords and the questions were both written for this project, so the boost may fit this set better than new questions.
- **Answer quality isn't scored yet.** The eval data includes reference answers (`expected_answer`), but only retrieval is measured.

```bash
python -m evaluation.eval_recall
python -m evaluation.eval_mrr
```

## Run it

Python 3.13.

```bash
git clone https://github.com/moatazsaad/legal-ai-assistant.git
cd legal-ai-assistant
python -m venv venv && venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

uvicorn app.fastapi_app:app --port 8000             # web form at http://127.0.0.1:8000
streamlit run streamlit_app.py                      # UI at http://localhost:8501
```

With Docker:

```bash
docker build -t legal-ai-assistant .
docker run -p 8000:8000 legal-ai-assistant
```

Kubernetes: `kubectl apply -f deployment.yaml -f service.yaml` (image `moatazosama/legal-ai-assistant:latest`).

## Tests

```bash
pip install -r requirements-dev.txt     # numpy, pandas, pytest only
pytest -q
```

14 unit tests cover the retrieval logic: clause-type keyword detection, cosine scoring, the +0.10 boost changing the ranking, top-k, prompt construction (every provision plus the "insufficient context" fallback), and input validation. A fake embedder replaces the model, so tests run in seconds with no downloads. CI also checks that `requirements.txt` can actually be installed together.

## Next steps

1. Score the generated answers against the reference answers (faithfulness + correctness), not just retrieval.
2. Grow the eval set to 100+ questions, with a held-out split the keywords were never tuned on.
3. Compare the keyword boost on and off, so its value is measured rather than assumed.
4. Add an end-to-end test that runs the real models on a few questions (slow, so as a separate job).

## Project files

| Path | Purpose |
|---|---|
| `app/legal_assistant.py` | Embedding, scoring, retrieval, prompt, generation |
| `app/fastapi_app.py` | Web form + `/ask` endpoint |
| `streamlit_app.py` | Streamlit UI |
| `evaluation/` | Labeled questions, Recall@K, MRR@K |
| `tests/` | Unit tests for retrieval and prompt building |
| `Dockerfile`, `deployment.yaml`, `service.yaml` | Container + Kubernetes |

**Stack:** Python · sentence-transformers · Hugging Face Transformers · pandas · FastAPI · Streamlit · Docker · Kubernetes (GKE) · AWS EC2 · MIT License
