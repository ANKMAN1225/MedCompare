# Phase 6: US Evaluation

Phase 6 measures retrieval quality separately from answer faithfulness. It is intentionally US-only: the retrieval benchmark reads only `region: "US"` chunks, and the hand-labelled cases must cite IDs from `data/processed/us/chunks.jsonl`.

## Retrieval benchmark

Copy `data/evaluation/us/retrieval_cases.template.jsonl` to
`data/evaluation/us/retrieval_cases.jsonl`, then label a representative set of
questions. Each JSONL row has this shape:

```json
{
  "case_id": "us-liver-warning-001",
  "query": "What liver warnings apply to acetaminophen?",
  "relevant_chunk_ids": ["a-real-chunk-id", "another-relevant-chunk-id"],
  "filter_metadata": {"brand_name": "Exact label product name"},
  "notes": "Why these chunks are relevant."
}
```

Replace the placeholder row before evaluation. The completed annotation file is
intentionally git-ignored so it can evolve with your local corpus. Use questions
spanning warnings, contraindications, adverse reactions, indications, dosage, and
interactions. Label all chunks needed to answer the question, not merely the first
acceptable result. Keep the cases independent of the embedding model being
benchmarked.

### Product scoped retrieval

Each current case includes `filter_metadata` with the exact label `brand_name`.
The evaluator applies that filter before ranking chunks. This matches the intended
application flow, where a user drug name is resolved first and retrieval is then
limited to that drug label. Without this step, identical or near identical text
from another product can outrank the correct product chunk and be scored as a
false miss. Add all chunks that genuinely support the answer to
`relevant_chunk_ids`; do not label only the first chunk that happens to mention a
term.

Run the benchmark after Phase 2 has produced US chunks:

```powershell
python scripts/evaluate_retrieval.py
```

The script builds a temporary, in-memory cosine index for each model from the same US chunk corpus and writes `data/evaluation/us/results/retrieval_benchmark.json`. This avoids comparing a query embedding from one model against documents embedded by another. By default it compares `all-MiniLM-L6-v2` with `NeuML/pubmedbert-base-embeddings`, a biomedical sentence-embedding model that publishes safe `safetensors` weights; model downloads must be available locally or through the configured Hugging Face cache. If a model cannot load, the report records it as `failed` and retains the results from any models that completed.

The report contains macro Precision@1/3/5 and Recall@1/3/5, plus each case's scores. Precision@k is relevant retrieved chunks divided by `k`; Recall@k is relevant retrieved chunks divided by all hand-labelled relevant chunks for that case.

## Faithfulness evaluation

Faithfulness applies only once Phase 7 can produce answers. For each generated answer, split it into factual claims and manually label every claim against the retrieved US label chunks:

- `supported`: the cited evidence entails the claim;
- `unsupported`: the evidence does not establish the claim;
- `contradicted`: the evidence conflicts with the claim.

Copy `data/evaluation/us/faithfulness_cases.template.jsonl` to
`data/evaluation/us/faithfulness_cases.jsonl`, then enter annotations. A supported
claim must cite one or more evidence chunk IDs:

```json
{
  "case_id": "us-answer-001",
  "claims": [
    {
      "text": "The label warns against exceeding the recommended daily dose.",
      "verdict": "supported",
      "evidence_chunk_ids": ["a-real-chunk-id"]
    }
  ]
}
```

Then run:

```powershell
python scripts/evaluate_faithfulness.py
```

It writes `data/evaluation/us/results/faithfulness.json` with claim-weighted faithfulness, unsupported, and contradiction rates. This is a review-based measure by design; it does not claim that lexical overlap is evidence of clinical correctness.

## Evaluation cache

The retrieval benchmark stores one corpus-embedding matrix per model under
`data/evaluation/us/cache`. The cache key includes the model name and every US
chunk ID and text value. The first run after a model or corpus change creates the
matrix. Later runs reuse it and embed only the evaluation queries. Use
`--force-rebuild-cache` only when deliberately checking a fresh embedding pass.

Hugging Face model files are also stored in the local `.cache/huggingface`
directory through `HF_HOME` in `.env`. After both models have been downloaded,
you may set `HF_HUB_OFFLINE=1` in your local `.env` to forbid Hub network calls.
