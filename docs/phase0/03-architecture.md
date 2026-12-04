# Proposed architecture
> Planning record. Docker was later dropped: see [the design](../design.md) for what was built.

## Offline (training) and online (serving) are separate

```
OFFLINE
raw CSVs -> validate -> clean -> split -> train + evaluate -> model artifacts + MLflow run
                                      \-> build retrieval index -> index artifacts

ONLINE
Streamlit -> FastAPI -> shared preprocessing -> +-> queue / type classifier (+ explanation)
                                                +-> priority model
                                                +-> sentiment (lexicon)
                                                +-> similar tickets (TF-IDF / BM25)
                              response aggregation -> PostgreSQL (tickets, predictions, latency)
                              monitoring job reads PostgreSQL -> drift report
```

## Decisions and trade-offs

| Decision | Why | Cost |
|---|---|---|
| Every ticket has a `track` (support / incident) that selects models and index | Data from the two sources never mixes | Two configurations to maintain |
| Priority does **not** take the predicted category as input | Chaining propagates classifier errors and needs out-of-fold predictions to train honestly. Test chaining as an experiment later | Might leave some signal unused |
| One scikit-learn `Pipeline` holds preprocessing and model | Same transformation in training and serving | Less flexible than a feature store (not needed) |
| Modular monolith, in-process inference | CPU-only laptop, one user | No independent scaling |
| Retrieval on SciPy sparse matrices in memory | At 33k documents a vector database adds nothing | Index rebuilt to add documents in bulk |
| BM25 implemented over sparse matrices | Fast, small, and every term of the formula is visible | We must test it against a reference implementation |
| PostgreSQL in Docker | Matches deployment; no local install | Needs Docker from Phase 5 |
| MLflow with a local backend | Tracking and versioning without a server to run | Single user |
| `uv` with a lock file, Python 3.12 | Reproducible environment | One more tool to learn |
| NLTK (VADER) rather than spaCy | Only light tokenisation and a lexicon are needed | No spaCy pipeline features |
| Sentence embeddings optional (all-MiniLM-L6-v2) | Must beat BM25 on measured Recall@10 to stay. PyTorch CPU install is large; ask before downloading | Lexical only until Phase 4 |

## Layout

As in the project brief, with `monitoring/`, `retrieval/` and so on created only when their
phase starts. No empty placeholder packages.
