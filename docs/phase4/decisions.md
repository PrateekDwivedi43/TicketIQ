# Phase 4 decisions and limitations

Numbers are in [retrieval_report.md](retrieval_report.md) and
[sentiment_report.md](sentiment_report.md).

## Retrieval

- Chosen on dev: unigram TF-IDF cosine, title repeated three times, description cut to 300
  words. It meets the rule "beat plain TF-IDF on dev Recall@10", but only by 0.712 to 0.705,
  and the test intervals overlap almost completely. Treat the two as equivalent.
- BM25 and rank fusion did worse. A possible reason is that the query is a whole ticket and
  this BM25 counts each query term once; that has not been tested.
- Spark is the hardest project (test Recall@10 0.55); Hadoop has only 15 test queries.
- IDF statistics are computed over each project's whole corpus, including later tickets.
  Candidates are still restricted to earlier ones.
- A candidate is flagged as a likely duplicate at cosine >= 0.5. **Its precision is unknown.**

## Not done

- **Sentence embeddings and hybrid semantic retrieval** (optional): they need PyTorch and a
  model download, which needs the owner's approval.
- **Sentiment evaluation:** needs human labels in `data/annotation/sentiment.csv`. VADER
  marks most support tickets positive, so it is likely unreliable here. The API marks it
  `validated: false`.
- **Duplicate precision audit:** needs yes/no labels in `data/annotation/duplicate_audit.csv`.

Later phases do not depend on these three, so work continued.
