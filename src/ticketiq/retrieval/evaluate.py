"""Phase 4: evaluate duplicate retrieval, then build the serving indexes.

    python -m ticketiq.retrieval.evaluate

Query = the later ticket of a known duplicate pair. Candidates = tickets of the same
project created before it. Methods are chosen on dev pairs; test pairs are scored once.
"""

import argparse
import json
import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ticketiq.core.logging import configure_logging
from ticketiq.data.download import sha256_of
from ticketiq.data.prepare import read_processed, save
from ticketiq.data.report import table
from ticketiq.models.registry import save_model
from ticketiq.models.specs import TrainConfig, load_train_config
from ticketiq.retrieval.index import (
    DUPLICATE_THRESHOLD,
    BM25Scorer,
    FusionScorer,
    SearchIndex,
    TfidfScorer,
)

logger = logging.getLogger(__name__)

KS = (1, 5, 10)
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


def _full(frame: pd.DataFrame) -> pd.Series:
    return frame["text"]


def _summary(frame: pd.DataFrame) -> pd.Series:
    return frame["summary"]


def _weighted(frame: pd.DataFrame) -> pd.Series:
    """Title counted three times; description cut to 300 words to limit log dumps."""
    body = frame["description"].str.split().str[:300].str.join(" ")
    return (frame["summary"] + "\n") * 3 + body


TEXTS: dict[str, Callable] = {"full": _full, "summary": _summary, "title3_body300": _weighted}


def methods() -> dict[str, tuple[str, Callable]]:
    """name -> (text variant, factory for an unfitted scorer)."""
    result: dict[str, tuple[str, Callable]] = {}
    for text in TEXTS:
        result[f"tfidf | {text}"] = (text, TfidfScorer)
        result[f"tfidf bigram | {text}"] = (text, lambda: TfidfScorer((1, 2)))
        for k1 in (0.9, 1.6):
            for b in (0.3, 0.75):
                result[f"bm25 k1={k1} b={b} | {text}"] = (
                    text,
                    lambda k1=k1, b=b: BM25Scorer(k1, b),
                )
    return result


BASELINE = "tfidf | full"


def ranks_for(
    tickets: pd.DataFrame, pairs: pd.DataFrame, text: str, factory: Callable
) -> pd.DataFrame:
    """One row per query: 1-based ranks of its known duplicates among earlier tickets."""
    rows = []
    for project, wanted in pairs.groupby("project"):
        corpus = tickets[tickets["project"] == project].sort_values(["created", "ticket_id"])
        corpus = corpus.reset_index(drop=True)
        # IDF statistics use the whole project corpus (unsupervised); candidates are
        # restricted to earlier tickets.
        scorer = factory().fit(TEXTS[text](corpus).tolist())
        position = pd.Series(corpus.index, index=corpus["ticket_id"])
        targets = wanted.groupby("query_id")["target_id"].apply(list)
        queries = position[targets.index].to_numpy()
        scores = scorer.scores(TEXTS[text](corpus.iloc[queries]).tolist())
        for row, (query_id, relevant) in enumerate(targets.items()):
            earlier = scores[row, : queries[row]]
            # Rank = 1 + candidates scoring at least as high (ties count against us).
            ranks = [int((earlier >= earlier[position[t]]).sum()) for t in relevant]
            rows.append({"project": project, "query_id": query_id, "ranks": sorted(ranks)})
    return pd.DataFrame(rows)


def metrics(ranks: pd.Series) -> dict[str, float]:
    result = {
        f"recall@{k}": float(np.mean([np.mean([r <= k for r in q]) for q in ranks])) for k in KS
    }
    result["mrr@10"] = float(np.mean([1 / q[0] if q[0] <= 10 else 0.0 for q in ranks]))
    result["precision@5"] = float(np.mean([sum(r <= 5 for r in q) / 5 for q in ranks]))
    return result


def bootstrap(ranks: pd.Series, name: str, seed: int, samples: int = 2000) -> list[float]:
    per_query = np.array([metrics(pd.Series([q]))[name] for q in ranks])
    rng = np.random.default_rng(seed)
    means = per_query[rng.integers(0, len(per_query), (samples, len(per_query)))].mean(axis=1)
    return [round(float(v), 3) for v in np.percentile(means, [2.5, 97.5])]


def threshold_table(tickets: pd.DataFrame, pairs: pd.DataFrame, seed: int) -> dict:
    """For TF-IDF cosine: how many true pairs pass each threshold, and how often does an
    arbitrary ticket get any candidate above it? Neither is precision."""
    rng = np.random.default_rng(seed)
    true_scores, alert_scores = [], []
    for project, wanted in pairs.groupby("project"):
        corpus = tickets[tickets["project"] == project].sort_values(["created", "ticket_id"])
        corpus = corpus.reset_index(drop=True)
        scorer = TfidfScorer().fit(corpus["text"].tolist())
        position = pd.Series(corpus.index, index=corpus["ticket_id"])
        matrix = scorer.matrix
        for q, t in zip(wanted["query_id"], wanted["target_id"], strict=True):
            true_scores.append(float(matrix[position[q]].multiply(matrix[position[t]]).sum()))
        linked = set(position[wanted["query_id"]])
        sample = rng.choice(np.arange(len(corpus) // 2, len(corpus)),
                            size=min(200, len(corpus) // 2), replace=False)  # fmt: skip
        for i in sample:
            if i not in linked and i > 0:
                alert_scores.append(float((matrix[:i] @ matrix[i].T).toarray().max()))
    return {
        str(t): {
            "known_pairs_at_or_above": round(float(np.mean(np.array(true_scores) >= t)), 3),
            "unlinked_tickets_with_a_candidate": round(
                float(np.mean(np.array(alert_scores) >= t)), 3
            ),
        }
        for t in THRESHOLDS
    }


def evaluate(config: TrainConfig) -> dict:
    tickets = read_processed(config.processed_dir / "incidents.csv")
    pairs = read_processed(config.processed_dir / "duplicate_pairs.csv")
    dev, test = pairs[pairs["split"] == "dev"], pairs[pairs["split"] == "test"]

    dev_results, specs = {}, methods()
    for name, (text, factory) in specs.items():
        started = time.perf_counter()
        dev_results[name] = metrics(ranks_for(tickets, dev, text, factory)["ranks"])
        dev_results[name]["seconds"] = round(time.perf_counter() - started, 1)
        logger.info("dev", extra={"fields": {"method": name, **dev_results[name]}})

    def best(prefix: str) -> str:
        names = [n for n in dev_results if n.startswith(prefix)]
        return max(names, key=lambda n: (dev_results[n]["recall@10"], dev_results[n]["mrr@10"]))

    # Fuse the best TF-IDF and best BM25 that read the same text.
    lexical = best("bm25")
    text = specs[lexical][0]
    partner = max(
        (n for n in dev_results if n.startswith("tfidf") and specs[n][0] == text),
        key=lambda n: (dev_results[n]["recall@10"], dev_results[n]["mrr@10"]),
    )
    fusion = f"fusion | {text}"
    specs[fusion] = (text, lambda: FusionScorer([specs[lexical][1](), specs[partner][1]()]))
    dev_results[fusion] = metrics(ranks_for(tickets, dev, *specs[fusion])["ranks"])

    chosen = max(dev_results, key=lambda n: (dev_results[n]["recall@10"], dev_results[n]["mrr@10"]))
    if dev_results[chosen]["recall@10"] <= dev_results[BASELINE]["recall@10"]:
        chosen = BASELINE

    test_results = {}
    for name in dict.fromkeys([BASELINE, best("tfidf"), lexical, fusion, chosen]):
        ranks = ranks_for(tickets, test, *specs[name])
        test_results[name] = {
            **metrics(ranks["ranks"]),
            "recall@10_ci95": bootstrap(ranks["ranks"], "recall@10", config.seed),
            "mrr@10_ci95": bootstrap(ranks["ranks"], "mrr@10", config.seed),
        }
        if name == chosen:
            by_project = {
                project: {"queries": len(group), **metrics(group["ranks"])}
                for project, group in ranks.groupby("project")
            }
    return {
        "dev": dev_results,
        "test": test_results,
        "chosen": chosen,
        "fusion_parts": [lexical, partner],
        "by_project": by_project,
        "thresholds": threshold_table(tickets, dev, config.seed),
        "queries": {"dev": int(dev["query_id"].nunique()), "test": int(test["query_id"].nunique())},
        "pairs": {"dev": len(dev), "test": len(test)},
    }


def write_audit_sheet(
    config: TrainConfig, threshold: float = DUPLICATE_THRESHOLD, size: int = 100
) -> Path:
    """Candidate duplicates above the threshold, for a person to judge (yes/no).

    Unlinked later tickets of the dev period are searched against earlier tickets of their
    project. An existing sheet is never overwritten.
    """
    sheet = config.processed_dir.parent / "annotation" / "duplicate_audit.csv"
    if sheet.exists():
        return sheet
    tickets = read_processed(config.processed_dir / "incidents.csv")
    pairs = read_processed(config.processed_dir / "duplicate_pairs.csv")
    linked = set(pairs["query_id"]) | set(pairs["target_id"])
    rng = np.random.default_rng(config.seed)
    found = []
    for _, corpus in tickets.groupby("project"):
        corpus = corpus.sort_values(["created", "ticket_id"]).reset_index(drop=True)
        matrix = TfidfScorer().fit(corpus["text"].tolist()).matrix
        pool = [i for i in range(1, len(corpus)) if corpus["ticket_id"][i] not in linked]
        for i in rng.choice(pool, size=min(300, len(pool)), replace=False):
            similarity = (matrix[:i] @ matrix[i].T).toarray().ravel()
            j = int(similarity.argmax())
            if similarity[j] >= threshold:
                found.append(
                    {
                        "ticket_id": corpus["ticket_id"][i],
                        "candidate_id": corpus["ticket_id"][j],
                        "similarity": round(float(similarity[j]), 4),
                        "ticket_text": corpus["text"][i][:600],
                        "candidate_text": corpus["text"][j][:600],
                        "is_duplicate": "",
                    }
                )
    frame = pd.DataFrame(found)
    if len(frame) > size:
        frame = frame.sample(size, random_state=config.seed)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    save(frame, sheet)
    return sheet


def build_indexes(config: TrainConfig, summary: dict) -> dict:
    """Serving indexes. Support answers are synthetic and shown for illustration only."""
    chosen = summary["chosen"]
    specs = methods()
    if chosen.startswith("fusion"):
        lexical, partner = summary["fusion_parts"]
        text = specs[lexical][0]
        scorer = FusionScorer([specs[lexical][1](), specs[partner][1]()])
    else:
        text, factory = specs[chosen]
        scorer = factory()

    incidents = read_processed(config.processed_dir / "incidents.csv")
    records = incidents[["ticket_id", "project", "summary", "description", "priority"]].copy()
    records["description"] = records["description"].str.slice(0, 600)
    support = read_processed(config.processed_dir / "support.csv")
    support = support[support["split"] != "test"]

    versions = {}
    for task, index, source, settings in (
        (
            "search_incident",
            SearchIndex(records, TEXTS[text](incidents), scorer),
            "incidents.csv",
            {"method": chosen},
        ),
        (
            "search_support",
            SearchIndex(
                support[["ticket_id", "subject", "body", "answer", "queue", "priority"]],
                support["text_no_greeting"],
                TfidfScorer((1, 2)),
            ),
            "support.csv",
            {"method": "tfidf bigram"},
        ),
    ):
        versions[task] = save_model(
            config.artifacts_dir,
            task,
            index,
            {
                "stage": "final",
                "settings": settings,
                "data_sha256": sha256_of(config.processed_dir / source),
            },  # fmt: skip
        )
    return versions


def render(summary: dict) -> str:
    def results_table(results: dict, top: int | None = None) -> str:
        frame = pd.DataFrame(results).T
        frame = frame.sort_values(["recall@10", "mrr@10"], ascending=False)
        columns = [c for c in frame.columns if c != "seconds"]
        frame = frame[columns].head(top) if top else frame[columns]
        frame = frame.map(lambda v: f"{v:.3f}" if isinstance(v, float) else v)
        frame.index = [name.replace("|", "/") for name in frame.index]
        return table(frame, "method")

    dev_rows = dict(summary["dev"])
    return (
        "\n\n".join(
            [
                "# Phase 4 retrieval report",
                "Generated by `python -m ticketiq.retrieval.evaluate`.",
                f"Dev: {summary['pairs']['dev']} pairs, {summary['queries']['dev']} queries. "
                f"Test: {summary['pairs']['test']} pairs, {summary['queries']['test']} queries. "
                "Candidates are earlier tickets of the same project.",
                f"**Chosen on dev: `{summary['chosen'].replace('|', '/')}`.** Baseline is "
                f"`{BASELINE.replace('|', '/')}`.",
                "## Dev (top 10 and baseline)",
                results_table(
                    {
                        **dict(
                            sorted(
                                dev_rows.items(),
                                key=lambda kv: (-kv[1]["recall@10"], -kv[1]["mrr@10"]),
                            )[:10]
                        ),
                        BASELINE: dev_rows[BASELINE],
                    }
                ),
                "## Test",
                results_table(summary["test"]),
                "Precision@5 is capped near 0.2 because most queries have one known duplicate.",
                "## Test by project (chosen method)",
                table(pd.DataFrame(summary["by_project"]).T.round(3), "project"),
                "## Duplicate threshold (TF-IDF cosine, dev)",
                "Unlinked tickets are not confirmed non-duplicates, so **precision is unknown**.",
                table(pd.DataFrame(summary["thresholds"]).T, "threshold"),
            ]
        )
        + "\n"
    )


def run(config: TrainConfig) -> dict:
    with threadpool_limits(config.threads):
        summary = evaluate(config)
        summary["index_versions"] = build_indexes(config, summary)
        write_audit_sheet(config)
    reports = config.artifacts_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "retrieval.json").write_text(json.dumps(summary, indent=2), "utf-8")
    document = config.docs_dir / "phase4" / "retrieval_report.md"
    document.parent.mkdir(parents=True, exist_ok=True)
    document.write_text(render(summary), encoding="utf-8", newline="\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/train.toml"))
    args = parser.parse_args(argv)
    configure_logging()
    summary = run(load_train_config(args.config))
    logger.info("chosen", extra={"fields": {"method": summary["chosen"]}})


if __name__ == "__main__":
    main()
