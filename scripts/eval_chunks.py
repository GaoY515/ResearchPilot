"""在相同的交通预测论文和页级标签上对比切块。无需 LLM API。"""
import json
import time

import numpy as np

from researchpilot.literature.library import DATA, chunks, pages, vectors

A, B = "2301.06650v3", "2410.19192v3"
# 目标是找回指定证据页，同一问题的其他相关页不计为命中。
CASES = [
    ("dynamic regression model for spatiotemporal forecasting error covariance", A, 9),
    ("traffic datasets number of nodes and time steps dataset description", A, 10),
    ("impact of dynamic regression on various forecasting models table 2", A, 14),
    ("probabilistic scores CRPS and risk for forecasting", A, 15),
    ("benefits of separately modeling the error dynamics appendix", A, 29),
    ("TEAM spatial attention graph attention network GAT", B, 5),
    ("TEAM algorithm 1 training procedure input model", B, 7),
    ("details of PEMS03-Evolve dataset table 1", B, 8),
    ("PEMS03-Evolve overall accuracy and runtime table 3", B, 10),
    ("accuracy during immediate periods PEMS04-Evolve table 7", B, 12),
]


def evaluate():
    corpus = {paper: pages(paper) for paper in (A, B)}
    queries = vectors([q for q, _, _ in CASES])
    report = []
    for size in (256, 512, 1024):
        rows = [(pid, p, doc) for pid, texts in corpus.items() for p, _, doc in chunks(texts, size)]
        start = time.perf_counter()
        matrix = vectors([doc for _, _, doc in rows])
        ranks = []
        for (_, pid, page), scores in zip(CASES, queries @ matrix.T):
            ordered = list(dict.fromkeys(rows[i][:2] for i in np.argsort(-scores)))
            ranks.append(ordered.index((pid, page)) + 1)
        report.append(dict(words=size, chunks=len(rows), hit1=ranks.count(1),
                           hit3=sum(r <= 3 for r in ranks), ranks=ranks,
                           seconds=round(time.perf_counter()-start, 2)))
        print(report[-1], flush=True)
    (DATA / "chunk-eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    evaluate()
