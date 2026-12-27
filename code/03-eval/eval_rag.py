"""RAGAS 评测 —— 用指标量化 RAG 系统的检索与生成质量。

运行：
    uv add ragas datasets langchain-openai
    uv run python eval_rag.py

评测集格式见 ../../data/eval_questions.csv
"""

import csv
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

EVAL_CSV = Path(__file__).parents[1] / "data" / "eval_questions.csv"


def load_dataset():
    """从 CSV 读评测集：question / ground_truth / relevant_source"""
    rows = []
    with open(EVAL_CSV, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "question": row["question"],
                    "ground_truth": row["ground_truth"],
                    "relevant_source": row.get("relevant_source", ""),
                }
            )
    return rows


def build_ragas_dataset(rows):
    """RAGAS 需要 question / answer / contexts / ground_truth 四列。

    这里的 answer 和 contexts 来自本项目 RAG 系统的实际输出。
    先跑一遍系统，把结果存下来，再喂给 RAGAS。
    """
    from ragas import Dataset

    dataset = Dataset(name="cnnvd_rag_eval", backend="local/csv", root_dir=".")
    for row in rows:
        dataset.append(
            {
                "question": row["question"],
                "answer": row.get("answer", ""),      # ← 系统输出
                "contexts": row.get("contexts", "").split("||"),  # ← 检索到的块
                "ground_truth": row["ground_truth"],
            }
        )
    dataset.save()
    return dataset


def evaluate(dataset):
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    result = ragas_evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    return result


if __name__ == "__main__":
    rows = load_dataset()
    print(f"载入 {len(rows)} 条评测问题")

    # 步骤：
    # 1. 用本项目的 RAG 系统跑这 50 个问题，把 answer 和 contexts 写回 CSV
    # 2. 取消下面两行注释，跑 RAGAS
    # dataset = build_ragas_dataset(rows)
    # result = evaluate(dataset)
    # print(result)
    # result.to_csv("eval_results.csv")

    print("\n拿到基线数字后，做一轮优化，再跑一次，对比变化。")
    print("结论写法：优化前 X → 优化后 Y，做了什么，为什么有效。")
