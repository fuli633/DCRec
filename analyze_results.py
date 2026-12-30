"""Aggregate ReChorus JSON experiment logs into summary tables and publication-quality plots."""

import glob
import json
import os
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_all_results(results_dir: str = "rechorus_results") -> List[Dict]:
    items = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            data["_file"] = os.path.basename(path)
            items.append(data)
    return items


def build_summary_table(results: List[Dict]) -> pd.DataFrame:
    rows = []
    for r in results:
        tm = r.get("test_metrics", {})
        row = {
            "dataset": r["dataset"],
            "model": r["model"],
            "seed": r["seed"],
            "tag": r.get("exp_tag", ""),
            "best_epoch": r.get("best_epoch", 0),
            "train_s_ep": round(r.get("train_time_per_epoch", 0.0), 2),
            "eval_s": round(r.get("eval_time", 0.0), 2),
        }
        for k in [
            "HR@1", "HR@5", "NDCG@5", "HR@10", "NDCG@10", "MRR",
            "Tail_HR@10", "Tail_NDCG@10", "Head_HR@10", "AvgPop@10",
            "Full_HR@5", "Full_NDCG@5", "Full_HR@10", "Full_NDCG@10", "Full_MRR",
            "Full_Tail_HR@10", "Full_Tail_NDCG@10", "Full_AvgPop@10",
        ]:
            if k in tm:
                row[k] = round(tm[k], 4)
        rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    res = load_all_results()
    df = build_summary_table(res)
    os.makedirs("report_assets", exist_ok=True)
    df.to_csv("report_assets/summary_metrics.csv", index=False)
    print(df.to_string(index=False))
