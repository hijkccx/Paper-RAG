"""python -m evaluation.evaluate 评估模拟材料，添加 --questions FILE 评估自己的库。"""
import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json
import pandas as pd
from config import ROOT, Settings
from src.database import Database
from src.demo import demo_papers
from src.embedding import Encoder
from src.library import Library
from src.retriever import retrieve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, help="指定题集后，使用正式论文库。")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--plain", action="store_true", help="关闭术语扩展作为对照。")
    args = parser.parse_args()
    cfg = replace(Settings.load(), top_k=args.k, api_key="")
    if not args.questions:
        cfg = replace(cfg, data=ROOT / ".local" / "evaluation")
    file = args.questions or ROOT / "evaluation/questions.json"
    cases = json.loads(file.read_text(encoding="utf-8-sig"))
    lib = Library(cfg, Database(cfg.data), Encoder(cfg))
    if args.questions:
        scope = {p["name"]: p["id"] for p in lib.db.papers() if p["index_name"] == cfg.index_name}
    else:
        scope = {name: lib.ingest(name, pdf)[0] for name, pdf in demo_papers()}
    rows = []
    for case in cases:
        filename, page = case["filename"], case["page"]
        if filename and filename not in scope:
            raise ValueError(f"请先入库或重建索引：{filename}")
        t0 = perf_counter()
        hits = retrieve(lib, case["question"], list(scope.values()), cfg.top_k, cfg.min_score,
                        expand=not args.plain)
        rank = next((i for i, h in enumerate(hits, 1)
                     if (h["filename"], h["page"]) == (filename, page)), 0)
        rows.append({**case, "rank": rank, "rejected": not hits,
                     "first_page": f"{hits[0]['filename']} p.{hits[0]['page']}" if hits else "",
                     "elapsed_ms": round((perf_counter() - t0) * 1000, 1)})
    results = pd.DataFrame(rows)
    pos = results[results.filename.notna()]
    neg = results[results.filename.isna()]
    if len(pos):
        print(f"有依据题 {len(pos)} 道，Hit@{args.k} = {(pos['rank'] > 0).mean():.3f}，"
              f"MRR@{args.k} = {pos['rank'].map(lambda r: 1 / r if r else 0).mean():.3f}")
    if len(neg):
        print(f"无依据题 {len(neg)} 道，检索无结果比例 = {neg['rejected'].mean():.3f}")
    folder = ROOT / "evaluation/results"
    folder.mkdir(exist_ok=True)
    prefix = "library" if args.questions else "demo"
    report = folder / (prefix + ("_plain.csv" if args.plain else ".csv"))
    results.to_csv(report, index=False, encoding="utf-8-sig")
    print(f"检索结果已写入 {report}。此处未评估大模型答案。")


if __name__ == "__main__":
    main()
