"""在隔离库中调用实际 ask 管线。默认只做本地检索，在线评测需显式指定 --online。"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import replace
import json
from pathlib import Path
import re
import sqlite3
from threading import Event
from time import perf_counter
from unittest.mock import patch

import httpx
from config import ROOT, Settings
from src import llm_client, rag_pipeline
from src.database import Database
from src.library import Library


BASE = ROOT / ".local" / "agent_audit"
CURRENT = ContextVar("case")
MAX_REQUESTS = 40


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare():
    """只读正式库的论文清单和指定 PDF，使用隔离的向量索引与空白测试会话。"""
    scope = read(BASE / "scope.json")
    production = Settings.load()
    work = BASE / "work"
    if work.resolve() == production.data.resolve():
        raise ValueError("测试库和正式库的路径不能相同。")
    cfg = replace(production, data=work, api_key="")
    library = Library(cfg, Database(work))
    url = (production.data / "paper_rag.db").as_uri() + "?mode=ro"
    with sqlite3.connect(url, uri=True) as db:
        for alias, pid in scope.items():
            paper = db.execute("SELECT name FROM papers WHERE id=?", (pid,)).fetchone()
            if not paper or not re.fullmatch(r"[0-9a-f]{64}", pid):
                raise ValueError(f"未找到指定论文 {alias}")
            raw = (production.data / "papers" / (pid + ".pdf")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != pid:
                raise ValueError(f"论文 {alias} 的编号与文件不一致。")
            _, changed = library.ingest(paper[0], raw)
            print(alias, "已更新" if changed else "已就绪")


class Budget:
    """先占用一次请求再发送。中途退出、并发、分轮执行都共用同一份计数。"""

    def __init__(self, path, ceiling):
        self.path = path
        self.limit = min(MAX_REQUESTS, ceiling)
        with sqlite3.connect(path) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS requests (
                           id INTEGER PRIMARY KEY, run TEXT, question TEXT, sent TEXT DEFAULT CURRENT_TIMESTAMP)""")

    def count(self):
        with sqlite3.connect(self.path) as db:
            return db.execute("SELECT count(*) FROM requests").fetchone()[0]

    def reserve(self, run, question):
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT count(*) FROM requests").fetchone()[0] >= self.limit:
                raise llm_client.ModelUnavailable("已到请求上限。")
            db.execute("INSERT INTO requests(run,question) VALUES(?,?)", (run, question))


def run(args):
    folder = BASE / args.run
    folder.mkdir(exist_ok=True, parents=True)
    work = BASE / "work"
    if not (work / "paper_rag.db").is_file():
        raise ValueError("请先准备隔离测试库。")
    production = Settings.load()
    if work.resolve() == production.data.resolve():
        raise ValueError("测试库和正式库的路径不能相同。")
    cfg = replace(production, data=work, api_key=production.api_key if args.online else "")
    if args.online and (not cfg.api_key or not cfg.base_url.startswith("https://")):
        raise ValueError("在线评测需要已配置的 HTTPS 接口与密钥。")
    db = Database(work)
    library = Library(cfg, db)
    scope = read(BASE / "scope.json")
    questions = read(BASE / args.suite)
    budget = Budget(BASE / "requests.db", args.ceiling)
    groups = {}
    for item in questions:
        key = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("题号格式有误。")
        if args.only and key not in args.only:
            continue
        groups.setdefault(item["thread"], []).append(item)
    groups = {name: cases for name, cases in groups.items()
              if any(not (folder / (c["id"] + ".json")).exists() for c in cases)}
    if not groups:
        print("没有待测题目。")
        return
    stop = Event()
    original_client = llm_client.OpenAI
    original_retrieve = rag_pipeline.retrieve
    original_complete = llm_client._complete

    def account(request):
        if not args.online or request.method != "POST":
            raise llm_client.ModelUnavailable("未启用在线评测。")
        record = CURRENT.get()
        budget.reserve(args.run, record["id"])
        record["requests"] += 1

    def client(**kwargs):
        kwargs.update(max_retries=0, timeout=120,
                      http_client=httpx.Client(timeout=120, follow_redirects=False,
                                               event_hooks={"request": [account]}))
        return original_client(**kwargs)

    def capture_retrieval(lib, query, *a, **kw):
        hits = original_retrieve(lib, query, *a, **kw)
        CURRENT.get().update(query=query, hits=hits)
        return hits

    def capture_completion(*a, **kw):
        try:
            output = original_complete(*a, **kw)
        except llm_client.ModelUnavailable as exc:
            CURRENT.get()["error"] = str(exc)
            stop.set()
            raise
        CURRENT.get()["outputs"].append(output)
        return output

    def thread(items):
        sid = db.new_session()
        for case in items:
            if stop.is_set() or (args.online and budget.count() >= budget.limit):
                return
            selected = [] if case["scope"] == "none" else [scope[c] for c in case["scope"]]
            dest = folder / (case["id"] + ".json")
            if dest.exists():
                previous = read(dest)
                if previous["online"] != args.online or previous["question"] != case["question"]:
                    raise ValueError("同一对话的历史评测与本次配置不一致。请更换轮次名。")
                db.save_turn(sid, selected, case["question"], previous)
                continue
            start = perf_counter()
            record = dict(case, hits=[], outputs=[], requests=0, online=args.online)
            CURRENT.set(record)
            result = rag_pipeline.ask(library, sid, case["question"], selected, cfg, online=args.online,
                                      compare=case["compare"], strict=case["strict"])
            record.update(result, seconds=round(perf_counter()-start, 2))
            with dest.open("x", encoding="utf8") as file:
                json.dump(record, file, ensure_ascii=False, indent=2)
            print(case["id"], result["mode"], [h["page"] for h in record["hits"]],
                  "calls", record["requests"], "total", budget.count(), record.get("error", ""), flush=True)

    with (patch.object(llm_client, "OpenAI", client),
          patch.object(llm_client, "_complete", capture_completion),
          patch.object(rag_pipeline, "retrieve", capture_retrieval),
          ThreadPoolExecutor(max_workers=args.workers) as pool):
        list(pool.map(thread, groups.values()))
    if stop.is_set():
        raise SystemExit("遇到接口错误或请求上限，已暂停后续调用。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=lambda s: s if re.fullmatch(r"[a-zA-Z0-9_-]+", s) else parser.error("轮次格式错误"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--suite", choices=["questions.json", "sealed.json"], default="questions.json")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--ceiling", type=int, default=MAX_REQUESTS)
    args = parser.parse_args()
    if args.prepare and not (args.run or args.online):
        prepare()
    elif not args.prepare and args.run:
        run(args)
    else:
        parser.error("单独使用 --prepare 准备隔离库，或提供轮次名执行评测。")
