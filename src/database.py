"""SQLite 保存论文清单、会话、选中的论文以及每轮的引用快照。"""
import json
import sqlite3
from contextlib import contextmanager


class Database:
    def __init__(self, data):
        data.mkdir(exist_ok=True, parents=True)
        self.path = data / "paper_rag.db"
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS papers(
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, pages INTEGER NOT NULL,
                    chunks INTEGER NOT NULL, index_name TEXT NOT NULL,
                    added TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS sessions(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL,
                    updated TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS session_papers(
                    session_id INTEGER REFERENCES sessions ON DELETE CASCADE,
                    paper_id TEXT REFERENCES papers ON DELETE CASCADE,
                    PRIMARY KEY(session_id, paper_id)
                );
                CREATE TABLE IF NOT EXISTS messages(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES sessions ON DELETE CASCADE,
                    role TEXT NOT NULL, content TEXT NOT NULL, mode TEXT NOT NULL,
                    scope TEXT NOT NULL, diagram TEXT NOT NULL DEFAULT '',
                    diagram_error TEXT NOT NULL DEFAULT '', notice TEXT NOT NULL DEFAULT '',
                    created TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS timeline ON messages(session_id,id);
                CREATE TABLE IF NOT EXISTS citations(
                    message_id INTEGER REFERENCES messages ON DELETE CASCADE,
                    number INTEGER, paper_id TEXT, filename TEXT, page INTEGER,
                    chunk_id TEXT, excerpt TEXT, score REAL, PRIMARY KEY(message_id,number)
                );
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(messages)")}
            if "trace" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN trace TEXT NOT NULL DEFAULT '[]'")
            if "diagram" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN diagram TEXT NOT NULL DEFAULT ''")
            if "diagram_error" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN diagram_error TEXT NOT NULL DEFAULT ''")
            if "notice" not in columns:
                db.execute("ALTER TABLE messages ADD COLUMN notice TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def rows(self, sql, *args):
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, args)]

    def papers(self):
        return self.rows("SELECT * FROM papers ORDER BY rowid DESC")

    def record_paper(self, pid, name, pages, chunks, index_name):
        with self.connect() as db:
            db.execute("""INSERT INTO papers(id,name,pages,chunks,index_name) VALUES(?,?,?,?,?)
                    ON CONFLICT(id) DO UPDATE SET chunks=excluded.chunks,
                    pages=excluded.pages,index_name=excluded.index_name""",
                       (pid, name, pages, chunks, index_name))

    def remove_paper(self, pid):
        with self.connect() as db:
            db.execute("DELETE FROM papers WHERE id=?", (pid,))

    def sessions(self):
        return self.rows("SELECT * FROM sessions ORDER BY updated DESC,id DESC")

    def new_session(self, ids=()):
        with self.connect() as db:
            sid = db.execute("INSERT INTO sessions(title) VALUES('新对话')").lastrowid
            db.executemany("INSERT INTO session_papers VALUES(?,?)", [(sid, p) for p in ids])
            return sid

    def delete_session(self, sid):
        with self.connect() as db:
            db.execute("DELETE FROM sessions WHERE id=?", (sid,))

    def selection(self, sid):
        return [r["paper_id"] for r in self.rows(
            "SELECT paper_id FROM session_papers WHERE session_id=? ORDER BY rowid", sid)]

    def set_selection(self, sid, ids):
        with self.connect() as db:
            db.execute("DELETE FROM session_papers WHERE session_id=?", (sid,))
            db.executemany("INSERT INTO session_papers VALUES(?,?)", [(sid, p) for p in ids])

    def save_turn(self, sid, ids, question, response):
        scope = json.dumps(sorted(ids))
        trace = []
        raw_trace = response.get("trace", [])
        if isinstance(raw_trace, list):
            for step in raw_trace[:20]:
                if isinstance(step, dict):
                    trace.append({key: str(step.get(key, ""))[:240]
                                  for key in ("stage", "label", "status", "summary")})
        trace_json = json.dumps(trace, ensure_ascii=False)
        with self.connect() as db:
            first = not db.execute("SELECT 1 FROM messages WHERE session_id=? LIMIT 1", (sid,)).fetchone()
            if first:
                db.execute("UPDATE sessions SET title=? WHERE id=?", (" ".join(question.split())[:32], sid))
            db.execute("UPDATE sessions SET updated=CURRENT_TIMESTAMP WHERE id=?", (sid,))
            diagram = response.get("diagram") or ""
            diagram_error = response.get("diagram_error") or ""
            notice = response.get("notice") or ""
            for role, content in (("user", question), ("assistant", response["answer"])):
                mid = db.execute("""INSERT INTO messages(session_id,role,content,mode,scope,trace,diagram,diagram_error,notice)
                              VALUES(?,?,?,?,?,?,?,?,?)""",
                                 (sid, role, content, response["mode"], scope,
                                  trace_json if role == "assistant" else "[]",
                                  diagram if role == "assistant" else "",
                                  diagram_error if role == "assistant" else "",
                                  notice if role == "assistant" else "")).lastrowid
            for ref in response["sources"]:
                db.execute("INSERT INTO citations VALUES(?,?,?,?,?,?,?,?)",
                           (mid, ref["number"], ref["paper_id"], ref["filename"], ref["page"],
                            ref["chunk_id"], ref["excerpt"], ref["score"]))

    def history(self, sid, ids, turns):
        # 仅将选中文献范围相同的历史传给模型，避免其他论文的上下文干扰本轮。
        rows = self.rows("""SELECT role,content,mode FROM messages WHERE session_id=? AND scope=?
                           ORDER BY id DESC LIMIT ?""", sid, json.dumps(sorted(ids)), 2 * turns)
        # 不把以前检索的原文（可能来自旧版排版索引）当作已经确认的回答再次发送。
        return [{"role": m["role"], "content": "上一轮仅展示本地摘录，需重新核对原文。"
                 if m["role"] == "assistant" and m["mode"] == "本地摘录" else m["content"][:550]}
                for m in reversed(rows)]

    def messages(self, sid):
        rows = self.rows("SELECT * FROM messages WHERE session_id=? ORDER BY id", sid)
        lookup = {r["id"]: r for r in rows}
        for m in rows:
            m["sources"] = []
            m["diagram"] = m.get("diagram") or ""
            m["diagram_error"] = m.get("diagram_error") or ""
            m["notice"] = m.get("notice") or ""
            try:
                parsed = json.loads(m.get("trace") or "[]")
                m["trace"] = parsed if isinstance(parsed, list) else []
            except (TypeError, ValueError):
                m["trace"] = []
        for ref in self.rows("""SELECT c.* FROM citations c JOIN messages m ON c.message_id=m.id
                                WHERE m.session_id=? ORDER BY c.message_id,c.number""", sid):
            lookup[ref["message_id"]]["sources"].append(ref)
        return rows
