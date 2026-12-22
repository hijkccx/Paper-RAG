"""论文入库和删除。文件内容决定 ID，PDF 文件名只用于界面展示。"""
import hashlib
from functools import cached_property
from pathlib import Path
from threading import RLock
from src.pdf_parser import extract_pages


class Library:
    def __init__(self, cfg, db, encoder=None):
        self.cfg, self.db = cfg, db
        if encoder is not None:
            self.encoder = encoder
        self.folder = cfg.data / "papers"
        self.folder.mkdir(exist_ok=True)
        self.lock = RLock()

    @cached_property
    def encoder(self):
        from src.embedding import Encoder
        return Encoder(self.cfg)

    @cached_property
    def store(self):
        from src.vector_store import VectorStore
        return VectorStore(self.cfg)

    def path(self, pid):
        if len(pid) != 64 or any(c not in "0123456789abcdef" for c in pid):
            raise ValueError("无效论文编号。")
        return self.folder / (pid + ".pdf")

    def upgrade_layout(self, paper):
        """只更新同一配置的旧版排版索引。新集合写完后才切换论文记录。"""
        if not self.cfg.needs_layout_upgrade(paper["index_name"]):
            return False
        with self.lock:
            raw = self.path(paper["id"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != paper["id"]:
                raise ValueError("原文件和论文编号不一致，已保留旧索引。")
            return self.ingest(paper["name"], raw)[1]

    def ingest(self, filename, raw, progress=None):
        from src.text_splitter import split_pages

        pid = hashlib.sha256(raw).hexdigest()
        name = Path(filename.replace("\\", "/")).name
        if not name.lower().endswith(".pdf"):
            raise ValueError("仅支持 PDF 格式。")
        with self.lock:
            found = next((p for p in self.db.papers() if p["id"] == pid), None)
            if found and found["index_name"] == self.cfg.index_name and self.path(pid).is_file():
                return pid, False
            if found:
                name = found["name"]
            elif name in {p["name"] for p in self.db.papers()}:
                name = f"{Path(name).stem} ({pid[:6]}).pdf"
            pages = extract_pages(raw)
            chunks = split_pages(pages, self.encoder, self.cfg)
            if not chunks:
                raise ValueError("无法生成有效文本块。")
            self.store.delete(pid)
            try:
                for i in range(0, len(chunks), self.cfg.batch):
                    batch = chunks[i:i + self.cfg.batch]
                    vectors = self.encoder.passages([text for _, text in batch])
                    self.store.write(pid, name, i, batch, vectors)
                    if progress:
                        progress((i + len(batch)) / len(chunks))
                if not self.path(pid).is_file():
                    self.path(pid).write_bytes(raw)
                self.db.record_paper(pid, name, len(pages), len(chunks), self.cfg.index_name)
            except Exception:
                self.store.delete(pid)
                if not found:
                    self.path(pid).unlink(missing_ok=True)
                raise
            return pid, True

    def remove(self, pid):
        with self.lock:
            path = self.path(pid)
            self.store.delete(pid, all_indexes=True)
            self.db.remove_paper(pid)
            path.unlink(missing_ok=True)
