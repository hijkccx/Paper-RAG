"""本地 Chroma 索引。应用负责所有向量化，禁用 Chroma 的默认模型。"""
import os
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
import chromadb
from chromadb.config import Settings


class VectorStore:
    def __init__(self, cfg):
        # Windows 原生索引以窄字符路径读写。启动脚本先切换到项目目录，
        # 再传入 data/chroma_db，避免中文父目录导致重启时索引文件丢失。
        path = cfg.data / "chroma_db"
        if os.name == "nt":
            if path.drive.lower() == os.path.splitdrive(os.getcwd())[0].lower():
                path = os.path.relpath(path)
            if not str(path).isascii():
                raise ValueError("请从 Paper-RAG 目录启动，并使用英文数据子目录。")
        self.client = chromadb.PersistentClient(
            path=str(path),
            # 这台 Windows 电脑使用 Rust 后端写入时会直接退出。
            settings=Settings(anonymized_telemetry=False, allow_reset=False,
                              chroma_api_impl="chromadb.api.segment.SegmentAPI"),
        )
        self.col = self.client.get_or_create_collection(
            name=cfg.index_name, metadata={"hnsw:space": "cosine"}, embedding_function=None)

    def write(self, pid, name, offset, chunks, vectors):
        self.col.upsert(
            ids=[f"{pid}:{offset + i}" for i in range(len(chunks))],
            documents=[text for _, text in chunks],
            metadatas=[{"paper_id": pid, "filename": name, "page": page} for page, _ in chunks],
            embeddings=vectors,
        )

    def delete(self, pid, all_indexes=False):
        if not all_indexes:
            self.col.delete(where={"paper_id": pid})
            return
        for collection in self.client.list_collections():
            if collection.name.startswith("papers_"):
                collection.delete(where={"paper_id": pid})

    def search(self, vector, ids, k):
        if not ids:
            return []
        selection = {"paper_id": {"$in": list(ids)}}
        out = self.col.query(query_embeddings=[vector], where=selection, n_results=k,
                             include=["metadatas", "documents", "distances"])
        return [dict(meta, chunk_id=cid, excerpt=text, score=max(-1., min(1., 1.0 - float(distance))))
                for cid, meta, text, distance in zip(out["ids"][0], out["metadatas"][0],
                                                    out["documents"][0], out["distances"][0])]

    def scan(self, vectors, ids):
        """概括整篇论文时按批读取本地索引，利用已经归一化的向量计算相似度。"""
        import numpy as np
        queries = np.asarray(vectors, dtype=np.float32)
        offset = 0
        while ids:
            batch = self.col.get(where={"paper_id": {"$in": list(ids)}}, offset=offset, limit=256,
                                 include=["documents", "metadatas", "embeddings"])
            if not batch["ids"]:
                break
            scores = np.max(np.asarray(batch["embeddings"]) @ queries.T, axis=1).clip(-1., 1.)
            for cid, meta, text, score in zip(batch["ids"], batch["metadatas"], batch["documents"], scores):
                yield dict(meta, chunk_id=cid, excerpt=text, score=float(score))
            offset += len(batch["ids"])
            if len(batch["ids"]) < 256:
                break
