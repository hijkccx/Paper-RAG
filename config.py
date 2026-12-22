"""集中读取项目配置。启动目录不影响数据库或模型的位置。"""
import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent
E5 = "intfloat/multilingual-e5-small"


@dataclass(frozen=True)
class Settings:
    data: Path = ROOT / "data"
    embedding: str = E5
    batch: int = 8
    threads: int = 4
    chunk_size: int = 350
    overlap: int = 50
    top_k: int = 5
    min_score: float = 0.80
    history_turns: int = 5
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    temperature: float = 0.1
    api_key: str = field(default="", repr=False)

    def __post_init__(self):
        if not 0 <= self.overlap < self.chunk_size or self.chunk_size < 32:
            raise ValueError("CHUNK_SIZE 至少为 32，CHUNK_OVERLAP 应更小且非负。")
        if not 1 <= self.top_k <= 20 or not -1 <= self.min_score <= 1:
            raise ValueError("TOP_K 需在 1~20 之间，MIN_SCORE 需在 -1~1 之间。")
        if self.batch < 1 or self.threads < 1 or not 0 <= self.history_turns <= 20:
            raise ValueError("批量大小和线程数必须为正数，历史轮数为 0~20。")

    def _index_name(self, version):
        identity = f"{version}|{self.embedding}|{self.chunk_size}|{self.overlap}"
        return "papers_" + hashlib.sha256(identity.encode()).hexdigest()[:16]

    @property
    def index_name(self):
        return self._index_name("v3")

    @property
    def previous_index_name(self):
        return self._index_name("v2")

    def needs_layout_upgrade(self, name):
        return name in {self._index_name("v1"), self.previous_index_name}

    @classmethod
    def load(cls):
        env = {**dotenv_values(ROOT / ".env", encoding="utf-8-sig"), **os.environ}
        return cls(
            data=Path(env.get("PAPER_RAG_DATA") or ROOT / "data").resolve(),
            embedding=env.get("EMBEDDING_MODEL") or E5,
            batch=int(env.get("BATCH_SIZE") or 8),
            threads=int(env.get("CPU_THREADS") or 4),
            chunk_size=int(env.get("CHUNK_SIZE") or 350),
            overlap=int(env.get("CHUNK_OVERLAP") or 50),
            top_k=int(env.get("TOP_K") or 5),
            min_score=float(env.get("MIN_SCORE") or cls.min_score),
            history_turns=int(env.get("HISTORY_TURNS") or 5),
            base_url=env.get("BASE_URL") or cls.base_url,
            model=env.get("MODEL_NAME") or cls.model,
            temperature=float(env.get("TEMPERATURE") or 0.1),
            api_key=(env.get("API_KEY") or "").strip(),
        )
