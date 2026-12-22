"""在 CPU 上加载模型。E5 的提问和文献需要使用不同前缀。"""
from pathlib import Path
import os
from config import E5, ROOT


class Encoder:
    def __init__(self, cfg):
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(cfg.threads)
        self.batch = cfg.batch
        self.e5 = "e5" in cfg.embedding.lower()
        model = cfg.embedding
        if model == E5:
            model = ROOT / "models" / "multilingual-e5-small"
            if not (model / "model.safetensors").is_file():
                raise FileNotFoundError("请先运行 download_model.py 下载并校验本地 E5 模型。")
        elif (ROOT / model).is_dir():
            model = ROOT / model
        self.net = SentenceTransformer(str(model), device="cpu", local_files_only=Path(model).is_dir(),
                                       trust_remote_code=False)
        self.limit = self.net.max_seq_length
        self.tokenizer = self.net.tokenizer

    def _encode(self, texts, prefix):
        items = [prefix + s if self.e5 else s for s in texts]
        return self.net.encode(items, batch_size=self.batch, normalize_embeddings=True,
                               show_progress_bar=False, convert_to_numpy=True).tolist()

    def passages(self, texts):
        return self._encode(texts, "passage: ")

    def query(self, question):
        return self._encode([question], "query: ")[0]
