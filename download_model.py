"""下载固定版本 E5 模型。只接收通过完整性检查的公开权重和配置。"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

TARGET = Path(__file__).resolve().parent / "models" / "multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
SOURCES = [
    "https://modelscope.cn/models/intfloat/multilingual-e5-small/resolve/master/",
    f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/",
]
FILES = {
    "model.safetensors": "1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
    "config.json": "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "sentencepiece.bpe.model": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865",
    "special_tokens_map.json": "d05497f1da52c5e09554c0cd874037a083e1dc1b9cfd48034d1c717f1afc07a7",
    "tokenizer_config.json": "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    dest = TARGET / name
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists() and digest(dest) == FILES[name]:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    for base in SOURCES * 2:
        try:
            print("Downloading", name, base.split("/")[2], flush=True)
            headers = {"User-Agent": "Paper-RAG/1.0"}
            if tmp.exists() and tmp.stat().st_size:
                headers["Range"] = f"bytes={tmp.stat().st_size}-"
            with urlopen(Request(base + name, headers=headers), timeout=90) as response:
                with tmp.open("ab" if response.status == 206 else "wb") as f:
                    shutil.copyfileobj(response, f, 1024 * 512)
            if digest(tmp) == FILES[name]:
                tmp.replace(dest)
                print("Verified", name, flush=True)
                return
            tmp.unlink()
        except OSError as exc:
            print(name, type(exc).__name__, str(exc)[:100], flush=True)
            if getattr(exc, "code", None) == 416:
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download and verify {name}. Run download_model.py again.")


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, FILES))
    print("All model files verified.")
