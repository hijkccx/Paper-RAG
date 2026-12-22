"""优先按段落和中英文句号切分，再用模型的分词器核对长度。"""
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_pages(pages, encoder, cfg):
    def tokens(text):
        return len(encoder.tokenizer.encode(text, add_special_tokens=False, verbose=False))

    size = min(cfg.chunk_size, encoder.limit - 8)
    if cfg.overlap >= size:
        raise ValueError("当前模型的输入上限过短，请调低 CHUNK_OVERLAP。")
    splitter = RecursiveCharacterTextSplitter(
        # PDF 换行常出现在句子和公式内部，优先保留完整的特征定义。
        separators=["\n\n", "。", ". ", "\n", "；", "，", " ", ""], keep_separator="end",
        chunk_size=size, chunk_overlap=cfg.overlap, length_function=tokens,
    )
    chunks = []
    for number, text in enumerate(pages, 1):
        for piece in splitter.split_text(text):
            # 单独分词再拼接可能改变词元数。按字符位置二次切分，避免静默截断。
            pending = [piece]
            while pending:
                part = pending.pop()
                if tokens(part) > size:
                    cut = len(part) // 2
                    pending.extend([part[cut:], part[:cut]])
                elif part.strip():
                    chunks.append((number, part.strip()))
    return chunks
