"""下载 Tshitoyan et al. Nature 2019 官方预训练 Word2vec。

这三份文件就是论文训练好的模型，不是重新从 330 万摘要训出来的替代品。
来源：https://github.com/materialsintelligence/mat2vec
"""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data_sample" / "mat2vec"

FILES = {
    "pretrained_embeddings": "https://storage.googleapis.com/mat2vec/pretrained_embeddings",
    "pretrained_embeddings.wv.vectors.npy": (
        "https://storage.googleapis.com/mat2vec/pretrained_embeddings.wv.vectors.npy"
    ),
    "pretrained_embeddings.trainables.syn1neg.npy": (
        "https://storage.googleapis.com/mat2vec/pretrained_embeddings.trainables.syn1neg.npy"
    ),
}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"下载 {url}\n  → {dest}")

    def _hook(block, block_size, total):
        if total <= 0:
            return
        done = min(block * block_size, total)
        pct = 100.0 * done / total
        print(f"\r  {pct:5.1f}%  {done / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, _hook)
    print()
    tmp.replace(dest)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = OUT / name
        if dest.is_file() and dest.stat().st_size > 1000:
            print(f"已存在，跳过: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        try:
            _download(url, dest)
        except Exception as e:
            print(f"失败: {e}", file=sys.stderr)
            print(
                "请手动下载后放到 data_sample/mat2vec/ ：\n"
                "  pretrained_embeddings\n"
                "  pretrained_embeddings.wv.vectors.npy\n"
                "  pretrained_embeddings.trainables.syn1neg.npy",
                file=sys.stderr,
            )
            return 1
    print("完成。权重目录:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
