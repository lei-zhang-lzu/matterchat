"""按论文方法在本地语料上训一个小 Word2vec（skip-gram + 负采样）。

完整复现需要约 150 万篇无机摘要；本脚本只验证训练流程。
查询请用官方预训练权重（scripts/download_mat2vec.py）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def iter_sentences(corpus: Path):
    for line in corpus.read_text(encoding="utf-8").splitlines():
        line = line.strip().lower()
        if line:
            yield line.split()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--corpus",
        type=Path,
        default=ROOT / "data_sample" / "mat2vec_corpus" / "example.txt",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data_sample" / "mat2vec" / "local_example",
    )
    p.add_argument("--dim", type=int, default=50)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()
    if not args.corpus.is_file():
        raise SystemExit(f"语料不存在: {args.corpus}")

    from gensim.models import Word2Vec

    sentences = list(iter_sentences(args.corpus))
    model = Word2Vec(
        sentences=sentences,
        vector_size=args.dim,
        window=8,
        min_count=1,
        sg=1,
        negative=15,
        epochs=args.epochs,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    print(f"已保存 {args.out}  vocab={len(model.wv)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
