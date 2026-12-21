"""Validate / test the AbrarAI knowledge base.

The live app embeds knowledge_base.txt at startup with
sentence-transformers/all-MiniLM-L6-v2 + FAISS IndexFlatIP, so no
prebuilt index file is committed. Run this to verify chunking and
retrieval quality before uploading a refreshed knowledge_base.txt:

    python build_index.py            # chunk stats + retrieval tests
    python build_index.py --write    # also write index.faiss + chunks.json
"""

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
KB_FILE = HERE / "knowledge_base.txt"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TEST_QUESTIONS = [
    "Who is Syed Abrar Hussain Shah?",
    "What projects has Syed built?",
    "What are Syed's technical skills?",
    "How can I contact Syed?",
    "Is Syed looking for an internship?",
    "What certificates and education does Syed have?",
]


def split_into_chunks(text: str) -> list[str]:
    """Same section-aware chunking as app.py."""
    sections, current = [], []
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^#{1,3}\s+", stripped) and current:
            block = "\n".join(current).strip()
            if block:
                sections.append(block)
            current = [stripped]
        else:
            current.append(line)
    if current:
        block = "\n".join(current).strip()
        if block:
            sections.append(block)

    chunks = []
    for section in sections:
        section = re.sub(r"\n{3,}", "\n\n", section).strip()
        if len(section) <= 1800:
            chunks.append(section)
            continue
        current_chunk = ""
        for paragraph in [p.strip() for p in section.split("\n\n") if p.strip()]:
            candidate = f"{current_chunk}\n\n{paragraph}".strip()
            if len(candidate) <= 1800:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = paragraph
        if current_chunk:
            chunks.append(current_chunk)
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true",
                        help="also write index.faiss and chunks.json")
    args = parser.parse_args()

    text = KB_FILE.read_text(encoding="utf-8").strip()
    chunks = split_into_chunks(text)
    print(f"knowledge_base.txt: {len(text)} chars, {len(chunks)} chunks")
    for chunk in chunks:
        heading = chunk.splitlines()[0][:70]
        print(f"  [{len(chunk):4d}] {heading}")

    from sentence_transformers import SentenceTransformer
    import faiss

    model = SentenceTransformer(EMBEDDING_MODEL)
    embeddings = model.encode(
        chunks, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    print(f"FAISS index: {index.ntotal} vectors, dim {embeddings.shape[1]}")

    for question in TEST_QUESTIONS:
        q = model.encode([question], convert_to_numpy=True,
                         normalize_embeddings=True,
                         show_progress_bar=False).astype("float32")
        distances, indices = index.search(q, 3)
        print(f"\nQ: {question}")
        for score, idx in zip(distances[0], indices[0]):
            heading = chunks[int(idx)].splitlines()[0]
            print(f"  {float(score):.3f}  {heading}")

    if args.write:
        faiss.write_index(index, str(HERE / "index.faiss"))
        (HERE / "chunks.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\nWrote index.faiss and chunks.json (local test artifacts only; "
              "the app rebuilds embeddings at startup).")


if __name__ == "__main__":
    main()
