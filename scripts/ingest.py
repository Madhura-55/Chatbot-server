"""Build the policy search index.

    python -m scripts.ingest              # incremental: only new or changed chunks
    python -m scripts.ingest --force      # rebuild everything
    python -m scripts.ingest --no-batch   # regular requests instead of the Batches API
    python -m scripts.ingest --no-context # skip contextual retrieval

Steps: chunk data/policies/*.md -> ask the helper model for each chunk's situating context
(Message Batches API by default) -> embed -> save to INDEX_DIR. BM25 is built at load time.
"""
import argparse

import anthropic

from chatbot.config import get_settings
from chatbot.rag.embeddings import make_embedder
from chatbot.rag.index import build_index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-batch", action="store_true")
    ap.add_argument("--no-context", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    client = anthropic.Anthropic(api_key=s.anthropic_api_key) if s.anthropic_api_key else None
    data = build_index(s, make_embedder(s), client=client, contextualize=not args.no_context,
                       use_batches=False if args.no_batch else None, force=args.force)
    print(f"Indexed {len(data.chunks)} chunks ({data.meta['with_context']} with context) "
          f"from {len(data.meta['documents'])} documents into {s.index_dir}")


if __name__ == "__main__":
    main()
