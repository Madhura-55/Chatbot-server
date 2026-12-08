import pytest

from chatbot.rag.chunking import Document, chunk_document, est_tokens, load_documents
from chatbot.rag.embeddings import HashingEmbedder
from chatbot.rag.index import build_index, load_index
from chatbot.rag.retriever import Retriever, reciprocal_rank_fusion

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_chunks_keep_heading_path_and_size():
    text = "# Policy\n\n## Refunds\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 80 for i in range(8))
    chunks = chunk_document(Document("p", "Policy", text), max_tokens=200, overlap_tokens=30)
    assert len(chunks) > 1
    assert all(c.heading == "Refunds" for c in chunks)
    assert all(est_tokens(c.text) <= 200 + 30 + 10 for c in chunks)
    # Overlap: the start of chunk 2 repeats the end of chunk 1.
    assert chunks[1].text[:40].split()[0] in chunks[0].text


def test_nested_headings():
    doc = Document("p", "Privacy", "# Privacy\n\n## Info\n\n### Cookies\n\nWe use cookies.\n\n## Rights\n\nYou may ask.")
    heads = [c.heading for c in chunk_document(doc)]
    assert heads == ["Info > Cookies", "Rights"]


def test_rrf_prefers_items_ranked_well_by_both():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] == 1 and {i for i, _ in fused} == {1, 2, 3, 4}


def test_policy_corpus_loads():
    docs = load_documents("data/policies")
    ids = {d.doc_id for d in docs}
    assert {"return_policy", "shipping_policy", "payment_policy", "seller_policy"} <= ids


async def test_build_index_is_incremental_and_searchable(settings):
    emb = HashingEmbedder()
    first = build_index(settings, emb, contextualize=False)
    assert first.meta["chunks"] == len(first.chunks) > 20
    loaded = load_index(settings.index_dir)
    assert loaded is not None and len(loaded.chunks) == len(first.chunks)

    r = Retriever(loaded, emb)
    hits = await r.search("free shipping above 499", k=3, use_rerank=False)
    assert any(h.chunk.doc_id == "shipping_policy" for h in hits)
    hits = await r.search("commission on fashion", k=3, use_rerank=False)
    assert hits[0].chunk.doc_id == "seller_policy"
