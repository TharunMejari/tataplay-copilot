"""Part D task 4: retrieval-augmented policy assistant (reusable module).

chunk_text() splits the policy files, build_collection() embeds them into an in-memory Chroma collection with
cosine distance, retrieve() returns the top-k chunks, and answer() / answer_ungrounded() call the model.
copilot.py imports retrieve(). The evaluation lives in part_d_rag.py.
"""
import os

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICY_DIR = os.path.join("data", "policies")
MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_NAME = "policies_400_60"
# Midpoint between the lowest answerable (0.3340) and highest unanswerable (0.3037) top-1 similarity measured by
# part_d_rag.py on the 16 questions of policy_eval.csv; part_d_rag.py recomputes it and asserts it still agrees.
THRESHOLD = 0.3188
FALLBACK = "I don't have enough information to answer that."
SYSTEM_GROUNDED = ("POLICY ASSISTANT. Answer using only the context below. If the context does not contain the "
                   "answer, say you do not have enough information.")
SYSTEM_UNGROUNDED = "POLICY ASSISTANT. Answer the question."

EMBEDDER_USED = None                   # set by _embedding_function(): which embedding function was actually loaded
_client = None
_default_collection = None


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters starting every size - overlap characters.

    A start position is used only while start + overlap < len(text), so no chunk holds only text already
    covered by the previous chunk.
    """
    step = size - overlap
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policies():
    """Return {file name: text} for every .txt file in data/policies/, in alphabetical order."""
    out = {}
    for name in sorted(os.listdir(POLICY_DIR)):
        if name.endswith(".txt"):
            with open(os.path.join(POLICY_DIR, name), encoding="utf-8") as f:
                out[name] = f.read()
    return out


def _embedding_function():
    """Return the sentence-transformers embedding function, or Chroma's ONNX build of the same model as a fallback."""
    global EMBEDDER_USED
    try:
        import sentence_transformers  # noqa: F401  (only checks that it is installed)
        EMBEDDER_USED = f"SentenceTransformerEmbeddingFunction({MODEL_NAME})"
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=MODEL_NAME)
    except ImportError:
        EMBEDDER_USED = "ONNXMiniLM_L6_V2 (sentence-transformers not installed)"
        return embedding_functions.ONNXMiniLM_L6_V2()


def _get_client():
    """Return one shared in-memory Chroma client."""
    global _client
    if _client is None:
        _client = chromadb.Client()
    return _client


def build_collection(size=400, overlap=60, name=DEFAULT_NAME):
    """Chunk the five policy files and store them in a fresh in-memory Chroma collection with cosine distance.

    Chunk ids are "<file>::<i>", metadata is {source, chunk}. An existing collection of the same name is replaced.
    """
    client = _get_client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name=name, embedding_function=_embedding_function(),
                                   metadata={"hnsw:space": "cosine"})
    ids, docs, metas = [], [], []
    for source, text in load_policies().items():
        for i, chunk in enumerate(chunk_text(text, size, overlap)):
            ids.append(f"{source}::{i}")
            docs.append(chunk)
            metas.append({"source": source, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def default_collection():
    """Return the cached 400/60 collection, building it on first use."""
    global _default_collection
    if _default_collection is None:
        _default_collection = build_collection()
    return _default_collection


def retrieve(query, k=3, collection=None):
    """Return the top-k chunks for `query` as a list of {source, similarity (= 1 - cosine distance), text}."""
    col = collection if collection is not None else default_collection()
    res = col.query(query_texts=[query], n_results=k)
    return [{"source": m["source"], "similarity": 1.0 - d, "text": t}
            for m, d, t in zip(res["metadatas"][0], res["distances"][0], res["documents"][0])]


def context_block(hits):
    """Format chunks as [<file>] newline chunk, separated by blank lines."""
    return "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)


def answer(question, k=3, collection=None, threshold=THRESHOLD):
    """Grounded answer: fallback sentence without a model call when the best similarity is below the threshold.

    Returns {"answer", "sources", "top_similarity", "called_model"}.
    """
    hits = retrieve(question, k, collection)
    best = hits[0]["similarity"] if hits else float("-inf")
    sources = [h["source"] for h in hits]
    if best < threshold:
        return {"answer": FALLBACK, "sources": sources, "top_similarity": best, "called_model": False}
    user = f"CONTEXT:\n{context_block(hits)}\nQUESTION:\n{question}"
    reply = call_llm([{"role": "system", "content": SYSTEM_GROUNDED}, {"role": "user", "content": user}])
    return {"answer": reply, "sources": sources, "top_similarity": best, "called_model": True}


def answer_ungrounded(question):
    """Ungrounded baseline: the question alone, no retrieved context and no threshold."""
    return call_llm([{"role": "system", "content": SYSTEM_UNGROUNDED}, {"role": "user", "content": question}])
