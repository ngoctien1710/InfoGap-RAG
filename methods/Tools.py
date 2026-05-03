import os
import json
from rank_bm25 import BM25Okapi
class Tools:
    def __init__(self):
        self.current_qid = None
        self.chunk_dir = "/home/tientn/TIEN/best/InforGap-RAG/chunks"
    def set_qid(self, qid):
        """Set current question id"""
        self.current_qid = qid
    # =========================
    # RETRIEVER FUNCTION
    # =========================
    def retriever(self, query, top_k=5):
        if self.current_qid is None:
            return "QID not set."
        file_path = os.path.join(self.chunk_dir, f"{self.current_qid}.json")
        if not os.path.exists(file_path):
            return f"No chunk file for qid: {self.current_qid}"
        # load chunks
        with open(file_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        if not chunks:
            return "Empty chunk file."
        # BM25 indexing
        tokenized_chunks = [c.lower().split() for c in chunks]
        bm25 = BM25Okapi(tokenized_chunks)
        # query scoring
        scores = bm25.get_scores(query.lower().split())
        # ranking
        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )
        # top-k results
        results = []
        for idx, _ in ranked[:top_k]:
            results.append(chunks[idx])

        return results