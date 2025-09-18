# backend/vector_store.py
import os
import faiss
import numpy as np
import pickle
from typing import List, Dict

class FaissVectorStore:
    """
    A minimal FAISS-backed vector store that persists vectors + metadata to disk.
    Stores:
      - vectors.npy
      - metas.pkl
      - faiss.index
    """
    def __init__(self, dim:int, path:str = "vs_store"):
        self.dim = dim
        self.path = path
        os.makedirs(self.path, exist_ok=True)
        self.index_file = os.path.join(self.path, "faiss.index")
        self.vecs_file = os.path.join(self.path, "vectors.npy")
        self.meta_file = os.path.join(self.path, "metas.pkl")

        # try load
        if os.path.exists(self.index_file):
            self.index = faiss.read_index(self.index_file)
            with open(self.meta_file, "rb") as f:
                self.metas = pickle.load(f)
            self.vectors = np.load(self.vecs_file)
        else:
            self.index = faiss.IndexFlatIP(dim)  # inner product (use normalized vectors)
            self.metas = []  # list of dicts
            self.vectors = np.zeros((0, dim), dtype='float32')

    def add(self, embeddings: np.ndarray, metas: List[Dict]):
        """
        embeddings: (n, dim) float32 (assumed normalized)
        metas: list length n
        """
        assert embeddings.shape[1] == self.dim
        self.index.add(embeddings)
        self.vectors = np.vstack([self.vectors, embeddings])
        self.metas.extend(metas)
        self._persist()

    def search(self, q_emb: np.ndarray, k:int = 5):
        """
        q_emb shape (1, dim) normalized
        returns list of (meta, score)
        """
        D, I = self.index.search(q_emb, k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if idx < 0 or idx >= len(self.metas):
                continue
            results.append((self.metas[idx], float(score)))
        return results

    def _persist(self):
        faiss.write_index(self.index, self.index_file)
        np.save(self.vecs_file, self.vectors)
        with open(self.meta_file, "wb") as f:
            pickle.dump(self.metas, f)
