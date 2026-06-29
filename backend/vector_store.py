import os
import torch
import backend.config as cfg

class PyTorchVectorStore:
    def __init__(self):
        self.chunks = []
        self.embeddings = torch.empty((0, 384), dtype=torch.float32)
        self.load()

    def load(self):
        """
        Loads the vector store from disk.
        """
        if os.path.exists(cfg.INDEX_PATH):
            try:
                # Load with weights_only=False since we trust our own data and it contains standard python dicts/lists
                data = torch.load(cfg.INDEX_PATH, map_location="cpu")
                self.chunks = data.get("chunks", [])
                self.embeddings = data.get("embeddings", torch.empty((0, 384), dtype=torch.float32))
                print(f"[VectorStore] Loaded {len(self.chunks)} chunks from {cfg.INDEX_PATH}")
            except Exception as e:
                print(f"[VectorStore] Error loading index, initializing empty: {e}")
                self.chunks = []
                self.embeddings = torch.empty((0, 384), dtype=torch.float32)
        else:
            print(f"[VectorStore] No index found at {cfg.INDEX_PATH}, initialized empty vector store.")
            self.chunks = []
            self.embeddings = torch.empty((0, 384), dtype=torch.float32)

    def save(self):
        """
        Saves the vector store to disk.
        """
        try:
            # Ensure the directory exists
            os.makedirs(os.path.dirname(cfg.INDEX_PATH), exist_ok=True)
            data = {
                "chunks": self.chunks,
                "embeddings": self.embeddings
            }
            torch.save(data, cfg.INDEX_PATH)
            print(f"[VectorStore] Saved {len(self.chunks)} chunks to {cfg.INDEX_PATH}")
        except Exception as e:
            print(f"[VectorStore] Error saving index: {e}")

    def add_documents(self, new_chunks: list[dict], new_embeddings: torch.Tensor):
        """
        Appends new chunks and concatenates their embeddings to the PyTorch tensor.
        """
        if not new_chunks:
            return
            
        self.chunks.extend(new_chunks)
        
        if self.embeddings.shape[0] == 0:
            self.embeddings = new_embeddings
        else:
            self.embeddings = torch.cat([self.embeddings, new_embeddings], dim=0)
            
        self.save()

    def delete_document(self, filename: str) -> bool:
        """
        Deletes all chunks and embeddings associated with a specific file source.
        Returns True if any documents were deleted, False otherwise.
        """
        if not self.chunks:
            return False

        # Find indices of chunks to keep
        indices_to_keep = [i for i, chunk in enumerate(self.chunks) if chunk["metadata"]["source"] != filename]
        indices_to_delete = [i for i, chunk in enumerate(self.chunks) if chunk["metadata"]["source"] == filename]

        if not indices_to_delete:
            return False

        # Update chunks list
        self.chunks = [self.chunks[i] for i in indices_to_keep]

        # Update embeddings tensor
        if not self.chunks:
            self.embeddings = torch.empty((0, 384), dtype=torch.float32)
        else:
            # Reconstruct the embedding tensor keeping only index indices_to_keep
            keep_tensor = torch.tensor(indices_to_keep, dtype=torch.long)
            self.embeddings = torch.index_select(self.embeddings, 0, keep_tensor)

        self.save()
        return True

    def search(self, query_embedding: torch.Tensor, k: int = 4) -> list[dict]:
        """
        Performs cosine similarity search using PyTorch tensor operations.
        Returns top-k matching chunks with similarity scores.
        """
        if self.embeddings.shape[0] == 0:
            return []

        # Ensure k is not larger than available chunks
        k = min(k, self.embeddings.shape[0])

        # Query embedding shape: (1, 384) or (384,)
        # Ensure it is 2D: (1, 384)
        if query_embedding.dim() == 1:
            query_embedding = query_embedding.unsqueeze(0)

        # Since embeddings and query are L2 normalized, cosine similarity is just the dot product:
        # similarities shape: (num_chunks,)
        similarities = torch.matmul(self.embeddings, query_embedding.T).squeeze(1)

        # Get top-k similarities and their indices
        top_scores, top_indices = torch.topk(similarities, k=k)

        results = []
        for score, idx_tensor in zip(top_scores.tolist(), top_indices.tolist()):
            chunk = self.chunks[idx_tensor]
            results.append({
                "id": chunk["id"],
                "text": chunk["text"],
                "metadata": chunk["metadata"],
                "score": float(score)
            })
            
        return results

    def get_documents(self) -> list[dict]:
        """
        Returns list of unique documents and their details.
        """
        docs_dict = {}
        for chunk in self.chunks:
            source = chunk["metadata"]["source"]
            if source not in docs_dict:
                docs_dict[source] = {
                    "filename": source,
                    "chunks_count": 0,
                    "pages": set(),
                }
            docs_dict[source]["chunks_count"] += 1
            if chunk["metadata"].get("page"):
                docs_dict[source]["pages"].add(chunk["metadata"]["page"])
                
        # Format for response
        return [
            {
                "filename": doc["filename"],
                "chunks_count": doc["chunks_count"],
                "pages_count": len(doc["pages"]) if doc["pages"] else 1,
                "pages_list": sorted(list(doc["pages"])) if doc["pages"] else []
            }
            for doc in docs_dict.values()
        ]

# Singleton instance
vector_store = PyTorchVectorStore()
