import torch
from transformers import AutoTokenizer, AutoModel
from backend.config import EMBEDDING_MODEL_NAME, DEVICE

class EmbeddingEngine:
    def __init__(self):
        self.tokenizer = None
        self.model = None

    def _lazy_load(self):
        if self.model is None:
            print(f"[EmbeddingEngine] Loading model '{EMBEDDING_MODEL_NAME}' onto {DEVICE}...")
            self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL_NAME)
            self.model = AutoModel.from_pretrained(EMBEDDING_MODEL_NAME)
            self.model.to(DEVICE)
            self.model.eval()
            print("[EmbeddingEngine] Model loaded successfully.")

    def _mean_pooling(self, model_output, attention_mask):
        # First element of model_output contains all token embeddings
        token_embeddings = model_output[0] 
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
        return sum_embeddings / sum_mask

    def get_embeddings(self, texts: list[str]) -> torch.Tensor:
        """
        Generates L2-normalized embeddings for a list of texts using PyTorch.
        Returns a PyTorch Tensor of shape (len(texts), embedding_dim) on CPU.
        """
        if not texts:
            return torch.empty((0, 384))  # all-MiniLM-L6-v2 produces 384-dimensional embeddings
            
        self._lazy_load()
        
        # Tokenize sentences
        encoded_input = self.tokenizer(
            texts, 
            padding=True, 
            truncation=True, 
            max_length=512, 
            return_tensors='pt'
        )
        
        # Move inputs to target device
        encoded_input = {k: v.to(DEVICE) for k, v in encoded_input.items()}
        
        # Compute token embeddings
        with torch.no_grad():
            model_output = self.model(**encoded_input)
            
        # Perform mean pooling
        sentence_embeddings = self._mean_pooling(model_output, encoded_input['attention_mask'])
        
        # Normalize embeddings to unit length (L2 norm)
        sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
        
        # Return embeddings on CPU for easy storage/handling
        return sentence_embeddings.cpu()

# Singleton instance
embedding_engine = EmbeddingEngine()
