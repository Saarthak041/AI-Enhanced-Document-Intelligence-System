import os
from pypdf import PdfReader
from backend.config import DEFAULT_CHUNK_SIZE, DEFAULT_CHUNK_OVERLAP

def extract_text_from_pdf(file_path: str) -> list[dict]:
    """
    Extracts text from a PDF file and returns a list of dictionaries with text and page metadata.
    """
    pages_content = []
    try:
        reader = PdfReader(file_path)
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                pages_content.append({
                    "text": text.strip(),
                    "page_number": page_num + 1
                })
    except Exception as e:
        print(f"[DocProcessor] Error reading PDF {file_path}: {e}")
    return pages_content

def extract_text_from_txt(file_path: str) -> str:
    """
    Extracts text from a text file.
    """
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except Exception as e:
        print(f"[DocProcessor] Error reading TXT {file_path}: {e}")
        return ""

class RecursiveCharacterTextSplitter:
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> list[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        
        if not separators:
            # If no separators left, force-split by chunk size
            return [text[i:i + self.chunk_size] for i in range(0, len(text), self.chunk_size - self.chunk_overlap)]

        separator = separators[0]
        splits = text.split(separator)
        
        # Merge splits into chunks that respect chunk_size and chunk_overlap
        chunks = []
        current_chunk = []
        current_length = 0
        
        for split in splits:
            split_len = len(split)
            # If a single split is larger than the chunk size, split it recursively with remaining separators
            if split_len > self.chunk_size:
                # Flush current chunk first
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                    current_chunk = []
                    current_length = 0
                
                sub_splits = self._split(split, separators[1:])
                chunks.extend(sub_splits)
            else:
                # Check if adding this split exceeds chunk_size
                # Account for separator length if joining
                sep_len = len(separator) if current_chunk else 0
                if current_length + sep_len + split_len > self.chunk_size:
                    if current_chunk:
                        chunks.append(separator.join(current_chunk))
                    
                    # Start new chunk with overlap if possible
                    # Keep track of overlap by pulling items from the end of current_chunk
                    overlap_chunk = []
                    overlap_len = 0
                    for item in reversed(current_chunk):
                        item_sep_len = len(separator) if overlap_chunk else 0
                        if overlap_len + item_sep_len + len(item) <= self.chunk_overlap:
                            overlap_chunk.insert(0, item)
                            overlap_len += item_sep_len + len(item)
                        else:
                            break
                    
                    current_chunk = overlap_chunk
                    current_length = overlap_len
                
                current_chunk.append(split)
                sep_len = len(separator) if len(current_chunk) > 1 else 0
                current_length += sep_len + split_len
        
        if current_chunk:
            chunks.append(separator.join(current_chunk))
            
        return [c.strip() for c in chunks if c.strip()]

def process_document(file_path: str, filename: str, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> list[dict]:
    """
    Loads a file, chunks it, and returns a list of chunk dicts containing text and metadata.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    
    _, ext = os.path.splitext(file_path.lower())
    
    if ext == ".pdf":
        pages = extract_text_from_pdf(file_path)
        chunk_idx = 0
        for page_data in pages:
            page_text = page_data["text"]
            page_num = page_data["page_number"]
            page_splits = splitter.split_text(page_text)
            
            for split in page_splits:
                chunks.append({
                    "id": f"{filename}_chunk_{chunk_idx}",
                    "text": split,
                    "metadata": {
                        "source": filename,
                        "page": page_num,
                        "chunk_idx": chunk_idx
                    }
                })
                chunk_idx += 1
    else:  # Treat as TXT
        full_text = extract_text_from_txt(file_path)
        splits = splitter.split_text(full_text)
        for chunk_idx, split in enumerate(splits):
            chunks.append({
                "id": f"{filename}_chunk_{chunk_idx}",
                "text": split,
                "metadata": {
                    "source": filename,
                    "page": None,
                    "chunk_idx": chunk_idx
                }
            })
            
    return chunks
