"""
Memory-Efficient Text Chunker
Splits large texts into manageable chunks with overlap
"""

from typing import List, Iterator
import logging

logger = logging.getLogger(__name__)


class MemoryEfficientChunker:
    """
    Chunks text efficiently for low-memory environments
    Uses generator pattern to avoid loading everything into memory
    """
    
    def __init__(self, chunk_size: int = 4000, chunk_overlap: int = 400):
        """
        Initialize chunker
        
        Args:
            chunk_size: Maximum characters per chunk
            chunk_overlap: Characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
    def chunk_text(self, text: str) -> Iterator[dict]:
        """
        Chunk text into overlapping segments
        
        Yields:
            dict with 'text', 'chunk_id', 'start_pos', 'end_pos'
        """
        if not text or len(text) < 10:
            return
        
        text_length = len(text)
        start = 0
        chunk_id = 0
        
        while start < text_length:
            end = start + self.chunk_size
            
            # If not at the end, try to break at sentence boundary
            if end < text_length:
                # Look for sentence endings
                search_start = max(start, end - 200)
                sentence_end = self._find_sentence_boundary(text, search_start, end)
                if sentence_end > start:
                    end = sentence_end
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                yield {
                    'text': chunk_text,
                    'chunk_id': chunk_id,
                    'start_pos': start,
                    'end_pos': end,
                    'length': len(chunk_text)
                }
                
                chunk_id += 1
            
            # Move forward with overlap
            start = end - self.chunk_overlap if end < text_length else text_length
            
            # Prevent infinite loop
            if start >= end:
                break
    
    def _find_sentence_boundary(self, text: str, start: int, end: int) -> int:
        """Find nearest sentence boundary before end position"""
        # Look for sentence endings
        sentence_endings = ['. ', '.\n', '! ', '!\n', '? ', '?\n']
        
        best_pos = end
        for ending in sentence_endings:
            pos = text.rfind(ending, start, end)
            if pos > start and pos < best_pos:
                best_pos = pos + len(ending)
        
        return best_pos if best_pos > start else end
    
    def chunk_documents(self, documents: List[dict]) -> Iterator[dict]:
        """
        Chunk multiple documents efficiently
        
        Args:
            documents: List of dicts with 'text' and optional metadata
            
        Yields:
            Chunk dict with text and combined metadata
        """
        for doc_id, doc in enumerate(documents):
            text = doc.get('text', '')
            
            if not text:
                continue
            
            # Extract metadata
            metadata = {k: v for k, v in doc.items() if k != 'text'}
            
            for chunk in self.chunk_text(text):
                # Combine chunk with document metadata
                chunk_with_meta = {
                    **chunk,
                    'doc_id': doc_id,
                    'source_file': metadata.get('source_file', 'unknown'),
                    'source_type': metadata.get('source_type', 'unknown'),
                    **metadata
                }
                
                yield chunk_with_meta
    
    def estimate_chunks(self, text: str) -> int:
        """Estimate number of chunks without actually chunking"""
        if not text:
            return 0
        
        effective_chunk_size = self.chunk_size - self.chunk_overlap
        return max(1, (len(text) + effective_chunk_size - 1) // effective_chunk_size)
    
    def get_statistics(self) -> dict:
        """Get chunker statistics"""
        return {
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'effective_chunk_size': self.chunk_size - self.chunk_overlap
        }