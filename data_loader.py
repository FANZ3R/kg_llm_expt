"""
Memory-Efficient Data Loader
Loads multiple file formats without keeping everything in memory
"""

import json
import logging
from pathlib import Path
from typing import Iterator, Dict
import pandas as pd

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Loads data from multiple formats with streaming support
    Returns iterator to avoid memory issues
    """
    
    SUPPORTED_FORMATS = {
        '.json': 'json',
        '.txt': 'text',
        '.csv': 'csv',
        '.xlsx': 'excel',
        '.xls': 'excel'
    }
    
    def __init__(self, min_text_length: int = 50):
        """Initialize loader"""
        self.min_text_length = min_text_length
        self.stats = {
            'files_processed': 0,
            'documents_loaded': 0,
            'total_characters': 0
        }
    
    def load_from_directory(self, directory_path: str) -> Iterator[Dict]:
        """
        Load all supported files from directory
        
        Yields:
            Document dict with 'text' and metadata
        """
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.error(f"Directory not found: {directory_path}")
            return
        
        logger.info(f"📂 Loading data from: {directory_path}")
        
        for file_path in directory.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                try:
                    logger.info(f"  Loading: {file_path.name}")
                    
                    # Load file and yield documents
                    for doc in self._load_file(file_path):
                        yield doc
                        self.stats['documents_loaded'] += 1
                        self.stats['total_characters'] += len(doc.get('text', ''))
                    
                    self.stats['files_processed'] += 1
                    
                except Exception as e:
                    logger.error(f"  Error loading {file_path.name}: {e}")
                    continue
        
        logger.info(f"✅ Loaded {self.stats['documents_loaded']} documents from "
                   f"{self.stats['files_processed']} files")
    
    def _load_file(self, file_path: Path) -> Iterator[Dict]:
        """Load documents from a single file"""
        ext = file_path.suffix.lower()
        
        if ext == '.json':
            yield from self._load_json(file_path)
        elif ext == '.txt':
            yield from self._load_text(file_path)
        elif ext == '.csv':
            yield from self._load_csv(file_path)
        elif ext in ['.xlsx', '.xls']:
            yield from self._load_excel(file_path)
    
    def _load_json(self, file_path: Path) -> Iterator[Dict]:
        """Load JSON file - handles both single objects and arrays"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if isinstance(data, list):
                for idx, item in enumerate(data):
                    text = self._extract_text_from_dict(item)
                    if text and len(text) >= self.min_text_length:
                        yield {
                            'text': text,
                            'source_file': file_path.name,
                            'source_type': 'json',
                            'index': idx,
                            'metadata': item if isinstance(item, dict) else {}
                        }
            
            elif isinstance(data, dict):
                text = self._extract_text_from_dict(data)
                if text and len(text) >= self.min_text_length:
                    yield {
                        'text': text,
                        'source_file': file_path.name,
                        'source_type': 'json',
                        'index': 0,
                        'metadata': data
                    }
        
        except Exception as e:
            logger.error(f"Error loading JSON {file_path}: {e}")
    
    def _load_text(self, file_path: Path) -> Iterator[Dict]:
        """Load plain text file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split into paragraphs
            paragraphs = [p.strip() for p in content.split('\n\n')]
            
            for idx, text in enumerate(paragraphs):
                if len(text) >= self.min_text_length:
                    yield {
                        'text': text,
                        'source_file': file_path.name,
                        'source_type': 'text',
                        'index': idx,
                        'metadata': {'paragraph': idx + 1}
                    }
        
        except Exception as e:
            logger.error(f"Error loading text {file_path}: {e}")
    
    def _load_csv(self, file_path: Path) -> Iterator[Dict]:
        """Load CSV file - processes in chunks to save memory"""
        try:
            # Process in chunks
            chunk_size = 1000
            
            for chunk_idx, chunk_df in enumerate(pd.read_csv(file_path, chunksize=chunk_size)):
                # Find text columns
                text_cols = [col for col in chunk_df.columns
                           if any(kw in col.lower() for kw in ['text', 'content', 'description', 'body'])]
                
                if not text_cols:
                    text_cols = [col for col in chunk_df.columns if chunk_df[col].dtype == 'object']
                
                for row_idx, row in chunk_df.iterrows():
                    text_parts = [str(row[col]) for col in text_cols 
                                if pd.notna(row[col]) and str(row[col]).strip()]
                    text = ' '.join(text_parts)
                    
                    if text and len(text) >= self.min_text_length:
                        yield {
                            'text': text,
                            'source_file': file_path.name,
                            'source_type': 'csv',
                            'index': row_idx,
                            'metadata': row.to_dict()
                        }
        
        except Exception as e:
            logger.error(f"Error loading CSV {file_path}: {e}")
    
    def _load_excel(self, file_path: Path) -> Iterator[Dict]:
        """Load Excel file"""
        try:
            df = pd.read_excel(file_path)
            
            # Find text columns
            text_cols = [col for col in df.columns
                       if any(kw in col.lower() for kw in ['text', 'content', 'description', 'body'])]
            
            if not text_cols:
                text_cols = [col for col in df.columns if df[col].dtype == 'object']
            
            for row_idx, row in df.iterrows():
                text_parts = [str(row[col]) for col in text_cols 
                            if pd.notna(row[col]) and str(row[col]).strip()]
                text = ' '.join(text_parts)
                
                if text and len(text) >= self.min_text_length:
                    yield {
                        'text': text,
                        'source_file': file_path.name,
                        'source_type': 'excel',
                        'index': row_idx,
                        'metadata': row.to_dict()
                    }
        
        except Exception as e:
            logger.error(f"Error loading Excel {file_path}: {e}")
    
    def _extract_text_from_dict(self, data: Dict) -> str:
        """Extract text from dictionary"""
        if isinstance(data, str):
            return data
        
        if isinstance(data, dict):
            # Look for common text fields
            for key in ['text', 'content', 'description', 'body', 'message', 'value']:
                if key in data and data[key]:
                    return str(data[key])
            
            # Concatenate all string values
            text_values = []
            for v in data.values():
                if isinstance(v, (str, int, float)) and str(v).strip():
                    text_values.append(str(v))
            
            return ' '.join(text_values)
        
        return str(data)
    
    def get_statistics(self) -> Dict:
        """Get loader statistics"""
        return self.stats.copy()