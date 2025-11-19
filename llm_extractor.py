"""
Streaming LLM-Based Knowledge Graph Extractor
Memory-efficient processing with direct Neo4j import
"""

import json
import re
import time
import logging
from typing import Iterator, Dict, List, Any
import requests
from collections import defaultdict

logger = logging.getLogger(__name__)


class StreamingLLMExtractor:
    """
    Memory-efficient LLM extractor that processes chunks and streams to Neo4j
    Never loads full dataset into memory
    """
    
    def __init__(self, config):
        """Initialize with configuration"""
        self.config = config
        self.api_key = config.OPENROUTER_API_KEY
        self.model = config.LLM_MODEL
        self.api_url = f"{config.OPENROUTER_BASE_URL}/chat/completions"
        
        self.entity_counter = 0
        self.relationship_counter = 0
        
        # Statistics
        self.stats = {
            'chunks_processed': 0,
            'api_calls': 0,
            'entities_extracted': 0,
            'relationships_extracted': 0,
            'errors': 0,
            'total_tokens': 0
        }
        
        logger.info(f"✅ Initialized StreamingLLMExtractor with model: {self.model}")
    
    def extract_from_chunks(self, chunks: Iterator[dict]) -> Iterator[Dict[str, List]]:
        """
        Extract entities and relationships from text chunks
        Yields batches of entities and relationships
        
        Args:
            chunks: Iterator of text chunks
            
        Yields:
            Dict with 'entities' and 'relationships' lists
        """
        entity_buffer = []
        relationship_buffer = []
        
        entity_dedup = set()  # Track seen entities for deduplication
        
        for chunk in chunks:
            try:
                # Extract from chunk
                extraction = self._extract_from_chunk(chunk)
                
                if not extraction:
                    continue
                
                # Add chunk metadata to entities and relationships
                chunk_id = chunk.get('chunk_id', 0)
                source = chunk.get('source_file', 'unknown')
                
                # Process entities
                for entity in extraction.get('entities', []):
                    # Generate unique ID
                    entity_key = f"{entity.get('text', '')}_{entity.get('type', '')}"
                    
                    # Deduplicate
                    if entity_key in entity_dedup:
                        continue
                    
                    entity_dedup.add(entity_key)
                    
                    # Enrich entity
                    entity['id'] = f"ent_{self.entity_counter}"
                    entity['chunk_id'] = chunk_id
                    entity['source'] = source
                    entity['block_id'] = chunk.get('doc_id', 0)
                    
                    # Normalize confidence
                    if 'confidence' not in entity or entity['confidence'] is None:
                        entity['confidence'] = 0.85
                    
                    entity_buffer.append(entity)
                    self.entity_counter += 1
                    self.stats['entities_extracted'] += 1
                
                # Process relationships
                for rel in extraction.get('relationships', []):
                    # Generate unique ID
                    rel['id'] = f"rel_{self.relationship_counter}"
                    rel['chunk_id'] = chunk_id
                    rel['source'] = source
                    rel['block_id'] = chunk.get('doc_id', 0)
                    
                    # Normalize confidence
                    if 'confidence' not in rel or rel['confidence'] is None:
                        rel['confidence'] = 0.80
                    
                    relationship_buffer.append(rel)
                    self.relationship_counter += 1
                    self.stats['relationships_extracted'] += 1
                
                self.stats['chunks_processed'] += 1
                
                # Yield batch if buffer is full
                if len(entity_buffer) >= self.config.MAX_MEMORY_ENTITIES:
                    logger.info(f"💾 Yielding batch: {len(entity_buffer)} entities, {len(relationship_buffer)} relationships")
                    yield {
                        'entities': entity_buffer,
                        'relationships': relationship_buffer
                    }
                    entity_buffer = []
                    relationship_buffer = []
                
                # Small delay to avoid rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error processing chunk {chunk.get('chunk_id', 'unknown')}: {e}")
                self.stats['errors'] += 1
                continue
        
        # Yield remaining items
        if entity_buffer or relationship_buffer:
            logger.info(f"💾 Yielding final batch: {len(entity_buffer)} entities, {len(relationship_buffer)} relationships")
            yield {
                'entities': entity_buffer,
                'relationships': relationship_buffer
            }
    
    def _extract_from_chunk(self, chunk: dict) -> Dict[str, List]:
        """Extract from a single chunk using LLM"""
        text = chunk.get('text', '')
        
        if not text or len(text.strip()) < 50:
            return {'entities': [], 'relationships': []}
        
        # Prepare prompt
        user_prompt = self.config.EXTRACTION_USER_PROMPT_TEMPLATE.format(text=text)
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.config.EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": self.config.LLM_TEMPERATURE,
            "max_tokens": self.config.LLM_MAX_TOKENS,
            "response_format": {"type": "json_object"}
        }
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/kg-extraction",
            "X-Title": "KG Extraction System"
        }
        
        try:
            response = requests.post(
                self.api_url,
                json=payload,
                headers=headers,
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            content = result['choices'][0]['message']['content']
            
            # Track token usage
            if 'usage' in result:
                self.stats['total_tokens'] += result['usage'].get('total_tokens', 0)
            
            self.stats['api_calls'] += 1
            
            # Parse extraction
            extraction = self._parse_llm_response(content)
            
            logger.debug(f"Extracted {len(extraction.get('entities', []))} entities, "
                        f"{len(extraction.get('relationships', []))} relationships from chunk")
            
            return extraction
            
        except requests.exceptions.RequestException as e:
            logger.error(f"API call failed: {e}")
            if hasattr(e, 'response') and e.response is not None:
                logger.error(f"Response: {e.response.text[:500]}")
            return {'entities': [], 'relationships': []}
        except Exception as e:
            logger.error(f"Extraction error: {e}")
            return {'entities': [], 'relationships': []}
    
    def _parse_llm_response(self, response_text: str) -> Dict:
        """Parse LLM JSON response with robust error handling"""
        # Remove markdown code blocks
        response_text = response_text.strip()
        response_text = re.sub(r'```json\s*', '', response_text)
        response_text = re.sub(r'```\s*', '', response_text)
        
        try:
            # Try direct parse
            data = json.loads(response_text)
            if 'entities' in data or 'relationships' in data:
                return {
                    'entities': data.get('entities', []),
                    'relationships': data.get('relationships', [])
                }
        except json.JSONDecodeError:
            pass
        
        # Try to extract JSON object
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(0))
                return {
                    'entities': data.get('entities', []),
                    'relationships': data.get('relationships', [])
                }
            except json.JSONDecodeError:
                pass
        
        logger.warning("Failed to parse LLM response, returning empty")
        return {'entities': [], 'relationships': []}
    
    def get_statistics(self) -> dict:
        """Get extraction statistics"""
        return self.stats.copy()