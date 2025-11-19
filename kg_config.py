"""
Configuration for Memory-Efficient LLM-Based Knowledge Graph Extraction
Optimized for 2-8GB RAM with chunking and streaming
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# =============================================================================
# API CONFIGURATION
# =============================================================================
OPENROUTER_API_KEY = os.getenv('OPENROUTER_API_KEY')
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Free, high-quality model
LLM_MODEL = "openai/gpt-oss-120b"  
# Alternatives:
# - "google/gemini-flash-1.5-8b" (faster, cheaper)
# - "meta-llama/llama-3.1-70b-instruct" (good quality)

LLM_TEMPERATURE = 0.1  # Low for consistent extraction
LLM_MAX_TOKENS = 4000

# =============================================================================
# NEO4J CONFIGURATION
# =============================================================================
NEO4J_URI = os.getenv('NEO4J_URI', 'bolt://localhost:7693')
NEO4J_USERNAME = os.getenv('NEO4J_USERNAME', 'neo4j')
NEO4J_PASSWORD = os.getenv('NEO4J_PASSWORD', '12345678')

# =============================================================================
# MEMORY OPTIMIZATION SETTINGS
# =============================================================================
# Chunk size for processing (characters)
CHUNK_SIZE = 4000  # ~1000 tokens per chunk
CHUNK_OVERLAP = 400  # Overlap to maintain context

# Batch sizes for Neo4j import
ENTITY_BATCH_SIZE = 500  # Small batches for low memory
RELATIONSHIP_BATCH_SIZE = 200

# Maximum items to keep in memory before flushing to Neo4j
MAX_MEMORY_ENTITIES = 2000
MAX_MEMORY_RELATIONSHIPS = 1000

# =============================================================================
# EXTRACTION SETTINGS
# =============================================================================
# Minimum confidence threshold
MIN_CONFIDENCE = 0.6

# Clear Neo4j database before import
CLEAR_DATABASE = True

# Entity types to extract (flexible - LLM can add more)
ENTITY_TYPES = [
    "ORGANIZATION", "PERSON", "PRODUCT", "SERVICE", "LOCATION",
    "DATE", "MONEY", "PROCESS", "TECHNOLOGY", "RISK", "COMPLIANCE",
    "CONTRACT", "SUPPLIER", "DEPARTMENT", "STANDARD", "REGULATION"
]

# Relationship types (flexible - LLM can add more)
RELATIONSHIP_TYPES = [
    "PROVIDES", "MANAGES", "REPORTS_TO", "LOCATED_IN", "PART_OF",
    "REQUIRES", "RELATED_TO", "CERTIFIED_BY", "COMPLIES_WITH",
    "SUPPLIES", "CONTRACTS_WITH", "RESPONSIBLE_FOR", "OWNED_BY"
]

# =============================================================================
# PROMPTS
# =============================================================================
EXTRACTION_SYSTEM_PROMPT = """You are an expert knowledge graph extraction system specializing in business, procurement, and organizational data.

Your task is to extract COMPREHENSIVE and DETAILED entities and relationships from text.

CRITICAL INSTRUCTIONS:
1. Extract EVERY meaningful entity - be exhaustive, not selective
2. Create relationships between ALL related entities
3. Use descriptive relationship types that capture the semantic meaning
4. Include ALL attributes and properties found in the text
5. Assign confidence scores (0.0-1.0) based on clarity and certainty
6. If predefined types don't fit, CREATE NEW appropriate types

ENTITY EXTRACTION:
- Extract: organizations, people, products, services, locations, dates, amounts, processes, technologies, risks, standards, contracts, suppliers, departments, regulations
- Include: full text, normalized name, type, all properties, confidence
- Be exhaustive - don't skip entities

RELATIONSHIP EXTRACTION:
- Connect ALL related entities
- Use semantic relationship types (e.g., "PROVIDES_SERVICE_TO", "CERTIFIED_UNDER", "MANAGED_BY")
- Include context, source sentence, confidence
- Create bidirectional relationships when appropriate

OUTPUT FORMAT (JSON):
{
  "entities": [
    {
      "id": "unique_id",
      "text": "exact text from source",
      "normalized": "canonical form",
      "type": "ENTITY_TYPE",
      "properties": {
        "attribute1": "value1",
        "attribute2": "value2"
      },
      "confidence": 0.95
    }
  ],
  "relationships": [
    {
      "subject_id": "entity1_id",
      "predicate": "RELATIONSHIP_TYPE",
      "object_id": "entity2_id",
      "properties": {
        "context": "supporting text",
        "source_sentence": "original sentence"
      },
      "confidence": 0.90
    }
  ]
}

REMEMBER: Be EXHAUSTIVE. Extract EVERYTHING. Create detailed, rich knowledge graphs."""

EXTRACTION_USER_PROMPT_TEMPLATE = """Extract ALL entities and relationships from this text. Be comprehensive and detailed.

TEXT CHUNK:
{text}

Return ONLY valid JSON with entities and relationships arrays. No markdown, no explanations."""

# =============================================================================
# LOGGING
# =============================================================================
LOG_LEVEL = "INFO"  # DEBUG, INFO, WARNING, ERROR
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"