"""
Streaming Neo4j Connector
Memory-efficient direct import from extraction stream
"""

import logging
from typing import Iterator, Dict, List
from neo4j import GraphDatabase
from tqdm import tqdm

logger = logging.getLogger(__name__)


class StreamingNeo4jConnector:
    """
    Streams extraction results directly to Neo4j
    Processes batches without accumulating in memory
    """
    
    def __init__(self, config):
        """Initialize with configuration"""
        self.config = config
        self.uri = config.NEO4J_URI
        self.username = config.NEO4J_USERNAME
        self.password = config.NEO4J_PASSWORD
        
        self.driver = None
        
        # Statistics
        self.stats = {
            'entities_imported': 0,
            'relationships_imported': 0,
            'batches_processed': 0,
            'errors': 0
        }
    
    def connect(self):
        """Connect to Neo4j"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.username, self.password),
                max_connection_lifetime=3600,
                max_connection_pool_size=50
            )
            
            # Test connection
            with self.driver.session() as session:
                session.run("RETURN 1")
            
            logger.info(f"✅ Connected to Neo4j at {self.uri}")
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to connect to Neo4j: {e}")
            return False
    
    def disconnect(self):
        """Close connection"""
        if self.driver:
            self.driver.close()
            logger.info("Disconnected from Neo4j")
    
    def setup_database(self):
        """Setup database - clear if configured and create constraints"""
        with self.driver.session() as session:
            # Clear database if configured
            if self.config.CLEAR_DATABASE:
                logger.info("🗑️  Clearing existing data...")
                session.run("MATCH (n) DETACH DELETE n")
                logger.info("✅ Database cleared")
            
            # Create constraints
            try:
                session.run("""
                    CREATE CONSTRAINT entity_id IF NOT EXISTS 
                    FOR (e:Entity) REQUIRE e.id IS UNIQUE
                """)
                logger.info("✅ Created entity ID constraint")
            except Exception as e:
                logger.warning(f"Constraint warning: {e}")
    
    def stream_import(self, extraction_stream: Iterator[Dict[str, List]]):
        """
        Import extraction results from stream
        Processes batches as they arrive without accumulating
        
        Args:
            extraction_stream: Iterator yielding {'entities': [...], 'relationships': [...]}
        """
        logger.info("🚀 Starting streaming import to Neo4j...")
        
        with self.driver.session() as session:
            for batch in extraction_stream:
                try:
                    entities = batch.get('entities', [])
                    relationships = batch.get('relationships', [])
                    
                    if entities:
                        self._import_entity_batch(session, entities)
                        self.stats['entities_imported'] += len(entities)
                    
                    if relationships:
                        self._import_relationship_batch(session, relationships)
                        self.stats['relationships_imported'] += len(relationships)
                    
                    self.stats['batches_processed'] += 1
                    
                    logger.info(f"📦 Batch {self.stats['batches_processed']}: "
                              f"{len(entities)} entities, {len(relationships)} rels imported")
                    
                except Exception as e:
                    logger.error(f"Error importing batch: {e}")
                    self.stats['errors'] += 1
                    continue
        
        logger.info(f"✅ Streaming import complete: "
                   f"{self.stats['entities_imported']} entities, "
                   f"{self.stats['relationships_imported']} relationships")
    
    def _import_entity_batch(self, session, entities: List[Dict]):
        """Import a batch of entities"""
        # Normalize entities for Neo4j
        entity_batch = []
        
        for ent in entities:
            # Extract properties
            properties = ent.get('properties', {})
            
            entity_data = {
                'id': str(ent.get('id')),
                'text': str(ent.get('text', '')),
                'normalized': str(ent.get('normalized', ent.get('text', ''))),
                'type': str(ent.get('type', 'ENTITY')),
                'confidence': float(ent.get('confidence', 0.85)),
                'source': str(ent.get('source', '')),
                'chunk_id': int(ent.get('chunk_id', 0)),
                'block_id': int(ent.get('block_id', 0)),
                # Flatten properties as separate fields
                **{f"prop_{k}": str(v) for k, v in properties.items() if v is not None}
            }
            
            entity_batch.append(entity_data)
        
        # Batch import using UNWIND
        query = """
        UNWIND $entities AS entity
        MERGE (e:Entity {id: entity.id})
        SET e.text = entity.text,
            e.normalized = entity.normalized,
            e.type = entity.type,
            e.confidence = entity.confidence,
            e.source = entity.source,
            e.chunk_id = entity.chunk_id,
            e.block_id = entity.block_id,
            e += entity
        """
        
        session.run(query, entities=entity_batch)
    
    def _import_relationship_batch(self, session, relationships: List[Dict]):
        """Import a batch of relationships"""
        # Normalize relationships for Neo4j
        rel_batch = []
        
        for rel in relationships:
            # Get subject and object IDs
            subject_id = rel.get('subject_id')
            if isinstance(subject_id, dict):
                subject_id = subject_id.get('id')
            
            object_id = rel.get('object_id')
            if isinstance(object_id, dict):
                object_id = object_id.get('id')
            
            if not subject_id or not object_id:
                continue
            
            # Extract properties
            properties = rel.get('properties', {})
            
            rel_type = str(rel.get('predicate', 'RELATED')).upper()
            rel_type = rel_type.replace(' ', '_').replace('-', '_')
            
            rel_data = {
                'subject_id': str(subject_id),
                'object_id': str(object_id),
                'type': rel_type,
                'confidence': float(rel.get('confidence', 0.80)),
                'chunk_id': int(rel.get('chunk_id', 0)),
                'block_id': int(rel.get('block_id', 0)),
                # Flatten properties
                **{f"prop_{k}": str(v) for k, v in properties.items() if v is not None}
            }
            
            rel_batch.append(rel_data)
        
        if not rel_batch:
            return
        
        # Batch import relationships
        query = """
        UNWIND $relationships AS rel
        MATCH (s:Entity {id: rel.subject_id})
        MATCH (o:Entity {id: rel.object_id})
        MERGE (s)-[r:RELATED {
            type: rel.type,
            confidence: rel.confidence,
            chunk_id: rel.chunk_id,
            block_id: rel.block_id
        }]->(o)
        SET r += rel
        """
        
        session.run(query, relationships=rel_batch)
    
    def create_indexes(self):
        """Create indexes AFTER import for performance"""
        logger.info("📑 Creating indexes (this may take 1-2 minutes)...")
        
        with self.driver.session() as session:
            indexes = [
                ("CREATE INDEX entity_text_idx IF NOT EXISTS FOR (e:Entity) ON (e.text)", "text"),
                ("CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.type)", "type"),
                ("CREATE INDEX entity_normalized_idx IF NOT EXISTS FOR (e:Entity) ON (e.normalized)", "normalized"),
                ("CREATE INDEX entity_confidence_idx IF NOT EXISTS FOR (e:Entity) ON (e.confidence)", "confidence"),
                ("""CREATE FULLTEXT INDEX entity_fulltext_idx IF NOT EXISTS 
                   FOR (e:Entity) ON EACH [e.text, e.normalized, e.type]""", "fulltext")
            ]
            
            for idx_query, name in indexes:
                try:
                    session.run(idx_query)
                    logger.info(f"  ✓ Created {name} index")
                except Exception as e:
                    logger.warning(f"Index {name}: {e}")
        
        logger.info("✅ All indexes created")
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        with self.driver.session() as session:
            # Entity count
            result = session.run("MATCH (n:Entity) RETURN count(n) as count")
            entity_count = result.single()['count']
            
            # Relationship count
            result = session.run("MATCH ()-[r:RELATED]->() RETURN count(r) as count")
            rel_count = result.single()['count']
            
            # Entity types
            result = session.run("""
                MATCH (n:Entity)
                RETURN n.type as type, count(*) as count
                ORDER BY count DESC
                LIMIT 10
            """)
            entity_types = result.data()
            
            # Relationship types
            result = session.run("""
                MATCH ()-[r:RELATED]->()
                RETURN r.type as type, count(*) as count
                ORDER BY count DESC
                LIMIT 10
            """)
            rel_types = result.data()
            
            return {
                'total_entities': entity_count,
                'total_relationships': rel_count,
                'top_entity_types': entity_types,
                'top_relationship_types': rel_types,
                **self.stats
            }
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.disconnect()