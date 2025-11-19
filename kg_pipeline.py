"""
Memory-Efficient LLM-Based Knowledge Graph Pipeline
Main orchestrator that ties everything together
"""

import logging
import time
from datetime import datetime

# Import components
import kg_config as config
from data_loader import DataLoader
from chunker import MemoryEfficientChunker
from llm_extractor import StreamingLLMExtractor
from neo4j_connector import StreamingNeo4jConnector

# Setup logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT
)
logger = logging.getLogger(__name__)


class KnowledgeGraphPipeline:
    """
    Main pipeline orchestrator
    Coordinates streaming processing from data to Neo4j
    """
    
    def __init__(self, data_directory: str):
        """
        Initialize pipeline
        
        Args:
            data_directory: Path to directory containing input data files
        """
        self.data_directory = data_directory
        self.config = config
        
        # Initialize components
        self.loader = DataLoader(min_text_length=50)
        self.chunker = MemoryEfficientChunker(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP
        )
        self.extractor = StreamingLLMExtractor(config)
        self.neo4j = StreamingNeo4jConnector(config)
        
        # Statistics
        self.start_time = None
        self.end_time = None
    
    def run(self):
        """
        Execute the complete pipeline
        
        Flow:
        1. Load documents from directory (streaming)
        2. Chunk documents (streaming)
        3. Extract entities/relationships with LLM (streaming)
        4. Import to Neo4j (streaming)
        5. Create indexes
        6. Report statistics
        """
        self.start_time = time.time()
        
        logger.info("="*80)
        logger.info("🚀 MEMORY-EFFICIENT LLM-BASED KNOWLEDGE GRAPH PIPELINE")
        logger.info("="*80)
        logger.info(f"Data Directory: {self.data_directory}")
        logger.info(f"LLM Model: {config.LLM_MODEL}")
        logger.info(f"Chunk Size: {config.CHUNK_SIZE} chars")
        logger.info(f"Max Memory: {config.MAX_MEMORY_ENTITIES} entities / {config.MAX_MEMORY_RELATIONSHIPS} rels")
        logger.info("="*80)
        
        try:
            # Stage 1: Connect to Neo4j
            logger.info("\n📡 Stage 1: Connecting to Neo4j...")
            if not self.neo4j.connect():
                raise ConnectionError("Failed to connect to Neo4j")
            
            self.neo4j.setup_database()
            
            # Stage 2: Load documents (streaming)
            logger.info("\n📂 Stage 2: Loading documents...")
            documents = self.loader.load_from_directory(self.data_directory)
            
            # Stage 3: Chunk documents (streaming)
            logger.info("\n✂️  Stage 3: Chunking documents...")
            chunks = self.chunker.chunk_documents(documents)
            
            # Stage 4: Extract with LLM (streaming)
            logger.info("\n🤖 Stage 4: Extracting with LLM...")
            logger.info("This will take time depending on data size and API speed...")
            extraction_stream = self.extractor.extract_from_chunks(chunks)
            
            # Stage 5: Stream to Neo4j
            logger.info("\n💾 Stage 5: Streaming to Neo4j...")
            self.neo4j.stream_import(extraction_stream)
            
            # Stage 6: Create indexes
            logger.info("\n📑 Stage 6: Creating indexes...")
            self.neo4j.create_indexes()
            
            self.end_time = time.time()
            
            # Stage 7: Report statistics
            self._report_statistics()
            
            logger.info("\n✅ PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info("="*80)
            
        except KeyboardInterrupt:
            logger.warning("\n⚠️  Pipeline interrupted by user")
            self._report_statistics()
            raise
        
        except Exception as e:
            logger.error(f"\n❌ Pipeline failed: {e}", exc_info=True)
            self._report_statistics()
            raise
        
        finally:
            self.neo4j.disconnect()
    
    def _report_statistics(self):
        """Generate and display comprehensive statistics"""
        duration = (self.end_time or time.time()) - self.start_time
        
        # Get statistics from all components
        loader_stats = self.loader.get_statistics()
        extractor_stats = self.extractor.get_statistics()
        neo4j_stats = self.neo4j.get_statistics()
        
        logger.info("\n" + "="*80)
        logger.info("📊 PIPELINE STATISTICS")
        logger.info("="*80)
        
        # Timing
        logger.info(f"\n⏱️  TIMING:")
        logger.info(f"  Total Duration: {duration:.2f} seconds ({duration/60:.1f} minutes)")
        
        # Data Loading
        logger.info(f"\n📂 DATA LOADING:")
        logger.info(f"  Files Processed: {loader_stats['files_processed']}")
        logger.info(f"  Documents Loaded: {loader_stats['documents_loaded']}")
        logger.info(f"  Total Characters: {loader_stats['total_characters']:,}")
        
        # Extraction
        logger.info(f"\n🤖 LLM EXTRACTION:")
        logger.info(f"  Chunks Processed: {extractor_stats['chunks_processed']}")
        logger.info(f"  API Calls Made: {extractor_stats['api_calls']}")
        logger.info(f"  Total Tokens Used: {extractor_stats['total_tokens']:,}")
        logger.info(f"  Entities Extracted: {extractor_stats['entities_extracted']:,}")
        logger.info(f"  Relationships Extracted: {extractor_stats['relationships_extracted']:,}")
        logger.info(f"  Errors: {extractor_stats['errors']}")
        
        # Neo4j Import
        logger.info(f"\n💾 NEO4J IMPORT:")
        logger.info(f"  Batches Processed: {neo4j_stats['batches_processed']}")
        logger.info(f"  Entities Imported: {neo4j_stats['entities_imported']:,}")
        logger.info(f"  Relationships Imported: {neo4j_stats['relationships_imported']:,}")
        logger.info(f"  Import Errors: {neo4j_stats['errors']}")
        
        # Database Statistics
        logger.info(f"\n📈 DATABASE STATISTICS:")
        logger.info(f"  Total Entities: {neo4j_stats['total_entities']:,}")
        logger.info(f"  Total Relationships: {neo4j_stats['total_relationships']:,}")
        
        # Top entity types
        if neo4j_stats.get('top_entity_types'):
            logger.info(f"\n🏷️  TOP ENTITY TYPES:")
            for item in neo4j_stats['top_entity_types'][:10]:
                logger.info(f"    {item['type']}: {item['count']:,}")
        
        # Top relationship types
        if neo4j_stats.get('top_relationship_types'):
            logger.info(f"\n🔗 TOP RELATIONSHIP TYPES:")
            for item in neo4j_stats['top_relationship_types'][:10]:
                logger.info(f"    {item['type']}: {item['count']:,}")
        
        # Performance metrics
        if duration > 0:
            logger.info(f"\n⚡ PERFORMANCE:")
            logger.info(f"  Chunks/minute: {extractor_stats['chunks_processed'] / (duration/60):.1f}")
            logger.info(f"  Entities/second: {neo4j_stats['entities_imported'] / duration:.1f}")
            logger.info(f"  Relationships/second: {neo4j_stats['relationships_imported'] / duration:.1f}")
        
        logger.info("\n" + "="*80)


def main():
    """Main entry point"""
    import sys
    
    # Get data directory from command line or use default
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        data_dir = "data/raw"
    
    logger.info(f"Using data directory: {data_dir}")
    
    # Create and run pipeline
    pipeline = KnowledgeGraphPipeline(data_dir)
    pipeline.run()


if __name__ == "__main__":
    main()