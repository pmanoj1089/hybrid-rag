import os
from neo4j import GraphDatabase
from PyPDF2 import PdfReader
from typing import List, Dict
import re
from openai import OpenAI
from dotenv import load_dotenv
import json

load_dotenv()

class KnowledgeGraph:
    def __init__(self, uri: str, username: str, password: str, pdf_path: str = None):
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self.openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        
        if pdf_path and os.path.exists(pdf_path):
            # Check if knowledge graph already has data
            if not self.has_data():
                print(f"Processing PDF for Knowledge Graph: {pdf_path}")
                self.process_pdf(pdf_path)
            else:
                print("Knowledge Graph already contains data. Skipping processing.")
    
    def has_data(self) -> bool:
        """Check if the knowledge graph already has entities"""
        with self.driver.session() as session:
            result = session.run("MATCH (n:Entity) RETURN count(n) as count")
            record = result.single()
            count = record['count'] if record else 0
            print(f"Knowledge Graph contains {count} entities")
            return count > 0
    
    def close(self):
        self.driver.close()
    
    def extract_entities_and_relations(self, text: str, page_num: int) -> List[Dict]:
        """Extract entities and relationships using OpenAI"""
        # Split into chunks if text is too long
        max_chunk_size = 3000
        if len(text) > max_chunk_size:
            # Process first chunk only to avoid too many API calls
            text = text[:max_chunk_size]
        
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": """Extract entities and relationships from the text. 
                    Return a JSON array of objects with: subject (entity name), relation (relationship type), object (related entity).
                    Focus on key concepts, technologies, processes, and their relationships.
                    Example: [{"subject": "Apache Kafka", "relation": "IS_A", "object": "Distributed Streaming Platform"}]"""},
                    {"role": "user", "content": f"Extract entities and relationships from:\n\n{text}"}
                ],
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # Try multiple possible keys for the entities list
            entities = (result.get('entities', []) or 
                       result.get('relationships', []) or 
                       result.get('relations', []) or
                       result.get('data', []) or
                       [])
            
            # If result is a list directly, use it
            if isinstance(result, list):
                entities = result
            
            print(f"  Extracted {len(entities)} entities from page {page_num}")
            
            # Ensure proper format
            formatted_entities = []
            for item in entities:
                if isinstance(item, dict) and 'subject' in item and 'object' in item:
                    formatted_entities.append({
                        'subject': str(item['subject'])[:100],
                        'relation': str(item.get('relation', 'RELATES_TO'))[:50],
                        'object': str(item['object'])[:200],
                        'page': page_num
                    })
            
            return formatted_entities
        except Exception as e:
            print(f"Entity extraction error on page {page_num}: {e}")
            return []
    
    def process_pdf(self, pdf_path: str):
        """Extract text from PDF and build knowledge graph"""
        reader = PdfReader(pdf_path)
        print(f"Processing {len(reader.pages)} pages for Knowledge Graph...")
        
        with self.driver.session() as session:
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if text.strip():
                    print(f"  Extracting entities from page {page_num + 1}...")
                    entities = self.extract_entities_and_relations(text, page_num + 1)
                    
                    for entity in entities:
                        # Create proper entity-to-entity relationships
                        session.run(
                            """
                            MERGE (s:Entity {name: $subject})
                            MERGE (o:Entity {name: $object})
                            MERGE (s)-[r:RELATIONSHIP {type: $relation, page: $page}]->(o)
                            SET r.type = $relation
                            """,
                            subject=entity['subject'],
                            object=entity['object'],
                            relation=entity['relation'],
                            page=entity['page']
                        )
        
        print("Knowledge Graph processing complete!")
    
    def query(self, query_text: str, limit: int = 5) -> List[Dict]:
        """Query the knowledge graph"""
        with self.driver.session() as session:
            # First, check what data exists
            count_result = session.run("MATCH (e:Entity) RETURN count(e) as count")
            entity_count = count_result.single()['count']
            print(f"Total entities in KG: {entity_count}")
            
            if entity_count == 0:
                print("Knowledge Graph is empty!")
                return []
            
            # Extract key terms from query
            search_terms = query_text.lower().split()
            print(f"Searching KG for terms: {search_terms}")
            
            # Try multiple search strategies
            results = []
            
            # Strategy 1: Search with full query
            result = session.run(
                """
                MATCH (e1:Entity)-[r]->(e2:Entity)
                WHERE toLower(e1.name) CONTAINS toLower($search_term) 
                   OR toLower(e2.name) CONTAINS toLower($search_term)
                   OR toLower(r.type) CONTAINS toLower($search_term)
                RETURN e1.name as subject, r.type as relation, e2.name as object, r.page as page
                ORDER BY r.page
                LIMIT $limit
                """,
                search_term=query_text,
                limit=limit
            )
            
            for record in result:
                results.append({
                    'entity': record['subject'],
                    'content': f"{record['subject']} {record['relation']} {record['object']}",
                    'page': record['page'],
                    'relation': record['relation'],
                    'object': record['object']
                })
            
            # Strategy 2: If no results, try with individual terms
            if not results and len(search_terms) > 0:
                print("No results with full query, trying individual terms...")
                for term in search_terms[:3]:  # Try first 3 terms
                    if len(term) > 2:  # Skip very short terms
                        result = session.run(
                            """
                            MATCH (e1:Entity)-[r]->(e2:Entity)
                            WHERE toLower(e1.name) CONTAINS $term 
                               OR toLower(e2.name) CONTAINS $term
                            RETURN e1.name as subject, r.type as relation, e2.name as object, r.page as page
                            LIMIT $limit
                            """,
                            term=term.lower(),
                            limit=limit
                        )
                        
                        for record in result:
                            results.append({
                                'entity': record['subject'],
                                'content': f"{record['subject']} {record['relation']} {record['object']}",
                                'page': record['page'],
                                'relation': record['relation'],
                                'object': record['object']
                            })
                        
                        if results:
                            break
            
            print(f"KG query returned {len(results)} results")
            return results[:limit]
