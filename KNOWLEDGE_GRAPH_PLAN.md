# Knowledge Graph Enhancement Plan

## Overview

Add a knowledge graph layer to the Legal RAG system to capture and query **relationships** between entities—not just extract entities in isolation. This enables powerful queries like "Who sued whom?", "What agencies regulate which programs?", and "Show all legal actions involving Madison Shockley."

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         DOCUMENT INGESTION                               │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
                                ▼
        ┌───────────────────────────────────────────────┐
        │              DUAL EXTRACTION                   │
        ├─────────────────────┬─────────────────────────┤
        │   Chunk Embeddings  │   Entity + Relations    │
        │   (existing)        │   (NEW - LLM-powered)   │
        └─────────┬───────────┴───────────┬─────────────┘
                  │                       │
                  ▼                       ▼
        ┌─────────────────┐     ┌─────────────────────┐
        │     Qdrant      │     │       Neo4j         │
        │  Vector Store   │     │   Knowledge Graph   │
        └─────────┬───────┘     └──────────┬──────────┘
                  │                        │
                  └──────────┬─────────────┘
                             ▼
                ┌─────────────────────────────┐
                │      HYBRID RAG QUERY       │
                │  Vector + Graph + Keyword   │
                └─────────────────────────────┘
```

## Technology Stack

| Component | Technology | Rationale |
|-----------|------------|-----------|
| Graph Database | **Neo4j Community** | Industry standard, Cypher queries, excellent Python driver, free |
| Extraction | **GPT-4o / Claude** | LLM-powered relationship extraction from legal text |
| Entity Resolution | **Custom + Embeddings** | Match "DCR" with "Department of Cannabis Regulation" |
| Visualization | **Neo4j Browser / Streamlit** | Built-in Neo4j viz + custom UI |

---

## Step 1: Add Neo4j Infrastructure

### Files to Create/Modify

- **`docker-compose.yml`** - Add Neo4j service
- **`src/config.py`** - Add Neo4j connection settings
- **`pyproject.toml`** - Add `neo4j` dependency

### Docker Compose Addition

```yaml
neo4j:
  image: neo4j:5.15-community
  container_name: legal-rag-neo4j
  ports:
    - "7474:7474"  # Browser UI
    - "7687:7687"  # Bolt protocol
  environment:
    - NEO4J_AUTH=neo4j/legalrag2024
    - NEO4J_PLUGINS=["apoc"]
  volumes:
    - neo4j_data:/data
    - neo4j_logs:/logs
  restart: unless-stopped
```

### Config Settings

```python
# Neo4j Configuration
neo4j_uri: str = Field(default="bolt://localhost:7687")
neo4j_user: str = Field(default="neo4j")
neo4j_password: str = Field(default="legalrag2024")
```

---

## Step 2: Define Legal Domain Schema

### Entity Types (Nodes)

| Node Label | Properties | Description |
|------------|------------|-------------|
| `Person` | name, role, aliases | Individuals (plaintiffs, defendants, witnesses) |
| `Organization` | name, type, aliases | Companies, advocacy groups (BLACC, SEOWA) |
| `Agency` | name, level, abbreviation | Government agencies (DCR, DCC, City Attorney) |
| `Program` | name, start_date, status | Social Equity Program, Priority Processing |
| `Case` | case_number, title, filed_date, status | Legal cases |
| `Document` | doc_id, filename, doc_type, date | Source documents |
| `LicenseType` | name, type_code | Retail, Delivery, Type 10, etc. |
| `Location` | name, type | Los Angeles, California, specific addresses |
| `ApplicationRound` | round_number, open_date, close_date | Round 1, 2, 3 |
| `LegalClaim` | claim_type, description | Due process, equal protection, breach of contract |

### Relationship Types (Edges)

| Relationship | From → To | Properties | Example |
|--------------|-----------|------------|---------|
| `FILED_AGAINST` | Person/Org → Agency/Org | date, case_number | Madison Shockley → City of LA |
| `REPRESENTS` | Person → Person/Org | role | Attorney → Client |
| `WORKS_FOR` | Person → Agency/Org | title, start_date | Cat Packer → DCR |
| `MANAGES` | Agency → Program | since | DCR → Social Equity Program |
| `APPLIED_TO` | Person/Org → Program | round, date, status | Applicant → SEP |
| `LICENSED_BY` | Person/Org → Agency | license_type, date | Business → DCR |
| `MENTIONED_IN` | Entity → Document | context, page | Any entity → Document |
| `ALLEGES` | Case → LegalClaim | | Case → Due Process Violation |
| `RELATED_TO` | Case → Case | relationship_type | Cross-complaint links |
| `LOCATED_IN` | Entity → Location | | Business → Los Angeles |
| `PARTICIPATED_IN` | Person → ApplicationRound | status | Applicant → Round 1 |

### Files to Create

- **`src/knowledge_graph/__init__.py`** - Package init
- **`src/knowledge_graph/schema.py`** - Node and relationship Pydantic models
- **`src/knowledge_graph/client.py`** - Neo4j client wrapper

---

## Step 3: LLM-Powered Relationship Extraction

### Extraction Pipeline

```
Document Chunk → LLM Prompt → Structured JSON → Neo4j Nodes + Edges
```

### Extraction Prompt Template

```python
RELATIONSHIP_EXTRACTION_PROMPT = """
You are a legal document analyst extracting entities and relationships.

Given this text from a legal document:
---
{chunk_text}
---

Document metadata:
- Case: {case_id}
- Document type: {doc_type}
- Source: {filename}

Extract ALL entities and relationships. Return valid JSON:

{
  "entities": [
    {"type": "Person", "name": "...", "role": "plaintiff|defendant|witness|attorney|official", "aliases": []},
    {"type": "Agency", "name": "...", "abbreviation": "...", "level": "city|state|federal"},
    {"type": "Organization", "name": "...", "org_type": "advocacy|business|government"},
    ...
  ],
  "relationships": [
    {"from": "entity_name", "to": "entity_name", "type": "FILED_AGAINST", "properties": {"date": "...", "context": "..."}},
    {"from": "entity_name", "to": "entity_name", "type": "WORKS_FOR", "properties": {"title": "..."}},
    ...
  ]
}

Rules:
1. Extract ONLY explicitly stated relationships, not inferences
2. Use consistent entity names (prefer full names over abbreviations)
3. Include the relationship context/evidence from the text
4. For legal claims, extract the specific type (due process, equal protection, etc.)
5. Include dates when mentioned
"""
```

### Files to Create

- **`src/knowledge_graph/extractor.py`** - LLM relationship extraction
- **`src/knowledge_graph/prompts.py`** - Extraction prompts
- **`src/knowledge_graph/resolver.py`** - Entity resolution (deduplication)

---

## Step 4: Entity Resolution

### Problem
Same entity appears different ways:
- "DCR" vs "Department of Cannabis Regulation" vs "the Department"
- "Madison Shockley" vs "Shockley" vs "Plaintiff"

### Solution: Multi-Strategy Resolution

1. **Alias Matching** - Known aliases from config
2. **Embedding Similarity** - Cosine similarity > 0.9
3. **LLM Confirmation** - For ambiguous cases

### Entity Resolution Flow

```
New Entity Extracted
       │
       ▼
┌──────────────────┐
│ Check Exact Match │ ──Yes──► Link to existing node
└────────┬─────────┘
         │ No
         ▼
┌──────────────────┐
│ Check Known Aliases│ ──Yes──► Link to existing node
└────────┬─────────┘
         │ No
         ▼
┌──────────────────────┐
│ Embedding Similarity │ ──Match──► LLM Confirm ──Yes──► Merge
│    (top 3 candidates)│
└────────┬─────────────┘
         │ No match
         ▼
    Create New Node
```

### Files to Create

- **`src/knowledge_graph/resolver.py`** - Entity resolution logic
- **`src/config.py`** - Add `ENTITY_ALIASES` mapping

---

## Step 5: Integrate with Ingestion Pipeline

### Modified Ingestion Flow

```python
# In pipeline.py

async def ingest_document(file_path: Path, ...):
    # 1. Existing: Extract text, chunk, embed
    document = await self.process_document(file_path, ...)
    chunks = self.chunker.chunk_document(document)
    
    # 2. NEW: Extract knowledge graph
    for chunk in chunks:
        # Extract entities and relationships from each chunk
        kg_data = await self.kg_extractor.extract(chunk)
        
        # Resolve entities (dedupe/merge)
        resolved = self.entity_resolver.resolve(kg_data)
        
        # Store in Neo4j
        await self.kg_client.store(resolved)
        
        # Link chunk to mentioned entities
        await self.kg_client.link_chunk_to_entities(chunk.id, resolved.entities)
    
    # 3. Existing: Store in Qdrant
    await self.qdrant.upsert(chunks)
```

### Files to Modify

- **`src/ingestion/pipeline.py`** - Add KG extraction step
- **`src/knowledge_graph/client.py`** - Add `store()` and `link_chunk_to_entities()`

---

## Step 6: Graph-Enhanced RAG Queries

### Query Enhancement Strategies

#### Strategy 1: Entity-Aware Retrieval
```python
def query(question: str):
    # Extract entities from question
    question_entities = kg_extractor.extract_entities(question)
    
    # Find related entities via graph traversal
    related = kg_client.find_related(question_entities, depth=2)
    
    # Use related entities to filter/boost vector search
    filters = QueryFilters(entities_mentioned=related)
    results = hybrid_search(question, filters=filters)
```

#### Strategy 2: Graph Context Injection
```python
def query(question: str):
    # Standard retrieval
    chunks = hybrid_search(question)
    
    # Enrich with graph context
    for chunk in chunks:
        # Get entity relationships for entities in this chunk
        graph_context = kg_client.get_context(chunk.entities)
        chunk.graph_context = graph_context
    
    # Include graph context in LLM prompt
    prompt = build_prompt(question, chunks, include_graph=True)
```

#### Strategy 3: Direct Graph Queries
```python
# For relationship questions, query graph directly
if is_relationship_question(question):
    # "Who sued the City of Los Angeles?"
    cypher = generate_cypher(question)
    graph_results = kg_client.query(cypher)
    
    # Combine with vector results
    return merge_results(graph_results, vector_results)
```

### Files to Create/Modify

- **`src/knowledge_graph/query.py`** - Graph query utilities
- **`src/retrieval/rag_chain.py`** - Integrate graph context
- **`src/llm/prompts.py`** - Add graph-aware prompts

---

## Step 7: CLI & API Endpoints

### New CLI Commands

```bash
# Build/rebuild knowledge graph
legal-rag graph build --case shockley

# Query the graph directly
legal-rag graph query "Who filed complaints against DCR?"

# Show entity relationships
legal-rag graph entity "Madison Shockley" --depth 2

# Export graph for visualization
legal-rag graph export --format cypher > graph.cypher

# Graph statistics
legal-rag graph stats
```

### New API Endpoints

```python
@app.get("/graph/entity/{name}")
async def get_entity(name: str, depth: int = 1):
    """Get entity and its relationships."""

@app.post("/graph/query")
async def query_graph(query: GraphQuery):
    """Execute a natural language graph query."""

@app.get("/graph/path")
async def find_path(from_entity: str, to_entity: str):
    """Find connection path between two entities."""

@app.get("/graph/stats")
async def graph_stats():
    """Get graph statistics (node/edge counts by type)."""
```

### Files to Modify

- **`src/interfaces/cli.py`** - Add `graph` command group
- **`src/interfaces/api.py`** - Add graph endpoints

---

## Step 8: Streamlit Visualization

### Graph Visualization Tab

Add a new tab to the Streamlit UI for exploring the knowledge graph:

1. **Entity Search** - Search for an entity, see its relationships
2. **Graph Explorer** - Interactive visualization (using pyvis or streamlit-agraph)
3. **Path Finder** - Find connections between two entities
4. **Statistics Dashboard** - Node/edge counts, most connected entities

### Files to Create/Modify

- **`src/interfaces/web.py`** - Add Graph Explorer tab
- **`requirements.txt`** - Add `pyvis` or `streamlit-agraph`

---

## Implementation Order

| Phase | Tasks | Estimated Effort |
|-------|-------|------------------|
| **Phase 1** | Neo4j setup, schema, client | 2-3 hours |
| **Phase 2** | LLM extraction pipeline | 3-4 hours |
| **Phase 3** | Entity resolution | 2-3 hours |
| **Phase 4** | Ingestion integration | 2 hours |
| **Phase 5** | RAG query enhancement | 3-4 hours |
| **Phase 6** | CLI & API endpoints | 2 hours |
| **Phase 7** | Streamlit visualization | 2-3 hours |
| **Phase 8** | Testing & refinement | 2-3 hours |

**Total: ~20-25 hours**

---

## Dependencies to Add

```toml
# pyproject.toml
neo4j = "^5.15.0"
pyvis = "^0.3.2"  # For graph visualization
```

```yaml
# docker-compose.yml
neo4j:
  image: neo4j:5.15-community
  ...

volumes:
  neo4j_data:
  neo4j_logs:
```

---

## Example Queries Enabled

After implementation, you'll be able to ask:

1. **Relationship queries**
   - "Who has filed lawsuits against the City of Los Angeles?"
   - "What agencies does Cat Packer work for?"
   - "Show all entities connected to the Social Equity Program"

2. **Path queries**
   - "How is Madison Shockley connected to DCR?"
   - "What's the relationship between BLACC and Round 1 applicants?"

3. **Aggregation queries**
   - "Which agency has the most complaints filed against it?"
   - "How many applicants from Round 1 have pending lawsuits?"

4. **Timeline queries**
   - "What actions did DCR take in 2021?"
   - "Show the sequence of events in the Shockley case"

---

## Success Metrics

| Metric | Target |
|--------|--------|
| Entity extraction accuracy | >90% |
| Relationship extraction accuracy | >85% |
| Entity resolution precision | >95% |
| Query latency (graph) | <500ms |
| Graph-enhanced answer quality | Measurable improvement in evaluation framework |

---

## Next Steps

1. Review and approve this plan
2. Start with Phase 1 (Neo4j infrastructure)
3. Iterate through phases, testing at each step
4. Re-run evaluation framework to measure improvement



