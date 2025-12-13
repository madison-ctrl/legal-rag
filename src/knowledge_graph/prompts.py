"""Prompts for LLM-powered knowledge graph extraction."""

# =============================================================================
# Entity and Relationship Extraction Prompt
# =============================================================================

ENTITY_RELATIONSHIP_EXTRACTION_PROMPT = """You are a legal document analyst specializing in cannabis social equity litigation. Your task is to extract entities and their relationships from legal documents.

## Document Context
- Case ID: {case_id}
- Document Type: {doc_type}
- Filename: {filename}

## Text to Analyze
---
{chunk_text}
---

## Entity Types to Extract

1. **Person**: Individuals mentioned (plaintiffs, defendants, witnesses, attorneys, officials)
   - Include: name, role (plaintiff/defendant/witness/attorney/official/applicant), title if mentioned

2. **Agency**: Government agencies (DCR, DCC, City Attorney, etc.)
   - Include: name, abbreviation, level (city/state/federal)

3. **Organization**: Non-government organizations (BLACC, SEOWA, businesses)
   - Include: name, type (advocacy/business/nonprofit)

4. **Program**: Government programs (Social Equity Program, Priority Processing)
   - Include: name, status if mentioned

5. **Case**: Legal cases mentioned
   - Include: name/title, case number if present, status

6. **LicenseType**: Cannabis license types (Retail, Type 10, Delivery)
   - Include: name, type code if mentioned

7. **LegalClaim**: Legal claims/causes of action (due process, equal protection)
   - Include: claim type, relevant statute if mentioned

8. **Location**: Relevant locations (Los Angeles, specific addresses)
   - Include: name, type (city/state/address)

9. **ApplicationRound**: Application rounds (Round 1, Round 2, Phase 1)
   - Include: name, round number if identifiable

## Relationship Types to Extract

- **FILED_AGAINST**: Person/Org filed legal action against Agency/Org
- **FILED_BY**: Legal filing authored by Person
- **REPRESENTS**: Attorney represents Person/Org
- **WORKS_FOR**: Person employed by Agency/Org
- **MANAGES**: Agency administers Program
- **APPLIED_TO**: Person/Org applied to Program
- **PARTICIPATED_IN**: Person/Org participated in ApplicationRound
- **LICENSED_BY**: Person/Org holds license from Agency
- **ALLEGES**: Case alleges LegalClaim
- **LOCATED_IN**: Entity is located in Location
- **RELATED_TO**: General association between entities
- **MENTIONED_IN**: Entity mentioned in Document (automatic, don't extract)

## Extraction Rules

1. **Only extract explicitly stated information** - do not infer or assume
2. **Use full names** when available, abbreviations as aliases
3. **Include context** - brief quote showing where relationship was found
4. **Be precise** - "Madison Shockley" not "the plaintiff" (unless name unknown)
5. **Extract dates** when mentioned (YYYY-MM-DD format)
6. **Confidence scores**: 1.0 for explicit, 0.8 for strongly implied, 0.6 for inferred

## Output Format

Return ONLY valid JSON (no markdown, no explanation):

{{
  "entities": [
    {{
      "type": "Person",
      "name": "Madison Shockley",
      "role": "plaintiff",
      "aliases": []
    }},
    {{
      "type": "Agency",
      "name": "Department of Cannabis Regulation",
      "abbreviation": "DCR",
      "level": "city",
      "aliases": ["DCR"]
    }},
    {{
      "type": "LegalClaim",
      "name": "Due Process Violation",
      "claim_type": "due process",
      "statute": "14th Amendment"
    }}
  ],
  "relationships": [
    {{
      "from_entity": "Madison Shockley",
      "from_type": "Person",
      "to_entity": "City of Los Angeles",
      "to_type": "Agency",
      "type": "FILED_AGAINST",
      "properties": {{"date": "2023-01-15"}},
      "context": "Shockley filed suit against the City of Los Angeles...",
      "confidence": 1.0
    }},
    {{
      "from_entity": "Department of Cannabis Regulation",
      "from_type": "Agency",
      "to_entity": "Social Equity Program",
      "to_type": "Program",
      "type": "MANAGES",
      "properties": {{}},
      "context": "DCR administers the Social Equity Program...",
      "confidence": 1.0
    }}
  ]
}}

If no entities or relationships are found, return:
{{"entities": [], "relationships": []}}

Extract all entities and relationships from the text now:"""


# =============================================================================
# Entity Resolution Prompt
# =============================================================================

ENTITY_RESOLUTION_PROMPT = """You are an entity resolution specialist. Determine if two entity references refer to the same real-world entity.

## Entity A
Name: {entity_a_name}
Type: {entity_a_type}
Properties: {entity_a_props}

## Entity B  
Name: {entity_b_name}
Type: {entity_b_type}
Properties: {entity_b_props}

## Instructions
Determine if these entities are the same. Consider:
1. Name variations (abbreviations, nicknames, formal vs informal)
2. Role/title consistency
3. Context clues in properties

## Output Format
Return ONLY valid JSON:

{{
  "same_entity": true/false,
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation"
}}"""


# =============================================================================
# Relationship Question Detection
# =============================================================================

RELATIONSHIP_QUESTION_PROMPT = """Determine if this question is asking about relationships between entities that would be best answered by a knowledge graph query.

Question: {question}

## Relationship Question Indicators
- Who filed/sued/represented...?
- What is the connection between X and Y?
- How is X related to Y?
- Which entities are involved with...?
- Show all cases/complaints/filings involving...?
- What agencies regulate/manage...?
- Who works for/leads...?

## Non-Relationship Questions
- What happened on [date]?
- Summarize the document...
- What are the main arguments?
- Explain the legal basis...

## Output Format
Return ONLY valid JSON:

{{
  "is_relationship_question": true/false,
  "entities_mentioned": ["entity1", "entity2"],
  "likely_relationship_types": ["FILED_AGAINST", "WORKS_FOR"],
  "suggested_cypher": "MATCH pattern if applicable, else null"
}}"""


# =============================================================================
# Cypher Query Generation
# =============================================================================

CYPHER_GENERATION_PROMPT = """Generate a Cypher query to answer this question using the knowledge graph.

Question: {question}

## Available Node Labels
- Person (name, role, title, organization)
- Organization (name, org_type)
- Agency (name, abbreviation, level)
- Program (name, status, administering_agency)
- Case (name, case_number, status, filed_date)
- Document (name, doc_id, doc_type, case_id)
- LicenseType (name, type_code, category)
- Location (name, location_type, city, state)
- ApplicationRound (name, round_number)
- LegalClaim (name, claim_type, statute)

## Available Relationship Types
- FILED_AGAINST, FILED_BY, REPRESENTS
- WORKS_FOR, MEMBER_OF, LEADS
- MANAGES, APPLIED_TO, PARTICIPATED_IN, LICENSED_BY
- MENTIONED_IN, AUTHORED, FILED_IN, REFERENCES
- LOCATED_IN, OPERATES_IN
- ALLEGES, RELATED_TO

## Output Format
Return ONLY the Cypher query, no explanation:

MATCH (p:Person)-[:FILED_AGAINST]->(a:Agency)
WHERE a.name CONTAINS 'Los Angeles'
RETURN p.name, a.name"""


# =============================================================================
# Graph Context Summary
# =============================================================================

GRAPH_CONTEXT_SUMMARY_PROMPT = """Summarize the knowledge graph context for answering a question.

## Question
{question}

## Graph Data
Entities found:
{entities}

Relationships:
{relationships}

## Instructions
Create a concise summary of relevant facts from the graph that would help answer the question. Focus on:
1. Key entities and their roles
2. Important relationships between entities
3. Any relevant dates or status information

## Output
Write 2-4 sentences summarizing the graph context:"""



