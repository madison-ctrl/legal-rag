"""Streamlit web interface for the Legal RAG system."""

import streamlit as st
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import settings
from src.models import CaseId, DocumentType, QueryFilters


def check_authentication() -> bool:
    """
    Check if user is authenticated.
    
    Returns True if authenticated or if auth is disabled.
    Shows login form if auth is required but user is not logged in.
    """
    from src.auth.api_keys import check_streamlit_password, streamlit_login_required
    
    # Check if authentication is required
    if not streamlit_login_required():
        return True
    
    # Check if already authenticated
    if st.session_state.get("authenticated", False):
        return True
    
    # Show login form
    st.title("🔐 Legal RAG - Login")
    st.markdown("Enter your API key to access the system.")
    
    with st.form("login_form"):
        password = st.text_input("API Key", type="password", key="login_password")
        submitted = st.form_submit_button("Login", use_container_width=True)
        
        if submitted:
            if check_streamlit_password(password):
                st.session_state.authenticated = True
                st.session_state.api_key = password
                st.rerun()
            else:
                st.error("Invalid API key")
    
    st.markdown("---")
    st.caption("Contact your administrator if you don't have an API key.")
    
    return False


def render_logout_button():
    """Render logout button in sidebar if authenticated."""
    from src.auth.api_keys import streamlit_login_required
    
    if streamlit_login_required() and st.session_state.get("authenticated", False):
        if st.sidebar.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.pop("api_key", None)
            st.rerun()


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "sources" not in st.session_state:
        st.session_state.sources = []
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False


def render_sidebar():
    """Render sidebar with filters and settings."""
    st.sidebar.title("⚖️ Legal RAG")
    st.sidebar.markdown("Cannabis Social Equity Justice")
    
    st.sidebar.divider()
    
    # Filters
    st.sidebar.subheader("Filters")

    # Add a clear filters button
    if st.sidebar.button("🔄 Clear All Filters", use_container_width=True):
        # Clear session state with the new keys
        for key in ["case_filter_v2", "doc_filter_v2"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

    # Use new keys (v2) to avoid stale session state from old keys
    case_filter = st.sidebar.multiselect(
        "Cases",
        options=[c.value for c in CaseId],
        default=[],
        key="case_filter_v2",
        help="Filter by specific cases (leave empty for all)",
    )

    # Only show common doc types to avoid overwhelming the UI
    common_doc_types = [
        "motion", "report", "complaint", "declaration", "exhibit",
        "ruling", "deposition", "transcript", "brief", "other"
    ]
    doc_filter = st.sidebar.multiselect(
        "Document Types",
        options=common_doc_types,
        default=[],
        key="doc_filter_v2",
        help="Filter by document type (leave empty for all)",
    )
    
    st.sidebar.divider()
    
    # Settings
    st.sidebar.subheader("Settings")
    
    provider = st.sidebar.selectbox(
        "LLM Provider",
        options=["auto", "openai", "anthropic"],
        index=0,
        help="Select AI model provider",
    )
    
    show_sources = st.sidebar.checkbox(
        "Show Sources",
        value=True,
        help="Display source documents with answers",
    )
    
    st.sidebar.divider()
    
    # Status
    st.sidebar.subheader("System Status")
    
    try:
        from src.vectordb import QdrantClient, CollectionManager
        client = QdrantClient()
        if client.health_check():
            st.sidebar.success("✓ Qdrant Connected")
            manager = CollectionManager(client)
            if manager.collection_exists():
                stats = manager.get_stats()
                st.sidebar.info(f"📚 {stats['total_chunks']} chunks indexed")
        else:
            st.sidebar.error("✗ Qdrant Disconnected")
    except Exception as e:
        st.sidebar.error(f"Error: {e}")
    
    return case_filter, doc_filter, provider, show_sources


def render_chat():
    """Render chat interface."""
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your legal documents..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching and analyzing..."):
                response = generate_response(prompt)
            st.markdown(response["answer"])
            
            # Show sources
            if response["sources"] and st.session_state.get("show_sources", True):
                with st.expander("📚 Sources", expanded=False):
                    for i, source in enumerate(response["sources"], 1):
                        st.markdown(f"**[{i}] {source['filename']}**")
                        if source.get("page"):
                            st.caption(f"Page {source['page']}")
                        st.text(source["content"][:300] + "..." if len(source["content"]) > 300 else source["content"])
                        st.divider()
        
        # Add assistant message
        st.session_state.messages.append({"role": "assistant", "content": response["answer"]})


def generate_response(question: str) -> dict:
    """Generate RAG response."""
    from src.retrieval import RAGChain

    # Get filters from session state (use v2 keys to avoid stale data)
    case_filter = st.session_state.get("case_filter_v2", [])
    doc_filter = st.session_state.get("doc_filter_v2", [])
    provider = st.session_state.get("provider", "auto")

    # Safely parse case IDs (handle stale session state with invalid values)
    valid_case_ids = []
    for c in case_filter:
        try:
            valid_case_ids.append(CaseId(c))
        except ValueError:
            pass  # Skip invalid case IDs

    # Safely parse document types
    valid_doc_types = []
    for d in doc_filter:
        try:
            valid_doc_types.append(DocumentType(d))
        except ValueError:
            pass  # Skip invalid doc types

    filters = None
    if valid_case_ids or valid_doc_types:
        filters = QueryFilters(
            case_ids=valid_case_ids if valid_case_ids else None,
            doc_types=valid_doc_types if valid_doc_types else None,
        )
    
    # Use auto provider selection if "auto"
    llm_provider = None if provider == "auto" else provider
    
    try:
        import sys
        print(f"[DEBUG] Starting query: {question}", file=sys.stderr)
        print(f"[DEBUG] Filters: {filters}", file=sys.stderr)
        chain = RAGChain()
        response = chain.query(
            question=question,
            filters=filters,
            provider=llm_provider,
            include_sources=True,
        )
        print(f"[DEBUG] Response answer length: {len(response.answer)}", file=sys.stderr)
        print(f"[DEBUG] Sources count: {len(response.sources)}", file=sys.stderr)

        sources = [
            {
                "filename": s.metadata.filename,
                "page": s.metadata.page_number,
                "content": s.content,
                "score": s.score,
            }
            for s in response.sources
        ]

        return {
            "answer": response.answer,
            "sources": sources,
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {
            "answer": f"Error generating response: {str(e)}",
            "sources": [],
        }


def render_upload():
    """Render document upload interface."""
    st.subheader("📤 Upload Documents")
    
    col1, col2 = st.columns(2)
    
    with col1:
        case_id = st.selectbox(
            "Case",
            options=["case_1", "case_2", "case_3"],
            help="Select case for this document",
        )
    
    with col2:
        doc_type = st.selectbox(
            "Document Type",
            options=["auto"] + [dt.value for dt in DocumentType],
            help="Document type (auto-detected if not specified)",
        )
    
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "mp3", "wav", "mp4", "mov", "jpg", "png"],
        accept_multiple_files=True,
    )
    
    if uploaded_files and st.button("Process Documents", type="primary"):
        process_uploads(uploaded_files, case_id, doc_type)


def process_uploads(files, case_id: str, doc_type: str):
    """Process uploaded files."""
    from src.chunking import LegalChunker, MetadataExtractor
    from src.embeddings import Embedder
    from src.ingestion import IngestionPipeline
    from src.vectordb import QdrantClient
    
    progress = st.progress(0)
    status = st.empty()
    
    pipeline = IngestionPipeline()
    chunker = LegalChunker()
    extractor = MetadataExtractor()
    embedder = Embedder()
    client = QdrantClient()
    client.create_collection()
    
    total_chunks = 0
    
    for i, file in enumerate(files):
        status.text(f"Processing {file.name}...")
        
        # Save to temp
        temp_path = settings.cache_dir / "uploads" / file.name
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(file.read())
        
        try:
            dtype = None if doc_type == "auto" else DocumentType(doc_type)
            
            processed = pipeline.process(
                file_path=temp_path,
                case_id=CaseId(case_id),
                doc_type=dtype,
            )
            processed = extractor.extract_all(processed)
            chunks = chunker.chunk_document(processed)
            embedded = embedder.embed_chunks(chunks)
            client.insert_chunks(embedded)
            
            total_chunks += len(chunks)
            
        except Exception as e:
            st.error(f"Error processing {file.name}: {e}")
        finally:
            temp_path.unlink(missing_ok=True)
        
        progress.progress((i + 1) / len(files))
    
    status.empty()
    progress.empty()
    st.success(f"✓ Processed {len(files)} documents, created {total_chunks} chunks")


def render_search():
    """Render search-only interface."""
    st.subheader("🔍 Search Documents")

    query = st.text_input("Search query", placeholder="Enter search terms...")

    col1, col2 = st.columns(2)
    with col1:
        limit = st.slider("Results", min_value=5, max_value=50, value=10)
    with col2:
        case_filter = st.multiselect("Filter by case", [c.value for c in CaseId])

    if query and st.button("Search", type="primary"):
        from src.retrieval import HybridSearcher

        # Safely parse case IDs
        valid_case_ids = []
        for c in case_filter:
            try:
                valid_case_ids.append(CaseId(c))
            except ValueError:
                pass

        filters = None
        if valid_case_ids:
            filters = QueryFilters(case_ids=valid_case_ids)
        
        with st.spinner("Searching..."):
            searcher = HybridSearcher()
            results = searcher.search(query, filters=filters, limit=limit)
        
        if not results:
            st.warning("No results found")
        else:
            for i, result in enumerate(results, 1):
                with st.expander(f"[{i}] {result.metadata.filename} - Score: {result.score:.3f}"):
                    st.caption(f"Case: {result.metadata.case_id} | Type: {result.metadata.doc_type}")
                    if result.metadata.page_number:
                        st.caption(f"Page: {result.metadata.page_number}")
                    st.text(result.content)


def render_knowledge_graph():
    """Render knowledge graph exploration interface."""
    st.subheader("🕸️ Knowledge Graph Explorer")
    
    # Check Neo4j connection
    try:
        from src.knowledge_graph import Neo4jClient
        client = Neo4jClient()
        connected = client.ping()
    except Exception as e:
        st.error(f"Knowledge Graph not available: {e}")
        st.info("Make sure Neo4j is running: `docker-compose up -d neo4j`")
        return
    
    if not connected:
        st.warning("Neo4j is not connected. Start it with: `docker-compose up -d neo4j`")
        return
    
    # Graph statistics
    with st.expander("📊 Graph Statistics", expanded=False):
        try:
            stats = client.get_stats()
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Nodes", stats.get("total_nodes", 0))
            with col2:
                st.metric("Total Relationships", stats.get("total_relationships", 0))
            with col3:
                node_types = len(stats.get("nodes_by_type", {}))
                st.metric("Node Types", node_types)
            
            if stats.get("nodes_by_type"):
                st.markdown("**Nodes by Type:**")
                for label, count in stats["nodes_by_type"].items():
                    st.write(f"- {label}: {count}")
        except Exception as e:
            st.error(f"Could not fetch stats: {e}")
    
    st.divider()
    
    # Tabs for different graph operations
    graph_tab1, graph_tab2, graph_tab3, graph_tab4 = st.tabs([
        "🔍 Entity Search", "🔗 Entity Details", "🛤️ Find Path", "💬 Graph Query"
    ])
    
    with graph_tab1:
        render_entity_search(client)
    
    with graph_tab2:
        render_entity_details(client)
    
    with graph_tab3:
        render_path_finder(client)
    
    with graph_tab4:
        render_graph_query()
    
    client.close()


def render_entity_search(client):
    """Render entity search interface."""
    search_query = st.text_input(
        "Search entities",
        placeholder="Enter entity name...",
        key="entity_search_query",
    )
    
    if search_query:
        with st.spinner("Searching..."):
            results = client.search_entities(search_query, limit=10)
        
        if not results:
            st.info("No entities found matching your search")
        else:
            st.markdown(f"**Found {len(results)} entities:**")
            
            for entity in results:
                labels = ", ".join(entity.get("labels", []))
                score = entity.get("search_score", 0)
                
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**{entity['name']}** ({labels})")
                    with col2:
                        st.caption(f"Score: {score:.2f}")
                    
                    # Show key properties
                    props = {k: v for k, v in entity.items() 
                            if k not in ["name", "labels", "search_score", "aliases", "source_doc_ids"]}
                    if props:
                        st.caption(" | ".join(f"{k}: {v}" for k, v in list(props.items())[:3]))
                    
                    st.divider()


def render_entity_details(client):
    """Render entity details and relationships."""
    entity_name = st.text_input(
        "Entity name",
        placeholder="Enter exact entity name...",
        key="entity_details_name",
    )
    
    if entity_name and st.button("Look up entity", key="lookup_entity"):
        with st.spinner("Fetching entity..."):
            entity = client.get_entity(entity_name)
            
            if not entity:
                # Try search
                matches = client.search_entities(entity_name, limit=3)
                if matches:
                    st.warning(f"Entity '{entity_name}' not found exactly. Did you mean:")
                    for match in matches:
                        st.write(f"- {match['name']}")
                else:
                    st.error(f"Entity not found: {entity_name}")
                return
            
            # Display entity info
            labels = ", ".join(entity.get("labels", []))
            st.markdown(f"### {entity['name']}")
            st.caption(f"Type: {labels}")
            
            # Properties
            st.markdown("**Properties:**")
            props = {k: v for k, v in entity.items() 
                    if k not in ["name", "labels", "aliases", "source_doc_ids", "created_at", "updated_at"]}
            if props:
                for k, v in props.items():
                    st.write(f"- **{k}:** {v}")
            
            # Aliases
            aliases = entity.get("aliases", [])
            if aliases:
                st.markdown(f"**Also known as:** {', '.join(aliases)}")
            
            st.divider()
            
            # Relationships
            st.markdown("**Relationships:**")
            relationships = client.get_relationships(entity["name"])
            
            if not relationships:
                st.info("No relationships found")
            else:
                outgoing = [r for r in relationships if r["direction"] == "outgoing"]
                incoming = [r for r in relationships if r["direction"] == "incoming"]
                
                if outgoing:
                    st.markdown("*Outgoing:*")
                    for rel in outgoing[:15]:
                        st.write(f"  → **{rel['type']}** → {rel['other_entity']}")
                
                if incoming:
                    st.markdown("*Incoming:*")
                    for rel in incoming[:15]:
                        st.write(f"  ← **{rel['type']}** ← {rel['other_entity']}")
                
                if len(relationships) > 30:
                    st.caption(f"... and {len(relationships) - 30} more relationships")


def render_path_finder(client):
    """Render path finding interface."""
    col1, col2 = st.columns(2)
    
    with col1:
        from_entity = st.text_input(
            "From entity",
            placeholder="First entity name...",
            key="path_from",
        )
    
    with col2:
        to_entity = st.text_input(
            "To entity",
            placeholder="Second entity name...",
            key="path_to",
        )
    
    max_depth = st.slider("Maximum path length", min_value=1, max_value=6, value=4, key="path_depth")
    
    if from_entity and to_entity and st.button("Find connection", key="find_path"):
        with st.spinner("Searching for path..."):
            path = client.find_path(from_entity, to_entity, max_depth=max_depth)
        
        if not path:
            st.warning(f"No path found between '{from_entity}' and '{to_entity}'")
        else:
            nodes = path.get("nodes", [])
            relationships = path.get("relationships", [])
            
            st.success(f"Found path with {len(nodes)} nodes!")
            
            # Visualize path
            st.markdown("**Connection Path:**")
            
            path_parts = []
            for i, node in enumerate(nodes):
                labels = ", ".join(node.get("labels", []))
                path_parts.append(f"**{node['name']}** ({labels})")
                
                if i < len(relationships):
                    rel = relationships[i]
                    path_parts.append(f" --[{rel['type']}]--> ")
            
            st.markdown("".join(path_parts))


def render_graph_query():
    """Render graph-enhanced query interface."""
    st.markdown("Ask questions that leverage the knowledge graph for relationship information.")
    
    question = st.text_area(
        "Your question",
        placeholder="e.g., Who has filed complaints against the City of Los Angeles?",
        key="graph_question",
    )
    
    col1, col2 = st.columns(2)
    with col1:
        graph_only = st.checkbox(
            "Use only knowledge graph",
            value=False,
            help="If checked, answers will be based solely on graph data without document search",
        )
    with col2:
        provider = st.selectbox(
            "LLM Provider",
            options=["openai", "anthropic"],
            key="graph_provider",
        )
    
    if question and st.button("Ask", type="primary", key="graph_ask"):
        from src.retrieval import GraphRAGChain
        
        with st.spinner("Querying knowledge graph..."):
            try:
                chain = GraphRAGChain(enable_graph=True)
                
                if graph_only:
                    response = chain.query_graph_only(question, provider=provider)
                else:
                    response = chain.query(question, provider=provider, use_graph=True)
                
                st.markdown("### Answer")
                st.markdown(response.answer)
                
                # Stats
                st.caption(
                    f"Time: {response.processing_time_seconds:.2f}s | "
                    f"Tokens: {response.total_tokens}"
                )
                
                # Sources if available
                if response.sources:
                    with st.expander("📚 Document Sources", expanded=False):
                        for i, source in enumerate(response.sources, 1):
                            st.markdown(f"**[{i}] {source.metadata.filename}**")
                            st.text(source.content[:200] + "..." if len(source.content) > 200 else source.content)
                            st.divider()
                            
            except Exception as e:
                st.error(f"Query failed: {e}")


def main():
    """Main app entry point."""
    st.set_page_config(
        page_title="Legal RAG",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    init_session_state()
    
    # Check authentication before showing the app
    if not check_authentication():
        return
    
    # Sidebar (filters are automatically stored via key= params)
    case_filter, doc_filter, provider, show_sources = render_sidebar()
    
    # Add logout button if authenticated
    render_logout_button()

    # Store non-filter settings in session state
    st.session_state.provider = provider
    st.session_state.show_sources = show_sources
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["💬 Chat", "🔍 Search", "🕸️ Knowledge Graph", "📤 Upload"])
    
    with tab1:
        render_chat()
    
    with tab2:
        render_search()
    
    with tab3:
        render_knowledge_graph()
    
    with tab4:
        render_upload()


if __name__ == "__main__":
    main()

