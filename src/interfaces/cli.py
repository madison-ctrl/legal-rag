"""Command-line interface for the Legal RAG system."""

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from ..config import settings
from ..models import CaseId, DocumentType, QueryFilters

app = typer.Typer(
    name="legal-rag",
    help="Multi-modal RAG system for legal document analysis",
    add_completion=False,
)

console = Console()


def setup_logging(verbose: bool = False):
    """Configure logging with rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, console=console)],
    )


@app.command()
def ingest(
    file_path: Path = typer.Argument(..., help="Path to document to ingest"),
    case_id: str = typer.Option(..., "--case-id", "-c", help="Case identifier (shockley, kika_keith, class_action)"),
    doc_type: Optional[str] = typer.Option(None, "--doc-type", "-t", help="Document type"),
    case_name: str = typer.Option("", "--case-name", "-n", help="Case name"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Ingest a single document into the RAG system."""
    setup_logging(verbose)
    
    from ..chunking import LegalChunker, MetadataExtractor, CannabisEquityEntityExtractor
    from ..embeddings import Embedder
    from ..ingestion import IngestionPipeline
    from ..vectordb import QdrantClient

    if not file_path.exists():
        console.print(f"[red]Error: File not found: {file_path}[/red]")
        raise typer.Exit(1)

    try:
        case = CaseId(case_id)
    except ValueError:
        console.print(f"[red]Error: Invalid case_id. Use: shockley, kika_keith, or class_action[/red]")
        raise typer.Exit(1)

    dtype = None
    if doc_type:
        try:
            dtype = DocumentType(doc_type)
        except ValueError:
            console.print(f"[yellow]Warning: Unknown doc_type '{doc_type}', using 'other'[/yellow]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Process document
        task = progress.add_task("Processing document...", total=None)
        
        pipeline = IngestionPipeline()
        processed = pipeline.process(
            file_path=file_path,
            case_id=case,
            doc_type=dtype,
            case_name=case_name,
        )
        
        progress.update(task, description="Extracting metadata...")
        extractor = MetadataExtractor()
        processed = extractor.extract_all(processed)
        
        progress.update(task, description="Extracting entities...")
        entity_extractor = CannabisEquityEntityExtractor()
        processed = entity_extractor.enrich_document(processed)
        
        progress.update(task, description="Chunking document...")
        chunker = LegalChunker()
        chunks = chunker.chunk_document(processed)
        
        # Enrich chunks with entities
        for chunk in chunks:
            entity_extractor.enrich_chunk(chunk)
        
        progress.update(task, description="Generating embeddings...")
        embedder = Embedder()
        embedded_chunks = embedder.embed_chunks(chunks)
        
        progress.update(task, description="Storing in vector database...")
        client = QdrantClient()
        client.create_collection()  # Ensure collection exists
        inserted = client.insert_chunks(embedded_chunks)
        
        progress.update(task, description="Done!", completed=True)

    # Show results
    console.print(Panel(
        f"[green]Successfully ingested document[/green]\n\n"
        f"File: {file_path.name}\n"
        f"Case: {case_id}\n"
        f"Type: {processed.metadata.doc_type.value}\n"
        f"Chunks: {len(chunks)}\n"
        f"Stored: {inserted} vectors",
        title="Ingestion Complete",
    ))


@app.command()
def ingest_dir(
    directory: Path = typer.Argument(..., help="Directory containing documents"),
    case_id: str = typer.Option(..., "--case-id", "-c", help="Case identifier (shockley, kika_keith, class_action)"),
    case_name: str = typer.Option("", "--case-name", "-n", help="Case name"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", "-r", help="Process subdirectories"),
    local: bool = typer.Option(False, "--local", "-L", help="Use local embeddings (no API calls, no rate limits)"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Ingest all documents in a directory."""
    setup_logging(verbose)

    from ..chunking import LegalChunker, MetadataExtractor, CannabisEquityEntityExtractor
    from ..embeddings import Embedder, LocalEmbedder
    from ..ingestion import IngestionPipeline
    from ..vectordb import QdrantClient

    if not directory.is_dir():
        console.print(f"[red]Error: Not a directory: {directory}[/red]")
        raise typer.Exit(1)

    try:
        case = CaseId(case_id)
    except ValueError:
        console.print(f"[red]Error: Invalid case_id[/red]")
        raise typer.Exit(1)

    pipeline = IngestionPipeline()
    chunker = LegalChunker()
    extractor = MetadataExtractor()
    entity_extractor = CannabisEquityEntityExtractor()

    # Choose embedder based on --local flag
    if local:
        console.print("[cyan]Using local embeddings (all-MiniLM-L6-v2, 384 dims)[/cyan]")
        embedder = LocalEmbedder()
        vector_size = 384  # all-MiniLM-L6-v2 dimension
    else:
        embedder = Embedder()
        vector_size = settings.embedding_dimensions

    client = QdrantClient()
    client.create_collection(vector_size=vector_size)

    # Find all supported files
    files = []
    for ext in pipeline.get_supported_extensions():
        if recursive:
            files.extend(directory.rglob(f"*{ext}"))
        else:
            files.extend(directory.glob(f"*{ext}"))

    console.print(f"Found [cyan]{len(files)}[/cyan] documents to process")

    total_chunks = 0
    errors = []

    with Progress(console=console) as progress:
        task = progress.add_task("Processing documents...", total=len(files))

        for file_path in files:
            try:
                processed = pipeline.process(
                    file_path=file_path,
                    case_id=case,
                    case_name=case_name,
                )
                processed = extractor.extract_all(processed)
                processed = entity_extractor.enrich_document(processed)
                chunks = chunker.chunk_document(processed)
                for chunk in chunks:
                    entity_extractor.enrich_chunk(chunk)
                embedded = embedder.embed_chunks(chunks)
                client.insert_chunks(embedded)
                total_chunks += len(chunks)
                
            except Exception as e:
                errors.append((file_path.name, str(e)))
                
            progress.advance(task)

    # Summary
    console.print(Panel(
        f"[green]Ingestion complete[/green]\n\n"
        f"Documents processed: {len(files) - len(errors)}/{len(files)}\n"
        f"Total chunks: {total_chunks}\n"
        f"Errors: {len(errors)}",
        title="Batch Ingestion Results",
    ))

    if errors:
        console.print("\n[yellow]Errors:[/yellow]")
        for filename, error in errors[:10]:
            console.print(f"  • {filename}: {error}")
        if len(errors) > 10:
            console.print(f"  ... and {len(errors) - 10} more")


@app.command()
def query(
    question: str = typer.Argument(..., help="Question to ask"),
    case_id: Optional[str] = typer.Option(None, "--case-id", "-c", help="Filter by case"),
    doc_type: Optional[str] = typer.Option(None, "--doc-type", "-t", help="Filter by document type"),
    provider: Optional[str] = typer.Option(None, "--provider", "-p", help="LLM provider (openai/anthropic)"),
    show_sources: bool = typer.Option(True, "--sources/--no-sources", "-s", help="Show source documents"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Query the RAG system."""
    setup_logging(verbose)
    
    from ..retrieval import RAGChain

    # Build filters
    filters = None
    if case_id or doc_type:
        filters = QueryFilters(
            case_ids=[CaseId(case_id)] if case_id else None,
            doc_types=[DocumentType(doc_type)] if doc_type else None,
        )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Searching and generating answer...", total=None)
        
        chain = RAGChain()
        response = chain.query(
            question=question,
            filters=filters,
            provider=provider,
            include_sources=show_sources,
        )
        
        progress.update(task, completed=True)

    # Display answer
    console.print(Panel(
        Markdown(response.answer),
        title="Answer",
        border_style="green",
    ))

    # Display sources
    if show_sources and response.sources:
        table = Table(title="Sources")
        table.add_column("Source", style="cyan")
        table.add_column("Document", style="white")
        table.add_column("Page", style="yellow")
        table.add_column("Score", style="green")

        for i, source in enumerate(response.sources, 1):
            page = str(source.metadata.page_number) if source.metadata.page_number else "-"
            score = f"{source.rerank_score:.3f}" if source.rerank_score else f"{source.score:.3f}"
            table.add_row(f"[{i}]", source.metadata.filename, page, score)

        console.print(table)

    # Stats
    console.print(f"\n[dim]Model: {response.model_used} | Time: {response.processing_time_seconds:.2f}s | Tokens: {response.total_tokens}[/dim]")


@app.command()
def search(
    query_text: str = typer.Argument(..., help="Search query"),
    limit: int = typer.Option(10, "--limit", "-l", help="Number of results"),
    case_id: Optional[str] = typer.Option(None, "--case-id", "-c", help="Filter by case"),
):
    """Search documents without generating an answer."""
    from ..retrieval import HybridSearcher

    filters = None
    if case_id:
        filters = QueryFilters(case_ids=[CaseId(case_id)])

    searcher = HybridSearcher()
    results = searcher.search(query_text, filters=filters, limit=limit)

    if not results:
        console.print("[yellow]No results found[/yellow]")
        return

    for i, result in enumerate(results, 1):
        meta = result.metadata
        console.print(Panel(
            f"{result.content[:500]}..." if len(result.content) > 500 else result.content,
            title=f"[{i}] {meta.filename} (p.{meta.page_number or '?'}) - Score: {result.score:.3f}",
            border_style="blue",
        ))


@app.command()
def status():
    """Show system status and statistics."""
    from ..vectordb import QdrantClient, CollectionManager

    console.print("[bold]Legal RAG System Status[/bold]\n")

    # Check Qdrant
    client = QdrantClient()
    if client.health_check():
        console.print("[green]✓[/green] Qdrant: Connected")
        
        manager = CollectionManager(client)
        if manager.collection_exists():
            stats = manager.get_stats()
            console.print(f"  Collection: {stats['collection_name']}")
            console.print(f"  Documents: {stats['total_chunks']} chunks")
            console.print(f"  Vector dimensions: {stats['vector_dimensions']}")
        else:
            console.print("  [yellow]Collection not created yet[/yellow]")
    else:
        console.print("[red]✗[/red] Qdrant: Not connected")
        console.print("  Run: docker-compose up -d")

    # Check API keys
    console.print()
    if settings.openai_api_key:
        console.print("[green]✓[/green] OpenAI API key configured")
    else:
        console.print("[red]✗[/red] OpenAI API key not set")

    if settings.anthropic_api_key:
        console.print("[green]✓[/green] Anthropic API key configured")
    else:
        console.print("[yellow]○[/yellow] Anthropic API key not set (optional)")

    if settings.cohere_api_key:
        console.print("[green]✓[/green] Cohere API key configured")
    else:
        console.print("[yellow]○[/yellow] Cohere API key not set (reranking disabled)")


@app.command()
def web():
    """Launch the Streamlit web interface."""
    import subprocess
    import sys
    
    web_path = Path(__file__).parent / "web.py"
    console.print("[cyan]Starting Streamlit web interface...[/cyan]")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(web_path)])


@app.command()
def api(
    host: str = typer.Option("0.0.0.0", "--host", "-h", help="Host to bind"),
    port: int = typer.Option(8000, "--port", "-p", help="Port to bind"),
    reload: bool = typer.Option(False, "--reload", "-r", help="Enable auto-reload"),
):
    """Start the FastAPI server."""
    import uvicorn
    
    console.print(f"[cyan]Starting API server at http://{host}:{port}[/cyan]")
    uvicorn.run(
        "src.interfaces.api:app",
        host=host,
        port=port,
        reload=reload,
    )


@app.command()
def init():
    """Initialize the system (create directories and collection)."""
    settings.ensure_directories()
    console.print("[green]✓[/green] Created data directories")

    from ..vectordb import CollectionManager
    
    manager = CollectionManager()
    try:
        manager.setup_legal_collection()
        console.print("[green]✓[/green] Created Qdrant collection")
    except Exception as e:
        console.print(f"[yellow]![/yellow] Could not create collection: {e}")
        console.print("  Make sure Qdrant is running: docker-compose up -d")

    console.print("\n[bold]System initialized![/bold]")
    console.print("Next steps:")
    console.print("  1. Add your API keys to .env")
    console.print("  2. Start Qdrant: docker-compose up -d")
    console.print("  3. Ingest documents: legal-rag ingest <file> --case-id case_1")


@app.command()
def evaluate(
    dataset_path: Optional[Path] = typer.Option(
        None, "--dataset", "-d", help="Path to evaluation dataset JSON"
    ),
    output_path: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Path to save results JSON"
    ),
    full_rag: bool = typer.Option(
        False, "--full-rag", "-f", help="Evaluate full RAG pipeline (slower)"
    ),
    provider: str = typer.Option(
        "openai", "--provider", "-p", help="LLM provider for full RAG evaluation"
    ),
    retrieval_limit: int = typer.Option(
        20, "--limit", "-l", help="Number of results to retrieve per query"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Evaluate retrieval quality on a test dataset."""
    setup_logging(verbose)
    
    from evaluation import EvaluationRunner, EvaluationDataset
    from evaluation.dataset import create_sample_dataset

    # Load or create dataset
    if dataset_path and dataset_path.exists():
        console.print(f"Loading dataset from [cyan]{dataset_path}[/cyan]")
        dataset = EvaluationDataset.from_json(dataset_path)
    else:
        console.print("Using sample evaluation dataset")
        dataset = create_sample_dataset()

    console.print(f"Dataset: [bold]{dataset.name}[/bold]")
    console.print(f"Queries: {len(dataset)}")

    # Create runner
    runner = EvaluationRunner(
        retrieval_limit=retrieval_limit,
        evaluate_answers=full_rag,
    )

    # Run evaluation
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        if full_rag:
            task = progress.add_task("Running full RAG evaluation...", total=None)
            result = runner.evaluate_full_rag(dataset, provider=provider)
        else:
            task = progress.add_task("Running retrieval evaluation...", total=None)
            result = runner.evaluate_retrieval(dataset)
        
        progress.update(task, completed=True)

    # Display results
    table = Table(title="Evaluation Results")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("MRR", f"{result.metrics.get('mrr', 0):.4f}")
    
    for k in [1, 3, 5, 10]:
        if f"recall@{k}" in result.metrics:
            table.add_row(f"Recall@{k}", f"{result.metrics[f'recall@{k}']:.4f}")
            table.add_row(f"Precision@{k}", f"{result.metrics[f'precision@{k}']:.4f}")
            table.add_row(f"NDCG@{k}", f"{result.metrics[f'ndcg@{k}']:.4f}")

    if "answer_accuracy" in result.metrics:
        table.add_row("Answer Accuracy", f"{result.metrics['answer_accuracy']:.4f}")

    console.print(table)
    console.print(f"\n[dim]Total time: {result.total_time_seconds:.2f}s[/dim]")

    # Save results if output path specified
    if output_path:
        result.to_json(output_path)
        console.print(f"\n[green]Results saved to {output_path}[/green]")


@app.command()
def cache_stats():
    """Show cache statistics."""
    try:
        from ..cache import CacheManager
        cache = CacheManager.get_cache()
        
        if not cache.is_connected:
            console.print("[yellow]Cache not connected[/yellow]")
            console.print("Start Redis: docker-compose up -d redis")
            return

        stats = cache.get_stats()
        
        console.print("[bold]Cache Statistics[/bold]\n")
        console.print(f"Connected: [green]Yes[/green]")
        console.print(f"Embedding cache size: {stats.get('embedding_cache_size', 'N/A')}")
        console.print(f"Query cache size: {stats.get('query_cache_size', 'N/A')}")
        console.print(f"Memory used: {stats.get('memory_used', 'N/A')}")
        
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


@app.command()
def cache_clear(
    queries_only: bool = typer.Option(False, "--queries-only", "-q", help="Clear only query cache"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Clear the cache."""
    try:
        from ..cache import CacheManager
        cache = CacheManager.get_cache()
        
        if not cache.is_connected:
            console.print("[yellow]Cache not connected[/yellow]")
            return

        if not confirm:
            if queries_only:
                msg = "Clear all cached query responses?"
            else:
                msg = "Clear ALL cache entries (embeddings and queries)?"
            
            if not typer.confirm(msg):
                console.print("Cancelled")
                return

        if queries_only:
            count = cache.invalidate_all_queries()
            console.print(f"[green]Cleared {count} cached queries[/green]")
        else:
            cache.clear_all()
            console.print("[green]Cache cleared[/green]")
            
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")


# =============================================================================
# Knowledge Graph Commands
# =============================================================================

graph_app = typer.Typer(
    name="graph",
    help="Knowledge Graph commands",
)
app.add_typer(graph_app, name="graph")


@graph_app.command("status")
def graph_status():
    """Show Knowledge Graph status and statistics."""
    from ..knowledge_graph import Neo4jClient

    console.print("[bold]Knowledge Graph Status[/bold]\n")

    try:
        client = Neo4jClient()
        if client.ping():
            console.print("[green]✓[/green] Neo4j: Connected")
            
            stats = client.get_stats()
            console.print(f"  Total nodes: {stats.get('total_nodes', 0)}")
            console.print(f"  Total relationships: {stats.get('total_relationships', 0)}")
            
            if stats.get("nodes_by_type"):
                console.print("\n  Nodes by type:")
                for label, count in stats["nodes_by_type"].items():
                    console.print(f"    • {label}: {count}")
            
            if stats.get("relationships_by_type"):
                console.print("\n  Relationships by type:")
                for rel_type, count in list(stats["relationships_by_type"].items())[:10]:
                    console.print(f"    • {rel_type}: {count}")
            
            client.close()
        else:
            console.print("[red]✗[/red] Neo4j: Not connected")
            console.print("  Run: docker-compose up -d neo4j")
    except Exception as e:
        console.print(f"[red]✗[/red] Neo4j: Error - {e}")
        console.print("  Make sure Neo4j is running: docker-compose up -d neo4j")


@graph_app.command("build")
def graph_build(
    directory: Optional[Path] = typer.Option(None, "--dir", "-d", help="Directory to process"),
    case_id: str = typer.Option(..., "--case-id", "-c", help="Case identifier"),
    case_name: str = typer.Option("", "--case-name", "-n", help="Case name"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", "-r"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Build knowledge graph from documents."""
    setup_logging(verbose)
    
    from ..ingestion import KGIngestionPipeline

    try:
        case = CaseId(case_id)
    except ValueError:
        console.print(f"[red]Error: Invalid case_id[/red]")
        raise typer.Exit(1)

    directory = directory or settings.raw_data_dir / case_id
    
    if not directory.exists():
        console.print(f"[red]Error: Directory not found: {directory}[/red]")
        raise typer.Exit(1)

    console.print(f"[cyan]Building knowledge graph from: {directory}[/cyan]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Initializing...", total=None)
        
        pipeline = KGIngestionPipeline(enable_kg=True)
        
        progress.update(task, description="Setting up databases...")
        pipeline.setup_databases()
        
        progress.update(task, description="Processing documents...")
        summary = pipeline.ingest_directory(
            directory=directory,
            case_id=case,
            case_name=case_name,
            recursive=recursive,
            extract_kg=True,
        )
        
        pipeline.close()
        progress.update(task, completed=True)

    console.print(Panel(
        f"[green]Knowledge Graph Build Complete[/green]\n\n"
        f"Documents processed: {summary['successful']}/{summary['total_files']}\n"
        f"Chunks created: {summary['total_chunks']}\n"
        f"Entities extracted: {summary['total_entities']}\n"
        f"Relationships extracted: {summary['total_relationships']}\n"
        f"Errors: {summary['failed']}",
        title="Build Results",
    ))

    if summary['errors']:
        console.print("\n[yellow]Errors:[/yellow]")
        for err in summary['errors'][:5]:
            console.print(f"  • {err['file']}: {err['error']}")


@graph_app.command("entity")
def graph_entity(
    entity_name: str = typer.Argument(..., help="Entity name to look up"),
    depth: int = typer.Option(1, "--depth", "-d", help="Relationship depth"),
):
    """Show entity and its relationships."""
    from ..knowledge_graph import Neo4jClient

    client = Neo4jClient()
    
    if not client.ping():
        console.print("[red]Neo4j not connected. Run: docker-compose up -d neo4j[/red]")
        return

    # Try exact match first
    entity = client.get_entity(entity_name)
    
    if not entity:
        # Try search
        matches = client.search_entities(entity_name, limit=5)
        if matches:
            console.print(f"[yellow]Entity '{entity_name}' not found exactly. Did you mean:[/yellow]")
            for match in matches:
                console.print(f"  • {match['name']} ({', '.join(match.get('labels', []))})")
            return
        else:
            console.print(f"[red]Entity not found: {entity_name}[/red]")
            return

    # Display entity info
    labels = entity.get("labels", [])
    console.print(Panel(
        f"[bold]{entity['name']}[/bold] ({', '.join(labels)})\n\n" +
        "\n".join(f"{k}: {v}" for k, v in entity.items() 
                 if k not in ["name", "labels", "aliases", "source_doc_ids"]),
        title="Entity Information",
        border_style="cyan",
    ))

    # Get relationships
    relationships = client.get_relationships(entity["name"], direction="both")
    
    if relationships:
        table = Table(title="Relationships")
        table.add_column("Direction", style="dim")
        table.add_column("Type", style="cyan")
        table.add_column("Connected Entity", style="white")
        
        for rel in relationships[:20]:
            direction = "→" if rel["direction"] == "outgoing" else "←"
            table.add_row(direction, rel["type"], rel["other_entity"])
        
        console.print(table)
        
        if len(relationships) > 20:
            console.print(f"[dim]... and {len(relationships) - 20} more[/dim]")
    else:
        console.print("[dim]No relationships found[/dim]")

    client.close()


@graph_app.command("query")
def graph_query_cmd(
    question: str = typer.Argument(..., help="Natural language question"),
    provider: str = typer.Option("openai", "--provider", "-p", help="LLM provider"),
    graph_only: bool = typer.Option(False, "--graph-only", "-g", help="Use only knowledge graph"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
):
    """Query using knowledge graph context."""
    setup_logging(verbose)
    
    from ..retrieval import GraphRAGChain

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Querying...", total=None)
        
        chain = GraphRAGChain(enable_graph=True)
        
        if graph_only:
            response = chain.query_graph_only(question, provider=provider)
        else:
            response = chain.query(question, provider=provider, use_graph=True)
        
        progress.update(task, completed=True)

    console.print(Panel(
        Markdown(response.answer),
        title="Answer",
        border_style="green",
    ))

    if response.sources:
        table = Table(title="Sources")
        table.add_column("Source", style="cyan")
        table.add_column("Document", style="white")
        
        for i, source in enumerate(response.sources, 1):
            table.add_row(f"[{i}]", source.metadata.filename)
        
        console.print(table)

    console.print(f"\n[dim]Time: {response.processing_time_seconds:.2f}s | Tokens: {response.total_tokens}[/dim]")


@graph_app.command("path")
def graph_path(
    entity_a: str = typer.Argument(..., help="First entity"),
    entity_b: str = typer.Argument(..., help="Second entity"),
    max_depth: int = typer.Option(4, "--depth", "-d", help="Maximum path length"),
):
    """Find connection path between two entities."""
    from ..knowledge_graph import Neo4jClient

    client = Neo4jClient()
    
    if not client.ping():
        console.print("[red]Neo4j not connected[/red]")
        return

    path = client.find_path(entity_a, entity_b, max_depth=max_depth)
    
    if not path:
        console.print(f"[yellow]No path found between '{entity_a}' and '{entity_b}'[/yellow]")
        client.close()
        return

    nodes = path.get("nodes", [])
    relationships = path.get("relationships", [])
    
    console.print(f"\n[bold]Path found ({len(nodes)} nodes):[/bold]\n")
    
    path_str = ""
    for i, node in enumerate(nodes):
        labels = ", ".join(node.get("labels", []))
        path_str += f"[cyan]{node['name']}[/cyan] ({labels})"
        if i < len(relationships):
            rel = relationships[i]
            path_str += f" --[{rel['type']}]--> "
    
    console.print(path_str)
    client.close()


@graph_app.command("clear")
def graph_clear(
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation"),
):
    """Clear all nodes and relationships from the knowledge graph."""
    from ..knowledge_graph import Neo4jClient

    if not confirm:
        if not typer.confirm("This will delete ALL nodes and relationships. Continue?"):
            console.print("Cancelled")
            return

    client = Neo4jClient()
    
    if not client.ping():
        console.print("[red]Neo4j not connected[/red]")
        return

    count = client.clear_graph()
    console.print(f"[green]Cleared {count} nodes from knowledge graph[/green]")
    client.close()


@graph_app.command("setup")
def graph_setup():
    """Initialize Neo4j schema (indexes and constraints)."""
    from ..knowledge_graph import Neo4jClient

    client = Neo4jClient()
    
    if not client.ping():
        console.print("[red]Neo4j not connected. Run: docker-compose up -d neo4j[/red]")
        return

    client.setup_schema()
    console.print("[green]✓[/green] Neo4j schema initialized")
    console.print("  Created indexes and constraints for optimal performance")
    client.close()


if __name__ == "__main__":
    app()

