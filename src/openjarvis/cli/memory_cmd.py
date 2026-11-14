"""``jarvis memory`` — memory management subcommands."""

from __future__ import annotations

import time
from pathlib import Path

import click
from rich.console import Console
from rich.progress import track
from rich.table import Table

from openjarvis.core.config import load_config
from openjarvis.core.registry import MemoryRegistry
from openjarvis.tools.storage.chunking import ChunkConfig
from openjarvis.tools.storage.ingest import ingest_path


def _get_backend(backend_key: str | None = None):
    """Instantiate the configured (or overridden) memory backend."""
    config = load_config()
    key = backend_key or config.memory.default_backend

    # Ensure backends are registered
    import openjarvis.tools.storage  # noqa: F401
    from openjarvis.tools.storage import register_builtin_storage_backends
    register_builtin_storage_backends()

    if not MemoryRegistry.contains(key):
        raise click.ClickException(
            f"Memory backend '{key}' not found. "
            f"Available: {', '.join(MemoryRegistry.keys())}"
        )

    if key == "sqlite":
        return MemoryRegistry.create(key, db_path=config.memory.db_path)
    return MemoryRegistry.create(key)


@click.group()
def memory() -> None:
    """Manage the memory store."""


@memory.command()
@click.argument("path")
@click.option(
    "--backend",
    "-b",
    default=None,
    help="Override the default memory backend.",
)
@click.option(
    "--chunk-size",
    default=512,
    type=click.IntRange(min=1),
    help="Chunk size in tokens.",
)
@click.option(
    "--chunk-overlap",
    default=64,
    type=click.IntRange(min=0),
    help="Overlap between chunks in tokens.",
)
def index(
    path: str,
    backend: str | None,
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    """Index documents from a file or directory."""
    console = Console(stderr=True)
    target = Path(path)

    if not target.exists():
        console.print(f"[red]Path not found:[/red] {path}")
        raise SystemExit(1)

    t0 = time.time()
    cfg = ChunkConfig(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    console.print(f"[cyan]Indexing[/cyan] {path} ...")
    chunks = ingest_path(target, config=cfg)

    if not chunks:
        console.print("[yellow]No indexable content found.[/yellow]")
        return

    mem = _get_backend(backend)
    try:
        replace_source = getattr(mem, "replace_source", None)
        if callable(replace_source):
            documents_by_source = {}
            for chunk in chunks:
                documents_by_source.setdefault(chunk.source, []).append(
                    (
                        chunk.content,
                        {
                            "offset": chunk.offset,
                            "index": chunk.index,
                        },
                    )
                )
            for source, documents in track(
                documents_by_source.items(),
                description="Replacing sources...",
                console=console,
            ):
                replace_source(source, documents)
        else:
            for chunk in track(
                chunks,
                description="Storing chunks...",
                console=console,
            ):
                mem.store(
                    chunk.content,
                    source=chunk.source,
                    metadata={
                        "offset": chunk.offset,
                        "index": chunk.index,
                    },
                )
    finally:
        if hasattr(mem, "close"):
            mem.close()

    elapsed = time.time() - t0
    sources = {c.source for c in chunks}
    console.print(
        f"[green]Indexed {len(chunks)} chunks "
        f"from {len(sources)} file(s) "
        f"in {elapsed:.1f}s.[/green]"
    )


@memory.command()
@click.argument("query", nargs=-1, required=True)
@click.option(
    "--top-k",
    "-k",
    default=5,
    type=int,
    help="Number of results to return.",
)
@click.option(
    "--backend",
    "-b",
    default=None,
    help="Override the default memory backend.",
)
def search(
    query: tuple[str, ...],
    top_k: int,
    backend: str | None,
) -> None:
    """Search the memory store."""
    console = Console()
    query_text = " ".join(query)

    mem = _get_backend(backend)
    try:
        results = mem.retrieve(query_text, top_k=top_k)
    finally:
        if hasattr(mem, "close"):
            mem.close()

    # Also search Tom persistent memory if available
    tom_res = []
    try:
        from openjarvis.memory import get_tom_memory

        tom_mem = get_tom_memory()
        tom_res = tom_mem.retrieve(query_text, top_k=top_k)
    except Exception:
        tom_res = []

    if not results and not tom_res:
        console.print("[yellow]No results found.[/yellow]")
        return

    if results:
        table = Table(title=f"Search: {query_text}")
        table.add_column("#", style="dim", width=3)
        table.add_column("Score", width=8)
        table.add_column("Source", style="cyan")
        table.add_column("Content")

        for i, r in enumerate(results, 1):
            # Truncate content for display
            preview = r.content[:200]
            if len(r.content) > 200:
                preview += "..."
            table.add_row(
                str(i),
                f"{r.score:.4f}",
                r.source or "-",
                preview,
            )

        console.print(table)

    if tom_res:
        tom_table = Table(title=f"Tom Long-Term Memory Results: {query_text}")
        tom_table.add_column("#", style="dim", width=3)
        tom_table.add_column("Score", width=8)
        tom_table.add_column("Category", style="cyan", width=14)
        tom_table.add_column("Key", style="bold", width=16)
        tom_table.add_column("Content")
        for i, tr in enumerate(tom_res, 1):
            preview = tr.content[:150] + ("..." if len(tr.content) > 150 else "")
            tom_table.add_row(str(i), f"{tr.score:.4f}", tr.category, tr.key, preview)
        console.print(tom_table)


def _get_fact_store():
    """Instantiate the automatic-memory fact store from config."""
    from openjarvis.memory.store import create_fact_store

    config = load_config()
    mem = config.memory
    return create_fact_store(
        getattr(mem, "backend", "local"),
        path=getattr(mem, "facts_path", "~/.openjarvis/memory_facts.jsonl"),
        max_facts=getattr(mem, "max_facts", 1000),
    )


@memory.command(name="list")
@click.option(
    "--category",
    "-c",
    default=None,
    help="Filter by category (user_profile, project, episodic, active_context).",
)
def list_facts(category: str | None = None) -> None:
    """List durable facts captured by automatic memory and Tom's persistent store."""
    console = Console()

    # If Tom's long-term memory has items or a category filter was specified, display them
    tom_items = []
    try:
        from openjarvis.memory import get_tom_memory

        tom_mem = get_tom_memory()
        tom_items = tom_mem.list_memories(category=category, limit=50)
    except Exception:
        tom_items = []

    if tom_items:
        title = f"Tom Persistent Memories ({len(tom_items)})"
        if category:
            title += f" [Category: {category}]"
        t = Table(title=title)
        t.add_column("ID", style="dim", width=12)
        t.add_column("Category", style="cyan", width=14)
        t.add_column("Key", style="bold", width=16)
        t.add_column("Content")
        t.add_column("Updated", style="dim", width=19)
        for m in tom_items:
            preview = m.content[:120] + ("..." if len(m.content) > 120 else "")
            t.add_row(m.id, m.category, m.key, preview, m.to_dict()["updated_at_iso"])
        console.print(t)
        if category:
            return

    store = _get_fact_store()
    facts = store.list()
    if not facts and not tom_items:
        console.print("[yellow]No memory facts stored yet.[/yellow]")
        return

    if facts:
        table = Table(title=f"Memory Facts ({len(facts)})")
        table.add_column("#", style="dim", width=4)
        table.add_column("Fact")
        table.add_column("Source", style="cyan")
        table.add_column("Trust")
        any_quarantined = False
        for i, fact in enumerate(facts, 1):
            quarantined = not fact.trusted_for_recall
            any_quarantined = any_quarantined or quarantined
            trust_disp = (
                "[red]⚠ quarantined[/red]"
                if quarantined
                else f"[green]{fact.trust or 'legacy'}[/green]"
            )
            table.add_row(str(i), fact.text, fact.source or "-", trust_disp)
        console.print(table)
        if any_quarantined:
            console.print(
                "[red]⚠ quarantined[/red] facts are retained for audit but excluded "
                "from model recall because they may contain hostile input. Review "
                "one and run [bold]jarvis memory trust <#>[/bold] to allow recall."
            )


@memory.command(name="remember")
@click.argument("content")
@click.option(
    "--category",
    "-c",
    default="active_context",
    type=click.Choice(["user_profile", "project", "episodic", "active_context"], case_sensitive=False),
    help="Memory category pillar.",
)
@click.option("--key", "-k", default="", help="Optional identifier or topic key.")
def remember_cmd(content: str, category: str, key: str) -> None:
    """Store a persistent memory item."""
    console = Console()
    from openjarvis.memory import SensitiveMemoryError, get_tom_memory

    try:
        tom_mem = get_tom_memory()
        mem_id = tom_mem.add_memory(
            content=content,
            category=category.lower(),
            key=key,
            source="cli.memory_remember",
        )
        console.print(f"[green]Stored memory {mem_id} [{category.lower()}]:[/green] {content}")
    except SensitiveMemoryError as exc:
        console.print(f"[red]Cannot store sensitive memory: {exc}[/red]")
        raise SystemExit(1)


@memory.command(name="update")
@click.argument("memory_id")
@click.argument("content")
@click.option("--key", "-k", default=None, help="Optional updated key.")
def update_cmd(memory_id: str, content: str, key: str | None) -> None:
    """Update content and key of an existing memory item."""
    console = Console()
    from openjarvis.memory import SensitiveMemoryError, get_tom_memory

    try:
        tom_mem = get_tom_memory()
        updated = tom_mem.update_memory(memory_id, content, key=key)
        if updated:
            console.print(f"[green]Updated memory {memory_id}.[/green]")
        else:
            console.print(f"[red]Memory {memory_id} not found.[/red]")
            raise SystemExit(1)
    except SensitiveMemoryError as exc:
        console.print(f"[red]Update blocked: {exc}[/red]")
        raise SystemExit(1)


@memory.command(name="delete")
@click.argument("memory_id")
@click.option("--yes", "-y", is_flag=True, default=False, help="Skip confirmation.")
def delete_cmd(memory_id: str, yes: bool) -> None:
    """Delete a memory item by ID."""
    console = Console()
    from openjarvis.memory import get_tom_memory

    tom_mem = get_tom_memory()
    if not yes:
        if not click.confirm(f"Delete memory {memory_id}?"):
            console.print("[dim]Aborted.[/dim]")
            return
    deleted = tom_mem.delete_memory(memory_id)
    if deleted:
        console.print(f"[green]Deleted memory {memory_id}.[/green]")
    else:
        console.print(f"[red]Memory {memory_id} not found.[/red]")
        raise SystemExit(1)


@memory.command(name="trust")
@click.argument("index", type=int)
def trust_fact(index: int) -> None:
    """Promote quarantined fact INDEX (as shown by `memory list`) to trusted.

    Only do this after reading the fact: a quarantined fact matched an
    injection pattern, and promoting it puts its text into future prompts.
    """
    console = Console()

    store = _get_fact_store()
    facts = store.list()
    if not 1 <= index <= len(facts):
        console.print(
            f"[red]No fact #{index}.[/red] "
            f"{len(facts)} fact(s) stored — see [bold]jarvis memory list[/bold]."
        )
        raise SystemExit(1)

    fact = facts[index - 1]
    if fact.trusted_for_recall:
        console.print(f"[yellow]Fact #{index} is already recallable.[/yellow]")
        return
    if not store.promote_reviewed(index - 1, fact.text):
        console.print(f"[red]Could not update fact #{index}.[/red]")
        raise SystemExit(1)
    console.print(f"[green]Fact #{index} is now trusted for recall:[/green]")
    console.print(f"  {fact.text}")


@memory.command()
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    default=False,
    help="Skip the confirmation prompt.",
)
def clear(yes: bool) -> None:
    """Remove all durable facts and persistent memories."""
    console = Console()

    store = _get_fact_store()
    count = store.count()

    try:
        from openjarvis.memory import get_tom_memory

        tom_mem = get_tom_memory()
        tom_count = tom_mem.count()
    except Exception:
        tom_mem = None
        tom_count = 0

    total = count + tom_count
    if total == 0:
        console.print("[yellow]No memory facts to clear.[/yellow]")
        return

    if not yes:
        if not click.confirm(f"Remove all {total} stored memory fact(s)?"):
            console.print("[dim]Aborted.[/dim]")
            return

    removed = 0
    if count > 0:
        removed += store.clear()
    if tom_mem is not None and tom_count > 0:
        removed += tom_mem.clear_all_memories(confirm=True)

    console.print(f"[green]Cleared {removed} memory fact(s).[/green]")


@memory.command()
@click.option(
    "--backend",
    "-b",
    default=None,
    help="Override the default memory backend.",
)
def stats(backend: str | None) -> None:
    """Show memory store statistics."""
    console = Console()

    mem = _get_backend(backend)
    try:
        count = 0
        if hasattr(mem, "count"):
            count = mem.count()

        table = Table(title="Memory Statistics")
        table.add_column("Property", style="cyan")
        table.add_column("Value")
        table.add_row("Backend", mem.backend_id)
        table.add_row("Documents", str(count))

        if hasattr(mem, "_db_path"):
            db_path = Path(mem._db_path)
            if db_path.exists():
                size_kb = db_path.stat().st_size / 1024
                table.add_row(
                    "Database size",
                    f"{size_kb:.1f} KB",
                )
            table.add_row("Database path", str(db_path))

        # Add Tom Memory stats if available
        try:
            from openjarvis.memory import (
                CATEGORY_ACTIVE_CONTEXT,
                CATEGORY_EPISODIC,
                CATEGORY_PROJECT,
                CATEGORY_USER_PROFILE,
                get_tom_memory,
            )

            tom_mem = get_tom_memory()
            table.add_row("Tom SQLite DB", str(tom_mem.db_path))
            table.add_row("Tom Memories (Total)", str(tom_mem.count()))
            table.add_row("  - User Profile", str(tom_mem.count(CATEGORY_USER_PROFILE)))
            table.add_row("  - Project", str(tom_mem.count(CATEGORY_PROJECT)))
            table.add_row("  - Episodic", str(tom_mem.count(CATEGORY_EPISODIC)))
            table.add_row("  - Active Context", str(tom_mem.count(CATEGORY_ACTIVE_CONTEXT)))
        except Exception:
            pass

        console.print(table)
    finally:
        if hasattr(mem, "close"):
            mem.close()
