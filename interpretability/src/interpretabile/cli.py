"""Command-line entry point.

  interpretabile analyze "What is the capital of France?"
  interpretabile trace   "2 + 2 ="
  interpretabile serve   --port 8000
"""

from __future__ import annotations

import json
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

from .agent import Orchestrator
from .config import get_settings


app = typer.Typer(no_args_is_help=True, add_completion=False)
console = Console()


@app.command()
def analyze(
    prompt: str,
    max_new_tokens: Optional[int] = typer.Option(None, "--max-new-tokens", "-n"),
    no_council: bool = typer.Option(False, "--no-council"),
    no_hallucination: bool = typer.Option(False, "--no-hallucination"),
    json_out: bool = typer.Option(False, "--json"),
):
    """Run the full agentic interpretability pipeline."""
    o = Orchestrator()
    res = o.analyze(
        prompt,
        max_new_tokens=max_new_tokens,
        run_hallucination=False if no_hallucination else None,
        run_council=not no_council,
    )
    if json_out:
        typer.echo(json.dumps(res.as_dict(), indent=2, default=str))
    else:
        console.print(Panel(res.synthesis, title="interpretabile", border_style="cyan"))
        console.print("[dim]agent decisions:[/dim]")
        for d in res.decisions:
            console.print(f"  • {d}")


@app.command()
def trace(prompt: str, max_new_tokens: int = 32):
    """Print a compact JSON trace."""
    from .attribution import attribution_summary
    from .trace import summarize_trace, Tracer
    from .models import load_model

    h = load_model()
    t = Tracer(h).run(prompt, max_new_tokens=max_new_tokens)
    out = {
        "answer": t.completion,
        "summary": summarize_trace(t),
        "attribution": attribution_summary(h, t, step_idx=-1, k=8),
    }
    typer.echo(json.dumps(out, indent=2, default=str))


@app.command()
def models():
    """List registered open-weight models."""
    from .models import REGISTRY
    for hf_id, info in REGISTRY.items():
        console.print(f"[bold]{hf_id}[/bold]  family={info.family}  tier={info.tier}  {info.notes}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False):
    """Start the FastAPI server."""
    import uvicorn
    uvicorn.run("interpretabile.api:app", host=host, port=port, reload=reload)


@app.command()
def info():
    s = get_settings()
    console.print(Panel.fit(
        f"model:     {s.model}\n"
        f"device:    {s.device}\n"
        f"dtype:     {s.dtype}\n"
        f"max_new:   {s.max_new_tokens}\n"
        f"provenance:{s.provenance_path}\n"
        f"judges (openrouter): {list(s.openrouter_judges)}\n"
        f"judges (together):   {list(s.together_judges)}\n"
        f"judges (hf):         {list(s.hf_judges)}\n"
        f"judges (local):      {list(s.local_judges)}\n",
        title="interpretabile",
    ))


if __name__ == "__main__":
    app()
