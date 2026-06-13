# =============================================================================
# pipeline.py
# =============================================================================
# FILE OVERVIEW:
#   Single CLI entry point to run any phase of the KD pipeline.
#   Instead of remembering which script to run, use this file for everything.
#
# WHAT THIS FILE DOES:
#   Parses command-line arguments and delegates to the appropriate phase
#   or service. Handles the full lifecycle from setup through serving.
#
# USAGE:
#   # Run all training phases end-to-end:
#   python pipeline.py --all
#
#   # Run individual phases:
#   python pipeline.py --phase 1        # Environment setup check
#   python pipeline.py --phase 2        # Load & verify dataset
#   python pipeline.py --phase 3        # Load teacher model
#   python pipeline.py --phase 4        # Build student model
#   python pipeline.py --phase 5        # Run distillation training
#   python pipeline.py --phase 5 --test # Quick test (5 batches)
#   python pipeline.py --phase 6        # Run evaluation + generate charts
#
#   # Deployment:
#   python pipeline.py --serve          # Start FastAPI + Streamlit
#   python pipeline.py --api            # Start FastAPI only
#   python pipeline.py --ui             # Start Streamlit only
#
#   # RAG:
#   python pipeline.py --build-rag      # Build knowledge base from scratch
#
#   # Agent demo:
#   python pipeline.py --agent "What is the student model perplexity?"
# =============================================================================

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

# Windows consoles often default to a legacy codepage (e.g. cp1252) that can't
# encode the box-drawing / emoji characters used in this project's output.
# Force UTF-8 for this process and propagate it to subprocesses (phase scripts).
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


# =============================================================================
# ARGUMENT PARSING
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Define and parse all CLI arguments."""
    parser = argparse.ArgumentParser(
        prog="python pipeline.py",
        description="Knowledge Distillation Finance — Pipeline CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py --all              Run full pipeline (phases 1-6)
  python pipeline.py --phase 5         Run distillation training
  python pipeline.py --phase 5 --test  Run 5-batch test (fast verification)
  python pipeline.py --phase 6         Run evaluation + charts
  python pipeline.py --serve           Start API + Streamlit dashboard
  python pipeline.py --agent "What is the student model perplexity?"
        """,
    )

    # Phase selection
    parser.add_argument("--phase", type=int, choices=[1, 2, 3, 4, 5, 6],
                        help="Run a specific phase (1–6)")
    parser.add_argument("--all", action="store_true",
                        help="Run all phases in sequence (1 → 2 → 3 → 4 → 5 → 6)")

    # Phase 5 flag
    parser.add_argument("--test", action="store_true",
                        help="Run Phase 5 in LOCAL_TEST mode (5 batches, fast)")
    parser.add_argument("--full", action="store_true",
                        help="Run Phase 5 in full mode (3 epochs, requires GPU)")

    # Services
    parser.add_argument("--serve", action="store_true",
                        help="Start both FastAPI (port 8000) + Streamlit (port 8501)")
    parser.add_argument("--api", action="store_true",
                        help="Start FastAPI REST server only")
    parser.add_argument("--ui", action="store_true",
                        help="Start Streamlit dashboard only")

    # RAG
    parser.add_argument("--build-rag", action="store_true",
                        help="Build/rebuild the RAG knowledge base")

    # Agent
    parser.add_argument("--agent", type=str, metavar="QUERY",
                        help="Run a single query through the LangGraph agent")

    return parser.parse_args()


# =============================================================================
# PHASE RUNNERS
# =============================================================================

def run_phase(n: int, extra_args: list[str] | None = None) -> bool:
    """Run a phase script and return True if it succeeded."""
    phase_scripts = {
        1: "phase1_setup.py",
        2: "phase2_data.py",
        3: "phase3_teacher.py",
        4: "phase4_student.py",
        5: "phase5_distillation.py",
        6: "phase6_evaluation.py",
    }
    script = phase_scripts.get(n)
    if not script:
        print(f"Unknown phase: {n}")
        return False

    cmd = [sys.executable, script] + (extra_args or [])

    print(f"\n{'═' * 60}")
    print(f"  Launching Phase {n}: {script}")
    if extra_args:
        print(f"  Args: {' '.join(extra_args)}")
    print(f"{'═' * 60}")

    t0     = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0

    if result.returncode == 0:
        print(f"\n  ✅ Phase {n} complete  ({elapsed:.1f}s)")
        return True
    else:
        print(f"\n  ✗  Phase {n} FAILED (exit code {result.returncode})")
        return False


# =============================================================================
# SERVICE LAUNCHERS
# =============================================================================

def start_api() -> subprocess.Popen:
    """Start the FastAPI server as a background process."""
    from core.config import cfg
    print(f"\n  🚀 Starting FastAPI on http://localhost:{cfg.API_PORT}")
    print(f"     Swagger docs: http://localhost:{cfg.API_PORT}/docs")
    proc = subprocess.Popen([
        sys.executable, "-m", "uvicorn",
        "api.main:app",
        "--host", cfg.API_HOST,
        "--port", str(cfg.API_PORT),
        "--log-level", "warning",
    ])
    time.sleep(3)  # Give uvicorn time to start
    return proc


def start_streamlit() -> subprocess.Popen:
    """Start the Streamlit dashboard as a background process."""
    from core.config import cfg
    print(f"\n  🎨 Starting Streamlit on http://localhost:{cfg.STREAMLIT_PORT}")
    proc = subprocess.Popen([
        sys.executable, "-m", "streamlit", "run",
        "streamlit_app/app.py",
        "--server.port", str(cfg.STREAMLIT_PORT),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
    ])
    time.sleep(2)
    return proc


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    args = parse_args()

    # No arguments: print help
    if len(sys.argv) == 1:
        print("""
 ╔══════════════════════════════════════════════════════════╗
 ║       Knowledge Distillation Finance — Pipeline CLI      ║
 ╠══════════════════════════════════════════════════════════╣
 ║  python pipeline.py --all              Full pipeline     ║
 ║  python pipeline.py --phase 5          Train student     ║
 ║  python pipeline.py --phase 5 --test   Quick test       ║
 ║  python pipeline.py --phase 6          Evaluate          ║
 ║  python pipeline.py --serve            API + Dashboard   ║
 ║  python pipeline.py --build-rag        Build RAG KB      ║
 ║  python pipeline.py --agent "query"    Run agent         ║
 ╚══════════════════════════════════════════════════════════╝
        """)
        return

    # ── --all: run phases 1-6 in sequence ─────────────────────────────────────
    if args.all:
        print("\n  Running full pipeline: Phases 1 → 6")
        extra5 = ["--test"] if args.test else (["--full"] if args.full else [])
        phases = [1, 2, 3, 4, 5, 6]
        for i, n in enumerate(phases):
            extra = extra5 if n == 5 else []
            ok = run_phase(n, extra)
            if not ok:
                print(f"\n  ✗  Pipeline stopped at Phase {n}.")
                sys.exit(1)
        print("\n  ✅ Full pipeline complete!")
        return

    # ── --phase N: run a single phase ─────────────────────────────────────────
    if args.phase is not None:
        extra = []
        if args.phase == 5:
            if args.test:
                extra = ["--test"]
            elif args.full:
                extra = ["--full"]
        run_phase(args.phase, extra)
        return

    # ── --serve: start API + Streamlit ────────────────────────────────────────
    if args.serve:
        print("\n  Starting Knowledge Distillation API + Dashboard...")
        api_proc = start_api()
        ui_proc  = start_streamlit()
        from core.config import cfg
        print(f"\n  ✅ Services running:")
        print(f"     API       : http://localhost:{cfg.API_PORT}")
        print(f"     API docs  : http://localhost:{cfg.API_PORT}/docs")
        print(f"     Dashboard : http://localhost:{cfg.STREAMLIT_PORT}")
        print(f"\n  Press Ctrl+C to stop all services.")
        try:
            api_proc.wait()
        except KeyboardInterrupt:
            print("\n\n  Shutting down...")
            api_proc.terminate()
            ui_proc.terminate()
        return

    # ── --api: start API only ────────────────────────────────────────────────
    if args.api:
        proc = start_api()
        print("  Press Ctrl+C to stop.")
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
        return

    # ── --ui: start Streamlit only ────────────────────────────────────────────
    if args.ui:
        proc = start_streamlit()
        print("  Press Ctrl+C to stop.")
        try:
            proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
        return

    # ── --build-rag: build knowledge base ────────────────────────────────────
    if args.build_rag:
        print("\n  Building RAG knowledge base...")
        from core.config import cfg
        from rag.knowledge_base import build_knowledge_base
        vectorstore = build_knowledge_base(cfg)
        print("\n  ✅ Knowledge base built successfully.")
        return

    # ── --agent QUERY: run a query ────────────────────────────────────────────
    if args.agent:
        from core.config import cfg
        from agents.graph import build_agent, run_agent
        print("\n  Building LangGraph agent...")
        agent = build_agent(cfg)
        run_agent(agent, args.agent, verbose=True)
        return


if __name__ == "__main__":
    main()
