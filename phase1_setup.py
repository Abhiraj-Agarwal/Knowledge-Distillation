# =============================================================================
# phase1_setup.py
# =============================================================================
# FILE OVERVIEW:
#   Phase 1 of the Knowledge Distillation pipeline — Environment Setup.
#   This is the FIRST script to run. It verifies that all required libraries
#   are correctly installed, checks whether a GPU is available, and locks in
#   a global random seed for reproducibility.
#
# WHAT THIS FILE DOES:
#   Step 1: Import-check all required libraries (transformers, datasets, torch, etc.)
#   Step 2: Detect CUDA GPU availability and print device details
#   Step 3: Set global random seed (42) across Python, NumPy, and PyTorch
#
# FIXES FROM NOTEBOOK VERSION:
#   - Removed sys.stdout.reconfigure() which crashes in Jupyter/Colab
#     (Jupyter's stdout is not a real file stream and has no reconfigure method)
#   - Now uses a safe try/except guard instead
#
# HOW TO RUN:
#   python phase1_setup.py
#
# EXPECTED OUTPUT:
#   [1/3] Checking library imports...
#         transformers : 4.x.x  ✓
#         datasets     : 2.x.x  ✓
#         ...
#   [2/3] Checking CUDA / GPU...
#         CUDA available : True/False
#   [3/3] Setting global seed to 42...
#         ✅ Seed set. All random operations are now reproducible.
#   ✅ Phase 1 complete. Ready for Phase 2.
# =============================================================================

import sys

# ---------------------------------------------------------------------------
# ENCODING FIX — Safe version
# ---------------------------------------------------------------------------
# The original notebook called sys.stdout.reconfigure(encoding="utf-8")
# This works in a terminal but raises AttributeError in Jupyter/Colab
# because Jupyter wraps stdout in its own OutStream object which lacks
# the reconfigure() method.
# FIX: wrap in try/except so the script works in BOTH environments.
# ---------------------------------------------------------------------------
try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass  # Running in Jupyter/Colab — already handles Unicode correctly

import os
import random

# ---------------------------------------------------------------------------
# STEP 1 — Verify all required libraries are importable
# ---------------------------------------------------------------------------
# Why do this explicitly?
#   pip install can succeed but leave broken installs in edge cases.
#   Importing here catches those immediately with a clear error message
#   rather than a confusing crash 200 lines later in Phase 3.
# ---------------------------------------------------------------------------

print("\n[1/3] Checking library imports...")
print("      " + "-" * 40)

required = {
    "transformers": "transformers",   # Hugging Face model library
    "datasets":     "datasets",       # Hugging Face dataset library
    "accelerate":   "accelerate",     # Mixed-precision / multi-GPU helper
    "torch":        "torch",          # PyTorch deep learning framework
    "numpy":        "numpy",          # Numerical array library
    "matplotlib":   "matplotlib",     # Chart generation
    "wandb":        "wandb",          # Weights & Biases experiment tracking
    "langchain":    "langchain",      # LangChain LLM orchestration
    "langgraph":    "langgraph",      # LangGraph multi-step agents
    "fastapi":      "fastapi",        # FastAPI REST server
    "streamlit":    "streamlit",      # Streamlit dashboard
    "faiss-cpu":    "faiss",          # FAISS vector store (RAG)
    "google-generativeai": "google.generativeai",  # Gemini LLM
}

all_ok   = True
warnings = []

for display_name, module_name in required.items():
    try:
        mod     = __import__(module_name)
        version = getattr(mod, "__version__", "unknown")
        print(f"      {display_name:<22}: {version}  ✓")
    except ImportError:
        # Distinguish between CRITICAL (core ML) and OPTIONAL (new features)
        critical = display_name in {"torch", "transformers", "datasets", "numpy"}
        if critical:
            print(f"      {display_name:<22}: NOT FOUND  ✗  ← CRITICAL")
            all_ok = False
        else:
            print(f"      {display_name:<22}: NOT FOUND  ⚠  (install with pip)")
            warnings.append(display_name)

if not all_ok:
    print("\n  ✗  Critical libraries missing.")
    print("     Run:  pip install -r requirements.txt")
    sys.exit(1)

if warnings:
    print(f"\n  ⚠  Optional libraries missing: {', '.join(warnings)}")
    print("     Run:  pip install -r requirements.txt  to install all.")

print()


# ---------------------------------------------------------------------------
# STEP 2 — Check CUDA / GPU availability
# ---------------------------------------------------------------------------
# What is CUDA?
#   CUDA is NVIDIA's parallel computing platform. PyTorch uses it to offload
#   tensor math to the GPU — dramatically faster for large model training.
#   torch.cuda.is_available() returns True ONLY IF:
#     a) An NVIDIA GPU is present, AND
#     b) The CUDA toolkit is installed, AND
#     c) Your PyTorch was compiled with CUDA support ("+cpu" builds → False)
# ---------------------------------------------------------------------------

import torch   # Imported AFTER the check loop above

print("[2/3] Checking CUDA / GPU...")
print("      " + "-" * 40)

cuda_available = torch.cuda.is_available()
print(f"      CUDA available : {cuda_available}")

if cuda_available:
    gpu_name  = torch.cuda.get_device_name(0)   # "Tesla T4", "RTX 3080", etc.
    total_mem = torch.cuda.get_device_properties(0).total_memory
    vram_gb   = total_mem / (1024 ** 3)

    print(f"      GPU name       : {gpu_name}")
    print(f"      VRAM (total)   : {vram_gb:.2f} GB")
    print("      ✅ GPU detected. All phases can run locally.")
else:
    print("      ⚠  Running on CPU only.")
    print("      → Phases 1–4 and 6 will run on CPU (slower but works).")
    print("      → Phase 5 (training) is much faster on a GPU.")

print()


# ---------------------------------------------------------------------------
# STEP 3 — Set global random seed
# ---------------------------------------------------------------------------
# Why FOUR separate seed calls?
#   Python, NumPy, PyTorch CPU, and PyTorch GPU each maintain their own
#   independent pseudo-random number generators (PRNGs).
#   Setting one does NOT affect the others — you must seed all four.
# ---------------------------------------------------------------------------

import numpy as np
from core.utils import set_seed

print("[3/3] Setting global seed to 42...")
print("      " + "-" * 40)

set_seed(42)
print("      ✅ Seed set. All random operations are now reproducible.")
print()


# ---------------------------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------------------------
print("=" * 50)
print("  ✅ Phase 1 complete. Ready for Phase 2.")
print("=" * 50)
print()
