"""
run_pipeline.py  --  One-Click Pipeline Runner
================================================
Runs all three data science pipeline steps in order:
  1. Preprocess  -- clean data, encode, scale, split
  2. Train       -- compare models, tune, train, save
  3. Evaluate    -- metrics, plots, report

Usage:
    python run_pipeline.py

After this completes successfully (~2-3 minutes), launch the app:
    streamlit run app.py
"""

import subprocess   # Runs shell commands from within Python
import sys          # Access to Python interpreter and command-line arguments
import time         # For timing each step


def run_step(step_name: str, command: list[str]) -> bool:
    """
    Run a single pipeline step and return True if it succeeded.

    Parameters:
        step_name : Human-readable name of the step (for display)
        command   : List of command-line arguments to run
                    e.g. [sys.executable, "-m", "src.preprocess"]

    Returns:
        True if the command succeeded (exit code 0)
        False if the command failed (non-zero exit code)
    """
    print(f"\n{'=' * 60}")
    print(f"  {step_name}")
    print(f"{'=' * 60}")

    start = time.time()

    # subprocess.run() executes the command and waits for it to finish
    # sys.executable = path to the current Python interpreter (e.g. venv/python.exe)
    # This ensures we use the SAME Python that's running this script
    result = subprocess.run(command, check=False)

    elapsed = time.time() - start
    status  = "DONE" if result.returncode == 0 else "FAILED"
    print(f"\n[{status}] {step_name} -- {elapsed:.1f}s")

    return result.returncode == 0


def main():
    print("\n" + "=" * 60)
    print("  Crop Yield Prediction -- Full Pipeline")
    print("  Steps: Preprocess -> Train -> Evaluate")
    print("=" * 60)

    total_start = time.time()
    all_passed  = True

    # ── Step 1: Preprocess ─────────────────────────────────────────────────────
    ok = run_step(
        step_name="Step 1/3: Data Preprocessing",
        command=[sys.executable, "-m", "src.preprocess"]
    )
    if not ok:
        print("\nERROR: Preprocessing failed. Fix errors above before continuing.")
        sys.exit(1)

    # ── Step 2: Train ──────────────────────────────────────────────────────────
    ok = run_step(
        step_name="Step 2/3: Model Training  (this takes 1-2 minutes)",
        command=[sys.executable, "-m", "src.train"]
    )
    if not ok:
        print("\nERROR: Training failed. Fix errors above before continuing.")
        sys.exit(1)

    # ── Step 3: Evaluate ───────────────────────────────────────────────────────
    ok = run_step(
        step_name="Step 3/3: Model Evaluation",
        command=[sys.executable, "-m", "src.evaluate"]
    )
    if not ok:
        print("\nERROR: Evaluation failed. Fix errors above before continuing.")
        sys.exit(1)

    # ── Summary ────────────────────────────────────────────────────────────────
    total = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"  Pipeline complete in {total:.1f}s")
    print("  All artifacts saved to models/ and reports/")
    print("=" * 60)
    print("\nLaunch the Streamlit app:")
    print("    streamlit run app.py\n")


if __name__ == "__main__":
    main()
