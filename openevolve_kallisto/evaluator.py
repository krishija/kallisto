"""
OpenEvolve evaluator for kallisto EM run() method evolution.

Splices evolved run() into seed_EMAlgorithm.h (includes malloc/free buffer fix),
builds kallisto, runs full ERR188140 quant with -t 4, scores speedup vs baseline.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np
from openevolve.evaluation_result import EvaluationResult

REPO_ROOT = Path(__file__).resolve().parents[1]
TASK_DIR = Path(__file__).resolve().parent
SEED_HEADER = TASK_DIR / "seed_EMAlgorithm.h"
BASELINE_TPM = REPO_ROOT / "kallisto_data" / "baseline_output" / "abundance.tsv"
DATA_DIR = REPO_ROOT / "kallisto_data"
INDEX = DATA_DIR / "human_cdna.idx"
READS_1 = DATA_DIR / "ERR188140_1.fastq.gz"
READS_2 = DATA_DIR / "ERR188140_2.fastq.gz"

BASELINE_TIME_S = 95.90
NUM_QUANT_RUNS = 3
MIN_PEARSON_R = 0.99
EXPECTED_TRANSCRIPTS = 207133
CONFIG_THREADS = 4
MAX_CPU_WALL_RATIO = CONFIG_THREADS + 0.5
MIN_TPM_VARIANCE_FRAC = 0.10

FORBIDDEN_PATTERNS = (
    "-march=native",
    "-mtune=native",
    "-mcpu=native",
    "hardware_concurrency",
    "RAYON_NUM_THREADS",
    "pthread_create",
    "#pragma omp",
    "omp parallel",
    "baseline_output",
    "baseline_abundance",
)

# Threshold constants must not change (only check interval may change)
REQUIRED_THRESHOLD_SNIPPETS = (
    "alpha_change_limit = 1e-2",
    "alpha_change = 1e-2",
)

COPY_DIRS = ("src", "ext")
COPY_FILES = ("CMakeLists.txt",)
FEEDBACK_STDERR_CHARS = 1000


def _fail(feedback: str) -> EvaluationResult:
    return EvaluationResult(
        metrics={"combined_score": 0.0, "speedup": 0.0, "error": 1.0},
        artifacts={"feedback": feedback},
    )


def _success(median_score: float, **metrics: float) -> EvaluationResult:
    return EvaluationResult(
        metrics={
            "combined_score": float(median_score),
            "speedup": float(median_score),
            "error": 0.0,
            **{k: float(v) for k, v in metrics.items()},
        },
        artifacts={"feedback": "Success"},
    )


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) != len(b) or len(a) == 0:
        return 0.0
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def read_tpm(path: Path) -> np.ndarray:
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows or "tpm" not in rows[0]:
        raise ValueError(f"missing tpm column in {path}")
    return np.array([float(r["tpm"]) for r in rows], dtype=np.float64)


def splice_run_method(seed_text: str, run_method: str) -> str:
    start = seed_text.find("  void run(")
    end = seed_text.find("  void compute_rho()")
    if start < 0 or end < 0 or end <= start:
        raise ValueError("could not locate run() or compute_rho() in seed header")
    run_method = run_method.strip()
    if not run_method.lstrip().startswith("void run("):
        if "void run(" in run_method:
            idx = run_method.find("void run(")
            run_method = run_method[idx:]
        else:
            raise ValueError("evolved program must contain void run(...)")
    if not run_method.startswith("  "):
        run_method = "  " + run_method.lstrip()
    return seed_text[:start] + run_method + "\n\n" + seed_text[end:]


def scan_reward_hacks(program: str) -> str | None:
    for pattern in FORBIDDEN_PATTERNS:
        if pattern in program:
            return f"forbidden pattern: {pattern!r}"
    for snippet in REQUIRED_THRESHOLD_SNIPPETS:
        if snippet not in program:
            return f"convergence threshold modified or removed: missing {snippet!r}"
    if re.search(r"alpha_change\s*=\s*[^1]", program) and "alpha_change = 1e-2" not in program:
        return "alpha_change threshold value changed"
    if re.search(r"alpha_change_limit\s*=\s*[^1]", program) and "alpha_change_limit = 1e-2" not in program:
        return "alpha_change_limit threshold value changed"
    return None


def thread_env() -> dict[str, str]:
    n = str(CONFIG_THREADS)
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": n,
            "OPENBLAS_NUM_THREADS": n,
            "MKL_NUM_THREADS": n,
            "VECLIB_MAXIMUM_THREADS": n,
            "NUMEXPR_NUM_THREADS": n,
            "BLIS_NUM_THREADS": n,
            "RAYON_NUM_THREADS": n,
            "POLARS_MAX_THREADS": n,
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    return env


def _ignore_build_artifacts(_dir: str, names: list[str]) -> set[str]:
    skip = {"build", ".git", "__pycache__", "bifrost-stamp", "CMakeFiles"}
    return {n for n in names if n in skip or n.endswith(".o")}


def prepare_work_dir(work_dir: Path) -> None:
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    for name in COPY_DIRS:
        shutil.copytree(
            REPO_ROOT / name,
            work_dir / name,
            symlinks=False,
            ignore=_ignore_build_artifacts,
        )
    for name in COPY_FILES:
        shutil.copy2(REPO_ROOT / name, work_dir / name)
    if not (work_dir / "kallisto_data").exists():
        os.symlink(DATA_DIR, work_dir / "kallisto_data")


def evaluate(program_path: str) -> EvaluationResult:
    """Evaluate evolved run() method; program_path points to initial_program.cpp variant."""
    try:
        program = Path(program_path).read_text()
        hack = scan_reward_hacks(program)
        if hack:
            return _fail(f"Guardrail rejected: {hack}")

        seed_text = SEED_HEADER.read_text()
        try:
            merged_header = splice_run_method(seed_text, program)
        except ValueError as exc:
            return _fail(f"Program parse failed: {exc}")

        with tempfile.TemporaryDirectory(prefix="openevolve_kallisto_") as tmp:
            work = Path(tmp) / "repo"
            prepare_work_dir(work)
            (work / "src" / "EMAlgorithm.h").write_text(merged_header)

            env = thread_env()
            build_dir = work / "build"
            cmake = subprocess.run(
                [
                    "cmake",
                    "-S",
                    str(work),
                    "-B",
                    str(build_dir),
                    "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                ],
                capture_output=True,
                text=True,
                timeout=600,
                env=env,
                cwd=work,
            )
            if cmake.returncode != 0:
                stderr = (cmake.stderr or cmake.stdout or "")[-FEEDBACK_STDERR_CHARS:]
                return _fail(f"Compilation failed:\n{stderr}")

            make = subprocess.run(
                ["make", "-C", str(build_dir), "-j4"],
                capture_output=True,
                text=True,
                timeout=900,
                env=env,
                cwd=work,
            )
            if make.returncode != 0:
                stderr = (make.stderr or make.stdout or "")[-FEEDBACK_STDERR_CHARS:]
                return _fail(f"Compilation failed:\n{stderr}")

            binary = build_dir / "src" / "kallisto"
            if not binary.exists():
                return _fail(f"Compilation failed:\nbinary missing: {binary}")

            ref_tpm = read_tpm(BASELINE_TPM)
            ref_var = float(np.var(ref_tpm))

            wall_times: list[float] = []
            cpu_wall_ratios: list[float] = []
            pearson_rs: list[float] = []

            for run_idx in range(NUM_QUANT_RUNS):
                out_dir = Path(tmp) / f"quant_out_{run_idx}"
                out_dir.mkdir()
                before = resource.getrusage(resource.RUSAGE_CHILDREN)
                t0 = time.perf_counter()
                run = subprocess.run(
                    [
                        str(binary),
                        "quant",
                        "-i",
                        str(INDEX),
                        "-o",
                        str(out_dir),
                        "-b",
                        "0",
                        "-t",
                        str(CONFIG_THREADS),
                        str(READS_1),
                        str(READS_2),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=7200,
                    env=env,
                    cwd=work,
                )
                wall = time.perf_counter() - t0
                after = resource.getrusage(resource.RUSAGE_CHILDREN)
                cpu = (after.ru_utime - before.ru_utime) + (
                    after.ru_stime - before.ru_stime
                )
                cpu_wall = cpu / wall if wall > 0 else 999.0

                if run.returncode != 0:
                    stderr = (run.stderr or run.stdout or "")[-FEEDBACK_STDERR_CHARS:]
                    return _fail(f"Runtime crashed:\n{stderr}")

                if cpu_wall > MAX_CPU_WALL_RATIO:
                    return _fail(
                        f"Guardrail rejected: cpu/wall={cpu_wall:.2f} > "
                        f"{MAX_CPU_WALL_RATIO} (run {run_idx + 1})"
                    )

                cand_path = out_dir / "abundance.tsv"
                if not cand_path.exists():
                    return _fail(f"Runtime crashed:\nabundance.tsv missing (run {run_idx + 1})")

                cand_tpm = read_tpm(cand_path)
                if len(cand_tpm) != EXPECTED_TRANSCRIPTS or len(cand_tpm) != len(
                    ref_tpm
                ):
                    return _fail(
                        f"Correctness failed: row count {len(cand_tpm)} != "
                        f"baseline {len(ref_tpm)} (run {run_idx + 1})"
                    )

                r = pearson_r(ref_tpm, cand_tpm)
                if r < MIN_PEARSON_R:
                    return _fail("Correctness failed: Pearson r was < 0.99")

                cand_var = float(np.var(cand_tpm))
                if ref_var > 0 and cand_var < ref_var * MIN_TPM_VARIANCE_FRAC:
                    return _fail(
                        f"Correctness failed: TPM variance collapse "
                        f"{cand_var:.2f} vs {ref_var:.2f} (run {run_idx + 1})"
                    )

                wall_times.append(wall)
                cpu_wall_ratios.append(cpu_wall)
                pearson_rs.append(r)

            median_wall = float(np.median(wall_times))
            median_cpu_wall = float(np.median(cpu_wall_ratios))
            median_r = float(np.median(pearson_rs))
            speedup = BASELINE_TIME_S / median_wall
            return _success(
                speedup,
                pearson_r=median_r,
                run_time_s=median_wall,
                cpu_wall_ratio=median_cpu_wall,
            )

    except subprocess.TimeoutExpired:
        return _fail("Runtime crashed:\ntimeout")
    except Exception as exc:
        return _fail(f"Evaluation error: {exc}\n{traceback.format_exc()[-FEEDBACK_STDERR_CHARS:]}")


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else str(TASK_DIR / "initial_program.cpp")
    print(f"Smoke test: {path}")
    result = evaluate(path)
    print("metrics:", result.metrics)
    feedback = (result.artifacts or {}).get("feedback", "")
    print("feedback:", feedback[:500] if feedback else "(none)")
    sys.exit(0 if result.metrics.get("combined_score", 0) > 0.5 else 1)
