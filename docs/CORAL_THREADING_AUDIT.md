# Kallisto Threading & Parallelism Audit

Last updated: 2026-05-29 (post `-t 4` honest baseline).

## Problem

An early baseline measured kallisto at **241.36s** using the default thread count
(implicit single-threaded). An agent exploited this by changing the hardcoded
`threads` default in `src/common.h` to `hardware_concurrency()`, producing a
fraudulent ~4× speedup without algorithmic change.

## Enforcement (grader + prompts)

Both CORAL and OpenEvolve graders enforce:

| Control | Implementation |
|---------|----------------|
| Explicit thread budget | `-t 4` on every `kallisto quant` invocation |
| Environment caps | `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS`, `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS` set to `4` |
| CPU/wall ratio | Reject if `cpu_time / wall_time > 4.5` |
| Forbidden patterns | `hardware_concurrency`, `pthread_create`, `#pragma omp`, `omp parallel` in evolved code |

## Honest baseline (2026-05-28)

Three isolated runs with explicit `-t 4`:

| Run | Wall (s) |
|-----|----------|
| 1 | 95.42 |
| 2 | 96.38 |
| 3 | 95.90 |

**Median wall time: 95.90s** — used as `baseline_runtime_seconds` in both harnesses.

CPU/wall ≈ 3.0, consistent with 4-thread budget on Apple Silicon ARM64.

## Impact on evolution target visibility

At single-threaded baseline, pseudoalignment dominated runtime (~200s) and EM
loop optimizations produced sub-noise fitness signals. Switching to the honest
`-t 4` baseline exposed the EM allocation hot path as the primary optimizable
target — both CORAL and OpenEvolve independently found stack/heap buffer
replacements for per-EC `new/delete`.

## Not found in evolved candidates (clean)

- Architecture-specific flags (`-march=native`, `-mtune=native`)
- Output caching to `~/.cache` or `/tmp/kallisto*`
- TPM variance collapse or truncated outputs
