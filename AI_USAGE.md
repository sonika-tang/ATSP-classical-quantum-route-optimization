# AI Usage Acknowledgement (Code)

This file records how AI tools were used in the code of our ATSP project, as required by the CSG10Y4T1-SE-QC AI Usage Policy 2026.

## Usage record

Source files are in `src/atsp/`; other paths are from the repository root. Claude and Claude Code used Opus 5.5 unless noted. The ChatGPT model is logged as GPT-6 for entries 7 and 8.

| # | File/area | Tool | AI help | Use, extent | Checked by | Can explain |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `grover/encoding.py` | ChatGPT | Explanation and example | Idea only, Small | Unit tests | Yes |
| 2 | `grover/diffuser.py` | ChatGPT | Code generation, explanation | Edited, Large | Circuit review, tests | Yes |
| 3 | `eval/metrics.py` | ChatGPT | Explained formulas, validation, errors | Edited, Medium | Hand-calculated examples | Yes |
| 4 | `data_fetch.py` | Claude | Wrote the distance request | As-is, Small | Code reading, location tests | Yes |
| 5 | `qaoa/circuit.py` | Claude | Wrote transpile and parameter functions | As-is, Small | Code reading | Yes |
| 6 | QAOA technical guide | Claude, ChatGPT | Documented existing workflow | As-is, Large | Compared with code | Yes |
| 7 | QUBO-to-Ising and QAOA circuit | ChatGPT | Explanation only | Idea only, Medium | Code and tests | Yes |
| 8 | QAOA optimizer and benchmark | ChatGPT | Code review, suggestions | Idea only, Small | pytest, Ruff | Yes |
| 9 | `frontend/` | Claude, ChatGPT | Generated nearly the whole frontend | Edited, Large | Vitest, browser tests | Partly |
| 10 | `qaoa/`, `experiments/`, QAOA tests | Claude, ChatGPT | Generated most modules and tests | Edited, Large | Methodology check, tests | Partly |
| 11 | `bruteforce.py`, `tests/test_bruteforce.py`, `run_bruteforce.py` | Claude, ChatGPT | Debugging, partial code | Edited, Medium | Tests, all 24 routes | Yes |
| 12 | Repository skeleton | Claude Code | Initial project structure | Edited, Medium | Check and edit before pushing | Yes |
| 13 | `grover/oracle.py`, `grover/start_state.py`, `grover/solver.py` | Claude Code | Help with coding, oracle explanation | Edited, Large | Read and worked through | Partly |
| 14 | `eval/experiments.py`, `eval/compare.py`, `results/grover_experiments/` | Claude Code | Design tests, charts, comparison | Edited, Medium | Figures vs runs | Partly |
| 15 | `Dockerfile`, Cloud Run, API/frontend/CI fixes | Claude Code (Opus 4.6) | Hosting setup, debugging | Edited, Small | Cloud Run console, manual test | Yes |

Notes:

- Entries 9 and 10: The student wrote the specifications. Claude later updated the QAOA settings, evaluation and deployment UI (9), refactored the circuit and optimizer code, and proposed the initial benchmark method (10).
- Entry 11: The student wrote the core `solve_brute_force()` and the original toy test.

## Prompts

1. "Simply explain and provide example of encoding and decoding of grover"
2. "Can you explain the process of making diffuser"
3. "Help me diagnose and fix the package import error in my ATSP Quantum Computing project."; "Implement the CSV export functionality for my existing Brute Force algorithm."
4. "Based on the location provided in phnom_penh_matrix.csv fetch the total distance of these location using open street map api"
5. "In circuit.py create function to transpile from logical gate into basic gate"
6. "Document our existing QAOA implementation, modules and workflow in a technical guide."
7. "Explain our existing QUBO-to-Ising conversion and how it connects to the current circuit."
8. "Review my existing QAOA code and suggest safe debugging, refactoring and local test steps."
9. "Next Task: Implement React Frontend and Integrate the Cleaned ATSP Backend"; "Implement QAOA Phase 2: Adopt the Verified Benchmark-v2 Deployment Configuration in the Application."
10. "Create the INITIAL PROJECT SKELETON for ATSP project that follow the project proposal uploaded"
11. "Create comparison evaluation figure for Grover based on the result of the run"
12. "Help set it up for Cloud Run"; "The ci run fail help fix it, show me step by step"

## Verification

AI-assisted code was checked with unit tests (pytest), Ruff, Vitest/npm tests, live browser smoke tests, and manual checks against known results. These included all 24 brute-force routes, hand-calculated metric examples and the actual runs. The table shows the check used for each entry.

## Acknowledgement statement

For the code, ChatGPT (GPT-6) and Claude (Opus 5.5; Claude Code with Opus 5.5 and Opus 4.6) were used to explain and debug code, write documentation and comments, set up the project skeleton and Cloud Run deployment, and generate parts of the code, including several QAOA and Grover modules, the React frontend, and the Grover evaluation charts. All AI-assisted code was reviewed and tested by the students using unit tests, pytest, Vitest and manual checks. The students, TANG Sonika, KEM Veysean, OENG Gechty, KEO Sivmey, take full responsibility for the code, as outlined in CADT policies.
