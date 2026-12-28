# kvscope documentation

| Page | What it covers |
|---|---|
| [Overview](overview.md) | The problem, what kvscope measures, and what it doesn't |
| [Architecture](architecture.md) | The parts, how events flow between them, and which parts exist today |
| [How tokens are classified](classification.md) | The exact rules behind each cause, with worked examples |
| [Trace format](trace-format.md) | Every event kind, its fields, and what makes a trace invalid |
| [The agent harness](harness.md) | How `kvscope replay` turns public agent traces into a vLLM workload, and what it can't reproduce |
| [Running kvscope](running.md) | Building, testing, and (from v0.1.0) recording and analyzing a run |
| [Results](results.md) | Measurements from real agent workloads, and the go/no-go gate |
| [Tier simulation](simulation.md) | `kvscope simulate`: what a CPU-memory or SSD tier would have saved, and how the estimate is made |
| [Related work](related-work.md) | Systems that already fix parts of the problem, and how kvscope relates to them |
| [Verification](verification.md) | How the code is checked: tests, Miri, Loom, mutation checks, Lean |

Pages marked **Not yet written** describe what will be there at v0.1.0
(December 31, 2026). Everything else describes the code as it is on `main`.
