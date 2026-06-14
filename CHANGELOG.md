# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/), and the project uses
semantic versioning.

## [0.1.0] - 2026-06-13

First public release.

### Added
- Coalesced Multi-Class Tsetlin Machine (`cdllm.tm`) with integer-weighted,
  clause-sharing policy, numba-parallel training, and pure-numpy inference.
- Clause-driven controller (`cdllm.control`) that routes, abstains, and escalates,
  with a vote-margin selective-prediction knob.
- Human-editable policy recourse: suppress, reweight, and add clauses, with a
  greedy clause-fix search and a measured edit-to-fix rate.
- Signed, SAT-checkable clause receipts (`cdllm.verify`) with DIMACS export and
  Glucose 4 replay.
- Frozen-LLM feature backends (sentence-transformer, Ollama, lexical TF-IDF) and
  a quantile thermometer booleniser.
- CLINC150 and Banking77 loaders, the full experiment scripts, the five-seed
  parallel sweep, and the figure and paper-input generators.
- Research paper (`paper/report.pdf`), novelty audit, and a pytest suite.
