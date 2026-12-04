# sigma(m_KKpi) handover

- **For Claude CLI at PSI:** start with `cli_tests/CLAUDE_INSTRUCTIONS.md`. It is self-contained.
- The method: `sigma_m_note.pdf`.
- Reference C++ implementation: `SigmaMKKPi.h` (test: `test_sigma.cc` with `test_vectors.csv`, `scale_check.cc`).
- `note_source/`: regenerates every number and the PDF (`bash note_source/run_all.sh build`).
- `sources_check.md`: verification of the references; `conversation_handover.md`: context summary.
