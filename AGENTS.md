# MiniOPC-CUDA Development Rules

- Write all repository content in English, including identifiers, comments, documentation, scripts, and error messages.
- Use C++17 and CUDA C++ for the core implementation.
- Restrict Python to plotting and post-processing unless the user explicitly approves another use.
- Keep code simple enough to explain line-by-line in a technical interview.
- Prefer correctness before optimization.
- Maintain a CPU reference implementation for validating GPU results.
- Never use fake benchmark values. Benchmark results must come from actual execution.
- Never claim industrial or production-level OPC accuracy.
- Never claim that this project uses NVIDIA cuLitho APIs.
- Describe the project as "cuLitho-inspired" only where appropriate.
- Keep CUDA-specific changes compatible with Linux HPC environments.
- Do not silently introduce new dependencies.
- Before changing public interfaces, inspect the existing code and keep CPU and CUDA APIs consistent.
- Add concise comments where CUDA-specific behavior may not be obvious.
- Split future development into small, reviewable tasks instead of making large speculative changes.