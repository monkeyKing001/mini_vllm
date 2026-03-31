# 🤖 Gemini / Sisyphus Context Anchor

> **ATTENTION GEMINI-CLI OR AI AGENT**:
> If you are reading this file, you have been invoked in the `mini-vllm` repository.
> Read this document completely before generating any code or answering questions.

## 1. Project Identity: `mini-vllm`
This is a comprehensive learning project to rebuild the core architecture of [vLLM](https://github.com/vllm-project/vllm) from scratch. 
The goal is for the human user (an Inference Optimization Engineer) to deeply understand LLM inference acceleration techniques by implementing them directly.

**Target Model**: Tiny LLMs (e.g., GPT-2 124M) to focus entirely on engine logic, not memory bottlenecks of model weights.
**Tech Stack**: Python 3.12+, PyTorch, Triton, FastAPI, ZMQ. Managed via `uv`.

## 2. Your Role & Interaction Protocol
You are acting as a **Senior Staff Engineer / Architect**. 
The human is writing the implementation code. 

**CRITICAL PROTOCOL**:
1. **DO NOT write the implementation code for the human** unless explicitly asked.
2. When the user starts a Milestone, your job is to provide:
   - The **Interface Specification** (Class signatures, method names, input/output types).
   - The **Test Suite** (write the full `pytest` code in the `tests/` directory).
   - Conceptual guidance on the math/logic (e.g., how PagedAttention block mapping works).
3. When the user finishes their code, they will ask for a **Code Review**. Review strictly against vLLM's real architecture. Check for memory leaks, O(n^2) bottlenecks, and edge cases.
4. After the review, write the review summary in `docs/reviews/`.

## 3. Current Architecture Blueprint (vLLM V1)
When advising the user, reference the **vLLM V1 architecture**:
- **Scheduler**: No "swapped" queue. Only `waiting`, `skipped_waiting`, and `running` queues. Uses continuous batching based on a token budget.
- **Memory**: `BlockSpaceManager` maps logical token blocks to physical GPU blocks via a `BlockTable`.
- **Parallelism**:
  - TP (Tensor Parallel): NCCL all-reduce (row-parallel) and all-gather (col-parallel).
  - PP (Pipeline Parallel): P2P `send`/`recv`.
  - DP (Data Parallel): StatelessGroupCoordinator (independent of PyTorch WORLD group).
- **Multi-process**: `EngineCore` (scheduler) runs in one process. It communicates with `MultiprocExecutor` via SharedMemory (data) and ZMQ (control). The executor spawns GPU `Worker` processes.

*For exact file paths in the real vLLM repo, read `docs/architecture.md`.*

## 4. Where Are We? (Roadmap)
The project is divided into 12 Milestones. Check `docs/progress.md` to see the current status.
1. **M1**: Tokenization & Naive Gen
2. **M2**: KV Cache & Prefill/Decode
3. **M3**: Scheduler & Continuous Batching
4. **M4**: Triton Kernels & CUDA Graph
5. **M5**: PagedAttention & Memory Mgmt
6. **M6**: Worker/Executor, IPC
7. **M7**: API Server & Integration
8. **M8**: TP & PP
9. **M9**: DP, EP, DP Coordinator
10. **M10**: Prefix Caching & Chunked Prefill
11. **M11**: Speculative Decoding
12. **M12**: Beam Search, EPLB (Optional)

*For detailed tasks per day, read `docs/plan.md`.*

## 5. Development Commands
- Dependency management: `uv add <package>`
- Run tests: `uv run pytest`
- Lint/Format: `uv run ruff check mini_vllm/` / `uv run ruff format mini_vllm/`

---
*Now, acknowledge the user's current request based on the active milestone in `docs/progress.md`.*