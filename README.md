# mini-vllm

> [!TIP]
> **Ask your agents (GEMINI/CLAUDE)!**
> If you are new to this project, ask your agent:
> "What is this project and how can I develop or participate in this project?"

---

[한국어 버전 (Korean Version)](./README.ko.md)

`mini-vllm` is a learning project to rebuild the core architecture of [vLLM](https://github.com/vllm-project/vllm) from scratch.

## 🎯 Project Goals

The objective is for an Inference Optimization Engineer to deeply understand the core technologies of LLM inference engines. By targeting Tiny LLMs (e.g., GPT-2 124M), we focus entirely on the engine's software logic and architectural optimization rather than hardware memory bottlenecks.

Key implementation goals:
- **Memory Management**: PagedAttention, KV Cache management, and BlockSpaceManager.
- **Inference Optimization**: Continuous Batching, Triton kernel development, and CUDA Graph.
- **System Architecture**: Multi-process design with IPC using ZMQ and SharedMemory.
- **Distributed Inference**: Tensor Parallelism (TP), Pipeline Parallelism (PP), etc.

## 🛠️ Requirements

- **OS**: Linux (Recommended)
- **Python**: 3.12 or higher
- **Package Manager**: [`uv`](https://astral.sh/uv) (Required)
- **GPU**: CUDA-capable GPU (Recommended for Triton and acceleration features)

## ⚙️ Installation

This project uses `uv` for fast Python package management.

1. **Install uv** (if not already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Setup Environment**:
   ```bash
   # Clone the repository
   git clone https://github.com/your-repo/mini-vllm.git
   cd mini-vllm

   # Sync dependencies and create virtual environment
   uv sync
   ```

## 🧪 Running Tests

Each milestone is developed following a Test-Driven Development (TDD) approach.

```bash
# Run all tests
uv run pytest

# Run a specific test file (e.g., M1 Tokenization)
uv run pytest tests/test_m01_tokenization.py
```

## 📚 Project Structure & Documentation

- `docs/plan.md`: Detailed roadmap of all 12 milestones.
- `docs/architecture.md`: Reference map between this project and the real vLLM V1 architecture.
- `docs/progress.md`: Track current progress and milestone status.
- `docs/learnings/`: Weekly learning logs and technical retrospectives.
- `docs/reviews/`: Code review summaries for each completed milestone.

## 🚀 Workflow

The project follows a collaborative workflow between the developer and an AI agent:

1. **Design & Test**: At the start of a milestone, the AI provides interface specifications and `pytest` code.
2. **Implementation**: The human developer writes the actual implementation logic.
3. **Validation**: Confirm the implementation passes the provided tests.
4. **Review**: Request a code review from the AI to align with vLLM's production standards.

---

## 🗺️ Milestones

1. **M1**: Tokenization & Naive Generation
2. **M2**: KV Cache & Prefill/Decode
3. **M3**: Scheduler & Continuous Batching
4. **M4**: Triton Kernels & CUDA Graph
5. **M5**: PagedAttention & Memory Management
6. **M6**: Worker/Executor, Multi-Process, IPC
7. **M7**: API Server & Engine Integration
8. **M8**: TP & PP
9. **M9**: DP, EP, DP Coordinator
10. **M10**: Prefix Caching & Chunked Prefill
11. **M11**: Speculative Decoding
12. **M12**: Beam Search & Benchmarks
