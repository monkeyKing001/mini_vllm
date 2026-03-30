# mini-vllm

A minimal but functionally complete LLM inference engine, built by reimplementing the core architecture of [vLLM](https://github.com/vllm-project/vllm).

## Purpose

Inference optimization engineer로서 LLM inference engine의 핵심 기술을 깊이 이해하기 위한 학습 프로젝트.

- PagedAttention, Continuous Batching, KV Cache 관리
- Triton 커널, CUDA Graph 최적화
- Multi-process architecture (Worker/Executor, ZMQ + SharedMemory IPC)
- Distributed inference (TP, PP, DP, EP)
- Prefix Caching, Chunked Prefill, Speculative Decoding

## Target Model

GPT-2 124M (또는 동급 Tiny LLM) — GPU 요구사항을 최소화하여 엔진 로직에 집중.

## Project Structure

```
mini-vllm/
├── docs/                    # 프로젝트 문서
│   ├── plan.md              # 전체 로드맵 (12 milestones, ~13 weeks)
│   ├── progress.md          # 진행상황 추적
│   ├── architecture.md      # vLLM 아키텍처 참조 맵
│   ├── learnings/           # 주차별 학습 내용
│   └── reviews/             # 마일스톤별 코드 리뷰
├── mini_vllm/               # 구현 코드
│   ├── core/                # Scheduler, Block Manager, KV Cache
│   ├── engine/              # LLMEngine, AsyncEngine, EngineCore
│   ├── worker/              # Worker, Executor
│   ├── attention/           # PagedAttention (PyTorch + Triton)
│   ├── distributed/         # TP, PP, DP, EP, NCCL
│   ├── entrypoints/         # HTTP API, CLI
│   └── spec_decode/         # Speculative Decoding
├── tests/                   # Test suites (AI-generated)
├── benchmarks/              # Performance measurement
└── kernels/                 # Triton kernels
```

## Milestones

| # | Milestone | Phase | Status |
|---|-----------|-------|--------|
| M1 | Tokenization & Naive Generation | Foundations | Not Started |
| M2 | KV Cache & Prefill/Decode | Foundations | Not Started |
| M3 | Scheduler & Continuous Batching | Core Engine | Not Started |
| M4 | Triton Kernels & CUDA Graph | Core Engine | Not Started |
| M5 | PagedAttention & Memory Management | Core Innovation | Not Started |
| M6 | Worker/Executor, Multi-Process, IPC | System Architecture | Not Started |
| M7 | API Server & Engine Integration | System Architecture | Not Started |
| M8 | Tensor Parallelism & Pipeline Parallelism | Distributed | Not Started |
| M9 | DP, EP, DP Coordinator | Distributed | Not Started |
| M10 | Prefix Caching & Chunked Prefill | Advanced | Not Started |
| M11 | Speculative Decoding | Advanced | Not Started |
| M12 | Beam Search, EPLB, Benchmarks | Optional | Not Started |

## Workflow

1. **AI** provides interface specs + test suite at milestone start (on request)
2. **Human** writes the implementation code
3. **Human** runs tests, confirms passing
4. **Human** requests code review → **AI** reviews
5. **Both** document learnings and feedback

See [docs/plan.md](docs/plan.md) for full details.

## Development Setup

This project uses [`uv`](https://github.com/astral-sh/uv) as the fast Python package manager and environment resolver.

1. **Install uv** (if not installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Initialize environment**:
   ```bash
   # Sync dependencies and create .venv
   uv sync
   
   # Or add new dependencies later
   # uv add torch transformers
   ```

3. **Code Quality Commands**:
   ```bash
   uv run ruff check mini_vllm/     # Lint
   uv run ruff format mini_vllm/    # Auto-format
   uv run pytest                    # Run tests
   ```

## Running the Engine

*(CLI will be available from M7 onwards)*

```bash
# Example usage (future state)
uv run python -m mini_vllm.entrypoints.cli serve --model gpt2
```

## Requirements

- Python 3.12+ (managed via `uv`)
- PyTorch 2.0+
- Triton (for M4+)
- FastAPI, uvicorn (for M7+)
- pyzmq (for M6+)
- NCCL (for M8+)
