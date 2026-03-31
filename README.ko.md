# mini-vllm (한국어)

> [!TIP]
> **에이전트(GEMINI/CLAUDE)에게 물어보세요!**
> 이 프로젝트를 처음 시작하신다면, 에이전트에게 다음과 같이 질문하여 도움을 받을 수 있습니다:
> "이 프로젝트는 무엇이며, 어떻게 개발에 참여하거나 진행할 수 있나요?"

---

[English Version](./README.md)

`mini-vllm`은 [vLLM](https://github.com/vllm-project/vllm)의 핵심 아키텍처를 밑바닥부터 직접 재구현하며 배우는 학습 프로젝트입니다.

## 🎯 프로젝트 목표

이 프로젝트의 목적은 Inference Optimization Engineer로서 LLM 추론 엔진의 핵심 기술을 깊이 있게 이해하는 것입니다. Tiny LLM(예: GPT-2 124M)을 대상으로 하여, 하드웨어 병목보다는 엔진의 소프트웨어 로직과 아키텍처 최적화에 집중합니다.

주요 학습 및 구현 목표:
- **메모리 관리**: PagedAttention, KV Cache 관리, BlockSpaceManager 구현.
- **추론 최적화**: Continuous Batching, Triton 커널 개발, CUDA Graph.
- **시스템 아키텍처**: Multi-process 구조, ZMQ/SharedMemory를 이용한 IPC.
- **분산 추론**: Tensor Parallelism (TP), Pipeline Parallelism (PP) 등.

## 🛠️ 요구 사항 (Requirements)

- **OS**: Linux (추천)
- **Python**: 3.12 이상
- **Package Manager**: [`uv`](https://astral.sh/uv) (필수)
- **GPU**: CUDA 지원 GPU (Triton 및 가속 기능을 위해 권장)

## ⚙️ 설치 방법 (Installation)

이 프로젝트는 고속 Python 패키지 관리자인 `uv`를 사용합니다.

1. **uv 설치** (미설치 시):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **환경 구축 및 의존성 설치**:
   ```bash
   # 저장소 복제 후 디렉토리 이동
   git clone https://github.com/your-repo/mini-vllm.git
   cd mini-vllm

   # 가상환경 생성 및 의존성 동기화
   uv sync
   ```

## 🧪 테스트 실행 (Testing)

모든 마일스톤은 테스트 주도 개발(TDD) 방식으로 진행됩니다.

```bash
# 전체 테스트 실행
uv run pytest

# 특정 테스트 파일 실행 (예: M1 토큰화)
uv run pytest tests/test_m01_tokenization.py
```

## 📚 프로젝트 구조 및 문서 (Documentation)

- `docs/plan.md`: 전체 12개 마일스톤에 대한 상세 로드맵.
- `docs/architecture.md`: 실제 vLLM V1 아키텍처와 본 프로젝트의 매핑 가이드.
- `docs/progress.md`: 현재 진행 상황 및 마일스톤 상태 추적.
- `docs/learnings/`: 주차별 학습 기록 및 기술적 회고.
- `docs/reviews/`: 마일스톤 완료 후 진행된 코드 리뷰 결과.

## 🚀 진행 방법 (Workflow)

본 프로젝트는 AI 에이전트와 협업하는 시니어 엔지니어의 워크플로우를 따릅니다.

1. **설계 및 테스트**: 마일스톤 시작 시 AI가 인터페이스 명세와 `pytest` 코드를 생성합니다.
2. **구현**: 개발자(인간)가 실제 로직을 구현합니다.
3. **검증**: 구현된 코드가 테스트를 통과하는지 확인합니다.
4. **리뷰**: AI에게 코드 리뷰를 요청하고, vLLM의 실제 구현과 비교하며 개선합니다.

---

## 🗺️ 마일스톤 (Milestones)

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
