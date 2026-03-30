# mini-vllm Project Plan

> **Last Updated**: 2026-03-30
> **Duration**: ~13 weeks (minimum)
> **Target Model**: Tiny LLM (GPT-2 124M or equivalent)
> **Stack**: Python, PyTorch, Triton, FastAPI, ZMQ

---

## 1. Project Overview

### What
Build a minimal but functionally complete LLM inference engine (`mini-vllm`) by reimplementing the core architecture of [vLLM](https://github.com/vllm-project/vllm).

### Why
- Inference optimization engineer로서 LLM inference engine에 대한 깊은 이해를 얻는다.
- PagedAttention, continuous batching, speculative decoding 등 최신 추론 가속 기술을 직접 구현하며 체득한다.
- Tokenization부터 distributed inference까지 전체 파이프라인을 end-to-end로 이해한다.

### Scope
- M1~M11: **Required** (11 milestones)
- M12: **Optional & Recommended** (1 milestone)
- Total: 12 milestones across 7 phases

---

## 2. Workflow Protocol

### Roles

| Role | Responsibility |
|------|---------------|
| **나 (Human)** | 코드 구현, 테스트 실행, 리뷰 요청, 학습 내용 정리 |
| **AI (Sisyphus)** | 인터페이스 설계, 테스트 코드 생성, 코드 리뷰, 기술 가이드 |

### Each Milestone Cycle

```
1. [AI]  Milestone 시작 시 → Interface 명세 + Test Suite 제공
         (테스트 코드는 Human이 착수를 요청할 때 생성)
2. [나]  코드 작성 (직접 구현)
3. [나]  테스트 실행 → 통과 확인
4. [나]  리뷰 요청 → AI가 코드 리뷰 수행
5. [양쪽] 학습 내용 문서화 (docs/learnings/weekNN-*.md)
6. [AI]  리뷰 결과 문서화 (docs/reviews/mNN-review.md)
```

### Test Code Policy
- **Test Suite는 AI가 전적으로 생성한다.**
- **생성 시점**: 각 Milestone 착수 시 Human이 요청할 때.
- **미리 생성하지 않는다.** 구현 경험에 따라 테스트 범위가 조정될 수 있기 때문.
- 테스트는 `tests/test_mNN_*.py` 형식으로 저장.
- Human이 테스트 통과를 확인한 뒤 리뷰 요청.

### Documentation Policy
- `docs/plan.md` — 전체 로드맵 (이 문서)
- `docs/progress.md` — 주차별 진행상황 추적
- `docs/architecture.md` — vLLM 아키텍처 참조 맵
- `docs/learnings/weekNN-topic.md` — 주차별 학습 내용
- `docs/reviews/mNN-review.md` — 마일스톤별 코드 리뷰 결과

---

## 3. Timeline Overview

```
Week  1   | M1  Tokenization & Naive Generation
Week  2   | M2  KV Cache & Prefill/Decode
Week  3   | M3  Scheduler & Continuous Batching
Week  4   | M4  Triton Kernels & CUDA Graph
Week  5-6 | M5  PagedAttention & Memory Management
Week  7   | M6  Worker/Executor, Multi-Process, IPC
Week  8   | M7  API Server & Engine Integration
Week  9-10| M8  Tensor Parallelism & Pipeline Parallelism
Week 10-11| M9  Data Parallelism, Expert Parallelism, DP Coordinator
Week 11-12| M10 Prefix Caching & Chunked Prefill
Week 12-13| M11 Speculative Decoding
Week 13+  | M12 Beam Search, EPLB, Benchmarks (Optional)
```

### Dependency Graph

```
M1 ──> M2 ──> M3 ──────────────────> M5 ──> M6 ──> M7
                |                      ^       |
                +──> M4 (Triton/CG) ───+       +──> M8 (TP/PP) ──> M9 (DP/EP)
                                               |
                                         M5 ───+──> M10 (Prefix/Chunked)
                                               +──> M11 (Spec Decode)
                                                        |
                                                        v
                                                    M12 (Optional)
```

---

## 4. Milestones

---

### Phase 1: Foundations (Week 1-2)

---

#### M1. Tokenization & Naive Generation

**Week 1 | Goal**: LLM이 텍스트를 처리하고 생성하는 가장 기본적인 과정을 이해한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | HuggingFace Tokenizer 로딩, `encode()` / `decode()` 구현 | BPE 알고리즘, vocabulary, special tokens (`<bos>`, `<eos>`, `<pad>`) |
| D2 | GPT-2 모델 weight 로딩 (HuggingFace → PyTorch) | 모델 구조 (embedding → transformer blocks → lm_head), state_dict, tensor shapes |
| D3 | Naive autoregressive generation loop (greedy decoding) | Forward pass, logits → next token, autoregressive 특성 |
| D4 | Sampling 전략 구현 (top-k, top-p, temperature) | 확률분포 조작, softmax temperature, nucleus sampling |
| D5 | Streaming `IncrementalDetokenizer` 구현 | Unicode boundary 처리, incremental decode, delta text 반환 |

**Deliverables**:
- `mini_vllm/tokenizer.py` — Tokenizer wrapper
- `mini_vllm/sampling.py` — Sampling strategies
- `mini_vllm/engine/naive_generator.py` — Naive autoregressive loop
- `mini_vllm/engine/detokenizer.py` — Incremental detokenizer

**vLLM Reference**:
- `vllm/v1/engine/detokenizer.py` — IncrementalDetokenizer (Fast/Slow paths)
- `vllm/v1/engine/input_processor.py` — Input tokenization pipeline

**Test Criteria**:
- Prompt → tokenize → generate → detokenize → readable text
- Streaming output: 토큰 생성 즉시 텍스트 출력
- Top-k, top-p sampling이 greedy와 다른 결과 생성
- Special token 올바른 처리 (`<eos>` 시 생성 중단)

---

#### M2. KV Cache & Prefill/Decode

**Week 2 | Goal**: 왜 KV Cache가 필수인지 체감하고, Prefill과 Decode 두 phase를 분리한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | Naive generation의 연산 낭비 분석 (O(n^2) 문제) | 매 step마다 전체 시퀀스 재연산 → 왜 느린지 정량적 분석 |
| D2 | KV Cache 자료구조 설계 (`past_key_values`) | `[layer][2][batch, heads, seq_len, head_dim]` tensor shape |
| D3 | **Prefill phase** 구현: 프롬프트 전체를 한번에 처리, KV 생성 | 병렬 처리의 이점, 초기 KV Cache 생성 |
| D4 | **Decode phase** 구현: KV 재사용하며 토큰 1개씩 생성 | Append-only KV cache, O(n) → O(1) per step |
| D5 | 벤치마크: Naive vs KV-cached 속도 비교 + 문서화 | TTFT (Time To First Token), TPOT (Time Per Output Token) 개념 |

**Deliverables**:
- `mini_vllm/core/kv_cache.py` — KV Cache data structure
- `mini_vllm/engine/generator.py` — Prefill/Decode separated generator
- `benchmarks/bench_kv_cache.py` — Performance comparison

**vLLM Reference**:
- Attention layer 내부의 `use_cache=True` 동작
- `past_key_values`의 tensor shape과 메모리 레이아웃

**Test Criteria**:
- KV Cache 유무에 따른 출력 동일성 검증 (deterministic sampling)
- Prefill 후 Decode가 올바르게 이어지는지 확인
- KV Cache 사용 시 latency 감소 측정

---

### Phase 2: Core Engine (Week 3-4)

---

#### M3. Scheduler & Continuous Batching

**Week 3 | Goal**: 단일 요청 처리에서 여러 요청을 동시에 처리하는 엔진으로 진화한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | `Request` 데이터 모델 설계 (WAITING → RUNNING → FINISHED) | State machine, request metadata (arrival time, token count, max_tokens) |
| D2 | Waiting / Running 큐 구현 (FCFS — First Come First Served) | deque 기반 큐, 큐 전환 조건 |
| D3 | `Scheduler.schedule()` 구현: token budget 기반 스케줄링 | Running 우선 처리 → 남은 budget으로 Waiting에서 추가 |
| D4 | **Continuous Batching**: 완료된 요청 즉시 제거, 새 요청 즉시 투입 | Static batching vs Continuous batching 차이, throughput 향상 원리 |
| D5 | 10개 동시 요청 처리 테스트 + throughput 벤치마크 | Batch 크기 변동 관찰, 평균 latency 측정 |

**Deliverables**:
- `mini_vllm/core/request.py` — Request data model + state machine
- `mini_vllm/core/scheduler.py` — Scheduler with token budget
- `mini_vllm/core/request_queue.py` — FCFS queue

**vLLM Reference**:
- `vllm/v1/core/sched/scheduler.py` — V1 Scheduler (105KB, 핵심 파일)
- `vllm/v1/request.py` — Request + RequestStatus enum
- `vllm/v1/core/sched/request_queue.py` — FCFSRequestQueue, PriorityRequestQueue

**Test Criteria**:
- FIFO 순서 보장
- Token budget 초과 시 요청이 Waiting에 남는지 확인
- 요청 완료 시 즉시 슬롯 반환 → 새 요청 투입
- 10개 동시 요청 전부 완료

---

#### M4. Triton Kernels & CUDA Graph

**Week 4 | Goal**: GPU 최적화 도구를 습득한다. M5에서 PagedAttention 커널을 작성하기 위한 선행 학습.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | Triton 기초: vector add 커널 | `tl.load`, `tl.store`, `tl.program_id`, block 단위 연산 |
| D2 | Triton matmul 커널 | Tiling, shared memory 활용, memory coalescing |
| D3 | Triton Softmax + Fused Attention 커널 | Fused kernel의 이점 (메모리 bandwidth 절약, kernel launch 감소) |
| D4 | **CUDA Graph**: capture / replay 메커니즘 구현 | Kernel launch overhead 제거, warmup 과정 |
| D5 | **CUDA Graph + Variable Batch**: BatchDescriptor, dispatch 로직 | Uniform decode vs mixed batch 구분, graph 재사용 조건 |

**Deliverables**:
- `kernels/vector_add.py` — Triton vector add
- `kernels/matmul.py` — Triton matmul
- `kernels/fused_softmax.py` — Triton fused softmax
- `mini_vllm/engine/cuda_graph.py` — CUDA Graph capture/replay wrapper

**vLLM Reference**:
- `vllm/compilation/cuda_graph.py` — CUDAGraphWrapper, CUDAGraphEntry
- `vllm/v1/cudagraph_dispatcher.py` — Batch-based dispatch (FULL, PIECEWISE, NONE)
- `vllm/forward_context.py` — BatchDescriptor dataclass

**Test Criteria**:
- Triton 커널 출력이 PyTorch reference와 일치 (numerical correctness)
- CUDA Graph capture → replay 시 결과 동일
- CUDA Graph 사용 시 latency 감소 측정

---

### Phase 3: The Core Innovation (Week 5-6)

---

#### M5. PagedAttention & Memory Management

**Week 5-6 | Goal**: vLLM의 핵심 혁신 — 메모리 단편화 없이 KV Cache를 관리하는 방법을 구현한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | 기존 KV Cache의 메모리 낭비 분석 | Fragmentation, over-reservation, max_seq_len 고정 할당 문제 |
| D2 | Logical Block / Physical Block 정의 | OS 가상 메모리와 동일한 개념: Page = Block, Page Table = Block Table |
| D3 | `BlockSpaceManager` 구현: block 할당/해제, free pool 관리 | Logical→Physical 매핑, reference counting |
| D4 | **Block Table** 구현 + **PyTorch PagedAttention** (reference impl) | `block_table[seq][logical_idx] = physical_idx`, gather 기반 KV lookup |
| D5 | **Triton PagedAttention 커널** 작성 | Block table lookup in kernel, tiled Q·K^T, paged V gather |
| D6 | Preemption 정책: 메모리 부족 시 RUNNING → WAITING 강제 이동 | 우선순위 정책, block 회수/재할당 |
| D7 | 전체 엔진 통합 + 메모리 사용량 벤치마크 | Paged vs Naive 메모리 비교, throughput 측정 |

**Deliverables**:
- `mini_vllm/core/block.py` — LogicalBlock, PhysicalBlock
- `mini_vllm/core/block_manager.py` — BlockSpaceManager
- `mini_vllm/core/block_table.py` — Block Table
- `mini_vllm/attention/paged_attention.py` — PyTorch reference impl
- `kernels/paged_attention.py` — Triton PagedAttention kernel
- `benchmarks/bench_memory.py` — Memory usage comparison

**vLLM Reference**:
- `vllm/core/block_manager.py` — BlockSpaceManager (V0, swapped queue 포함)
- `vllm/core/block/block_table.py` — Block Table mapping
- `vllm/v1/core/kv_cache_manager.py` — V1 KV Cache Manager
- `vllm/v1/core/block_pool.py` — Physical block pool
- `csrc/attention/paged_attention_v2.cu` — CUDA kernel reference

**Test Criteria**:
- Logical→Physical 매핑 정확성
- Block 할당/해제 후 free pool 상태 일관성
- Triton 커널 출력 = PyTorch reference 출력
- Preemption 후 요청 재개 시 출력 정확성
- 메모리 부족 상황에서 graceful degradation

---

### Phase 4: System Architecture (Week 7-8)

---

#### M6. Worker/Executor, Multi-Process, IPC

**Week 7 | Goal**: Engine과 GPU Worker를 별도 프로세스로 분리하고, 프로세스 간 통신을 구현한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | **WorkerBase** 인터페이스 설계: `init_model()`, `execute_model()` | Worker 추상화, device 독립적 설계 |
| D2 | **GPUWorker** 구현: GPUModelRunner 통합 | Worker가 model runner를 감싸는 구조, 모델 실행 위임 |
| D3 | **Executor** 추상화: `collective_rpc()`, `UniProcExecutor` (단일 프로세스) | Executor가 Worker를 오케스트레이션하는 패턴 |
| D4 | **MultiprocExecutor**: `multiprocessing.Process`로 Worker 분리 | 프로세스 생성, lifecycle 관리, health monitoring |
| D5 | **IPC 구현**: ZMQ (control plane) + SharedMemory (data plane) | MessageQueue, SchedulerOutput 브로드캐스트, 응답 수집 |

**Deliverables**:
- `mini_vllm/worker/worker_base.py` — WorkerBase interface
- `mini_vllm/worker/gpu_worker.py` — GPU Worker
- `mini_vllm/worker/executor.py` — Executor (UniProc + Multiproc)
- `mini_vllm/distributed/ipc.py` — ZMQ + SharedMemory IPC

**vLLM Reference**:
- `vllm/v1/worker/worker_base.py` — WorkerBase, WorkerWrapperBase
- `vllm/v1/worker/gpu_worker.py` — GPU Worker
- `vllm/v1/executor/abstract.py` — Executor base
- `vllm/v1/executor/multiproc_executor.py` — MultiprocExecutor
- `vllm/distributed/device_communicators/shm_broadcast.py` — ZMQ + SharedMemory IPC

**Execution Flow** (이 Milestone에서 구현):
```
EngineCore ──ZMQ──> Executor ──SharedMem──> Worker Process(es) ──> GPU
```

**Test Criteria**:
- 단일 프로세스(UniProc) 모드 정상 동작
- 멀티 프로세스(Multiproc) 모드 정상 동작
- Worker 프로세스 crash 시 감지 및 에러 전파
- IPC를 통한 SchedulerOutput 전달 및 ModelRunnerOutput 수집 정확성

---

#### M7. API Server & Engine Integration

**Week 8 | Goal**: Scheduler + Executor + I/O를 하나의 Engine으로 통합하고, HTTP API로 외부에 노출한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | `LLMEngine` 클래스: Scheduler + Executor + OutputProcessor 통합 | Engine loop, `step()` 메서드, component orchestration |
| D2 | `AsyncLLMEngine`: asyncio 기반 비동기 요청 처리 | async generator, concurrent request handling |
| D3 | **EngineCore ↔ Client**: ZMQ 기반 별도 프로세스 통신 | REQ/REP 패턴, 직렬화/역직렬화 |
| D4 | **HTTP API** (FastAPI): `/v1/completions`, `/v1/chat/completions` | OpenAI-compatible format, request validation, error handling |
| D5 | **Streaming SSE** + **CLI** (`mini-vllm serve`) | Server-Sent Events, argparse CLI, graceful shutdown |

**Deliverables**:
- `mini_vllm/engine/llm_engine.py` — Synchronous LLMEngine
- `mini_vllm/engine/async_engine.py` — AsyncLLMEngine
- `mini_vllm/engine/core.py` — EngineCore (separate process)
- `mini_vllm/engine/core_client.py` — EngineCore ZMQ client
- `mini_vllm/entrypoints/api_server.py` — FastAPI OpenAI-compatible server
- `mini_vllm/entrypoints/cli.py` — CLI (`mini-vllm serve`)

**vLLM Reference**:
- `vllm/v1/engine/async_llm.py` — AsyncLLM (= AsyncLLMEngine)
- `vllm/v1/engine/core.py` — EngineCore
- `vllm/v1/engine/core_client.py` — ZMQ client
- `vllm/entrypoints/openai/api_server.py` — FastAPI server
- `vllm/entrypoints/cli/serve.py` — CLI serve command

**Test Criteria**:
- `curl` 로 `/v1/completions` 요청 → 정상 응답
- Streaming SSE 응답 수신 확인
- 동시 요청 5개 이상 처리
- `mini-vllm serve --model gpt2` CLI 정상 동작
- Graceful shutdown (SIGINT/SIGTERM)

---

### Phase 5: Distributed Inference (Week 9-11)

---

#### M8. Tensor Parallelism & Pipeline Parallelism

**Week 9-10 | Goal**: 단일 GPU를 넘어 다중 GPU에서 모델을 분할하여 실행한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | `parallel_state` 구현: TP/PP 그룹 생성, rank 관리 | Process group, world_size, local_rank, group 계층 |
| D2 | NCCL 통신 기본: `all_reduce`, `all_gather`, `send`/`recv` | 집합통신 primitives, bandwidth vs latency tradeoff |
| D3 | **TP — Column-Parallel Linear**: Weight를 열 방향으로 분할 | 각 GPU가 일부 열 담당, `all-gather`로 결과 합침 |
| D4 | **TP — Row-Parallel Linear**: Weight를 행 방향으로 분할 | 각 GPU가 일부 행 담당, `all-reduce`로 결과 합침 |
| D5 | TP 통합: Attention + MLP에 TP 적용 | 분할된 QKV projection, 분할된 FFN |
| D6 | **PP — Stage 분할**: 레이어를 GPU별 stage로 배치 | `num_layers // pp_size`, stage assignment |
| D7 | **PP — Micro-batching + P2P 통신** | `send_tensor_dict` / `recv_tensor_dict`, pipeline bubble |
| D8 | TP + PP 조합 테스트 (e.g., TP=2, PP=2 on 4 GPU) | 2D parallelism, 그룹 간 통신 분리 |

**Deliverables**:
- `mini_vllm/distributed/parallel_state.py` — Process group management
- `mini_vllm/distributed/communication_op.py` — TP/PP communication primitives
- `mini_vllm/distributed/tensor_parallel.py` — ColumnParallelLinear, RowParallelLinear
- `mini_vllm/distributed/pipeline_parallel.py` — Stage assignment, P2P communication

**vLLM Reference**:
- `vllm/distributed/parallel_state.py` — GroupCoordinator
- `vllm/distributed/communication_op.py` — `tensor_model_parallel_all_reduce()` 등
- `vllm/distributed/device_communicators/cuda_communicator.py` — NCCL backend

**Test Criteria**:
- TP=2: 출력이 TP=1과 동일 (numerical correctness)
- PP=2: 출력이 PP=1과 동일
- TP=2 + PP=2: 4 GPU에서 정상 동작
- Collective communication latency 측정

---

#### M9. Data Parallelism, Expert Parallelism, DP Coordinator

**Week 10-11 | Goal**: 모델 복제(DP)와 MoE 전문가 분배(EP)를 구현하고, 요청 라우팅을 학습한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | **DP 아키텍처**: 독립 replica, 각각 full model 보유 | TP/PP와의 차이: 모델 복제 vs 모델 분할 |
| D2 | **StatelessGroupCoordinator**: PyTorch WORLD 그룹 없이 독립 DP 그룹 | TCPStore 기반 rendezvous, 독립 프로세스 그룹 |
| D3 | **DP Coordinator / Load Balancer**: 요청 분배 정책 | Round-robin, least-loaded, request-aware routing |
| D4 | **EP 기초**: MoE 모델의 Expert를 GPU 간 분배 | Router → Expert mapping, capacity factor |
| D5 | **EP all-to-all**: 토큰을 해당 Expert가 있는 GPU로 전송 | all-to-all collective, token routing |
| D6 | DP + TP 조합 테스트 (3D parallelism) | 그룹 계층 구조, 통신 오버헤드 분석 |

**Deliverables**:
- `mini_vllm/distributed/dp_coordinator.py` — DP load balancer
- `mini_vllm/distributed/expert_parallel.py` — EP all-to-all, expert distribution

**vLLM Reference**:
- `vllm/distributed/stateless_coordinator.py` — StatelessGroupCoordinator
- `vllm/distributed/device_communicators/all2all.py` — all-to-all backends
- `vllm/distributed/eplb/` — Expert Parallelism Load Balancing

**Test Criteria**:
- DP=2: 두 replica가 독립적으로 요청 처리
- Load balancer가 요청을 균등 분배
- EP: Expert routing 정확성 (올바른 GPU로 토큰 전달)

---

### Phase 6: Advanced Optimizations (Week 11-13)

---

#### M10. Prefix Caching & Chunked Prefill

**Week 11-12 | Goal**: 공통 프롬프트 캐싱으로 중복 연산을 제거하고, 긴 프롬프트를 효율적으로 처리한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | **Block Hashing**: 블록 내 token sequence의 content hash 생성 | `hash(parent_hash + token_ids)` — chain hash |
| D2 | **Content-Addressable Cache**: hash로 블록 lookup, hit 시 재사용 | 시스템 프롬프트 100개 요청 → 1개 블록 세트만 할당 |
| D3 | **Eviction**: LRU 기반 캐시 블록 해제 | FreeKVCacheBlockQueue, reference counting, eviction order |
| D4 | **Copy-on-Write**: 공유 블록 수정 시에만 복제 | Fork semantics: ref_count > 1 → copy then write |
| D5 | **Chunked Prefill**: 긴 프롬프트를 chunk 단위로 분할 | `long_prefill_token_threshold`, 점진적 KV 생성 |
| D6 | **Prefill-Decode 혼합 배치**: 같은 batch에 prefill chunk + decode 공존 | GPU utilization 극대화, TTFT vs throughput tradeoff |
| D7 | 벤치마크: prefix hit율, chunked prefill 성능 영향 | 캐시 히트율, 청크 크기별 TTFT 비교 |

**Deliverables**:
- `mini_vllm/core/kv_cache_utils.py` — Block hashing, content-addressable cache
- `mini_vllm/core/prefix_cache.py` — Prefix cache with LRU eviction
- `mini_vllm/core/scheduler.py` (확장) — Chunked prefill, mixed batch scheduling

**vLLM Reference**:
- `vllm/v1/core/kv_cache_utils.py` — BlockHash, hash_block_tokens()
- `vllm/v1/core/block_pool.py` — FreeKVCacheBlockQueue (LRU)
- `vllm/v1/core/sched/scheduler.py` — `long_prefill_token_threshold`

**Test Criteria**:
- 동일 prefix 공유 시 블록 재사용 확인 (할당 블록 수 감소)
- LRU eviction 정확성
- Copy-on-Write: 공유 블록 수정 시 원본 불변
- Chunked prefill 출력 = 일괄 prefill 출력 (정확성)
- Mixed batch에서 prefill + decode 동시 처리

---

#### M11. Speculative Decoding

**Week 12-13 | Goal**: Draft-Target 구조로 LLM 추론을 가속한다.

| Day | Task | Key Learnings |
|-----|------|---------------|
| D1 | Speculative Decoding 이론: Draft-Target 구조 이해 | 작은 모델이 K개 추측 → 큰 모델이 1 forward로 검증 |
| D2 | **Draft Model** 셋업: GPT-2 Small(draft) + GPT-2 Medium(target) | Draft model 선택 기준, vocabulary 일치 필수 |
| D3 | **Speculation**: Draft model로 K개 토큰 생성 | Autoregressive draft, `num_speculative_tokens` 설정 |
| D4 | **Verification**: Target model의 1 forward pass로 K+1개 logits 획득 | Batch verification, 병렬 검증의 연산 이점 |
| D5 | **Rejection Sampling**: 각 토큰 수용/거절 판정 | `p_target(x) / p_draft(x)` 비교, acceptance rate 계산 |
| D6 | 스케줄러 통합: speculation-aware scheduling | Speculative token budget, lookahead slots |
| D7 | 벤치마크: acceptance rate, speedup 측정 | Draft model 크기 vs acceptance rate vs 속도 tradeoff |

**Deliverables**:
- `mini_vllm/spec_decode/draft_model.py` — Draft model interface
- `mini_vllm/spec_decode/proposer.py` — Token proposer
- `mini_vllm/spec_decode/verifier.py` — Verification + rejection sampling
- `mini_vllm/spec_decode/spec_engine.py` — Speculative decoding engine integration

**vLLM Reference**:
- `vllm/v1/spec_decode/draft_model.py` — Draft model setup
- `vllm/v1/spec_decode/eagle.py` — EAGLE implementation
- `vllm/v1/spec_decode/metrics.py` — Acceptance rate tracking

**Test Criteria**:
- Speculative decoding 출력 = vanilla decoding 출력 (correctness 보장)
- Acceptance rate 측정 및 보고
- Speedup 측정 (latency 비교)
- K (num_speculative_tokens) 변화에 따른 성능 변화

---

### Phase 7: Optional & Recommended (Week 13+)

---

#### M12. Beam Search, EPLB, Comprehensive Benchmarks

| Task | Key Learnings |
|------|---------------|
| **Beam Search** | K개 beam 유지, PagedAttention과 copy-on-write 연동, length penalty, `BeamSearchSequence` 관리 |
| **EPLB (Expert Load Balancing)** | Expert 간 부하 불균형 감지, dynamic rebalancing, expert migration between devices |
| **Comprehensive Benchmark Suite** | Throughput (tokens/sec), Latency (TTFT, TPOT, E2E), Memory utilization, Scaling efficiency (TP=1→2→4) 체계적 측정 |
| **N-gram Speculative Decoding** | Draft model 없이 입력 자체의 n-gram 패턴으로 추측 (CPU 기반, 비용 제로) |

**vLLM Reference**:
- `vllm/beam_search.py` — BeamSearchSequence, BeamSearchInstance
- `vllm/distributed/eplb/` — EPLB utils, rebalance, state
- `vllm/v1/spec_decode/ngram_proposer.py` — N-gram proposer

---

## 5. Project Structure

```
mini-vllm/
├── docs/
│   ├── plan.md                          # 전체 로드맵 (이 문서)
│   ├── progress.md                      # 주차별 진행상황 추적
│   ├── architecture.md                  # vLLM 아키텍처 참조 맵
│   ├── learnings/
│   │   ├── week01-tokenization.md
│   │   ├── week02-kv-cache.md
│   │   └── ...
│   └── reviews/
│       ├── m01-review.md
│       └── ...
├── mini_vllm/
│   ├── __init__.py
│   ├── tokenizer.py
│   ├── sampling.py
│   ├── core/                            # Scheduler, Block Manager, KV Cache
│   │   ├── __init__.py
│   │   ├── request.py
│   │   ├── scheduler.py
│   │   ├── request_queue.py
│   │   ├── kv_cache.py
│   │   ├── block.py
│   │   ├── block_manager.py
│   │   ├── block_table.py
│   │   ├── kv_cache_utils.py
│   │   └── prefix_cache.py
│   ├── engine/                          # LLMEngine, AsyncEngine, EngineCore
│   │   ├── __init__.py
│   │   ├── naive_generator.py
│   │   ├── generator.py
│   │   ├── detokenizer.py
│   │   ├── llm_engine.py
│   │   ├── async_engine.py
│   │   ├── core.py
│   │   ├── core_client.py
│   │   └── cuda_graph.py
│   ├── worker/                          # Worker, Executor
│   │   ├── __init__.py
│   │   ├── worker_base.py
│   │   ├── gpu_worker.py
│   │   └── executor.py
│   ├── attention/                       # PagedAttention
│   │   ├── __init__.py
│   │   └── paged_attention.py
│   ├── distributed/                     # TP, PP, DP, EP, NCCL
│   │   ├── __init__.py
│   │   ├── parallel_state.py
│   │   ├── communication_op.py
│   │   ├── tensor_parallel.py
│   │   ├── pipeline_parallel.py
│   │   ├── dp_coordinator.py
│   │   ├── expert_parallel.py
│   │   └── ipc.py
│   ├── entrypoints/                     # HTTP API, CLI
│   │   ├── __init__.py
│   │   ├── api_server.py
│   │   └── cli.py
│   └── spec_decode/                     # Speculative Decoding
│       ├── __init__.py
│       ├── draft_model.py
│       ├── proposer.py
│       ├── verifier.py
│       └── spec_engine.py
├── tests/                               # AI-generated test suites
│   ├── __init__.py
│   ├── test_m01_tokenization.py
│   ├── test_m02_kv_cache.py
│   └── ...
├── benchmarks/                          # Performance measurement
│   ├── bench_kv_cache.py
│   ├── bench_latency.py
│   ├── bench_throughput.py
│   └── bench_memory.py
└── kernels/                             # Triton kernels
    ├── vector_add.py
    ├── matmul.py
    ├── fused_softmax.py
    └── paged_attention.py
```

---

## 6. Conventions & Rules

### Code
- Python 3.10+
- Type hints 필수
- Docstrings (Google style)
- `ruff` for formatting / linting

### Git
- Branch per milestone: `milestone/m01-tokenization`, `milestone/m02-kv-cache`, ...
- Commit message: `[M01] Add tokenizer wrapper`
- 각 milestone 완료 시 main에 merge

### Naming
- Classes: `PascalCase` (e.g., `BlockSpaceManager`)
- Functions/variables: `snake_case` (e.g., `schedule_requests`)
- Constants: `UPPER_SNAKE_CASE` (e.g., `MAX_SEQ_LEN`)
- Files: `snake_case.py`
