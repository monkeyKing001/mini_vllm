# mini-vllm Progress Tracker

> 각 Milestone 완료 시 아래 테이블과 해당 섹션을 업데이트한다.

---

## Summary

| Phase | Milestone | Status | Start | End | Notes |
|-------|-----------|--------|-------|-----|-------|
| 1 | M1: Tokenization & Naive Generation | In Progress | 2026-03-31 | - | |
| 1 | M2: KV Cache & Prefill/Decode | Not Started | - | - | |
| 2 | M3: Scheduler & Continuous Batching | Not Started | - | - | |
| 2 | M4: Triton Kernels & CUDA Graph | Not Started | - | - | |
| 3 | M5: PagedAttention & Memory Management | Not Started | - | - | |
| 4 | M6: Worker/Executor, Multi-Process, IPC | Not Started | - | - | |
| 4 | M7: API Server & Engine Integration | Not Started | - | - | |
| 5 | M8: Tensor Parallelism & Pipeline Parallelism | Not Started | - | - | |
| 5 | M9: DP, EP, DP Coordinator | Not Started | - | - | |
| 6 | M10: Prefix Caching & Chunked Prefill | Not Started | - | - | |
| 6 | M11: Speculative Decoding | Not Started | - | - | |
| 7 | M12: Beam Search, EPLB, Benchmarks | Not Started | - | - | Optional |

**Status Legend**: `Not Started` → `In Progress` → `Review` → `Complete`

---

## Weekly Log

### Week 1 — M1: Tokenization & Naive Generation

**Goal**: LLM이 텍스트를 처리하고 생성하는 기본 과정 이해

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | Tokenizer 로딩 + encode/decode | | |
| D2 | GPT-2 weight 로딩 | | |
| D3 | Naive autoregressive loop | | |
| D4 | Sampling (top-k, top-p, temperature) | | |
| D5 | Streaming IncrementalDetokenizer | | |

**Test Results**: (테스트 통과 여부 기록)
```
# pytest tests/test_m01_tokenization.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m01-review.md`

---

### Week 2 — M2: KV Cache & Prefill/Decode

**Goal**: KV Cache의 필요성 체감, Prefill/Decode 분리

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | Naive generation 연산량 분석 | | |
| D2 | KV Cache 자료구조 설계 | | |
| D3 | Prefill phase 구현 | | |
| D4 | Decode phase 구현 | | |
| D5 | 벤치마크 + 문서화 | | |

**Test Results**:
```
# pytest tests/test_m02_kv_cache.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m02-review.md`

---

### Week 3 — M3: Scheduler & Continuous Batching

**Goal**: 여러 요청 동시 처리, Continuous Batching

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | Request 데이터 모델 | | |
| D2 | Waiting/Running 큐 | | |
| D3 | Scheduler.schedule() | | |
| D4 | Continuous Batching | | |
| D5 | 통합 테스트 + 벤치마크 | | |

**Test Results**:
```
# pytest tests/test_m03_scheduler.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m03-review.md`

---

### Week 4 — M4: Triton Kernels & CUDA Graph

**Goal**: GPU 최적화 도구 습득

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | Triton vector add | | |
| D2 | Triton matmul | | |
| D3 | Triton fused softmax/attention | | |
| D4 | CUDA Graph capture/replay | | |
| D5 | CUDA Graph + variable batch | | |

**Test Results**:
```
# pytest tests/test_m04_triton.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m04-review.md`

---

### Week 5-6 — M5: PagedAttention & Memory Management

**Goal**: vLLM 핵심 혁신 구현

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | 기존 KV Cache 메모리 낭비 분석 | | |
| D2 | Logical/Physical Block 정의 | | |
| D3 | BlockSpaceManager 구현 | | |
| D4 | Block Table + PyTorch PagedAttention | | |
| D5 | Triton PagedAttention 커널 | | |
| D6 | Preemption 정책 | | |
| D7 | 전체 통합 + 벤치마크 | | |

**Test Results**:
```
# pytest tests/test_m05_paged_attention.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m05-review.md`

---

### Week 7 — M6: Worker/Executor, Multi-Process, IPC

**Goal**: Engine ↔ Worker 프로세스 분리, IPC

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | WorkerBase 인터페이스 | | |
| D2 | GPUWorker 구현 | | |
| D3 | Executor (UniProc) | | |
| D4 | MultiprocExecutor | | |
| D5 | ZMQ + SharedMemory IPC | | |

**Test Results**:
```
# pytest tests/test_m06_worker.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m06-review.md`

---

### Week 8 — M7: API Server & Engine Integration

**Goal**: 외부에서 호출 가능한 LLM 서버

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | LLMEngine 통합 | | |
| D2 | AsyncLLMEngine | | |
| D3 | EngineCore ↔ Client ZMQ | | |
| D4 | HTTP API (FastAPI) | | |
| D5 | Streaming SSE + CLI | | |

**Test Results**:
```
# pytest tests/test_m07_api.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m07-review.md`

---

### Week 9-10 — M8: Tensor Parallelism & Pipeline Parallelism

**Goal**: 다중 GPU 분할 추론

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | parallel_state 구현 | | |
| D2 | NCCL 통신 기본 | | |
| D3 | TP - Column-Parallel Linear | | |
| D4 | TP - Row-Parallel Linear | | |
| D5 | TP 통합 (Attention + MLP) | | |
| D6 | PP - Stage 분할 | | |
| D7 | PP - Micro-batching + P2P | | |
| D8 | TP + PP 조합 테스트 | | |

**Test Results**:
```
# pytest tests/test_m08_parallelism.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m08-review.md`

---

### Week 10-11 — M9: DP, EP, DP Coordinator

**Goal**: 모델 복제(DP), Expert 분배(EP), 요청 라우팅

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | DP 아키텍처 | | |
| D2 | StatelessGroupCoordinator | | |
| D3 | DP Coordinator / Load Balancer | | |
| D4 | EP 기초 (MoE) | | |
| D5 | EP all-to-all | | |
| D6 | DP + TP 조합 테스트 | | |

**Test Results**:
```
# pytest tests/test_m09_dp_ep.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m09-review.md`

---

### Week 11-12 — M10: Prefix Caching & Chunked Prefill

**Goal**: 중복 연산 제거, 긴 프롬프트 효율 처리

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | Block Hashing | | |
| D2 | Content-Addressable Cache | | |
| D3 | LRU Eviction | | |
| D4 | Copy-on-Write | | |
| D5 | Chunked Prefill | | |
| D6 | Prefill-Decode 혼합 배치 | | |
| D7 | 벤치마크 | | |

**Test Results**:
```
# pytest tests/test_m10_prefix_chunked.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m10-review.md`

---

### Week 12-13 — M11: Speculative Decoding

**Goal**: Draft-Target 구조 추론 가속

| Day | Plan | Actual | Blockers |
|-----|------|--------|----------|
| D1 | Speculative Decoding 이론 | | |
| D2 | Draft Model 셋업 | | |
| D3 | Speculation (K개 토큰 생성) | | |
| D4 | Verification (1 forward) | | |
| D5 | Rejection Sampling | | |
| D6 | 스케줄러 통합 | | |
| D7 | 벤치마크 | | |

**Test Results**:
```
# pytest tests/test_m11_speculative.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m11-review.md`

---

### Week 13+ — M12: Beam Search, EPLB, Benchmarks (Optional)

| Task | Status | Notes |
|------|--------|-------|
| Beam Search | | |
| EPLB | | |
| Comprehensive Benchmark Suite | | |
| N-gram Speculative Decoding | | |

**Test Results**:
```
# pytest tests/test_m12_optional.py -v
```

**Review Requested**: [ ] Yes / [ ] No
**Review Result**: → `docs/reviews/m12-review.md`
