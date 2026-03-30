# vLLM Architecture Reference Map

> mini-vllm 구현 시 참조할 vLLM 실제 파일 경로 및 아키텍처 정보.
> vLLM V1 아키텍처 기준 (2026년 기준 최신).
>
> Repository: https://github.com/vllm-project/vllm

---

## 1. Overall Architecture

```
                        ┌──────────────┐
                        │  Client/CLI  │
                        │  (HTTP/gRPC) │
                        └──────┬───────┘
                               │ ZMQ (REQ/REP)
                        ┌──────▼───────┐
                        │  EngineCore  │ (separate process)
                        │  - Scheduler │
                        │  - KV Cache  │
                        │    Manager   │
                        └──────┬───────┘
                               │ SharedMemory + MessageQueue
                        ┌──────▼───────┐
                        │   Executor   │
                        │  (Multiproc) │
                        └──────┬───────┘
                               │ multiprocessing.Process
                  ┌────────────┼────────────┐
                  │            │            │
           ┌──────▼──┐  ┌─────▼───┐  ┌─────▼───┐
           │ Worker 0 │  │ Worker 1│  │ Worker N│
           │ (GPU 0)  │  │ (GPU 1) │  │ (GPU N) │
           └──────────┘  └─────────┘  └─────────┘
                  │            │            │
                  └──── NCCL (TP/PP/EP) ────┘
```

---

## 2. Entry Points & API Server

| Component | File Path | Description |
|-----------|-----------|-------------|
| CLI Main | `vllm/entrypoints/cli/main.py` | argparse 기반 메인 CLI |
| Serve Command | `vllm/entrypoints/cli/serve.py` | `vllm serve` 서브커맨드 |
| API Server | `vllm/entrypoints/openai/api_server.py` | FastAPI OpenAI-compatible 서버 |
| App Builder | `vllm/entrypoints/openai/server_app.py` | `build_app()` — FastAPI 앱 구성 |
| Chat Completions | `vllm/entrypoints/openai/chat_completion.py` | `/v1/chat/completions` |
| Completions | `vllm/entrypoints/openai/completion.py` | `/v1/completions` |
| Streaming SSE | `vllm/entrypoints/openai/serving_chat.py` | Server-Sent Events 구현 |
| Engine Client | `vllm/entrypoints/openai/engine/__init__.py` | OpenAIEngineClient |

### Connection Flow
```
CLI (vllm serve)
  → ServeSubcommand
    → build_async_engine_client_from_engine_args()
      → AsyncLLM.from_vllm_config()
    → build_and_serve() → FastAPI app
      → Endpoints call engine_client.generate()
```

---

## 3. Engine Layer

| Component | File Path | Description |
|-----------|-----------|-------------|
| AsyncLLMEngine | `vllm/engine/async_llm_engine.py` | Alias for `vllm.v1.engine.async_llm.AsyncLLM` |
| AsyncLLM | `vllm/v1/engine/async_llm.py` | V1 async engine implementation |
| EngineCore | `vllm/v1/engine/core.py` | Scheduler + Model Executor (separate process) |
| CoreClient | `vllm/v1/engine/core_client.py` | ZMQ client to EngineCore |
| Input Processor | `vllm/v1/engine/input_processor.py` | Prompt validation, tokenization |
| Output Processor | `vllm/v1/engine/output_processor.py` | Generation output handling |
| Detokenizer | `vllm/v1/engine/detokenizer.py` | Streaming incremental detokenization |
| Engine Protocol | `vllm/engine/protocol.py` | `EngineClient` interface |

### EngineCore ↔ Client Communication
- **Protocol**: ZMQ (REQ/REP over TCP)
- **EngineCore** runs in a separate process
- **CoreClient** sends requests, receives responses via ZMQ sockets

---

## 4. Scheduler & Request Management

| Component | File Path | Description |
|-----------|-----------|-------------|
| **V1 Scheduler** | `vllm/v1/core/sched/scheduler.py` | 핵심 스케줄러 (105KB) |
| Async Scheduler | `vllm/v1/core/sched/async_scheduler.py` | 비동기 스케줄러 |
| Request Queue | `vllm/v1/core/sched/request_queue.py` | FCFS, Priority 큐 구현 |
| Scheduler Output | `vllm/v1/core/sched/output.py` | SchedulerOutput 정의 |
| Request | `vllm/v1/request.py` | Request + RequestStatus enum |

### V1 Scheduler Queues
```python
# vllm/v1/core/sched/scheduler.py (line ~164)
self.waiting = create_request_queue(self.policy)      # Waiting requests
self.skipped_waiting = create_request_queue(self.policy)  # Skipped due to constraints
self.running: list[Request] = []                      # Currently executing
```

### RequestStatus States
```python
class RequestStatus(enum.IntEnum):
    WAITING = auto()
    RUNNING = auto()
    PREEMPTED = auto()
    FINISHED_STOPPED = auto()
    FINISHED_LENGTH_CAPPED = auto()
    # ... more finished states
```

### Key: V1 does NOT have a swapped queue (V0 had it, V1 removed it)

---

## 5. KV Cache & Memory Management

| Component | File Path | Description |
|-----------|-----------|-------------|
| KV Cache Manager | `vllm/v1/core/kv_cache_manager.py` | V1 KV Cache manager |
| KV Cache Utils | `vllm/v1/core/kv_cache_utils.py` | BlockHash, hash_block_tokens(), 66KB |
| Block Pool | `vllm/v1/core/block_pool.py` | Physical block pool, LRU eviction |
| KV Cache Coordinator | `vllm/v1/core/kv_cache_coordinator.py` | KV cache coordination |
| Block Manager (V0) | `vllm/core/block_manager.py` | BlockSpaceManager (V0, swapped queue 포함) |
| Block Table (V0) | `vllm/core/block/block_table.py` | Block table mapping |
| Block Interfaces | `vllm/core/block/interfaces.py` | Block abstract class |
| Block Common | `vllm/core/block/common.py` | BlockList, BlockId, RefCount |

### Block Hashing (Prefix Caching)
```python
# vllm/v1/core/kv_cache_utils.py
BlockHash = NewType("BlockHash", bytes)

def hash_block_tokens(
    hash_function,
    parent_block_hash: BlockHash | None,
    curr_block_token_ids: Sequence[int],
    extra_keys: tuple[Any, ...] | None = None,
) -> BlockHash
```

### Memory Layout
```
K cache: [num_blocks, num_kv_heads, head_size/x, block_size, x]
V cache: [num_blocks, num_kv_heads, head_size, block_size]
```

---

## 6. Attention Kernels (CUDA/Triton)

| Component | File Path | Description |
|-----------|-----------|-------------|
| Main Kernel | `csrc/attention/attention_kernels.cu` | 주 Paged Attention 커널 |
| PA v1 | `csrc/attention/paged_attention_v1.cu` | Paged Attention v1 |
| PA v2 | `csrc/attention/paged_attention_v2.cu` | Paged Attention v2 (default) |
| Generic | `csrc/attention/attention_generic.cuh` | Generic attention templates |
| Cache Kernels | `csrc/cache_kernels.cu` | KV cache copy/transfer 커널 |
| Attention Layers | `vllm/attention/` | Python attention layer interfaces |

---

## 7. Worker & Executor

| Component | File Path | Description |
|-----------|-----------|-------------|
| WorkerBase | `vllm/v1/worker/worker_base.py` | Worker abstract base + WorkerWrapperBase |
| GPU Worker | `vllm/v1/worker/gpu_worker.py` | GPU-specific worker |
| GPU Model Runner | `vllm/v1/worker/gpu_model_runner.py` | Model execution, batching, attention |
| CPU Worker | `vllm/v1/worker/cpu_worker.py` | CPU inference worker |
| Executor Base | `vllm/v1/executor/abstract.py` | `collective_rpc()`, `execute_model()` |
| MultiprocExecutor | `vllm/v1/executor/multiproc_executor.py` | Multiprocess executor (main V1) |
| UniProcExecutor | `vllm/v1/executor/uniproc_executor.py` | Single-process executor |
| Ray Executor | `vllm/v1/executor/ray_executor.py` | Ray-based distributed |

### IPC Mechanism

| Component | File Path | Mechanism |
|-----------|-----------|-----------|
| Control Plane | `vllm/distributed/device_communicators/shm_broadcast.py` | ZMQ (PUB/SUB) for notifications |
| Data Plane | `vllm/distributed/device_communicators/shm_broadcast.py` | SharedMemory + MessageQueue |
| Tensor IPC | `vllm/v1/engine/tensor_ipc.py` | torch.multiprocessing.Queue |
| Engine-Client | `vllm/v1/engine/core.py` | ZMQ (REQ/REP) |

### Execution Flow
```
EngineCore
  → Executor.execute_model(scheduler_output)
    → collective_rpc("execute_model", args=(scheduler_output,))
      → SharedMemory broadcast to all workers
        → Worker.execute_model(scheduler_output)
          → GPUModelRunner.execute_model()
            → torch.forward() → GPU
```

---

## 8. Distributed / Parallelism

| Component | File Path | Description |
|-----------|-----------|-------------|
| Parallel State | `vllm/distributed/parallel_state.py` | TP/PP/DP group management (core) |
| Communication Ops | `vllm/distributed/communication_op.py` | TP communication primitives |
| CUDA Communicator | `vllm/distributed/device_communicators/cuda_communicator.py` | NCCL backend |
| PyNCCL | `vllm/distributed/device_communicators/pynccl.py` | Low-level NCCL bindings |
| Custom AllReduce | `vllm/distributed/device_communicators/custom_all_reduce.py` | Optimized all-reduce |
| Stateless Coord | `vllm/distributed/stateless_coordinator.py` | Stateless DP coordinator |
| All-to-All | `vllm/distributed/device_communicators/all2all.py` | EP all-to-all backends |
| EPLB | `vllm/distributed/eplb/` | Expert Parallelism Load Balancing |

### Parallelism Communication Patterns

| Strategy | Primitive | Use Case |
|----------|-----------|----------|
| **TP** | `all-reduce` | Row-Parallel Linear 결과 합산 |
| **TP** | `all-gather` | Column-Parallel Linear 결과 합침 |
| **PP** | `send` / `recv` | Stage 간 activation P2P 전달 |
| **DP** | `broadcast` | Replica 간 요청 분배 |
| **EP** | `all-to-all` | MoE expert routing |

### Key Code
```python
# communication_op.py
def tensor_model_parallel_all_reduce(input_: torch.Tensor) -> torch.Tensor:
    return get_tp_group().all_reduce(input_)

def tensor_model_parallel_all_gather(input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return get_tp_group().all_gather(input_, dim)
```

---

## 9. CUDA Graph

| Component | File Path | Description |
|-----------|-----------|-------------|
| CUDA Graph Core | `vllm/compilation/cuda_graph.py` | CUDAGraphWrapper, CUDAGraphEntry |
| CG Dispatcher | `vllm/v1/cudagraph_dispatcher.py` | Batch-based dispatch (FULL/PIECEWISE/NONE) |
| Batch Descriptor | `vllm/forward_context.py` | BatchDescriptor (num_tokens, num_reqs, uniform) |
| CG Config | `vllm/config/compilation.py` | CUDAGraphMode enum |
| Attention CG | `vllm/v1/attention/backend.py` | AttentionCGSupport enum |

### CUDA Graph Modes
```python
class CUDAGraphMode:
    NONE             # Eager execution
    PIECEWISE        # Per-layer capture
    FULL             # Full model capture
    FULL_DECODE_ONLY # Full capture for decode only
    FULL_AND_PIECEWISE
```

### Key Concepts
- **Variable-length handling**: `BatchDescriptor.uniform` flag로 prefill/mixed vs decode 구분
- **Warmup**: 첫 forward call에서 graph capture (dummy run)
- **Nested design**: FULL wrapper가 모델 바깥, PIECEWISE wrapper가 내부

---

## 10. Speculative Decoding

| Component | File Path | Description |
|-----------|-----------|-------------|
| Draft Model | `vllm/v1/spec_decode/draft_model.py` | Draft model interface |
| EAGLE | `vllm/v1/spec_decode/eagle.py` | EAGLE speculative decoding (78KB) |
| Medusa | `vllm/v1/spec_decode/medusa.py` | Medusa heads |
| N-gram Proposer | `vllm/v1/spec_decode/ngram_proposer.py` | CPU-based n-gram |
| N-gram GPU | `vllm/v1/spec_decode/ngram_proposer_gpu.py` | GPU n-gram |
| Suffix Decoding | `vllm/v1/spec_decode/suffix_decoding.py` | Suffix-based |
| Utils | `vllm/v1/spec_decode/utils.py` | Shared utilities |
| Metadata | `vllm/v1/spec_decode/metadata.py` | Speculation metadata |
| Metrics | `vllm/v1/spec_decode/metrics.py` | Acceptance rate tracking |

### Supported Methods
- EAGLE, MTP, Draft Models, PARD, MLP, N-gram, Suffix Decoding

---

## 11. Beam Search

| Component | File Path | Description |
|-----------|-----------|-------------|
| Beam Search | `vllm/beam_search.py` | BeamSearchSequence, BeamSearchInstance |

### Score Calculation
```python
def get_beam_search_score(tokens, cumulative_logprob, eos_token_id, length_penalty=1.0):
    seq_len = len(tokens)
    if tokens[-1] == eos_token_id:
        seq_len -= 1
    return cumulative_logprob / (seq_len ** length_penalty)
```

---

## 12. Detokenization

| Component | File Path | Description |
|-----------|-----------|-------------|
| Detokenizer | `vllm/v1/engine/detokenizer.py` | IncrementalDetokenizer (Fast/Slow) |
| Detokenizer Utils | `vllm/tokenizers/detokenizer_utils.py` | Utility functions |

### Two Implementations
- **FastIncrementalDetokenizer**: HuggingFace tokenizers의 `DecodeStream` (tokenizers >= 0.22.0)
- **SlowIncrementalDetokenizer**: Python-based fallback

---

## 13. Input Processing

| Component | File Path | Description |
|-----------|-----------|-------------|
| Input Processor | `vllm/v1/engine/input_processor.py` | Prompt validation, tokenization |
| Preprocess | `vllm/inputs/preprocess.py` | InputPreprocessor |
| Renderer | `vllm/renderers/base.py` | tokenize_prompt() methods |
| Tokenize API | `vllm/entrypoints/serve/tokenize/protocol.py` | Tokenize/Detokenize protocols |

### Input Types
- Text prompt → tokenized → `prompt_token_ids`
- Pre-computed embeddings → `prompt_embeds`

---

## 14. Quick Reference: Key File Sizes

> 파일 크기는 해당 컴포넌트의 복잡도를 대략적으로 나타낸다.

| File | Size | Importance |
|------|------|------------|
| `vllm/v1/core/sched/scheduler.py` | ~105KB | ★★★★★ |
| `vllm/v1/spec_decode/eagle.py` | ~78KB | ★★★★ |
| `vllm/v1/core/kv_cache_utils.py` | ~66KB | ★★★★ |
| `vllm/v1/executor/multiproc_executor.py` | large | ★★★★ |
| `vllm/v1/worker/gpu_model_runner.py` | large | ★★★★ |
| `vllm/distributed/parallel_state.py` | large | ★★★★ |
