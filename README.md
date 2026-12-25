# colab-sync — 从零手写的极简 LLM 推理引擎

一个纯 PyTorch 实现、教学与实战导向的极简大语言模型推理引擎。完全绕开 HuggingFace 的 `model.generate()` 和 `DynamicCache` 黑盒，直接复用开源模型（如 `Qwen2.5-1.5B-Instruct` / `Qwen2.5-0.5B-Instruct` / `TinyLlama`）的权重层，从零实现了现代推理引擎（vLLM V1 风格）的核心控制面与前向执行流水线。

---

## 核心特性

- **分页 KV Cache（Paged KV Cache）**：将各层 Key/Value 切分为固定大小的物理块（`block_size`），通过页表（`block_table`）按需分配与回收，消除外部碎片。
- **自动前缀缓存（Automatic Prefix Caching, APC）**：
  - 链式块哈希（Chained Block Hash），严格保证因果注意力上下文唯一性；
  - 活跃请求并发共享物理块（`ref_count >= 2`）；
  - 延迟释放 + LRU 驱逐池，支持后续请求“复活”命中共享 System Prompt / 多轮对话历史；
  - 整除 Prompt 边界保护（至少保留 1 个未算 token 产出首位 logits）。
- **Chunked Prefill + Continuous Batching + 抢占重算（Preemption）**：
  - 按 `max_num_batched_tokens` 预算混排 Decode（1 token）与 Chunked Prefill（切块）；
  - 物理块不足时按 FCFS 倒序抢占队尾请求并重置计算进度，空间释放后自动恢复（支持从 LRU 缓存复活已算前缀）。
- **变长混合批处理（Ragged Batching）**：
  - 将同一拍内多条变长请求的 token 打平为 `[T, hidden_size]`，所有 `Embedding / RMSNorm / QKV / O_proj / SwiGLU` 共享一次批量矩阵乘（GEMM）；
  - 向量化变长 RoPE（`apply_rope_varlen`）与 GQA（Grouped-Query Attention）；
  - 仅对到达序列末尾的请求做 `norm + lm_head` 投影，跳过中间 Chunk 的词表大矩阵乘。
- **独立采样器（Sampler）**：完整实现 `Repetition Penalty -> Temperature / Greedy -> Top-K -> Top-P (Nucleus) -> Multinomial` 流水线，支持引擎级默认配置与请求级覆盖。
- **对话模板与多 EOS 早停**：内置 `use_chat_template` / `system_prompt` 支持，自动合并 `generation_config.eos_token_id` 与 `tokenizer.eos_token_id`。
- **严格数值对齐与静态类型安全**：
  - Chunked Prefill 与 Prefix Caching 均通过与 HuggingFace 官方 `model.generate(do_sample=False)` 的 **100% 逐 Token 对齐验证**；
  - 全仓通过 `basedpyright` 严格模式检查（0 errors, 0 warnings）。

---

## 架构概览

```mermaid
flowchart LR
    U["用户请求 (Prompt / Chat)"] --> E["BatchedMiniEngine.submit_request"]
    E --> S["ChunkedScheduler\n(Running 优先 + Token Budget 切块 + 抢占)"]
    S <--> BM["PrefixCacheBlockManager\n(链式哈希 / 引用计数 / LRU 驱逐)"]
    S --> RB["Ragged Batching\n打平为 [T] + positions + seq_meta"]
    RB --> FWD["_forward_batch\n共享 GEMM + Varlen RoPE + GQA"]
    FWD <--> KV["PagedKVCache\n[layers, blocks, kv_heads, block_size, head_dim]"]
    FWD --> REG["register_full_blocks\n真实 KV 落盘后注册满块哈希"]
    FWD --> SMP["Sampler\nRepetition Penalty / Temp / Top-K / Top-P"]
    SMP --> OUT["输出 Token / EOS 早停回收物理块"]
```

---

## 目录结构

```text
colab-sync/
├── pyproject.toml
├── src/colab_sync/
│   ├── __init__.py          # CLI 入口（colab-sync -> run_e2e_test）
│   ├── request.py           # SeqStatus、Request 请求状态与进度定义
│   ├── block_manager.py     # PrefixCacheBlockManager（链式哈希 + 引用计数 + LRU 驱逐）
│   ├── kv_cache.py          # PagedKVCache 存储池、RoPE / Varlen RoPE、GQA 扩展
│   ├── scheduler.py         # ChunkedScheduler（Token Budget 混排 + 抢占 + 前缀匹配回滚）
│   ├── sampler.py           # SamplingParams 与独立 Sampler 采样流水线
│   └── engine.py            # BatchedMiniEngine 引擎主循环与 3 项端到端验收测试
└── tests/
    ├── test_kvcache.py      # BlockManager / APC / PagedKVCache / RoPE 单测
    ├── test_scheduler.py    # ChunkedScheduler 混排 / 抢占 / 回滚 / OOM 单测
    ├── test_sampler.py      # Sampler 各项过滤与边界单测
    └── test_engine.py       # 端到端对齐（FP32/BF16）、混排、抢占、APC、Chat Template 单测
```

---

## 快速开始

### 1. 本地运行（推荐 `uv`）

```bash
# 同步虚拟环境
uv sync

# 运行全部离线单元测试（无需下载真实权重，约 1 秒完成）
.venv/bin/python -m unittest discover -s tests -v

# 运行模块自带验收单测
.venv/bin/python -m colab_sync.block_manager
.venv/bin/python -m colab_sync.sampler

# 静态类型检查（如已安装 basedpyright）
basedpyright src tests

# 运行端到端真实模型验收测试（默认 Qwen/Qwen2.5-1.5B-Instruct，可通过 MODEL_ID 切换）
MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct" .venv/bin/python -m colab_sync.engine
```

`engine.py` 内置 3 项端到端验收测试：
1. **Test 1（Chunked Prefill 黄金对齐）**：以 `max_num_batched_tokens=3` 强制多拍切块，与 HF 官方 `generate()` 100% 逐 Token 比对；
2. **Test 2（多请求混排 + 对话早停）**：Chat Template + Decode/Prefill 同拍混排 + 随机采样 + EOS 自动早停插队；
3. **Test 3（Prefix Caching 加速验证）**：共享长 System Prompt，对比冷启动与热缓存的前向 token 消耗、耗时及 100% 输出一致性。

---

### 2. Google Colab 运行（模型缓存到 Google Drive，避免重连重复下载）

在 Colab Notebook 中直接运行：

```python
import os
from google.colab import drive
from huggingface_hub import snapshot_download

# 1. 挂载 Google Drive 持久化模型权重
drive.mount("/content/drive")

MODEL_REPO = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL_DIR = "/content/drive/MyDrive/models/Qwen2.5-1.5B-Instruct"

if not os.path.exists(os.path.join(LOCAL_MODEL_DIR, "config.json")):
    snapshot_download(repo_id=MODEL_REPO, local_dir=LOCAL_MODEL_DIR)

os.environ["MODEL_ID"] = LOCAL_MODEL_DIR

# 2. 拉取/更新代码
REPO_URL = "https://github.com/lizubian/colab-sync"
REPO_DIR = "colab-sync"

%cd /content
if not os.path.exists(REPO_DIR):
    !git clone {REPO_URL}
else:
    %cd /content/{REPO_DIR}
    !git pull

%cd /content/{REPO_DIR}

# 3. 跑单测 + 端到端引擎测试
!PYTHONPATH=src python -m unittest discover -s tests -v
!PYTHONPATH=src python -m colab_sync.engine
```

---

## 核心配置参数说明

| 参数 | 含义 | 作用 |
| :--- | :--- | :--- |
| `max_seq_len` | 单条序列最大上下文长度 | 预计算 RoPE 频率表大小，限制 `len(prompt) + len(output)` 上限 |
| `max_num_seqs` | 最大并发请求数 | 限制 `running` 队列同时活跃的请求条数 |
| `max_num_batched_tokens` | 单拍最大 Token 预算 | 控制 `_forward_batch` 扁平 Batch 长度 `T` 与 Chunked Prefill 切块粒度 |
| `num_blocks` / `block_size` | 物理块数 / 每块槽位数 | 决定 KV Cache 总容量（`num_blocks * block_size`）与前缀缓存匹配粒度 |
| `SamplingParams` | 采样参数 | 控制 `temperature`（`<=0` 为贪心）、`top_k`、`top_p`、`repetition_penalty` |

---

## 后续演进方向

- [ ] **异步流式引擎与 HTTP 服务**：`asyncio` + FastAPI SSE 逐 token 流式输出（OpenAI 兼容接口）
- [ ] **GPU + 半精度加速与性能剖析**：统计 TTFT / TPOT / Throughput，验证 Prefill（Compute-bound）与 Decode（Memory-bandwidth-bound）特征
- [ ] **Triton PagedAttention 算子**：消除 `read_sequence` 拷贝与 Python 序列循环，实现真正的零拷贝分页注意力
- [ ] **投机采样（Speculative Decoding）**：小模型草稿 + 大模型并行验证无损加速
- [ ] **CUDA Graph & 权重量化（W4A16 / FP8）**：进一步压缩 Decode 延迟与显存占用
