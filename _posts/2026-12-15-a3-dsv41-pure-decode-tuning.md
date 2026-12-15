---
title: "Ascend A3 · DeepSeek-V4.1-Flash 纯 Decode 性能调优实战复盘"
date: 2026-12-15 10:00:00 +0800
categories: [sglang]
tags: [sglang, DeepSeek, NPU, Ascend, 性能调优]
mermaid: true
---

> **硬件与评测基线**
>
> - **硬件**：Ascend 910 A3（`arch22`），单机 8 物理双芯卡（16 NPU Die，64 GB HBM / Die），TP16 / DP16 / EP16
> - **软件与代码**：内部镜像（CANN 9.2 B066），模型 `DeepSeek-V4.1-Flash-1017-w4a8`，`DSpark 7/8`，代码基线 [`Ascend/sglang#1592`](https://github.com/Ascend/sglang/pull/1592)（`HEAD = f7e3b1a191`）
> - **评测约束**：`ais_bench`（`--request-rate 0`，100% Prefix Cache 预热命中），**硬约束 `Mean TPOT < 20.0 ms`**

---

## 一、全局总览：四组 Case 达标结果与全栈优化地图

### 1.1 四组核心场景最终达标汇总（实测凭证）

| 场景 | 口径（固化默认参数） | 目标吞吐 | 初期基线 | **最终实测吞吐** | 单卡（÷8） | **Mean TPOT** | 较基线提升 | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **16K / 1K 非稳态** | `default_perf` (`C=448, N=448`) | ≥ 18,700 tok/s | 13,267 tok/s | **18,805.7 tok/s** | 2,350.7 / 卡 | **19.9 ms** | **+41.7%** | **PASS (+105.7)** |
| **16K / 1K 稳态** | `stable_stage` (`C=448, N=1536`) | ≥ 19,670 tok/s | 12,452 tok/s | **22,671.6 tok/s** | 2,834.0 / 卡 | **19.3 ms** | **+82.1%** | **PASS (+3,001.6)** |
| **64K / 1K 非稳态** | `default_perf` (`C=416, N=416`) | ≥ 14,735 tok/s | 7,726 tok/s | **16,827.0 tok/s** | 2,103.4 / 卡 | **19.8 ms** | **+117.8%** | **PASS (+2,092.0)** |
| **64K / 1K 稳态** | `stable_stage` (`C=384, N=1536`) | TPOT < 20 ms | 10,751 tok/s | **24,017.0 tok/s** | 3,002.1 / 卡 | **19.4 ms** | **+123.4%** | **PASS** |

### 1.2 全周期吞吐爬坡曲线（`Mean TPOT < 20.0 ms`）

```mermaid
xychart-beta
    title "六轮调优输出吞吐演进 (上: 16K稳态 | 中: 16K非稳态 | 下: 64K非稳态)"
    x-axis ["R1基线", "R2零同步", "R3融合", "R4卸载", "R5双制式", "R6两波"]
    y-axis "Output Token Throughput (tok/s)" 6000 --> 25000
    line [14889, 16196, 20058, 20333, 20592, 22672]
    line [13267, 15520, 15793, 17122, 18382, 18806]
    line [7726, 8009, 8213, 14352, 16827, 16827]
```
> 曲线顺序（自上而下）：① **16K 稳态**（`14.9K → 22.7K`）｜② **16K 非稳态**（`13.3K → 18.8K`）｜③ **64K 非稳态**（`7.7K → 16.8K`，R4/R5 借双制式 Paged Indexer 垂直跃升）

### 1.3 全局「问题 → 破局方案」映射全景图

```mermaid
flowchart LR
    classDef prob fill:#fdecea,stroke:#d93025,stroke-width:1.5px,color:#7f1d1d
    classDef sol fill:#e6f4ea,stroke:#1e8e3e,stroke-width:1.5px,color:#134e2a

    subgraph P["六大核心瓶颈（为什么慢 / 卡在哪里）"]
        P1["R1 瓶颈: 后端不稳 + Bounded Replay 开启 + 压测口径混杂"]:::prob
        P2["R2 瓶颈: A3 每步强制 D2H 同步 + GlueGraph 冻结 AICPU 精度"]:::prob
        P3["R3 瓶颈: 单层 40+ 零散小算子 + mHC 79层串行 + 16K 误走 Paged"]:::prob
        P4["R4 瓶颈: Engram 占 12GB/Die 致 HBM 仅剩 0.7GB + VMM 冲突报错"]:::prob
        P5["R5 瓶颈: 64K 下原生 SparseIndexer 暴涨至 82.9ms/步 吞噬半程"]:::prob
        P6["R6 瓶颈: 发包 2.65s 单波空等 + 两波撞 SWA 85K 池死锁 18s"]:::prob
    end

    subgraph S["对应破局方案（怎么解决）"]
        S1["R1 方案: 锁定 cann_ops_transformer + PR#1585 + 关 Replay + 拆脚本"]:::sol
        S2["R2 方案: 放开 arch22 seq_lens_cpu_int 零同步 + GlueGraph 限 arch35 + NZ"]:::sol
        S3["R3 方案: Triton 融合套件 + mHC 副流重叠 + 解耦 MoE 前后端"]:::sol
        S4["R4 方案: PR#1526 Engram CPU 卸载 + HCCL 先于 MemFabric 预热"]:::sol
        S5["R5 方案: 双制式图自动分发 (<=24K 原生 / >24K 优化 Paged) + Mega-mHC"]:::sol
        S6["R6 方案: SWA Ratio=0.7 解锁队列 + COALESCE=1850/PD=4 黄金 20+8 两波"]:::sol
    end

    P1 --> S1
    P2 --> S2
    P3 --> S3
    P4 --> S4
    P5 --> S5
    P6 --> S6
```

---

## 二、按实践主题拆解六大调优轮次（图解问题与方案）

### 第 1 轮：基线收敛与纯 Decode 核心开关校准

- **目标**：拉通 A3 纯 Decode 100% Cache 稳定基线，率先突破单卡 `1,700+ tok/s`（`Mean TPOT < 20 ms`）。
- **差距**：初期 16K 稳态仅 `12,452 tok/s`（`1,556 tok/s/卡`），`kernel` 仓 MegaMoE 难拉起，且非稳态混用 `N = 3×C` 导致口径失真。

#### 图解：问题根因 vs 收敛方案

```mermaid
flowchart LR
    classDef prob fill:#fdecea,stroke:#d93025,color:#7f1d1d
    classDef sol fill:#e6f4ea,stroke:#1e8e3e,color:#134e2a

    subgraph Bad["问题现场（为什么基线只有 12.4K）"]
        B1["MegaMoE 用 kernel 仓: 拉起困难且不稳定"]:::prob
        B2["缺少 PR #1585 且 encoder/decoder bounded replay 开启"]:::prob
        B3["非稳态脚本混用 N=3xC: 稳态与排队互相污染"]:::prob
    end

    subgraph Good["解决方案（基线收敛四件套）"]
        G1["固定 SGL_MEGA_MOE_ARCH22_IMPL=cann_ops_transformer"]:::sol
        G2["合入 PR #1585 + FIAS V2 + SHM_SYNC + 全关 Bounded Replay"]:::sol
        G3["彻底拆分稳态 (stable_stage) 与非稳态 (N=C, default_perf)"]:::sol
    end

    B1 --> G1
    B2 --> G2
    B3 --> G3
```

- **发现与手段**：锁定 `cann_ops_transformer` 后端；合入 `Ascend/sglang#1585`（`3e36a1f9`）并关闭 encoder/decoder `bounded replay`；开启 `--request-rate 0` 满速发包并拆分为独立一键脚本。
- **结果**：16K 稳态跃升至 **`14,889.4 tok/s`（`1,861.2 tok/s/卡`，Mean TPOT `16.9 ms`）**，首次跨过 `1.7K/卡`；64K 稳态达 `14,591.1 tok/s @ 18.6 ms`。

---

### 第 2 轮：跨分支 PR 移植与 A3 零同步链路打通（`b59a2c30` + 精度双修复）

- **目标**：冲击新目标 **16K 单卡 ≥ 2,457 tok/s（整机 ≥ 19,656 tok/s）**，从 `randgun/sglang:dsv41-perf-1202` 甄选并移植对 A3 收益最大、改动最收敛的 PR。
- **差距**：统一 64K `v3c` 基线在 `c=320` 仅 `13,007.5 tok/s @ 21.1 ms`、`c=384` 为 `14,698.8 tok/s @ 20.3 ms`，距离目标差约 `5,000 tok/s`。

#### 图解：每步同步气泡 & AICPU 精度陷阱 vs A3 安全零同步方案

```mermaid
sequenceDiagram
    participant CPU as Host CPU (Scheduler)
    participant NPU as A3 NPU Main Stream
    participant AICPU as A3 AICPU (SparseFlashMlaMetadata)

    Note over CPU,AICPU: 【问题 1】旧代码仅 arch35 直通，A3 每步强制 D2H 同步打断流水线
    NPU->>CPU: fm.seq_lens_cpu_int.copy_(attn_seq_lens) [触发 rtStreamSynchronize 气泡!]
    CPU->>NPU: 紧接着又拷回 NPU，流水线每步停顿

    Note over CPU,AICPU: 【问题 2】若在 A3 强开 MetadataGlueGraph，AICPU 冻结 seq_len 导致精度崩塌
    CPU--xAICPU: 抓图冻结 seq_len=6 -> 回放时序列增长但 tiling 不更新 -> accept_len 暴跌至 1.00!

    Note over CPU,AICPU: 【解决方案】arch22 放开设备端直通 + GlueGraph 仅限 arch35 + Deferred Draft KV 入图
    CPU->>AICPU: Eager 动态刷新 SparseFlashMlaMetadata (seq_len 实时更新，accept_len=7.5 零衰减)
    CPU->>NPU: torch._foreach_copy_ 合并 input_ids 与 positions
    Note over NPU: fm.seq_lens_cpu_int = attn_seq_lens (纯设备端零同步!)
    NPU->>NPU: NPUGraph Replay (Deferred Draft KV 同流执行，消除跨流等待 + wo_b/lm_head FRACTAL_NZ)
```

- **发现与手段**：
  1. **修复 #1（放开零同步）**：将 `_refresh_graph_seq_metadata()` 直通条件改为 `is_npu_arch22() or is_npu_arch35()`，根除每步 D2H 同步；
  2. **修复 #2（A3 精度护栏）**：将 `glue_target_verify_metadata()` / `glue_draft_metadata()` 重新限制为 `is_npu_arch35()`（`TARGET_VERIFY_METADATA_GLUE=0`），保护 AICPU tiling 动态更新；
  3. **叠加 PR #2 (`#142` Draft BF16 `wo_a` 转置 BMM) + PR #3 (`#143`) + `wo_b/lm_head` 转 `FRACTAL_NZ`**（微基准实测 `1.18×–1.23×`，`0.0 diff`；剔除负收益的小矩阵）。
- **结果**：
  - 仅 `PR #1` 即带来 `c=320` 吞吐 **`+8.4%`**（`13,007.5 → 14,099.3 tok/s`）、TPOT `-1.7 ms`（`21.1 → 19.4 ms`）；
  - 叠加后 16K 稳态首次突破 `2,000/卡`：**`16,196.4 tok/s`（`2,024.5/卡`，Mean TPOT `19.1 ms`）**，`c=416` 进一步推至 `16,710.2 tok/s`。

---

### 第 3 轮：A3 vs A5 硬件 Trace 对标与 Triton 算子融合攻坚

- **目标**：把 16K 稳态从 `16.7K` 推过 **`19,656 tok/s`（`2,457 tok/s/卡`）** 红线。
- **差距**：对比 A5 理想 Trace（单层仅 **8 个融合算子，`199 us/层`**），A3 单层存在 **40+ 零散小算子（`2,408 us/层`**），且 16K 误开 `PAGED_INDEXER=1` 白白多花 `9.3 ms/步`。

#### 图解 A：Trace 逐热点优化前后耗时对比（单位：ms / 轮）

```mermaid
xychart-beta
    title "A3 单轮非GEMM热点耗时对比: 柱=优化前 vs 折线=优化后 (ms/step)"
    x-axis ["16K Indexer", "mHC 79层", "死行清零", "KV Scatter", "topk过滤", "MoE Pad"]
    y-axis "单轮耗时 (ms)" 0 --> 12
    bar [11.02, 8.56, 2.44, 2.02, 1.15, 0.80]
    line [2.53, 4.63, 0.19, 0.31, 0.00, 0.31]
```
> 柱状为**优化前**单轮耗时（总计 `25.99 ms`），折线为**优化后**耗时（总计 `7.97 ms`，单轮净削 **`-18.02 ms`**）。

#### 图解 B：mHC 跨子层串行阻塞 vs Mega-mHC 单核融合 + 副流异步重叠

```mermaid
flowchart LR
    classDef prob fill:#fdecea,stroke:#d93025,color:#7f1d1d
    classDef sol fill:#e6f4ea,stroke:#1e8e3e,color:#134e2a
    classDef side fill:#e8f0fe,stroke:#1a73e8,color:#174ea6

    subgraph Before["优化前：79 组串行执行 + 4-stream HBM 反复读写 (8.56 ms/轮)"]
        direction LR
        B1["MhcPost (2.79ms)"]:::prob --> B2["mhc_combine + RmsNorm (2.06ms)"]:::prob --> B3["MhcPreSinkhornV2 阻塞主流 (3.71ms)"]:::prob --> B4["Sublayer Cube"]
    end

    subgraph After["优化后：Mega-mHC 比特级单核 + 副流全掩盖 (4.63 ms/轮，0.0 diff)"]
        direction LR
        A1["主计算流: _npu_mhc_post_combine_norm_kernel (单核消中间读写)"]:::sol --> A2["主计算流: Sublayer Cube (全速计算)"]:::sol
        A1 -. "Event 异步触发" .-> A3["副流 Side Stream: MhcPreSinkhornV2 (79次 100% 重叠隐藏)"]:::side
        A3 -. "下一子层同步" .-> A2
    end
```

- **发现与手段**：
  1. **关闭 16K 分页索引（`PAGED_INDEXER=0`）**：直接释放双份 K 展开与去重的 **`9.3 ms/步`** 净负开销；
  2. **解耦 MoE 前后端**：`{"prefill":"alltoallv","decode":"fused_op"}` + `DISPATCH_TOKENS=224` + `bs=28 (c=448)`；
  3. **三波 `0.0 diff` 比特级 Triton 融合**：
     - Batch #1：40 核 early-exit 死行清零（`2.44 → 0.19 ms`，**12.8×**）+ MoE 非满载路由 `cast+pad`；
     - mHC 副流重叠 + Mega-mHC：单核融合 `MhcPost + combine + RmsNorm` 并把 79 次 `MhcPreSinkhornV2` 移至副流异步掩盖；
     - Batch #3：48 次 BF16 KV Scatter 合并为 6 合 1 内核（**6.38×**）+ 跳过空闲 `recorder_topk_ids` 掩码（`-1.15 ms`）。
  4. **精度红线回退**：实验 `4A (kv_norm+RoPE+scatter)` 时因 `1 ULP` 舍入导致 `accept len` 从 `7.54 → 6.15`，立即回退，确保零精度损失。
- **结果**：16K 稳态连续五级跳：`15,260 → 17,265 → 17,833 → 18,680 → 19,557 → `**`20,057.6 tok/s`（`2,507.2 tok/s/卡` @ `Mean TPOT 19.5 ms`）**，首次达标！

---

### 第 4 轮：显存墙破局 — PR #1526 Engram Host Offload 与 HCCL 预热修复

- **目标**：解除高并发与 64K 大 KV 池的 HBM 容量死锁，消除 `empty_cache` 分配器抖动。
- **差距**：203 GB Engram 权重常驻 16 卡导致抓图后每 Die 仅剩 **`0.73–1.55 GB`** 空闲 HBM，一放开 `CHUNK_SIZE` 或 64K 并发即 OOM。

#### 图解：HBM 显存解放对比 & HCCL / MemFabric 初始化冲突根因修复

```mermaid
flowchart TD
    classDef prob fill:#fdecea,stroke:#d93025,color:#7f1d1d
    classDef sol fill:#e6f4ea,stroke:#1e8e3e,color:#134e2a
    classDef info fill:#e8f0fe,stroke:#1a73e8,color:#174ea6

    subgraph Mem["A. 单 Die 64GB HBM 显存账本变化"]
        direction LR
        M1["卸载前: 权重+Engram(12GB)+图 -> 仅剩 0.73~1.55 GB (高频 OOM / empty_cache)"]:::prob
        M2["PR #1526 卸载后: Engram 移入 Host DRAM (16卡并发读仅 0.281ms/轮) -> 剩余 12.47~13.10 GB!"]:::sol
        M1 --> M2
    end

    subgraph Bug["B. A3 抓图崩溃 errcode=1 根因与修复 (commit 21d5d0d8c9)"]
        direction LR
        E1["问题时序: MemFabric VMM 映射先执行 -> HCCL 懒初始化后执行 -> AiCPU 报 SparseFlashMlaMetadata errcode=1"]:::prob
        E2["修复时序: 启动前置 HCCL 预热 -> 再建 MemFabric Host Pool -> bs=1..32 全部 13 档抓图一次通过"]:::sol
        E1 --> E2
    end

    Mem --> Next["为 64K KV 池扩容至 196,608 tokens 与 16K CHUNK=131072 扫清显存障碍"]:::info
    Bug --> Next
```

- **发现与手段**：
  - 针对 A3（`ascend910_9382`）编译安装 `libmf_hybm_accoffload.so`；
  - 通过 16 卡最小复现与 4 组 2 卡对照锁定 HCCL 懒初始化晚于 MemFabric VMM 映射导致 `errcode=1`，提交 **`21d5d0d8c9`** 前置预热 HCCL；
  - 16 卡锁步并发微基准证实 `mapped_engram_gather` 仅 **`0.141 ms/层`（`0.281 ms/轮`）**，零带宽退化。
- **结果**：每 Die 净释放 **`~12 GB HBM`**（图后余量 `0.73 GB → 13.10 GB`），16K 稳态达 **`20,333.4 tok/s @ 19.9 ms`**，64K 稳态 `c=160` 立涨 `+14.6%`（`10,751 → 12,324 tok/s @ 16.1 ms`）。

---

### 第 5 轮：64K 绝地逆袭 — 双制式 Indexer 图分发与 PR #1592 重构收敛

- **目标**：攻克 **64K/1K 非稳态 ≥ 14,735 tok/s（Mean TPOT < 20 ms）**，并将全部 A3 算子收敛至独立文件 `dsv4_a3_fused_ops.py` 形成干净 PR。
- **差距**：显存解放后，64K 非稳态 `c=256` 竟仍停在 **`7,726–8,009 tok/s @ 22.3–23.3 ms`**，距 `14,735` 目标几乎腰斩！

#### 图解 A：64K 性能雪崩真相 — 原生 Indexer 非线性悬崖 vs 优化版 Paged Indexer

```mermaid
xychart-beta
    title "4个C1消费层总耗时: 柱=原生SparseIndexer(PI=0) vs 折线=Paged(PI=1)"
    x-axis ["16K bs=28", "64K bs=10", "64K bs=11"]
    y-axis "4 层总耗时 (ms/step)" 0 --> 90
    bar [2.52, 41.56, 82.88]
    line [6.25, 3.48, 6.80]
```
> 柱状为**原生 `SparseLightningIndexer`**（16K 最快仅 `2.52 ms`，但 64K `bs=11` 雪崩至 **`82.88 ms`**）；折线为**分页 `LightningIndexerV2`**（64K 稳定在 **`3.48–6.80 ms`**，直砍 `70–100+ ms/步`）。

#### 图解 B：PR #1592 零同步双制式图路由 + 持久化双写去重架构

```mermaid
flowchart TD
    classDef prob fill:#fdecea,stroke:#d93025,color:#7f1d1d
    classDef sol fill:#e6f4ea,stroke:#1e8e3e,color:#134e2a
    classDef route fill:#e8f0fe,stroke:#1a73e8,color:#174ea6

    Start["ForwardBatch 进入 Decode / Verify (零 D2H 同步判定)"]:::route
    Start --> Gate{"max_seq_len <= 24576 ?"}:::route

    Gate -- "是 (16K 短上下文)" --> BranchA["NPUGraph 变体 A: 原生 SparseLightningIndexer (仅 2.52 ms/步)"]:::sol
    Gate -- "否 (64K 长上下文)" --> BranchB["NPUGraph 变体 B: 优化版 Paged LightningIndexerV2"]:::sol

    subgraph Opt["Paged Indexer 两大 Triton 提速 (消除 5ms 额外开销)"]
        O1["KV 写入时同步双写持久化 index_k_dup_buffer: 根除每步 400MB k.expand.contiguous 拷贝"]:::sol
        O2["Triton _even_filter_prep_kernel + return_value=0: 224/224行 Top-512 精确去重 (-3.25 ms)"]:::sol
    end

    BranchB --> Opt
    BranchA --> SharedPool["共享同一 NPUGraph 显存池 (零额外 HBM) + Greedy Markov 快路径 + 共享专家重叠"]:::route
    Opt --> SharedPool
```

- **发现与手段**：
  - 四组 Profiling 揪出核心元凶：原生 `SparseLightningIndexer` 在 64K `bs=11` 下单层暴涨至 `20.70 ms`（4 层占 **`82.88 ms/步`**），而走 `Paged LightningIndexerV2` 仅 `6.80 ms/步`，直接砍掉 **`70–100+ ms/步`**！
  - 重构收敛为 [`Ascend/sglang#1592`](https://github.com/Ascend/sglang/pull/1592) 最终 **4 个干净单行 commit**（`HEAD = f7e3b1a191`，12 文件 `+661/-35` 行）：
    1. `21d5d0d8c9`：A3 上前置 HCCL 预热；
    2. `dc197c8057`：独立文件 `dsv4_a3_fused_ops.py` 集成 Mega-mHC（`-3.93 ms`）、Paged 去重（`-3.25 ms`）、双写 KV Scatter；
    3. `f4e2ac6644`：`A3PagedIndexerGraphVariants` 双制式自动分发 + 64K cached `EXTEND` 分页支持；
    4. `f7e3b1a191`：Greedy Markov 快路径 + 跳过空闲 `topk recorder` + 共享专家重叠 + 跨 DP 空闲聚合。
- **结果（64K 两组双双大幅超标！）**：
  - **64K/1K 非稳态 (`C=416, N=416`)**：`8,009 → `**`16,827.0 tok/s`（`2,103.4/卡` @ `Mean TPOT 19.8 ms`，+110%）**，超 `14,735` 目标 **`+2,092 tok/s`**；
  - **64K/1K 稳态 (`C=384, N=1536`)**：高达 **`24,017.0 tok/s`（`3,002.1/卡` @ `Mean TPOT 19.4 ms`）**！

---

### 第 6 轮：16K 非稳态临门一脚 — 纯脚本突破 SWA 排队墙与黄金两波重叠

- **目标**：不改一行代码（保持 PR #1592 `f7e3b1a191`），将最后一项未达标项 **16K/1K 非稳态 (`C=448, N=448`)** 从 `18,382 tok/s` 推过 **`18,700 tok/s @ Mean TPOT < 20.0 ms`**。
- **差距**：1-Wave 单波方案（`COALESCE=3500`）稳态虽已达 `20.6K–24.1K`，但非稳态被死锁在 `18,381.8 tok/s @ 19.8 ms`，距离目标只差最后 **`318 tok/s`（仅 `0.43 秒`）**！

#### 图解：三种调度策略生死对决（为什么只有 `SWA=0.7` + `20+8` 黄金两波能达标）

```mermaid
sequenceDiagram
    participant Client as ais_bench (发送 448x16K POST 固有需 2.65s)
    participant NPU as A3 16-DP 服务

    Note over Client,NPU: 【失败方案 1】1-Wave 单波 (COALESCE=3500) -> 18,382 tok/s (差 0.43s)
    Client->>NPU: 0.00s ~ 2.65s 串行发包 448 条
    Note over NPU: NPU 完全空等 2.65s 才开工!
    NPU->>Client: 2.65s 起跑 28 req/DP 单波 Prefill (2.06s) + Decode -> 总 Dur 24.95s

    Note over Client,NPU: 【失败方案 2】普通 2-Wave + 默认 SWA mode=cap (swa_tokens=85,120) -> 队列死锁!
    Client->>NPU: 1.10s 触发 Wave 1，剩余请求紧随到达
    Note over NPU: SWA 85K 池恰好卡满 -> 每 DP 有 2 条请求被锁在队列干等 18 秒!

    Note over Client,NPU: 【最终方案】--swa-full-tokens-ratio 0.7 (114,688) + COALESCE=1850 / QUIET=350 / PD=4 -> 18,805.7 tok/s 达标!
    Client->>NPU: 0.00s ~ 1.85s 到达前 20 req/DP
    par 关键重叠窗口 (白赚约 0.8s 吞吐)
        NPU->>NPU: 1.85s 立即启动 Wave 1 Prefill (20 req/DP) + 4 步高速 bs=20 Decode
    and
        Client->>NPU: 1.85s ~ 2.65s 客户端并发发送尾波 8 req/DP
    end
    NPU->>NPU: SWA=0.7 零排队无缝合入 Wave 2 (8 req/DP) -> 满载 bs=28 Decode
    NPU->>Client: 总 Dur 压缩至 24.39s，Mean TPOT 精准稳在 19.9 ms -> 18,805.7 tok/s!
```

- **发现与手段（100% 纯脚本配置）**：
  1. **`TOK_WORKERS` 对照实验证伪服务端瓶颈**：`TOK_WORKERS=128` 与 `32` 的到达跨度完全一致（`2.66 s`），坐实 `2.65 s` 为 `ais_bench` 发送 448×16K JSON 的客户端固有耗时，单波必然浪费 2.65 s 空等；
  2. **解锁 SWA 隐蔽死锁**：显式加 `--swa-full-tokens-ratio 0.7`（`swa_tokens` 从 `85,120 → 114,688`），彻底消灭两波交错时 2 req/DP 被卡死 18 s 的排队黑洞；
  3. **黄金 `20 + 8` 两波参数**：`SGL_IDLE_COALESCE_MS=1850`, `SGL_IDLE_COALESCE_QUIET_MS=350`, `PD_INTERVAL=4`, `SGLANG_NPU_USE_SCATTER_PA_KV_CACHE=1`，既避开 `14+14` 近似平局长尾，又利用头尾低 `bs` 步把 Mean TPOT 压进 `19.9 ms`。
- **结果**：
  - **16K/1K 非稳态 (`C=448, N=448`)**：连续 3 次 100% 确定性收敛 `#new-seq: 20 + 8`，实测 **`18,735.8 / 18,782.9 / 18,805.7 tok/s`**，全部超 `18,700` 目标且 Mean TPOT **`19.9 ms < 20.0 ms`**；
  - **16K/1K 稳态 (`C=448, N=1536`，同服务)**：**`22,671.6 tok/s`（`2,834.0/卡` @ `Mean TPOT 19.3 ms`）**，超 `19,670` 目标 **`+3,001.6 tok/s`**！

---

## 三、图解避坑决策树（8 项实测排雷清单，防后续返工）

```mermaid
flowchart TD
    classDef ok fill:#e6f4ea,stroke:#1e8e3e,color:#134e2a
    classDef no fill:#fdecea,stroke:#d93025,color:#7f1d1d
    classDef q fill:#e8f0fe,stroke:#1a73e8,color:#174ea6

    Root["A3 + CANN 9.2 B066 调优决策检查点"]:::q

    Root --> Q1{"1. Engram 放 GPU 还是 CPU?"}:::q
    Q1 -- "GPU (即使 16K)" --> N1["禁止: +11GB/Die 致图后仅剩 1.93GB，预热直接 OOM"]:::no
    Q1 -- "CPU Offload (#1526)" --> Y1["推荐: 释放 12GB HBM，16卡并发读仅 0.28ms/轮"]:::ok

    Root --> Q2{"2. 尝试开启的新开关/特性?"}:::q
    Q2 -- "PAGE8_INDEXER=1 (#1589)" --> N2["禁止: B066 缺 aclnnLightningIndexerV2Page8 符号"]:::no
    Q2 -- "TASK_QUEUE_ENABLE=2" --> N3["禁止: NPUGraph 抓图直接报错不支持"]:::no
    Q2 -- "A3 开 MetadataGlueGraph" --> N4["禁止: 冻结 AICPU tiling，accept_len 暴跌至 1.0"]:::no

    Root --> Q3{"3. 算子与并发激进调整?"}:::q
    Q3 -- "4A kv_norm+RoPE 融合" --> N5["回退: 1 ULP BF16 舍入使 accept_len 7.54->6.15"]:::no
    Q3 -- "小矩阵 wq_a/wkv/gate 转 NZ" --> N6["回退: 微基准 0.98x 负收益，仅 wo_b/lm_head 转 NZ"]:::no
    Q3 -- "DISPATCH_TOKENS=256 (c=480/512)" --> N7["超线: TPOT 飙至 21~22ms，锁定 cap=224 (c=448)"]:::no
    Q3 -- "PD_MIN_BS=18" --> N8["禁止: 首波连续 15 次 prefill 打崩草稿接受率"]:::no
```

---

## 四、最终配置对照与一键复现

### 4.1 16K vs 64K 服务脚本核心参数差异

| 关键配置项 | `serve_dsv4_pure_d_16k.sh` | `serve_dsv4_pure_d_64k.sh` | 设计意图 |
| :--- | :---: | :---: | :--- |
| `--context-length` / `--max-total-tokens` | `20480` / `163840` | `69632` / `196608` | 贴合上下文长度并留足 KV 池 |
| `--swa-full-tokens-ratio` | **`0.7`** (`114,688`) | 默认 | 16K 消除两波 18 s 队列卡死 |
| `SGLANG_NPU_DSV41_PAGED_INDEXER` | **`0`**（原生） | **`1`**（阈值 `24576`） | 16K 省 9.3 ms；64K 避开 82.9 ms 悬崖 |
| `SGL_IDLE_COALESCE_MS` / `QUIET_MS` | **`1850` / `350`** | `1100` / `250` | 16K 确定性锁定 `20+8` 两波重叠 |
| `--prefill-decode-interval` | **`4`** | `8` | 16K `PD=4` 兼顾吞吐与 `<20 ms` TPOT |
| `SGLANG_NPU_USE_SCATTER_PA_KV_CACHE` | **`1`** | `0` | 加速 16K 两波高频 KV 写入 |
| `--engram-config` | `{"placement":"cpu","replication":"per_node"}` | `{"placement":"cpu","replication":"per_node"}` | 统一 CPU 卸载，释放 12 GB HBM/Die |
| `req_*.sh` 固化默认参数（非稳态 / 稳态） | `448/448` \| `448/1536` | `416/416` \| `384/1536` | 内嵌数据集生成+预热，无参一键运行 |

### 4.2 归档与一键复现

完整脚本、服务端日志与原生 `ais_bench` 打屏日志/报表已在两台内网机器镜像归档（节点地址与账号路径已脱敏），代码位于 [PR #1592](https://github.com/Ascend/sglang/pull/1592) `f7e3b1a191`。目录结构如下（`$ARCH` 为归档根目录）：

```bash
# 16K 场景（16K 非稳态 & 稳态共用同一服务）
bash $ARCH/16k/serve_dsv4_pure_d_16k.sh
bash $ARCH/16k/req_16k_1k_nonsteady.sh   # 18,805.7 tok/s @ 19.9 ms
bash $ARCH/16k/req_16k_1k_steady.sh      # 22,671.6 tok/s @ 19.3 ms

# 64K 场景（64K 非稳态 & 稳态共用同一服务）
bash $ARCH/64k/serve_dsv4_pure_d_64k.sh
bash $ARCH/64k/req_64k_1k_nonsteady.sh   # 16,827.0 tok/s @ 19.8 ms
bash $ARCH/64k/req_64k_1k_steady.sh      # 24,017.0 tok/s @ 19.4 ms
```

---

*本文为内部调优实战复盘的公开整理版：文中的内网 IP、主机账号与归档路径均已脱敏。所有吞吐数据与结论保持原文实测值。*
