---
title: "sglang & vllm-ascend PR 日报 2026-12-19"
date: 2026-12-19 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-18 08:00 → 2026-12-19 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 282 | 119 | 27 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 203 | 95 | 16 |

- **sglang 侧**：NPU DSA 双特性合入——**indexer Q/K 预处理与 early TP query sharding 融合**、**DSv4.1 vision tower VLM 内存预留**（B300 4×空闲从 0.76–2.52 GiB 升至 6+ GiB）；deepseek_ocr SAM 注意力融合与多颗积压 PR 清仓；🆕 DeepSeek-V4.1 登陆 **XPU**；环境周报：kernel import 修复当日回退、XPU graph 完整支持回退后维持。
- **vllm-ascend 侧**：**QFA flashinfer 导入修复一日三折**（合入→回退→re-apply 排队）；FlashInfer Ascend **一天从 0.1.0b2 升到 0.1.0b3**；DSv4.1 多份部署文档合入（950DT Prefill EPLB 启用、1214 checkpoint 一度切回 1017）；v0.34.0/0.35.0rc 双线推进。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（9）

**[#57840](https://github.com/sgl-project/sglang/pull/57840) [NPU] dsa：indexer Q/K 预处理与 early TP query sharding 融合**　`✅`　`@tzh-xs`

原先每层跑 `split→RoPE→cat→Hadamard→dynamic_quant` 多算子链且 query 切片过晚；融合后消除结构瓶颈（依赖 sgl-kernel-npu#1197）。12-16 新提，今日合入。

**[#58561](https://github.com/sgl-project/sglang/pull/58561) server-args：为 DeepSeek-V4.1 vision tower 预留 VLM 内存**　`✅`　`@mickqian`

DSv4.1 服务图像时默认 `--mem-fraction-static` 下 GPU 余量几乎为零；现与其他 VLM 一致固定预留 8 GiB。4×B300 上 computer-use 负载的最低空闲显存从 0.76–2.52 GiB 升至 6+ GiB。

**[#56176](https://github.com/sgl-project/sglang/pull/56176) [NVIDIA] deepseek_ocr：融合 SAM global-block 相对位置注意力**　`✅`　`@ychu824`

DeepSeek-OCR 系（含 DeepSeek-OCR-2、Unlimited-OCR、Unlimited-SVG）的 SAM ViT-B 四个 global block 相对位置偏置分解 + masked SDPA 融合为单 kernel。12-11 新提，多日后合入。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56831](https://github.com/sgl-project/sglang/pull/56831) | @0x412e42 | processor：DSv4/4.1 forced tool calls 与 strict tools 降到 xgrammar `deepseek_v4(_1)` model tags（12-11 新提，多日后合入） |
| [#56529](https://github.com/sgl-project/sglang/pull/56529) | @phphlio1 | deepseek-v4.1：eager SWA tails 重算 MoE shard 数（padded 宽度残留计数会把 2 个有效行当 padding，12-11 新提今日合入） |
| [#56663](https://github.com/sgl-project/sglang/pull/56663) | @bingxche | [AMD] aiter：DSv4 TP4 shared-expert down_proj（M=177..192）改用接受列主序 x_scale 的 CK kernel（12-11 新提今日合入） |
| [#59173](https://github.com/sgl-project/sglang/pull/59173) | @bingxche | [AMD] dsa：prefill filter 的 head sum 按已安装 FlyDSL 方式舍入（AITER pin 620fdaac5 后 8 个 bitwise 用例失败） |
| [#59167](https://github.com/sgl-project/sglang/pull/59167) | @bingxche | [AMD] dsv4：FlyDSL 0.5.5 下 decode 的 AGPR 预算保持受限 |
| [#58925](https://github.com/sgl-project/sglang/pull/58925) | @lihaoming45 | [Doc][NPU] Flash-1214 的 Ascend Docker 部署文档（A3 与 950PR/DT 分页） |

### A2 · DeepSeek 相关 · 新提出（22）

**🆕 [#59425](https://github.com/sgl-project/sglang/pull/59425) [XPU] deepseek-v4.1：启用 DeepSeek-V4.1 XPU 服务**　`🆕`　`@cyxlily`

**🚧 [#59474](https://github.com/sgl-project/sglang/pull/59474) [NVIDIA] dsv41：Rubin 上可选 target dense MXFP4**　`🚧`　`@ekrim`

**🆕 [#59428](https://github.com/sgl-project/sglang/pull/59428) speculative：多流 HC 原生 MTP prefill 捕获（Qwen4Exp & DeepSeek-V4）**　`🆕`　`@jiapingW`

**🆕 [#59401](https://github.com/sgl-project/sglang/pull/59401) dense-dwdp：block-FP8 投影、通用家族注册表与 DeepSeek MLA/shared experts**　`🆕`　`@007Taylor`

#### AMD gfx942 DeepSeek fused block-scale GEMM 系列（@kevinwang-gfx9）

| PR | 要点 |
| --- | --- |
| [#59405](https://github.com/sgl-project/sglang/pull/59405) | DeepSeek-R1 decode RMSNorm + fp8 quant 融合 kernel（1.28–2.02×，bit-identical） |
| [#59413](https://github.com/sgl-project/sglang/pull/59413) | DeepSeek-R1 投影 M 65-256 提速（gfx942 fused block-scale GEMM） |
| [#59252](https://github.com/sgl-project/sglang/pull/59252) | DeepSeek-R1 投影扩展到 M ≤ 256 |
| [#59221](https://github.com/sgl-project/sglang/pull/59221) | R1 投影的融合 preshuffled block-scale GEMM |

#### 修复与 EPLB

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59493](https://github.com/sgl-project/sglang/pull/59493) | @Jiminator | deepseek-v4：RoPE 表预留投机 decode-ahead headroom |
| [#59490](https://github.com/sgl-project/sglang/pull/59490) | @carterfleet | deepseek_v4：修 presharded 加载的 Engram peer/group shards、RoPE meta cache 与 post-load 初始化 |
| [#59434](https://github.com/sgl-project/sglang/pull/59434) / [#59404](https://github.com/sgl-project/sglang/pull/59404) | @ashishdhillon / @NingLee | dsa：kpool_fp8_index online softmax 的 -inf 防护（cherry-pick 与独立修复两份，注意收敛） |
| [#59321](https://github.com/sgl-project/sglang/pull/59321) | @dharaghodasara | MLA：AITER eager 执行与 graph capture 使用当前 FP8 KV scales |
| 🚧 [#59318](https://github.com/sgl-project/sglang/pull/59318) | @dharaghodasara | 权重重载后刷新 AITER MLA FP8 KV scale |
| [#59337](https://github.com/sgl-project/sglang/pull/59337) | @xuebwang | EPLB：融合 expert-count kernel + 延迟归一 Cholesky 削减 LPLB 求解开销 |
| 🚧 [#59330](https://github.com/sgl-project/sglang/pull/59330) | @yz-wqf | 协方差感知 EPLB（prefill+decode，CUDA graph replay） |
| [#59398](https://github.com/sgl-project/sglang/pull/59398) | @007Taylor | eplb：locality-preserving 放置匹配、逐层迟滞与 EWMA 平滑 |
| 🚧 [#59424](https://github.com/sgl-project/sglang/pull/59424) | @akaashrp | moe：DP attention 下允许 DSpark 搭配 FlashInfer MegaMoE |

### B1 · 公共模块 · 已合入（精选）

**路由（@ShangmingCai 连发）**

| PR | 要点 |
| --- | --- |
| [#59488](https://github.com/sgl-project/sglang/pull/59488) | sgl-router：消费 per-rank 具体 KV-event endpoints 做多节点 DP 发现 |
| [#59484](https://github.com/sgl-project/sglang/pull/59484) | PD decode worker 跳过 BlockSizeOracle 与 KV 订阅 |
| [#59483](https://github.com/sgl-project/sglang/pull/59483) | cache-affinity 命中阈值应用到 DP-rank prefix pinning |
| [#59363](https://github.com/sgl-project/sglang/pull/59363) | 拒绝可证明会使某 pool 饥饿的 PD selector |
| [#57703](https://github.com/sgl-project/sglang/pull/57703) | 去重等价的 Kubernetes PD selector |
| [#59195](https://github.com/sgl-project/sglang/pull/59195) | --affinity-load-factor 默认提到 4 并补调参文档（昨日新提今日合入） |

**PD / Mooncake / 内存**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59392](https://github.com/sgl-project/sglang/pull/59392) | @ch-wan | disaggregation：统一 PD decode 预分配预算（重构） |
| [#49445](https://github.com/sgl-project/sglang/pull/49445) | @qidaye | retract rebootstrap 固定到接收方绑定的 prefill DP rank / connect 阶段限时 |
| [#58966](https://github.com/sgl-project/sglang/pull/58966) / [#58949](https://github.com/sgl-project/sglang/pull/58949) | @metamergebot | pd：最后一次 KV send 的 host index copies 先于 forward 排队 / 上报 decode 已预留 KV 的 bootstrap 请求（均 12-15 新提今日合入） |
| [#58299](https://github.com/sgl-project/sglang/pull/58299) | @shyeh25 | mooncake：TP-up 的 SWA/draft-ring head slices 在 GPU 聚合（12-11 新提今日合入） |
| [#58896](https://github.com/sgl-project/sglang/pull/58896) / [#58889](https://github.com/sgl-project/sglang/pull/58889) / [#59233](https://github.com/sgl-project/sglang/pull/59233) | @metamergebot | mem_cache：retracted 请求 unified KV 免 host sync 备份恢复 / 网络传输持有行的 unified-memory ends 设备端打包 / 只 fence stream reader 持有的页 |
| [#54256](https://github.com/sgl-project/sglang/pull/54256) | @xenshinu | cuda-graph：**持久化 breakable prefill graphs**（启动提速系列落地） |
| [#58887](https://github.com/sgl-project/sglang/pull/58887) / [#58880](https://github.com/sgl-project/sglang/pull/58880) / [#58878](https://github.com/sgl-project/sglang/pull/58878) | @metamergebot | rust-server：多模态输入免 /generate 处理 / 异步多模态 offload / radix-tree 公共 Rust API（均 12-15 新提今日合入） |
| [#57978](https://github.com/sgl-project/sglang/pull/57978) | @Shunkangz | WeightCache：快照选择、加载校验与发布跨 rank 协调（highest-priority，12-15 新提今日合入） |
| [#59491](https://github.com/sgl-project/sglang/pull/59491) | @metamergebot | logprob：token-id 索引经 pinned memory 暂存 |
| [#59170](https://github.com/sgl-project/sglang/pull/59170) | @metamergebot | model-runner：共享 graph-pool 内存用 off-stream reader events 围栏 |
| [#58862](https://github.com/sgl-project/sglang/pull/58862) | @jybsuper | [NVIDIA] mHC：防 Hopper BF16x3 投影的共享内存竞态 |
| [#58876](https://github.com/sgl-project/sglang/pull/58876) | @metamergebot | dp-attention：idle rank 的 dummy extend 改在设备端填充 |
| [#59068](https://github.com/sgl-project/sglang/pull/59068) | @metamergebot | scheduler：请求准入后才计 LoRA 为 running；parked storage hits 按 bootstrap 状态分类 |
| [#58884](https://github.com/sgl-project/sglang/pull/58884) | @metamergebot | spec：无 draft 提议的 decode 轮不计入验收统计（12-15 新提今日合入） |
| [#58961](https://github.com/sgl-project/sglang/pull/58961) | @metamergebot | multimodal：>2 MiB 时并行 BLAKE3 摘要限 4 线程 |

### B2 · 公共模块 · 新提出（精选）

**内核 / 性能**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59476](https://github.com/sgl-project/sglang/pull/59476) | @JustinTong0323 | kernels：Blackwell CuTe-DSL MXFP4 MoE、SM12x b12x MXFP8 linear、NVLS wide-residual push（大合集） |
| 🆕 [#59326](https://github.com/sgl-project/sglang/pull/59326) | @thomaszhang2661 | [NVIDIA] attention：Hopper（SM90）以分页 NVFP4 decode kernel 服务 --kv-cache-dtype nvfp4 |
| 🆕 [#59457](https://github.com/sgl-project/sglang/pull/59457) | @thomaszhang2661 | [NVIDIA] attention：SM90 nvfp4 的 static K mean（--kv-cache-k-mean-path） |
| [#59262](https://github.com/sgl-project/sglang/pull/59262) | @tbzhang | 融合 HC combine 与 per-branch RMSNorm |
| [#59489](https://github.com/sgl-project/sglang/pull/59489) | @zhengshuomm | rmsnorm：16B 调度调优并在 SM89/SM90 启用 JIT RMSNorm |
| [#59398](https://github.com/sgl-project/sglang/pull/59398) 等见 A2 | — | EPLB 系列同日多连 |

**调度 / 服务 / 投机**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59470](https://github.com/sgl-project/sglang/pull/59470) | @bojiang-li | scheduler：上报 shortest prefill 队列的最长等待 |
| 🆕 [#59222](https://github.com/sgl-project/sglang/pull/59222) | @weikaih04 | speculative：EAGLE/EAGLE3/NEXTN 支持 return_sampling_mask |
| 🚧 [#59507](https://github.com/sgl-project/sglang/pull/59507) | @metamergebot | disaggregation：prefill overlap loop 增加时间延迟批的重试钩子（重构） |
| 🆕 [#59239](https://github.com/sgl-project/sglang/pull/59239) | @galletas1712 | disaggregation：NIXL 启动延迟到 checkpoint restore 之后 |
| [#59512](https://github.com/sgl-project/sglang/pull/59512) | @littlemex | model-runner：post-capture KV sizing 计入 sampler 实测 headroom |

**多模态 / 协议 / 其他**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59236](https://github.com/sgl-project/sglang/pull/59236) | @shang988 | entrypoints：Messages/Responses 支持内联 MP4 与视频 token 计数 |
| 🆕 [#59213](https://github.com/sgl-project/sglang/pull/59213) | @mickqian | rust-server：多模态 metadata 类型从单一 schema 同时生成 Rust 与 Python |
| 🆕 [#59207](https://github.com/sgl-project/sglang/pull/59207) | @shimib | sgl-router：lowered OpenAI 请求经 gRPC Generate 流式发送 |
| [#59414](https://github.com/sgl-project/sglang/pull/59414) | @CrazyHZM | sampling：字节级 tokenizer 的简单无界停止正则增量检查 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#59465](https://github.com/sgl-project/sglang/pull/59465) / [#59290](https://github.com/sgl-project/sglang/pull/59290) / [#59396](https://github.com/sgl-project/sglang/pull/59396) / [#59277](https://github.com/sgl-project/sglang/pull/59277) | Mistral 5 | Day-0 支持（Nano 95B/7B、Flash 422B/24B）/ NemoChonk 服务 / MI355X Flash 启用 / params.json·score-space routing·MXFP8·MXFP4 加载 |
| [#59462](https://github.com/sgl-project/sglang/pull/59462) | Mistral 5 ✅ | Nano 与 Flash 部署 cookbook |
| [#58158](https://github.com/sgl-project/sglang/pull/58158) / [#57731](https://github.com/sgl-project/sglang/pull/57731) | ergo ✅ | SM90 MXFP4 Marlin W4A16 + DP attention all-reduce EP / SM107 persistent experts + split-K GEMM 表 |
| [#59469](https://github.com/sgl-project/sglang/pull/59469) / [#59459](https://github.com/sgl-project/sglang/pull/59459) | muse-spark | post-layer-61 prefill tail 优化 / prefill 融合 QK-norm+RoPE+KV store |
| [#55236](https://github.com/sgl-project/sglang/pull/55236) | minimax ✅ | SM90 FP8-KV 稀疏 prefill attention 与 dense 路径 |
| [#59163](https://github.com/sgl-project/sglang/pull/59163) / [#59162](https://github.com/sgl-project/sglang/pull/59162) | Step5 ✅ | 稀疏注意力支持 fp8_e4m3 KV cache / Vision Encoder 支持 |
| [#55220](https://github.com/sgl-project/sglang/pull/55220) / [#56429](https://github.com/sgl-project/sglang/pull/56429) | qwen4 ✅ | Qwen4 checkpoint 服务于 Qwen4-Exp 模型 / [sglang-miles] 暴露 LoRA modules 与 hidden dims |
| [#57386](https://github.com/sgl-project/sglang/pull/57386) | web search ✅ | /v1/chat/completions 启用原生 web_search 与 web_fetch（12-14 新提今日合入） |
| [#58105](https://github.com/sgl-project/sglang/pull/58105) | nemotron_shortcut ✅ | breakable prefill CUDA graph 支持；🆕 [#59418](https://github.com/sgl-project/sglang/pull/59418) 另增 Triton GDP 后端（SM80/89/120 + ROCm） |
| [#51878](https://github.com/sgl-project/sglang/pull/51878) / [#51471](https://github.com/sgl-project/sglang/pull/51471) | NPU/paged-experts | Ascend eager Paged Experts 支持 / 缺失专家拷贝融合进 Triton·Marlin MoE kernels |
| [#59248](https://github.com/sgl-project/sglang/pull/59248) / [#59124](https://github.com/sgl-project/sglang/pull/59124) ⚠️ | kernel import | layernorm register_kernel import 修复当日回退（导出符号问题待解） |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（9）

**[#26410](https://github.com/vllm-project/vllm-ascend/pull/26410) v0.34.0：BF16 直接重载保留 DeepSeek-V4 wo_a storage**　`✅`　`@Davida1999`

DSv4 加载 2D checkpoint 权重重排为分组 3D 张量推理，直接重载时地址保持路径在 v0.35.0 起效。⚠️ **订正**：本 PR 于 12-16 新提出，昨日日报误列入已合入，实际于今日合入。

**[#26966](https://github.com/vllm-project/vllm-ascend/pull/26966) MRV2（v0.35.0）：KV consumers 上 lockstep DSpark MoE drafting 免每步 DP all-reduce**　`✅`　`@GDzhu01`（当日提出当日合入）

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25966](https://github.com/vllm-project/vllm-ascend/pull/25966) | @shiyuan680 | CI：DSv4.1 weight-transfer layout 改读已同步 checkpoint（12-16 新提今日合入） |
| [#26643](https://github.com/vllm-project/vllm-ascend/pull/26643) | @ZYY76 | 950DT EP 设置与 CPU 绑定修正（main 分支，v0.34.0 版昨日已合入） |

DS 文档批（合入）：950DT DP8 启用 Prefill EPLB（[#26797](https://github.com/vllm-project/vllm-ascend/pull/26797)）、950DT Prefill EPLB 对齐并精简指南（[#26803](https://github.com/vllm-project/vllm-ascend/pull/26803)）、recipe 950DT DP8 同步（[#26464](https://github.com/vllm-project/vllm-ascend/pull/26464)）、⚠️ v0.34.0 **恢复 1017 checkpoints**（[#26996](https://github.com/vllm-project/vllm-ascend/pull/26996)，回退昨日切 1214 的更新，A2/A3 恢复 W4A8 1017、950DT 恢复官方 MXFP 1017）。

### A2 · DeepSeek 相关 · 新提出（9）

**🚧 [#26944](https://github.com/vllm-project/vllm-ascend/pull/26944) (v0.27.1rc)：修 DSpark V2 graph capture 与 SWA index replay**　`🚧`　`@Wwwtrrr`

**🆕 [#26990](https://github.com/vllm-project/vllm-ascend/pull/26990) SpecDecode：校准 DSpark verification 成本并为 DSv4.1 选择公共 DP graphs**　`🆕`　`@PHOEBEMOON0802`

**🚧 [#26912](https://github.com/vllm-project/vllm-ascend/pull/26912) Spec Decode：MTP 保留的 SWA history 经 MooncakeConnectorV1 传输**　`🚧`　`@drslark`

**🆕 [#26980](https://github.com/vllm-project/vllm-ascend/pull/26980) v0.30.0：保留 DeepSeek V4 预展开图像 prompts**　`🆕`　`@ke-working`

**🆕 [#26945](https://github.com/vllm-project/vllm-ascend/pull/26945) DeepSeek V4：Hash-MoE 后续 pipeline stage 保留 token IDs**　`🆕`　`@Xuyzhen`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#27060](https://github.com/vllm-project/vllm-ascend/pull/27060) / [#27059](https://github.com/vllm-project/vllm-ascend/pull/27059) | @pgzddxx | 950DT DeepInfer presets for Flash-1214（recipe + 指南） |
| 🚧 [#26951](https://github.com/vllm-project/vllm-ascend/pull/26951) | @shiyuan680 | [Test] DSv4-Flash DSpark BF16 A5/A3 精度与性能用例 |

### B1 · 公共模块 · 已合入（精选）

**环境往返：QFA flashinfer 导入一日三折**

⚠️ 昨日合入的「platform bootstrap 期导入 flashinfer 找到 QFA 算子」（#26695/#26742）今日被回退（[#27006](https://github.com/vllm-project/vllm-ascend/pull/27006)/[#27007](https://github.com/vllm-project/vllm-ascend/pull/27007)），随后 re-apply PR 已排队（[#27065](https://github.com/vllm-project/vllm-ascend/pull/27065)/[#27066](https://github.com/vllm-project/vllm-ascend/pull/27066)，见 B2）。同时 **FlashInfer Ascend 一天连跳两个版本**：0.1.0b2（[#26766](https://github.com/vllm-project/vllm-ascend/pull/26766)）→ **0.1.0b3**（[#27004](https://github.com/vllm-project/vllm-ascend/pull/27004)/[#27005](https://github.com/vllm-project/vllm-ascend/pull/27005)）。

| PR | 作者 | 要点 |
| --- | --- | --- |
| **[#25654](https://github.com/vllm-project/vllm-ascend/pull/25654)** | @faceItCalmly | **Breakable ACLGraph 3/N：GLM-5.3-Flash 迁离 torch.compile** |
| [#26399](https://github.com/vllm-project/vllm-ascend/pull/26399) | @Angazenn | 原生 KVCacheGroup 迁移 1A：清理 kv_cache_compat 死代码（重构） |
| [#26776](https://github.com/vllm-project/vllm-ascend/pull/26776) | @recky-c | write_paged_cache dispatch 从 DeviceOperator 移到 SFA backend（重构） |
| [#26774](https://github.com/vllm-project/vllm-ascend/pull/26774) / [#26549](https://github.com/vllm-project/vllm-ascend/pull/26549) | @lijiahang226 / @xiaohaifeng1999 | 移除未使用的 GLM Triton KPool 路径 / 移除过时 DP supervisor PCP patch（重构） |
| [#26227](https://github.com/vllm-project/vllm-ascend/pull/26227) | @tomleeai | Mooncake：layerwise GQA Push 支持 PCP 轴 DCP（12-16 新提今日合入） |
| [#26451](https://github.com/vllm-project/vllm-ascend/pull/26451) | @caozuoba | EPLB：无限预算 STAIR 候选放置批处理 |
| [#25880](https://github.com/vllm-project/vllm-ascend/pull/25880) | @izowie | CANN MegaMoe 活跃时保持 GEMM+ReduceScatter 融合关闭 |
| [#26698](https://github.com/vllm-project/vllm-ascend/pull/26698) | @wei-yubo | AscendStore：存在检查失败后跳过 saves（昨日新提今日合入） |
| [#26679](https://github.com/vllm-project/vllm-ascend/pull/26679) | @wei-yubo | LoRA：EP 下拒绝非线性 expert placement |
| [#27058](https://github.com/vllm-project/vllm-ascend/pull/27058) / [#26807](https://github.com/vllm-project/vllm-ascend/pull/26807) / [#26790](https://github.com/vllm-project/vllm-ascend/pull/26790) | @tangdafu / @Notics-L | memfabric/memcache 1.5.0.dev20261218 / CANN 9.2.5 + SWR / CANN 9.3.0 bump |

### B2 · 公共模块 · 新提出（精选）

**SpecDecode / 融合 kernel 系列**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27090](https://github.com/vllm-project/vllm-ascend/pull/27090) | @voidAlex | SpecDecode：Ascend 上 greedy target-argmax verification 快路径 |
| 🆕 [#26999](https://github.com/vllm-project/vllm-ascend/pull/26999) | @recky-c | SpecDecode：HierarchicalLMHead 稀疏打分配融合 Triton-Ascend kernel |
| 🆕 [#26961](https://github.com/vllm-project/vllm-ascend/pull/26961) | @pbhfcycssjlmm | SpecDecode：DFlash2 grouped conv 的零 gather Ascend Triton kernel |
| 🆕 [#26964](https://github.com/vllm-project/vllm-ascend/pull/26964) | @pbhfcycssjlmm | AscendQwen4ExpMTP 支持 local argmax reduction（get_top_tokens） |
| 🚧 [#26892](https://github.com/vllm-project/vllm-ascend/pull/26892) | @drslark | 原型：MRV2 draft early-exit predicate |
| 🚧 [#26930](https://github.com/vllm-project/vllm-ascend/pull/26930) | @drslark | MRV2：Ascend 采样与验证共享融合 temperature+top-p 过滤 |
| [#26939](https://github.com/vllm-project/vllm-ascend/pull/26939) / [#27026](https://github.com/vllm-project/vllm-ascend/pull/27026) | @mamashengde | 恢复 QuaRot checkpoints 的 Qwen3.5 MTP scaling（main + v0.34.0） |

**Qwen4 / Qwen3.5 / GLM / 大编译**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#27093](https://github.com/vllm-project/vllm-ascend/pull/27093) | @qjgggsse | Qwen4Exp：QSA、MRoPE、GBSA prep 与 HC combine_final 的持久 2D-tiled Triton kernels |
| 🚧 [#26956](https://github.com/vllm-project/vllm-ascend/pull/26956) | @yeyunu | Qwen3.8-Flash：QSA prefill、GBSA 与 HC 跨批不变 |
| [#26924](https://github.com/vllm-project/vllm-ascend/pull/26924) / [#26923](https://github.com/vllm-project/vllm-ascend/pull/26923) | @voidAlex | Qwen4Exp：QSA RoPE cache gather 单 Triton launch / pure-spec PLE decode metadata 融合 |
| 🆕 [#27083](https://github.com/vllm-project/vllm-ascend/pull/27083) / [#27055](https://github.com/vllm-project/vllm-ascend/pull/27055) | @gaoyuan777 / @caoyizhong | GLM-5.3-Flash：新增 FlashInfer KDA prefill 后端 / flashinfer-ascend glm.flash_kda 算子（A3） |
| [#26934](https://github.com/vllm-project/vllm-ascend/pull/26934) | @dogeByte | GLM：A3 融合 KDA 投影与 PCP token 重排 |
| 🆕 [#26983](https://github.com/vllm-project/vllm-ascend/pull/26983) | @Hanya001 | **支持 Inductor 后端的全图编译** |
| 🚧 [#26987](https://github.com/vllm-project/vllm-ascend/pull/26987) | @iKeybot-code | GDN：复用 mixed-batch indices、head-first QKV 视图与原生 prefill workspaces |

**HiSparse / KV Pool / 新模型 / overlay**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27104](https://github.com/vllm-project/vllm-ascend/pull/27104) / [#27103](https://github.com/vllm-project/vllm-ascend/pull/27103) | @Lethobenthos20 | HiSparse：启用 decode pipeline parallelism / 支持 multi-head TP1 PD 传输 |
| [#27003](https://github.com/vllm-project/vllm-ascend/pull/27003) / [#27000](https://github.com/vllm-project/vllm-ascend/pull/27000) | @hoyoho / @liser0019 | HiSparse：A5 residency resolver 泛化到 14336 hot slots / 950 decode KV cache 管理优化 |
| [#27064](https://github.com/vllm-project/vllm-ascend/pull/27064) | @cocobronie2333-dot | KV Pool：layerwise scheduler 读改用 leased MemCache GVA |
| [#26919](https://github.com/vllm-project/vllm-ascend/pull/26919) / [#26922](https://github.com/vllm-project/vllm-ascend/pull/26922) | @bowgneo | KV Pool：跨 prefill chunk 免重复 Mooncake 前缀读（main + v0.34.0） |
| 🆕 [#27089](https://github.com/vllm-project/vllm-ascend/pull/27089) | @do420 | Mistral 5 Nano：稀疏 MQA 与 1M 上下文（2/N） |
| 🆕 [#26926](https://github.com/vllm-project/vllm-ascend/pull/26926) / [#27109](https://github.com/vllm-project/vllm-ascend/pull/27109) / [#27051](https://github.com/vllm-project/vllm-ascend/pull/27051) | @jinersu-06 | 新增 Qwen3.5-122B-A10B / Qwen3.5-397B-A17B / Qwen3.6-35B-A3B 的 Ascend overlay |
| 🆕 [#26890](https://github.com/vllm-project/vllm-ascend/pull/26890) | @yinxiaoyun-tech | Profiler：启动期 opt-in ACLGraph capture profiling |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#26571](https://github.com/vllm-project/vllm-ascend/pull/26571) | MiniMax ✅ | Indexer CP candidate packing 与 TopK merge 融合 |
| [#27101](https://github.com/vllm-project/vllm-ascend/pull/27101) / 🚧 [#27100](https://github.com/vllm-project/vllm-ascend/pull/27100) | MiniMax | A3 TP4 prefill 用转置 INT8 MMRS |
| [#26885](https://github.com/vllm-project/vllm-ascend/pull/26885) / [#26886](https://github.com/vllm-project/vllm-ascend/pull/26886) | Kimi ✅ | ReplaySSM 保留 FP32 KDA verify records（main + v0.34.0） |
| [#26967](https://github.com/vllm-project/vllm-ascend/pull/26967) 🚧 | Kimi | 950 支持 FP32/BF16 KDA Verify records 与 head pair 交错（v0.34.0 cherry-pick） |
| [#27079](https://github.com/vllm-project/vllm-ascend/pull/27079) | HY4 | A5 批处理 C8 IndexPool 并跳过空 decode tile |
| [#26702](https://github.com/vllm-project/vllm-ascend/pull/26702) | Qwen4 ✅ | 修 QSA INT8 key/query 半步附近舍入 |
| [#26947](https://github.com/vllm-project/vllm-ascend/pull/26947) | MoE | token_combine 清零非活跃 MC2 combine 行 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
