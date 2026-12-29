---
title: "sglang & vllm-ascend PR 日报 2026-12-29"
date: 2026-12-29 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-28 08:00 → 2026-12-29 08:00（UTC+8，周一）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 336 | 118 | 56 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 223 | 77 | 28 |

- **sgl-project/sglang**（周一放量，新提 336）：**AMD DSv4.1 Engram 只 all-gather 本主行**（16k prompt 每层 201MB→26MB）、**Intel XPU 上 MLA 长上下文 DCP 落地**、DSv4.1 grammar gate thinking 默认两连修复合入；🚧 端：@nvpohanh 深夜 16 连「单 launch 化」系列（NextN draft 单 kernel 步、FP8 稀疏 MLA decode 融合、GLM-5 indexer q path 等）；@hnyls2002 spec worker 重构潮合入 6 连、PP 传输默认回 NCCL。
- **vllm-project/vllm-ascend**：**DSv4.1 BF16 rotated Engram 融合 gate 统一 A2/A3**、**W4A8 owner-routing（DP=EP）AllGather MoE** 合入；`enable_kv_nz` 弃用落地（NZ 内部路径全删）；GLM-5.4 target 模型合入。🚧 端：HiFloat4 indexer cache 进入 DSv4.1、@Lethobenthos20 Qwen4 BF16 8/8 系列、@freyfwt EPLB HIXL 零拷贝迁移大潮 9 连。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（15）

**[#42502](https://github.com/sgl-project/sglang/pull/42502) [AMD] deepseek-v4.1：Engram 只 all-gather 本主行**　`✅`　`@amd-pedghazi`

Engram 行表按 GPU 分片存放，此前每次查找每个 GPU 都向所有其他 GPU 发送全尺寸结果（大部分是零）——改为各 GPU 只发送自己的行（以紧凑存储形态），opt-in 默认关。16k token prompt chunk 在 4 GPU 上从每层 201 MB 降到 26 MB。

**[#54971](https://github.com/sgl-project/sglang/pull/54971) [Intel] attention：MLA 长上下文 decode context parallelism 上 XPU**　`✅`　`@AnuSajikumar6264`

MLA 的单一 latent KV 头在每个 TP rank 上复制——TP 买不到 KV 容量，MLA 恰恰最需要 DCP。XPU 上放开 dense MLA 与稀疏 DSA 的 `--dcp-size>1`，并启用 PD pack gather：dense 走逐 rank partial + base-2 LSE 合并。

**[#61633](https://github.com/sgl-project/sglang/pull/61633) PD 分离：DSA cache-layer-split KV 路由按 CP-TP 组共享门控**　`✅`　`@David-mXu`

`--enable-dsa-cache-layer-split` 的 B300 双机 nightly GSM8K 从 0.94 掉到 0.06——prefill 侧把 index cache 层拆给不同 rank 时，decode 侧的 KV 路由必须按 CP-TP 组共享关系对齐。

**[#58819](https://github.com/sgl-project/sglang/pull/58819) + [#62342](https://github.com/sgl-project/sglang/pull/62342) deepseek-v4.1：grammar gate 对齐 recipe thinking 默认 + 收尾修复**　`✅`　`@phphlio1` / `@ShangmingCai`

`SGLANG_DEFAULT_THINKING=1` 时 recipe 渲染 `<think>` 头，但调度器仍可能拿到 `require_reasoning=False` 在首个推理 token 上启动答案约束语法；后续修复补上 `thinking: null` 泄漏等三个缺口。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62104](https://github.com/sgl-project/sglang/pull/62104) ✅ | @zcnrex | GLM prefill indexer 行跨 CUDA TP 分片（≥1024 query 行启用，NVLink 聚合选中索引；昨日 🆕 卡片） |
| [#61874](https://github.com/sgl-project/sglang/pull/61874) ✅ | @JustinTong0323 | hicache：混合 Mooncake TP 布局枚举 + DSA index 页复用（昨日 🆕） |
| [#61873](https://github.com/sgl-project/sglang/pull/61873) ✅ | @JustinTong0323 | spec：DSpark MLA、KDA verify 裁剪、draft SWA window（昨日 🆕） |
| [#61019](https://github.com/sgl-project/sglang/pull/61019) ✅ | @yihao-liang | deepseek_ocr：vision 编码按本地 crop 数捕获 CUDA graph 重放 + 像素 uint8（12-25 🆕） |
| [#60069](https://github.com/sgl-project/sglang/pull/60069) ✅ | @zhaoan12-prc | [AMD] dsv4：gfx950 attention-block 快路径与 wqkv_a/o_proj 调优（12-22 🆕） |
| [#62437](https://github.com/sgl-project/sglang/pull/62437) | @arathi-hlab | [Intel] deepseek_v4：XPU 上禁用 FP8 wo_a GEMM（DeepGEMM 无 XPU 构建，8×B70 启动崩溃） |
| [#58721](https://github.com/sgl-project/sglang/pull/58721) | @weireweire | dsv41：SM103a Split-K=2 2-CTA DSMEM MXFP8 wo_a_einsum + 权重预取 PDL |
| [#55497](https://github.com/sgl-project/sglang/pull/55497) | @wutaosang | [NPU] qwen3.8-27b：CANN FlashAttention prefill 路径 + NEXTN draft prefill 去冗余同步 |
| [#52538](https://github.com/sgl-project/sglang/pull/52538) | @shiyuan680 | mem_cache：DSA compress-tail 缓冲纳入 KV memory-saver region，`release_memory_occupation` 不再泄漏映射 |
| [#55187](https://github.com/sgl-project/sglang/pull/55187) | @weireweire | dspark：5 步 Markov 与验证接受跑 NVLink 词表分片 |

### A2 · DeepSeek 相关 · 新提出（41）

**🚧 @nvpohanh 单 launch 化系列（16 连，GLM-5 / DSv4.1 / NextN decode 全链路）**

| PR | 要点 |
| --- | --- |
| 🚧 [#62505](https://github.com/sgl-project/sglang/pull/62505) | NextN draft：EAGLE topk=1 单 kernel 步边界（opt-in） |
| 🚧 [#62497](https://github.com/sgl-project/sglang/pull/62497) | dsa：trtllm 路线 FP8 稀疏 MLA decode 融合 merge + W_UV |
| 🚧 [#62549](https://github.com/sgl-project/sglang/pull/62549) | NextN draft decode 两 kernel MLA attention 前端 |
| 🚧 [#62502](https://github.com/sgl-project/sglang/pull/62502) | dsa：请求 verify 行单遍 FP8 paged MQA logits |
| 🚧 [#62503](https://github.com/sgl-project/sglang/pull/62503) / [#62494](https://github.com/sgl-project/sglang/pull/62494) | GLM-5 indexer q path 单 launch（decode/verify 行）+ MTP 图内 absorb 挪到 indexer 下 |
| 🚧 [#62501](https://github.com/sgl-project/sglang/pull/62501) | GLM-5 k-pool verify indexer 按数据边调度 |
| 🚧 [#62548](https://github.com/sgl-project/sglang/pull/62548) | DSA draft-step metadata refresh 融合，host 前导整数走 kernel 参数 |
| 🚧 [#62498](https://github.com/sgl-project/sglang/pull/62498) / [#62504](https://github.com/sgl-project/sglang/pull/62504) | NextN draft：M=1 TP8 BF16 MoE 单 launch / 融合 embed+eh_norm 与 push-plane AR |
| 🚧 [#62493](https://github.com/sgl-project/sglang/pull/62493) / [#62500](https://github.com/sgl-project/sglang/pull/62500) / [#62495](https://github.com/sgl-project/sglang/pull/62495) / [#62496](https://github.com/sgl-project/sglang/pull/62496) | serving-shape 启动预热 + GLM-5 Next mHC prewarm / GLM5 mHC 终 norm 融合 + 小复制 embedding gather / GLM-5.3-Flash TP4 BF16 warp split-K MTP verify / FlashInfer mm_bf16 low-M q_a/kv_a |
| 🚧 [#62499](https://github.com/sgl-project/sglang/pull/62499) / [#62547](https://github.com/sgl-project/sglang/pull/62547) | 小-M NVFP4 GEMM 路由 cutedsl_low_latency / autotune 侧流隔离保 cuBLAS workspace |

**🆕 [#62363](https://github.com/sgl-project/sglang/pull/62363) attention：Ling 压缩稀疏注意力（CSA）与 DSpark 验证**　`@JustinTong0323`（Ling-3.3-flash 拆分系列第 1 部分）

**🆕 [#62295](https://github.com/sgl-project/sglang/pull/62295) speculative：标定版 DFlash-2 Tree-16 投机解码**　`@stuchapin909`

**🆕 [#62400](https://github.com/sgl-project/sglang/pull/62400) [Intel] GLM-5.3-Flash：CPU 稀疏 MLA 与 paged FP8 DSA KV 反量化 kernel [7/N]**　`@mingfeima`

#### NVIDIA / AMD DSA

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62262](https://github.com/sgl-project/sglang/pull/62262) | @JustinTong0323 | dsa：图捕获期钉住跨流 indexer 张量生命周期 |
| 🆕 [#62450](https://github.com/sgl-project/sglang/pull/62450) | @yuychang | [AMD] dsa：gfx950 FP8 prefill logits 部分行块补齐 |
| 🚧 [#62348](https://github.com/sgl-project/sglang/pull/62348) | @tnguyeng | [AMD] gfx942 bf16 Triton 稀疏 decode 免 LDS 暂存 |
| 🆕 [#62551](https://github.com/sgl-project/sglang/pull/62551) | @b8zhong | dsv4：池化 padded query 缓冲、LPM 保 128 等待请求、JIT loader GC 崩溃修复 |
| 🆕 [#62419](https://github.com/sgl-project/sglang/pull/62419) / [#62410](https://github.com/sgl-project/sglang/pull/62410) | @under-stand | Dsv41CandidateGraphVariants max seq len 跨 attention-DP 同步 / decoder tail BCG 捕获保留缺失 DP gather 元数据 |
| 🆕 [#62332](https://github.com/sgl-project/sglang/pull/62332) | @whybeyoung | deepseek-v4：response_format 语法与 prompt 用同一 thinking 决策 |
| 🆕 [#62621](https://github.com/sgl-project/sglang/pull/62621) | @ShangmingCai | mem_cache：DSA request-tail provider 类型化 + index 页防护收紧 |

#### NPU / Engram

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62481](https://github.com/sgl-project/sglang/pull/62481) / [#62480](https://github.com/sgl-project/sglang/pull/62480) | @Sptbr | [NPU] dsa：CP prefill 交错 index keys 按 CP rank 序 scatter / 免冗余 token 过滤与全局 request IDs |
| 🆕 [#62362](https://github.com/sgl-project/sglang/pull/62362) | @lilDss | [NPU] dsv41：FlashMLA prefill 聚合选中的压缩 KV slots |
| 🆕 [#62270](https://github.com/sgl-project/sglang/pull/62270) | @HEX1A0A | [NPU] dsv4：使用融合 BF16 attention 算子 |
| 🚧 [#62265](https://github.com/sgl-project/sglang/pull/62265) | @AkiYangDev | [Ascend] Engram：FP8 scales 按 node-local MTE 行 offload |
| 🚧 [#62361](https://github.com/sgl-project/sglang/pull/62361) | @zooeyQAQ | Engram：all-to-all 查找扩展到 prefill CP |

#### 量化 / MoE / lora / mem_cache

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62395](https://github.com/sgl-project/sglang/pull/62395) / [#62396](https://github.com/sgl-project/sglang/pull/62396) | @zhouyiyang9508 | DeepGEMM contiguous 融合 SwiGLU+UE8M0 量化（MXFP8/clamped 激活）/ Blackwell 稠密 SwiGLU+MXFP8 量化融合 |
| 🆕 [#62607](https://github.com/sgl-project/sglang/pull/62607) | @jybsuper | lora：自动探测目标排除 DSA indexer 模块 |
| 🆕 [#62402](https://github.com/sgl-project/sglang/pull/62402) | @Muqi1029 | RunAI streamer 按 model-aware shard 选择（DSv4 MTP/DSpark 只取所需分片） |
| 🚧 [#62558](https://github.com/sgl-project/sglang/pull/62558) | @b8zhong | model-loader：移除 in-loader offline quant / expert_pack / layered / npcache |
| 🆕 [#62360](https://github.com/sgl-project/sglang/pull/62360) / [#62278](https://github.com/sgl-project/sglang/pull/62278) / [#62254](https://github.com/sgl-project/sglang/pull/62254) | @LIUYellowBlack | FP4 MLA block scales 三连：计入 KV 内存核算 / 随 DCP shard 保留 / CPU retraction 间保留 |

### B1 · 公共模块 · 已合入（精选）

**[#61202](https://github.com/sgl-project/sglang/pull/61202) sgl-router：GLM-5.4 路由 + VLM 渲染 + 多机 KV-event 支持**　`✅`　`@JustinTong0323`（12-25 🆕 highest-priority，今日合入）

**[#62281](https://github.com/sgl-project/sglang/pull/62281) pp：默认 PP 传输回 NCCL**　`✅`　`@YAMY1234`（12-27 合入的 copy-engine 方案回退为非默认；另 [#62565](https://github.com/sgl-project/sglang/pull/62565) 给 copy engine 的 flag 写入加栅栏）

**@hnyls2002 spec worker 重构潮（6 连合入）**：[#62326](https://github.com/sgl-project/sglang/pull/62326) spec worker 直接持有 draft `ModelRunner` / [#62448](https://github.com/sgl-project/sglang/pull/62448) EAGLE DraftWorker helper 摊平到 ModelRunners / [#62476](https://github.com/sgl-project/sglang/pull/62476) 抽取 EAGLE 纯函数便于直测 / [#62471](https://github.com/sgl-project/sglang/pull/62471) EAGLE 族边界情况修复 / [#62378](https://github.com/sgl-project/sglang/pull/62378) draft_worker 改名 spec_worker / [#62376](https://github.com/sgl-project/sglang/pull/62376) draft 模型改写移入 draft_model_config registry

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62264](https://github.com/sgl-project/sglang/pull/62264) / [#62261](https://github.com/sgl-project/sglang/pull/62261) / [#62147](https://github.com/sgl-project/sglang/pull/62147) | @hnyls2002 | KV 启动阶段简化 + 两阶段 retraction / 移除 UOCR shim 与异步 SHM 物化 / kv_cache_configurator 统一（昨日 🆕 今日 ✅） |
| [#61823](https://github.com/sgl-project/sglang/pull/61823) ✅ | @Shunkangz | WeightDaemon 终态校验器（12-26 🆕） |
| [#60389](https://github.com/sgl-project/sglang/pull/60389) / [#60386](https://github.com/sgl-project/sglang/pull/60386) ✅ | @ch-wan | gdn：CUDA graph 内刷新统一 decode 状态与 checkpoint 索引 / 跳过非活跃 decode checkpoint（12-23 🆕） |
| [#61875](https://github.com/sgl-project/sglang/pull/61875) ✅ | @JustinTong0323 | Ling CSA FP8 paged MQA 与 DSpark verify kernels（昨日 🆕） |
| [#59028](https://github.com/sgl-project/sglang/pull/59028) / [#59026](https://github.com/sgl-project/sglang/pull/59026) / [#59025](https://github.com/sgl-project/sglang/pull/59025) / [#59022](https://github.com/sgl-project/sglang/pull/59022) / [#59020](https://github.com/sgl-project/sglang/pull/59020) | @dengyx21 | sglang-processor 五连合入：严格 JinjaTemplate renderer + ModelReasoningHooks / Draft 2020-12 tool JSON Schema / chat 协议校验统一 / 推理起始态检测对齐 / 旧模板与 BOS 处理对齐 |
| [#54634](https://github.com/sgl-project/sglang/pull/54634) / [#42739](https://github.com/sgl-project/sglang/pull/42739) | @nvpohanh / @YAMY1234 | PD 分离：decode 准入以 k 个运行请求封顶 + 最大等待保护 / 纯 DP attention 下投机只交换 greedy draft top-1 |
| [#56763](https://github.com/sgl-project/sglang/pull/56763) / [#62577](https://github.com/sgl-project/sglang/pull/62577) | @Ronnie-Rui / @YAMY1234 | UE8M0 分组权重有界批原地重量化 / kv_canary 自测修复 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#62334](https://github.com/sgl-project/sglang/pull/62334) / [#62307](https://github.com/sgl-project/sglang/pull/62307) qwen4：QSA / HC / GDN / MoE / draft lm_head / scheduler 全面优化**　`@Martins3`（同题双 PR）

**🆕 [#62543](https://github.com/sgl-project/sglang/pull/62543) / [#62542](https://github.com/sgl-project/sglang/pull/62542) EPLB：协方差单副本专家再平衡 / 规划与 SymmMem copy-engine 传输同 forward 重叠**　`@Heisenberg-Yin`

**🆕 [#62423](https://github.com/sgl-project/sglang/pull/62423) entrypoints：Messages 与 Responses 支持内联 MP4 视频输入**　`@shang988`

**🆕 [#62595](https://github.com/sgl-project/sglang/pull/62595) session：无 radix cache 时流式会话保留 Mamba checkpoint**　`@Jad-yehya`

#### scheduler / mem_cache / PD 分离

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62616](https://github.com/sgl-project/sglang/pull/62616) | @hnyls2002 | scheduler：抽取 `DecodeTokenEstimator` 并封装 running budget |
| 🆕 [#62333](https://github.com/sgl-project/sglang/pull/62333) / [#62384](https://github.com/sgl-project/sglang/pull/62384) / [#62383](https://github.com/sgl-project/sglang/pull/62383) / [#62382](https://github.com/sgl-project/sglang/pull/62382) / [#62389](https://github.com/sgl-project/sglang/pull/62389) | @Viror-Huang / @QiQiGitH / @colman08 / @under-stand | 共享前缀 decode 投影线性化 / 等待前缀刷新免多余列表拷贝 / merge/abort/retract 遍历 chunked_reqs / 静默非流式步跳过输出聚合 / retract 重排队恢复 FCFS 到达序 |
| 🆕 [#62588](https://github.com/sgl-project/sglang/pull/62588) / [#62586](https://github.com/sgl-project/sglang/pull/62586) / [#62488](https://github.com/sgl-project/sglang/pull/62488) | metrics | pipeline stage 上报 PD prefill 引擎分解 / 前向、空闲、恢复、收尾分段计时 / 请求接收时计数 received_prompt_tokens_total |
| 🚧 [#62599](https://github.com/sgl-project/sglang/pull/62599) / [#62585](https://github.com/sgl-project/sglang/pull/62585) / [#62582](https://github.com/sgl-project/sglang/pull/62582) / [#62579](https://github.com/sgl-project/sglang/pull/62579) | @YAMY1234 | PP prefill 四连：保留结果的 draft 行提前拷贝 / 已完成微批不再等后续 forward / PD prefill 默认走 copy engine / 其他流免等 forward 的计算 |
| 🆕 [#62566](https://github.com/sgl-project/sglang/pull/62566) / [#62535](https://github.com/sgl-project/sglang/pull/62535) / [#62506](https://github.com/sgl-project/sglang/pull/62506) / [#62373](https://github.com/sgl-project/sglang/pull/62373) / [#62377](https://github.com/sgl-project/sglang/pull/62377) | PD 分离 | 阻塞 tick 排空失败 bound prealloc / 延迟 decode 分配策略下允许 decode L2 HiCache / PD 握手比对解析后 auto KV dtype / 清理断连与绑定的 ZMQ PUSH socket / decode 预留跨准入-需求-上限一致封顶 |
| 🆕 [#62390](https://github.com/sgl-project/sglang/pull/62390) / [#62354](https://github.com/sgl-project/sglang/pull/62354) / [#62365](https://github.com/sgl-project/sglang/pull/62365) / [#62346](https://github.com/sgl-project/sglang/pull/62346) / [#62345](https://github.com/sgl-project/sglang/pull/62345) / [#62292](https://github.com/sgl-project/sglang/pull/62292) | mem_cache | draft KV 直接从活跃 draft runner 定容 / 免 host 阻塞 scalar 状态重置 / HostMemReleaseQueue 批量释放 host 索引 / 增量写回期间 pin Full host 拷贝 / 空 PP stage 同步固定 Mamba 容量 / 等待前缀刷新只返回 cache actions |

#### attention / kernel / 采样 / rust

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62619](https://github.com/sgl-project/sglang/pull/62619) | @zcnrex | flashinfer：单 chunk decode 图跳过 split-KV merge |
| 🆕 [#62606](https://github.com/sgl-project/sglang/pull/62606) / [#62397](https://github.com/sgl-project/sglang/pull/62397) / [#62380](https://github.com/sgl-project/sglang/pull/62380) | FA3 | scheduler metadata 从 kernel 页表规划 / decode graph metadata 按静态页表宽取尺寸 / paged prefill 输出原地写入 `_attn_output` |
| 🆕 [#62294](https://github.com/sgl-project/sglang/pull/62294) | @SivanWho | [NVIDIA] gdn：SM120 上无逐节点快照重放投机树 |
| 🆕 [#62358](https://github.com/sgl-project/sglang/pull/62358) / [#62446](https://github.com/sgl-project/sglang/pull/62446) / [#62453](https://github.com/sgl-project/sglang/pull/62453) / [#62552](https://github.com/sgl-project/sglang/pull/62552) / 🚧 [#62407](https://github.com/sgl-project/sglang/pull/62407) | MoE/量化 | pre-SM89 block-FP8 回退 / RTX 6000D [32,32] 配置 / SM90 block-FP8 routed decode opt-in / trtllm-gen workspace NVFP4/FP8/BF16 复用 / SM120 FP4 KV 原地批读 |
| 🆕 [#62623](https://github.com/sgl-project/sglang/pull/62623) | @zhengshuomm | sampler：TP leader 广播 token IDs 替代 all_reduce(MIN) |
| 🆕 [#62581](https://github.com/sgl-project/sglang/pull/62581) | @JackZeng0208 | dspark：FP8 Markov walk + CUDA FP8 draft lm_head + 选择性 FP8 draft |
| 🆕 [#62485](https://github.com/sgl-project/sglang/pull/62485) / [#62313](https://github.com/sgl-project/sglang/pull/62313) | rust | rust-server 免内部 /generate JSON 往返 / Rust 侧从 scheduler 偏移推导 decode 行长 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#62283](https://github.com/sgl-project/sglang/pull/62283) – [#62302](https://github.com/sgl-project/sglang/pull/62302) | AMD gfx1250 bringup 潮 @bingxche ~16 连 | sgl-kernel/JIT wave32 构建、FP8/MXFP4/INT4-FP8 MoE 服务、DSv4 Triton decode、非 MLA 默认 Triton、采样/注意力/kvcache 逐项位精确修复 |
| 🚧 [#62620](https://github.com/sgl-project/sglang/pull/62620) / [#62608](https://github.com/sgl-project/sglang/pull/62608) / [#62605](https://github.com/sgl-project/sglang/pull/62605) | AMD @tnguyeng 调优连载 🚧 | gfx942 W4A16 MoE tile 调优 MiniMax-M3.1-Flash TP8 / DFlash2 融合 draft kernel（gfx942）/ MiniMax-M3.1 DSpark 滑窗注意力上 split-KV kernel |
| [#62459](https://github.com/sgl-project/sglang/pull/62459) / [#62445](https://github.com/sgl-project/sglang/pull/62445) / [#62415](https://github.com/sgl-project/sglang/pull/62415) / [#62414](https://github.com/sgl-project/sglang/pull/62414) / [#62572](https://github.com/sgl-project/sglang/pull/62572) / [#62561](https://github.com/sgl-project/sglang/pull/62561) | diffusion | sglang-miles：零字节 loader stub 免加载 DiT/VAE、encoder_only VAE 模式 / 权重释放改 release 而非拷回 host / 任意 rank 失败即上报权重更新 / MAGI-2 Base RL 与 rollout / MAGI-2 模型支持 |
| [#62576](https://github.com/sgl-project/sglang/pull/62576) | Ascend | MAGI-2 上 Ascend 950 优化 |
| [#62369](https://github.com/sgl-project/sglang/pull/62369) / [#62443](https://github.com/sgl-project/sglang/pull/62443) / [#62447](https://github.com/sgl-project/sglang/pull/62447) | Intel CPU | INT4/MXFP4/FP8 量化 MoE prefill 调度 + Stage2 预解包 / softcap 分组 decode 免 padding / gemma3 AMX QK 归一化修复 |
| [#62279](https://github.com/sgl-project/sglang/pull/62279) / [#62291](https://github.com/sgl-project/sglang/pull/62291) | Ascend | NPU 文本模型 bringup workflow skill / Wan2.2 TI2V-5B TeaCache |
| [#62464](https://github.com/sgl-project/sglang/pull/62464) / [#62457](https://github.com/sgl-project/sglang/pull/62457) / [#62426](https://github.com/sgl-project/sglang/pull/62426) / [#62431](https://github.com/sgl-project/sglang/pull/62431) | simulator @WEIXILIN0307 / @hhr2449 | 折叠并行 HiCache 存储作用域 + BLOCKING L3 预取限速 / 基准收尾冲刷事件 / Autobench 行号进报错 / 回放 stage 指标拒绝非法 rank |
| [#62474](https://github.com/sgl-project/sglang/pull/62474) / [#62473](https://github.com/sgl-project/sglang/pull/62473) / [#62434](https://github.com/sgl-project/sglang/pull/62434) – [#62425](https://github.com/sgl-project/sglang/pull/62425) | benchmark @hhr2449 | TPOT 免 max_tokens 推断 / 每 rank KV 容量校验 / diffusion 基准与离线清单校验五连 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（5）

**[#25738](https://github.com/vllm-project/vllm-ascend/pull/25738) DeepSeek-V4.1：BF16 rotated Engram 融合 gate 统一 A2/A3**　`✅`　`@QwertyJack`

rotated checkpoint 的全局旋转是共享 [32,32] 块——此前 `ENGRAM_ROTATED_GATE` 只在 A3 启用，A2 回退到未融合 PyTorch 路径（FP32 逆旋转 MatMul）；且 A3 上 `fused_engram_gate` 也未全融合。统一后两代硬件走同一融合 gate。

**[#25737](https://github.com/vllm-project/vllm-ascend/pull/25737) DeepSeek-V4.1：W4A8 owner-routing（DP=EP，PCP=1）AllGather MoE**　`✅`　`@QwertyJack`

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28580](https://github.com/vllm-project/vllm-ascend/pull/28580) ✅ | @Angazenn | `enable_kv_nz` 弃用落地：内部 KV-cache NZ 执行路径全删（27Q1 移除开关），并清理 🔴 Unmaintained 模型测试（12-25 🚧 卡片） |
| [#28234](https://github.com/vllm-project/vllm-ascend/pull/28234) ✅ | @yancqiang | SFA：NoPE 稀疏 MLA 输出未写行清零（FULL 图 padding 尾部残留 NaN 会流经 o_proj；12-27 🆕） |
| [#27832](https://github.com/vllm-project/vllm-ascend/pull/27832) ✅ | @wzx0726 | GLM-5.2 / Kimi-K3.1-Pro MLA DSpark + DCP 用 device lengths，免每步 CPU 快照（12-26 🆕） |

### A2 · DeepSeek 相关 · 新提出（23）

**🆕 [#28914](https://github.com/vllm-project/vllm-ascend/pull/28914) HiFloat4 indexer cache 进入 DeepSeek-V4.1**　`@ksiyuan`（HiF4 量化家族从 GLM-Next 扩展到 DS 旗舰）

**🚧 [#28884](https://github.com/vllm-project/vllm-ascend/pull/28884) A3 dense MLA prefill 启用 FA3 varlen**　`@xbwcj`

**🚧 [#28955](https://github.com/vllm-project/vllm-ascend/pull/28955) DSV4.1：950 上 opt-in FlashInfer 稀疏 MLA**　`@rikakuhi`

**🚧 [#29060](https://github.com/vllm-project/vllm-ascend/pull/29060) 可选编译版 MLA output gate**　`@duopingfang`（同系列 [#29059](https://github.com/vllm-project/vllm-ascend/pull/29059) 编译 SITU / [#29058](https://github.com/vllm-project/vllm-ascend/pull/29058) 编译 clamped SwiGLU）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28939](https://github.com/vllm-project/vllm-ascend/pull/28939) | @Eurasia32 | `weight_nz_mode=2` 下单组 wo_a 用 2D FRACTAL_NZ matmul |
| 🆕 [#28933](https://github.com/vllm-project/vllm-ascend/pull/28933) | @Eurasia32 | 非 A5 NPU 上单 launch packed_cache_slot_mapping Triton kernel |
| 🆕 [#28947](https://github.com/vllm-project/vllm-ascend/pull/28947) | @delabench | PCP：DSv4.1 prefill 跳过未用的本地 C2 token metadata |
| 🆕 [#28962](https://github.com/vllm-project/vllm-ascend/pull/28962) / [#29051](https://github.com/vllm-project/vllm-ascend/pull/29051) | @xu12345dd | 逐请求 metadata 复用裁剪后 block-table 视图 / MLA draft-window metadata 列表异步 H2D |
| 🆕 [#28964](https://github.com/vllm-project/vllm-ascend/pull/28964) | @willi4869 | DCP decode/prefill 支持 padded 物理 MLA KV cache |
| 🚧 [#28949](https://github.com/vllm-project/vllm-ascend/pull/28949) | @YujianGuo | DSv4.1 免共享 indexer 输出二次拷贝 |
| 🆕 [#29108](https://github.com/vllm-project/vllm-ascend/pull/29108) / [#29107](https://github.com/vllm-project/vllm-ascend/pull/29107) | @YLlllllllllll | PIECEWISE ACLGraph 下拆分 wait op 实现多流 Engram 重叠 / `build_dspark_swa_indices_triton` 复用预分配输出缓冲 |
| 🆕 [#29091](https://github.com/vllm-project/vllm-ascend/pull/29091) | @YLlllllllllll | 按 `is_unused_checkpoint_weight` 跳过未用 MTP 与非 draft checkpoint 分片 |
| 🆕 [#29090](https://github.com/vllm-project/vllm-ascend/pull/29090) / [#29085](https://github.com/vllm-project/vllm-ascend/pull/29085) | @congcongwu | GLM MLA DSpark：延迟 valid KV length 读取 / 尊重逐层滑窗 |
| 🚧 [#29068](https://github.com/vllm-project/vllm-ascend/pull/29068) / [#29066](https://github.com/vllm-project/vllm-ascend/pull/29066) | @wang2001-hust | 950 上加载 DSv4/V4.1 E8M0 block scales / E8M0 scale 物化修复 |
| 🚧 [#29081](https://github.com/vllm-project/vllm-ascend/pull/29081) | @u626cyale | DSv4.1 PCP+DCP prefill 支持 pipeline parallelism（#28694 第三次重提） |
| 🆕 [#28880](https://github.com/vllm-project/vllm-ascend/pull/28880) | @Big-BlackCat | PP 下修 DSpark dummy 加载与辅助状态槽 |
| 🚧 [#28967](https://github.com/vllm-project/vllm-ascend/pull/28967) | @Hartwell666 | 只上报本地加载的 DeepSeek expert 权重 |

### B1 · 公共模块 · 已合入（精选）

**[#28115](https://github.com/vllm-project/vllm-ascend/pull/28115) GLM-5.4 target 模型与 Loop attention 上 Ascend**　`✅`　`@bnbryan`（12-25 🆕 卡片，今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28358](https://github.com/vllm-project/vllm-ascend/pull/28358) / [#28991](https://github.com/vllm-project/vllm-ascend/pull/28991) / [#27577](https://github.com/vllm-project/vllm-ascend/pull/27577) / [#28907](https://github.com/vllm-project/vllm-ascend/pull/28907) | HiSparse | GLM-5.4 local HiSparse（R05）/ GLM-5.3-Flash Mooncake Pull + layerwise Push / 多机共置 PD（AscendStore）/ 独立 HiSparseConnector 启用 TP 共享 MemFabric Host pool |
| [#27791](https://github.com/vllm-project/vllm-ascend/pull/27791) ✅ / [#27734](https://github.com/vllm-project/vllm-ascend/pull/27734) ✅ | @q664171689 / @Spicy-Stick | DFlash 滑窗细粒度前缀命中 / Step-3.5/3.7 统一 KV 分配（12-25 🆕） |
| [#25930](https://github.com/vllm-project/vllm-ascend/pull/25930) | @millerluo18 | PP 通信对齐上游 PPTransport |
| [#25741](https://github.com/vllm-project/vllm-ascend/pull/25741) / [#25739](https://github.com/vllm-project/vllm-ascend/pull/25739) | @QwertyJack | A2 AllGather W4A8 prefill 微批 SDMA 流水线 / A2 大 batch GMM2 tuning_config |
| [#28433](https://github.com/vllm-project/vllm-ascend/pull/28433) ✅ / [#27898](https://github.com/vllm-project/vllm-ascend/pull/27898) ✅ / [#28185](https://github.com/vllm-project/vllm-ascend/pull/28185) ✅ / [#28695](https://github.com/vllm-project/vllm-ascend/pull/28695) ✅ / [#28881](https://github.com/vllm-project/vllm-ascend/pull/28881) ✅ / [#28879](https://github.com/vllm-project/vllm-ascend/pull/28879) ✅ | 昨日/前日 🆕 今日 ✅ | EPLB 迁移流事件栅栏 / 加载权重前冻结启动堆 / KV Offload 加急传输专用 handler / 分片 indexer 候选打包加速 / QSA 免 Triton 重编译 / MiniMax A3 TP4 解除 BF16 MMRS 上限 |
| [#27566](https://github.com/vllm-project/vllm-ascend/pull/27566) / [#28007](https://github.com/vllm-project/vllm-ascend/pull/28007) / [#28212](https://github.com/vllm-project/vllm-ascend/pull/28212) / [#27612](https://github.com/vllm-project/vllm-ascend/pull/27612) | 修复/重构 | QFA 静态 kernel INT8 KV 图捕获修复 / LoRA MoE token slots 跨 DP 对齐 / RFork 死分支清理 / msprobe 生命周期移入 observability |
| [#29067](https://github.com/vllm-project/vllm-ascend/pull/29067) / [#29062](https://github.com/vllm-project/vllm-ascend/pull/29062) / [#28910](https://github.com/vllm-project/vllm-ascend/pull/28910) | 依赖 | **FlashInfer Ascend 0.1.0 正式版** / triton-ascend 3.6.0.post4 / memfabric/memcache-hybrid 1.5.0.dev20261227 |

### B2 · 公共模块 · 新提出（精选）

**🚧 [#28990](https://github.com/vllm-project/vllm-ascend/pull/28990) – [#28998](https://github.com/vllm-project/vllm-ascend/pull/28998) @Lethobenthos20 Qwen4 BF16 系列 8/8**：GDN QKVZ+BA 投影合并 / 融合 GDN AllGather+packed 投影 / Prefill MoE 索引分发与 gather 重叠 / SIMD metadata 与 Lookahead2 Prefill reader 融合 / shared experts 独立推进 / A3 HC Prefill 窗口合并 / 小行 HC gate 与投影优化 / A3 原生 Union GBSA 后端

**🆕 @freyfwt EPLB 大潮 9 连**：[#28983](https://github.com/vllm-project/vllm-ascend/pull/28983) 零拷贝直写 slot HIXL 迁移（read-only-until-detached 波次协议）/ [#28985](https://github.com/vllm-project/vllm-ascend/pull/28985) 迁移带宽限速与波次配速 / [#28989](https://github.com/vllm-project/vllm-ascend/pull/28989) MXFP4 键重映射 + MXFP8 token 动态检测 / [#28977](https://github.com/vllm-project/vllm-ascend/pull/28977) / [#28975](https://github.com/vllm-project/vllm-ascend/pull/28975) 批量负载记录与均衡度 Triton 融合 / [#28972](https://github.com/vllm-project/vllm-ascend/pull/28972) 副本路由表刷新单 kernel / [#28938](https://github.com/vllm-project/vllm-ascend/pull/28938) 负载统计归约下沉 host CPU Gloo / [#28930](https://github.com/vllm-project/vllm-ascend/pull/28930) 融合 copy_rows / [#28877](https://github.com/vllm-project/vllm-ascend/pull/28877) + [#28870](https://github.com/vllm-project/vllm-ascend/pull/28870) STAIR CPU 开销削减

**🆕 @youlituao AscendC 融合算子 3 连**：[#29110](https://github.com/vllm-project/vllm-ascend/pull/29110) gate_up+SwiGLU（BF16 decode）/ [#29109](https://github.com/vllm-project/vllm-ascend/pull/29109) AddRMSNorm+QKV / [#29101](https://github.com/vllm-project/vllm-ascend/pull/29101) QKV+RoPE

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29122](https://github.com/vllm-project/vllm-ascend/pull/29122) | @bnbryan | GLM-5.4 接入 FlashInfer Ascend C INT8 QSMLA |
| 🆕 [#28965](https://github.com/vllm-project/vllm-ascend/pull/28965) | @Kunkun066 | A5：Qwen3.6-35B BF16 TileLang RecoverSSM 支持七个 DFlash2 draft |
| 🆕 [#28923](https://github.com/vllm-project/vllm-ascend/pull/28923) / [#28922](https://github.com/vllm-project/vllm-ascend/pull/28922) | @Sunny66888 / @shenyunyang | PCP 支持自适应验证 / A3 INT8 GQA QuantFlashAttn 支持 PCP + Qwen3 KV 分配 |
| 🆕 [#29137](https://github.com/vllm-project/vllm-ascend/pull/29137) / [#29074](https://github.com/vllm-project/vllm-ascend/pull/29074) / 🚧 [#29087](https://github.com/vllm-project/vllm-ascend/pull/29087) / 🚧 [#29086](https://github.com/vllm-project/vllm-ascend/pull/29086) | GDN | spec token argsort 改无 sort 分区 / Qwen4 内部 checkpoint 用 CANN 内建分段 prefill / 950 RecoverSSM Verify/Commit Ascend C kernel / Qwen3.5 decode 融合 packed MXFP8 准备与门控 |
| 🆕 [#29093](https://github.com/vllm-project/vllm-ascend/pull/29093) / [#29072](https://github.com/vllm-project/vllm-ascend/pull/29072) / [#28940](https://github.com/vllm-project/vllm-ascend/pull/28940) / [#28941](https://github.com/vllm-project/vllm-ascend/pull/28941) | Engram | SharedUvaBuffer 分配与 MXFP8 加载提速（memfd THP + 并行 pread）/ bound-checkpoint 访问器 / dp=1,tp>1 时 Host-UVA 层批 TP all_gather / bigtensorloader 接入 Engram 配置 |
| 🆕 [#29123](https://github.com/vllm-project/vllm-ascend/pull/29123) / [#29089](https://github.com/vllm-project/vllm-ascend/pull/29089) / 🚧 [#29015](https://github.com/vllm-project/vllm-ascend/pull/29015) / [#28924](https://github.com/vllm-project/vllm-ascend/pull/28924) / 🚧 [#28894](https://github.com/vllm-project/vllm-ascend/pull/28894) | KV Transfer | Mooncake layerwise 发送跨块复用 block 位置 / wait_for_save 同步 NPU 流 / V2 Push 延迟同步前缀命中 / 首个心跳先于周期续约 / NDS 直读 SSD（memcache layerwise） |
| 🆕 [#28995](https://github.com/vllm-project/vllm-ascend/pull/28995) / [#29041](https://github.com/vllm-project/vllm-ascend/pull/29041) / [#29078](https://github.com/vllm-project/vllm-ascend/pull/29078) / [#29017](https://github.com/vllm-project/vllm-ascend/pull/29017) / [#29016](https://github.com/vllm-project/vllm-ascend/pull/29016) / [#28929](https://github.com/vllm-project/vllm-ascend/pull/28929) 🚧 | Qwen | Qwen4Exp 精确 39-token prefill piecewise ACL 图 / A5 TP1 生产者启用 GDN 内部 prefill checkpoint / INT8/FP8 QSA Indexer QLI 查询准备 + 4:1 key 组压缩融合 / QSA 主 Q/Gate 拆分+查询量化+KV 页写融合 / Union GBSA 输入广播+直接 sigmoid 门控融合 / Qwen3.6 MTP3 decode MegaGDN V4 |
| 🆕 [#29075](https://github.com/vllm-project/vllm-ascend/pull/29075) / [#28905](https://github.com/vllm-project/vllm-ascend/pull/28905) / 🚧 [#28927](https://github.com/vllm-project/vllm-ascend/pull/28927) | HY4 | 免 eager decode 长度回读 + IndexPool/SWA 读批处理 / 退役被取代的 IndexPool kernel 并简化 QSFA 分发 / HY4-Flash decode opt-in CatCCOS LatentMoE |
| 🆕 [#29077](https://github.com/vllm-project/vllm-ascend/pull/29077) / [#29052](https://github.com/vllm-project/vllm-ascend/pull/29052) / [#29050](https://github.com/vllm-project/vllm-ascend/pull/29050) / [#29042](https://github.com/vllm-project/vllm-ascend/pull/29042) / [#28984](https://github.com/vllm-project/vllm-ascend/pull/28984) / [#28959](https://github.com/vllm-project/vllm-ascend/pull/28959) / [#28963](https://github.com/vllm-project/vllm-ascend/pull/28963) | 修复 | DSpark draft 设 num_moe_layers 使 EPLB 注册 / DFlash 细粒度前缀查找以 max_length 封顶 / 只读 host 注册 rc=207000 回退 / 异步 EPLB 维护 committed layers 与进度 / Ascend910 安全 FLA prefill 契约 / sleep 不重建 HCCL 时保留 ACL 图 / 单 token PD recompute 保持 FlashMLA decode ACL 图资格 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#28988](https://github.com/vllm-project/vllm-ascend/pull/28988) / [#28909](https://github.com/vllm-project/vllm-ascend/pull/28909) | 量化 | ModelSlim W8A8 HiFloat8 上 950 / GLM-Next HiF4 indexer cache |
| [#28889](https://github.com/vllm-project/vllm-ascend/pull/28889) / [#28873](https://github.com/vllm-project/vllm-ascend/pull/28873) | 优化 | GLM-5.3-Flash prefill 状态直接 FP32 gather / Gemma norm、MXFP8 激活量化、LM head NZ、GDN 路径综合优化 |
| [#29136](https://github.com/vllm-project/vllm-ascend/pull/29136) / [#29134](https://github.com/vllm-project/vllm-ascend/pull/29134) / [#29097](https://github.com/vllm-project/vllm-ascend/pull/29097) / [#28971](https://github.com/vllm-project/vllm-ascend/pull/28971) | 310P | MTP 验证跳过未用 target argmax 与标量读 / 复用 FP32 logits 免 sampler 过滤 host 读 / logits 推断词表大小时保留 top-k 上限 / LoRA prefill/decode 提速 |
| [#29100](https://github.com/vllm-project/vllm-ascend/pull/29100) | 平台 | worker 热循环线程与 CANN 家务线程隔离（x86_64）/ OMP_NUM_THREADS 按 cgroup 配额封顶 |
| [#29023](https://github.com/vllm-project/vllm-ascend/pull/29023) / [#28920](https://github.com/vllm-project/vllm-ascend/pull/28920) 已列 A2 / [#29002](https://github.com/vllm-project/vllm-ascend/pull/29002) | 其他 | 捕获命令保留内联 profiler 设置 / 950DT 六模型部署指南 Docker 挂载对齐 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
