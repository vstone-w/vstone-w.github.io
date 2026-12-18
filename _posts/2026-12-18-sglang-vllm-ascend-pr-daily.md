---
title: "sglang & vllm-ascend PR 日报 2026-12-18"
date: 2026-12-18 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-17 08:00 → 2026-12-18 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 295 | 89 | 36 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 199 | 86 | 21 |

- **sglang 侧**：NPU 两条 DSv4.1 大捕获特性合入——**prefill graph 捕获低压缩比 sources 与 attention（A5）**、**DSpark verify metadata 进 NPUGraph（950DT）**；🚧 一份 H20 上 DSv4.1-Flash-1214 的**成本分析报告**（110 TPS/用户，$5.03/GPU·小时错峰）；**sglang-processor 约 20 连大重构**（PreparedChat/严格 Jinja/推理状态统一）；Live Update 接口与 Epochal 原生 web search 合入。
- **vllm-ascend 侧**：DSv4.1 producer DCP 启动崩溃修复合入；🆕 **MoonEP 专家负载均衡**（950）；v0.34.0 进入发布准备；CANN 9.2.5/9.3 基线与 MemCache/MemFabric 组件版本更迭（v0.35.0rc 回退 1.3.1 稳定化）；🚧 HiSparse 静态大页 host pools 双分支推进。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（10）

**[#52427](https://github.com/sgl-project/sglang/pull/52427) [NPU] DeepSeek-v4.1：prefill graph 捕获低压缩比 sources 与 attention**　`✅`　`@kyrotiko`

A5 上 ratio-1/2 compressor、indexer（QLI/QSLI/candidate）与 MQSMLA attention 原先是大量小 eager 算子；现有捕获契约只支持 V4（ratio 4/128），本 PR 扩展后这些算子全部进入 breakable NPU prefill graph 回放。

**[#54913](https://github.com/sgl-project/sglang/pull/54913) [NPU] attention：DeepSeek V4.1 DSpark verify metadata 捕获进 NPUGraph**　`✅`　`@AndyLi429`

950DT 上 DSpark 已用 NPUGraph 回放 target forward，但 C1/C2 行准备、index 页表展开与 MQSMLA/QLI/QSLI dispatch metadata 每次回放前仍由逐个 Host launch 刷新；现全部入图，消除短静态 verify 窗口的提交开销。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58356](https://github.com/sgl-project/sglang/pull/58356) | @jybsuper | lora：DSv4.1 attention / compressor / MoE adapters 全支持（保留激活 clamp、SWA replay 裁剪行对齐；昨日新提今日合入） |
| [#58525](https://github.com/sgl-project/sglang/pull/58525) | @jybsuper | deepseek-v4：fused compressor slots 对齐 live prefill 行（208 行桶 193 live 行时调度器退出，昨日新提今日合入） |
| [#56180](https://github.com/sgl-project/sglang/pull/56180) | @phphlio1 | deepseek-v4.1：Torch prefill indexer 峰值内存优化（1 GiB 计算缓冲的 epilogue 峰值 3 GiB → 消除） |
| [#56577](https://github.com/sgl-project/sglang/pull/56577) | @weireweire | mhc：SM103a TMA HC-mix + Sinkhorn decode kernel（12-11 新提，多日后合入） |
| [#58615](https://github.com/sgl-project/sglang/pull/58615) | @arathi-hlab | [Intel] mla：XPU 上 fp8 w_kc/w_vc 用 bf16 upcast bmm（修 Mistral-Small-4 fp8 checkpoint 首跑崩溃，昨日新提今日合入） |
| [#58908](https://github.com/sgl-project/sglang/pull/58908) | @yhyang201 | Step5：rollback 保留 ring tags、校验 MTP flags（#56992 后续修复） |
| [#51629](https://github.com/sgl-project/sglang/pull/51629) | @trevor-m | [NVIDIA] flashinfer_megamoe：SM107 W4A4 MXFP4 MegaMoE + DP attention 下 decoder SWA bounded replay |
| [#43996](https://github.com/sgl-project/sglang/pull/43996) | @McZyWu | [NPU] speculative：MHA/MLA 支持 NGRAM 解码（附 12-09 GSM8K 精度重验证） |

### A2 · DeepSeek 相关 · 新提出（28）

**🚧 [#59073](https://github.com/sgl-project/sglang/pull/59073) [Don't merge] SGLang 优化 DeepSeek-V4.1-Flash-1214 on H20：110 TPS/用户，错峰 $5.03/GPU·小时**　`🚧`　`@DarkraiHL`

一份罕见的**成本视角**调优报告：单用户 110 TPS 的优化组合与每 GPU 小时成本核算。

**🆕 [#58985](https://github.com/sgl-project/sglang/pull/58985) hicache：层条带 MLA/DSA host 去重 + packed draft + 异步双流 P2P CE 重叠**　`🆕`　`@Seadawn`

**🆕 [#58916](https://github.com/sgl-project/sglang/pull/58916) hicache：MLA host 去重的零 SM 节内 NVLink P2P copy-engine 广播**　`🆕`　`@Seadawn`

**🆕 [#59081](https://github.com/sgl-project/sglang/pull/59081) [NPU] deepseek_v4：DSv4.1 prefill 期 mHC 行按 attention TP rank 分片**　`🆕`　`@xiedeyantu`

**🚧 [#58929](https://github.com/sgl-project/sglang/pull/58929) 修复 Flash-1214 短 prompt 输出塌缩：对非 BOS token 屏蔽 22 个 BOS-sink MoE experts**　`🚧`　`@yudian0504`

#### NPU / 内核 / 性能

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59056](https://github.com/sgl-project/sglang/pull/59056) | @lihaoming45 | [NPU] dspark：compact verify 免每步 verify_lens D2H 同步 |
| 🆕 [#59149](https://github.com/sgl-project/sglang/pull/59149) | @xiedeyantu | [NPU] attention：target verification 期间重叠 attention 准备 |
| 🆕 [#59147](https://github.com/sgl-project/sglang/pull/59147) | @xiedeyantu | [NPU] dspark：target 与 draft 共享 decode graph 内存池 |
| 🚧 [#59099](https://github.com/sgl-project/sglang/pull/59099) | @xiongkai666 | [NVIDIA] dsa：单 pass BF16 TileLang attention 屏蔽 KV 载荷清零 |
| 🚧 [#59093](https://github.com/sgl-project/sglang/pull/59093) | @xiongkai666 | dsa：padded verify ranks 的空 host sequence lengths 处理 |
| 🚧 [#59097](https://github.com/sgl-project/sglang/pull/59097) | @xiongkai666 | hicache：layer-sharded DSA index 页按 page_first 布局回写 |
| 🚧 [#59105](https://github.com/sgl-project/sglang/pull/59105) | @xiongkai666 | dsa：CP rank 间只广播 live KV 与 index 页 |
| [#59168](https://github.com/sgl-project/sglang/pull/59168) | @sam0532 | kernels/dsv4：FP4 index-K cache 的融合 Triton gather-dequant kernel |
| [#59122](https://github.com/sgl-project/sglang/pull/59122) | @xuebwang | mem_cache：--enable-deepseek-v4-fp4-indexer 下 c4 indexer rows 按 MXFP4 定价 |
| [#59133](https://github.com/sgl-project/sglang/pull/59133) | @eric15342335 | deepseek_v4：hc_pre_from_prev_sublayer 时跳过 mhc_pre 预热 |
| [#59109](https://github.com/sgl-project/sglang/pull/59109) | @akao-amd | [AMD] mono-kernel pin 到 ba75a45 使 DSv4.1 DSpark 能捕获 draft graphs（backport） |
| [#59095](https://github.com/sgl-project/sglang/pull/59095) | @syhya | deepseek_v4：graph 重捕时重置请求级 SWA 状态 |
| [#59072](https://github.com/sgl-project/sglang/pull/59072) | @JIANGBOFENG | [NVIDIA] Hopper BF16x3 mHC 投影修正 |
| 🚧 [#58988](https://github.com/sgl-project/sglang/pull/58988) | @IceShip423 | [NPU] kda/dsa：padded spec batches 修复、KDA output_h 门控、prefill plan 预校验 |

#### DS 工具调用 / 多模态

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59012](https://github.com/sgl-project/sglang/pull/59012) / [#59011](https://github.com/sgl-project/sglang/pull/59011) | @YangChen-pro | function_call：拒绝 DSML 溢出数字 / 单个 invoke 解析失败保留后续调用 |
| [#59030](https://github.com/sgl-project/sglang/pull/59030) | @dengyx21 | sglang-processor：tool_choice 过滤前校验 DSv4/V4.1 message tools |
| 🆕 [#59169](https://github.com/sgl-project/sglang/pull/59169) | @yhyang201 | multimodal：MiniMax-M3 / GLM-4V·5.3 / Inkling2 / DSv4.1 启用 MediaArtifactCacheMixin |
| [#58897](https://github.com/sgl-project/sglang/pull/58897) | @calyoung80 | [Doc] ascend-npus：新增 DSv4-Flash 950PR/DT recipe |
| [#58925](https://github.com/sgl-project/sglang/pull/58925) | @lihaoming45 | [Doc][NPU] Flash-1214 的 Ascend Docker 部署文档 |
| 🚧 [#58948](https://github.com/sgl-project/sglang/pull/58948) | @amd-tianlwan | [Doc] MI355X DSpark 低延迟配方改跑 monokernel |

### B1 · 公共模块 · 已合入（精选）

**Live Update / 服务能力**

**[#56515](https://github.com/sgl-project/sglang/pull/56515) Live_update：在线更新接口（highest-priority）**　`✅`　`@Shunkangz`

**🆕→✅ [#57385](https://github.com/sgl-project/sglang/pull/57385) search：新增 Epochal 原生 web search 后端**　`✅`　`@ihasdapie`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58976](https://github.com/sgl-project/sglang/pull/58976) / [#47018](https://github.com/sgl-project/sglang/pull/47018) | @JustinTong0323 | openai：ebnfful/full_assistant_ebnf 工具约束缓存（两连合入） |
| [#53199](https://github.com/sgl-project/sglang/pull/53199) | @dlal-sgl | megakernel：providers 按设备目标注册 |
| [#58515](https://github.com/sgl-project/sglang/pull/58515) | @metamergebot | model-runner：可插拔 graph-pool borrow 后端与 dummy-run buffer opt-out |
| [#58526](https://github.com/sgl-project/sglang/pull/58526) | @Johnsonms | fa4：vendored FA4 CuTe 目录冻结副本与 wrapper（昨日新提今日合入） |
| [#37390](https://github.com/sgl-project/sglang/pull/37390) | @fcczzz | hicache：Mooncake 副本放置与读 buffer 控制 |
| [#56023](https://github.com/sgl-project/sglang/pull/56023) | @mattteochen | disaggregation：PD decode 非阻塞预分配 opt-in |
| [#58410](https://github.com/sgl-project/sglang/pull/58410) / [#58416](https://github.com/sgl-project/sglang/pull/58416) | @metamergebot / @yhyang201 | rust-server 多模态队列家族一致准入 / router 聊天图片预取（均昨日新提今日合入） |
| [#57432](https://github.com/sgl-project/sglang/pull/57432) | @em-dreyer | dflash：写滑窗 KV 的 draft 跳过 aux graph capture |
| [#58011](https://github.com/sgl-project/sglang/pull/58011) | @dlal-sgl | numa：worker 绑定使用解析后的 NUMA 放置 |

### B2 · 公共模块 · 新提出（精选）

**sglang-processor 大重构系列（@dengyx21 约 20 连，rust 前端聊天协议整体重写）**

核心：[#59018](https://github.com/sgl-project/sglang/pull/59018) 抽取共享 chat 协议与模型 Jinja 渲染、[#59029](https://github.com/sgl-project/sglang/pull/59029) PreparedChat/ValidatedChat host API 与热路径借用、[#59028](https://github.com/sgl-project/sglang/pull/59028) 通用严格 JinjaTemplate 渲染器、[#59026](https://github.com/sgl-project/sglang/pull/59026) Draft 2020-12 工具 JSON Schema 与 tool_choice 校验、[#59027](https://github.com/sgl-project/sglang/pull/59027) 统一模型 reasoning 钩子与 effort 优先级、[#59025](https://github.com/sgl-project/sglang/pull/59025)/[#59022](https://github.com/sgl-project/sglang/pull/59022)/[#59021](https://github.com/sgl-project/sglang/pull/59021)/[#59020](https://github.com/sgl-project/sglang/pull/59020)/[#59019](https://github.com/sgl-project/sglang/pull/59019) 协议校验/思考检测/命名模板/legacy 对齐、[#59036](https://github.com/sgl-project/sglang/pull/59036)/[#59035](https://github.com/sgl-project/sglang/pull/59035)/[#59034](https://github.com/sgl-project/sglang/pull/59034) chat·messages·responses·tokenize 路由迁移、[#59032](https://github.com/sgl-project/sglang/pull/59032)/[#59031](https://github.com/sgl-project/sglang/pull/59031)/[#59024](https://github.com/sgl-project/sglang/pull/59024) Hunyuan·Nemotron·Kimi-K3 规则对齐。

**live_update / WeightCache / 权重热更新**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59070](https://github.com/sgl-project/sglang/pull/59070) | @zanes-ops | live_update：1-slot GPU/TMS CUDA Graph 回滚、StateGuard、FAST_UNDO、CustomAllReduceV2 slot 回收 |
| [#59126](https://github.com/sgl-project/sglang/pull/59126) | @leejnau | cuda-graph：autotune cache 复用关闭时拒绝 persistence SAVE |
| [#59091](https://github.com/sgl-project/sglang/pull/59091) | @AkiYangDev | [NPU] arch22 MegaMoE 权重与 EPLB 保持同步 |
| [#59089](https://github.com/sgl-project/sglang/pull/59089) | @Memory-cq-arch | [NPU] refit 时刷新 GDN 卷积权重 |
| [#59141](https://github.com/sgl-project/sglang/pull/59141) | @NingLee | 释放 DWDP VMM 权重 buffer 前同步设备 |

**HiCache / KV / 内存**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58983](https://github.com/sgl-project/sglang/pull/58983) | @Seadawn | hicache：跨引擎 host 内存预算账本（seqlock 快照 + 多节点共识） |
| 🆕 [#59007](https://github.com/sgl-project/sglang/pull/59007) / [#59003](https://github.com/sgl-project/sglang/pull/59003) | @nainiu258 | hicache：buffer_only storage 启用 DCP / 逻辑 token 计入 buffer-only staging |
| [#58996](https://github.com/sgl-project/sglang/pull/58996) | @ygr9237 | hicache：Mooncake 尾窗口单遍扫描 |
| [#58993](https://github.com/sgl-project/sglang/pull/58993) / [#58997](https://github.com/sgl-project/sglang/pull/58997) | @Miya315? / @KimGLee | FastFile 驱逐竞态下的重复写重校验（两份互补） |
| [#58890](https://github.com/sgl-project/sglang/pull/58890) | @Miya-315 | hicache：write-back window prefetch 从匹配的 host anchor 开始 |
| [#58939](https://github.com/sgl-project/sglang/pull/58939) | @sunlight798 | linker：首次 prefill 准入时测量 prefetch 覆盖率 |
| [#59194](https://github.com/sgl-project/sglang/pull/59194) / [#59148](https://github.com/sgl-project/sglang/pull/59148) | @metamergebot / @Chosen-David | mem_cache：SWA 副本找 host 空间时保留 leaf Full host copy / 增量 write-back 期间 pin Full host copy |
| [#58911](https://github.com/sgl-project/sglang/pull/58911) | @suishou88 | mem_cache：release_host_resources 前排空 fenced write-back 拷贝 |

**PD / Mooncake / NIXL**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59196](https://github.com/sgl-project/sglang/pull/59196) | @guapisolo | disagg：修 PD rebootstrap 鉴权、prefill 权重版本与 NIXL GQA 异构 TP |
| [#59127](https://github.com/sgl-project/sglang/pull/59127) | @sam0532 | disaggregation/nixl：传输描述符打包向量化 + DCP draft 传输合并 |
| [#59059](https://github.com/sgl-project/sglang/pull/59059) | @zjq6 | nixl：异构 TP 源切片 dlist 按切片几何键控 |
| [#59038](https://github.com/sgl-project/sglang/pull/59038) | @zjq6 | disagg：HybridLinearKVPool 导出全注意力 BLOCK_SCALE buffer |
| [#58949](https://github.com/sgl-project/sglang/pull/58949) | @metamergebot | disagg：上报 decode 已预留 KV 的 prefill bootstrap 请求 |
| [#58968](https://github.com/sgl-project/sglang/pull/58968) | @weireweire | disagg：泛化非阻塞 decode metadata readback + ZMQ send_metadata 下放 |
| [#58966](https://github.com/sgl-project/sglang/pull/58966) | @metamergebot | pd：最后一次 KV send 的 host index copies 先于 forward 排队 |

**投机解码 / DLLM / 调度 / 其他**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58998](https://github.com/sgl-project/sglang/pull/58998) | @zhaoyizhang-ai | speculative：NGRAM 自适应投机解码支持 |
| 🚧 [#59064](https://github.com/sgl-project/sglang/pull/59064) | @wes-lyu | spec：结构化输出的 Grammar-as-a-Drafter（GaaD）独立解码 |
| 🆕 [#59193](https://github.com/sgl-project/sglang/pull/59193) | @qilong-cs | dllm：连续扩散语言模型的高效服务 |
| [#58942](https://github.com/sgl-project/sglang/pull/58942) | @Monstertail | dllm：Gemma4Renoise 去噪按 TP rank 分区 |
| [#58986](https://github.com/sgl-project/sglang/pull/58986) / [#58970](https://github.com/sgl-project/sglang/pull/58970) | @NingLee / @Miya-315 | scheduler：prefill 预算精确适配 / decode retraction 后恢复 FCFS 到达序 |
| [#58924](https://github.com/sgl-project/sglang/pull/58924) | @xiedeyantu | scheduler：shortest-prefill-first 排名复用 prompt ids |
| [#59023](https://github.com/sgl-project/sglang/pull/59023) | @blankhoney | [NVIDIA] moe：0-bit-diff SM89+ 融合 SwiGLU + block-128 FP8 量化 |
| [#58979](https://github.com/sgl-project/sglang/pull/58979) / [#58978](https://github.com/sgl-project/sglang/pull/58978) | @yz-wqf | flashinfer：DFlash 滑窗+全 KV index gather 融合 / 从 host lengths 规划 |
| [#59154](https://github.com/sgl-project/sglang/pull/59154) | @Ronnie-Rui | EAGLE tree-build 扫描限界 + int64 加宽 |
| [#59198](https://github.com/sgl-project/sglang/pull/59198) | @Ronnie-Rui | quantization：WNA16 Marlin MoE 原地重排 + AWQ ZP 免 host sync |
| 🆕 [#58887](https://github.com/sgl-project/sglang/pull/58887) / [#58880](https://github.com/sgl-project/sglang/pull/58880) | @metamergebot | rust-server：多模态输入免 /generate 处理（highest-priority）/ 异步多模态 offload 与状态携带错误 |
| 🆕 [#59055](https://github.com/sgl-project/sglang/pull/59055) / [#59075](https://github.com/sgl-project/sglang/pull/59075) / [#58914](https://github.com/sgl-project/sglang/pull/58914) | 多人 | multimodal/router：tokenizer worker 绑定 GPU / Qwen3.8·GLM-5.3·Kimi-K3 media affinity / 视觉 token 计数参与路由分桶 |
| 🆕 [#59065](https://github.com/sgl-project/sglang/pull/59065) | @Bo-Vincent | sgl-router：支持无初始 worker 启动 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#58898](https://github.com/sgl-project/sglang/pull/58898) | ergo | [NVIDIA] ModelOpt NVFP4 routed experts 支持 |
| [#54808](https://github.com/sgl-project/sglang/pull/54808) / [#54806](https://github.com/sgl-project/sglang/pull/54806) / [#54789](https://github.com/sgl-project/sglang/pull/54789) | ergo ✅ | 融合 kernel + 序列并行 prefill + token 缓存 / FlashInfer Prims-TS MoE 后端 / MXFP4 非门控 ReLU2 runner |
| [#58264](https://github.com/sgl-project/sglang/pull/58264) / [#56306](https://github.com/sgl-project/sglang/pull/56306) / [#55140](https://github.com/sgl-project/sglang/pull/55140) | muse-spark ✅ | MegaMoE symmetric buffer 跨精度共享 / prefill FP8 GEMM 按配方宽度 / DFlash 上下文投影提前到 SP gather 前 |
| [#59163](https://github.com/sgl-project/sglang/pull/59163) / [#59162](https://github.com/sgl-project/sglang/pull/59162) | Step5 | 稀疏注意力支持 fp8_e4m3 KV cache / Vision Encoder 支持 |
| [#58945](https://github.com/sgl-project/sglang/pull/58945) | MoE 配置 | H20 BF16 Triton MoE（Qwen4-35B-A3B，TP8） |
| [#59156](https://github.com/sgl-project/sglang/pull/59156) | gemma4 | tied embed_tokens 走 VocabParallelEmbedding 分片 |
| [#58937](https://github.com/sgl-project/sglang/pull/58937) ⚠️ | XPU | 回退「XPU graph 完整支持」（#54689，同日进出） |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（14）

**[#26587](https://github.com/vllm-project/vllm-ascend/pull/26587) KV Cache：修复 DSv4.1 producer DCP 的布局解析启动崩溃**　`✅`　`@Angazenn`

PCP>1 且 DCP>1 时 DSv4.1 启动即崩：#25265 的单 layer-major 物理打包与 #25388 的布局假设相互作用所致；昨日 draft 今日合入。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26733](https://github.com/vllm-project/vllm-ascend/pull/26733) | @Hartwell666 | LoRA：修 DSv4 projected compressor history 读取（Triton Ascend，A3 nightly 19 case 失败根因） |
| [#26622](https://github.com/vllm-project/vllm-ascend/pull/26622) | @CeruleanRaven | MRV2：prefill 排空后 eager MTP dummy DP sync 修复（v0.34.0 backport） |
| [#26720](https://github.com/vllm-project/vllm-ascend/pull/26720) | @dianWang325 | SpecDecode：修 A5 上 suffix corpus voting 编译 |
| [#26372](https://github.com/vllm-project/vllm-ascend/pull/26372) | @rikakuhi | 950DT 1P1D 与 Memcache 设置统一（main 分支，昨日合入的是其 v0.34.0 backport） |

DS 文档批（合入）：Flash W4A8/MXFP checkpoint 统一到 1214（[#26690](https://github.com/vllm-project/vllm-ascend/pull/26690)/[#26691](https://github.com/vllm-project/vllm-ascend/pull/26691)/[#26692](https://github.com/vllm-project/vllm-ascend/pull/26692) 三分支）、1214 recipe 覆盖 950DT/910C/910B（[#26244](https://github.com/vllm-project/vllm-ascend/pull/26244)）、A3 W4A8 presets 同步主教程（[#26502](https://github.com/vllm-project/vllm-ascend/pull/26502)）、950DT EP 设置与 CPU 绑定修正（[#26644](https://github.com/vllm-project/vllm-ascend/pull/26644)）。

### A2 · DeepSeek 相关 · 新提出（9）

**🚧 [#26619](https://github.com/vllm-project/vllm-ascend/pull/26619) DeepSeek-V4.1：修复 950 上 QW/PCP 的 Flash MXFP8 权重重载**　`🚧`　`@wang2001-hust`

**🚧 [#26614](https://github.com/vllm-project/vllm-ascend/pull/26614) KV Cache：DeepSeek V4 / V4.1 恢复 BLNHC**　`🚧`　`@real-CLiang`

**🚧 [#26609](https://github.com/vllm-project/vllm-ascend/pull/26609) DeepSeek V4.1：PCP C2 metadata 跨 decode steps 复用**　`🚧`　`@zzy-6666`

**🚧 [#26758](https://github.com/vllm-project/vllm-ascend/pull/26758) DeepSeek-V4.1：设备端图像归一化（BF16 parity）**　`🚧`　`@lcg1215`

**🆕 [#26743](https://github.com/vllm-project/vllm-ascend/pull/26743) DeepSeek-V4 vision attention：SDPA 输入批处理**　`🆕`　`@Cold-E`

**🆕 [#26666](https://github.com/vllm-project/vllm-ascend/pull/26666) SpecDecode：纯 KV producers 的 opt-in prefill MTP cache-only 模式**　`🆕`　`@pbhfcycssjlmm`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26803](https://github.com/vllm-project/vllm-ascend/pull/26803) / 🚧 [#26797](https://github.com/vllm-project/vllm-ascend/pull/26797) | @rikakuhi | 950DT Prefill EPLB 启用并精简部署指南（main + v0.34.0） |
| 🚧 [#26734](https://github.com/vllm-project/vllm-ascend/pull/26734) | @pgzddxx | 950DT DeepInfer 1P1D 与 Memcache 部署文档 |
| [#26728](https://github.com/vllm-project/vllm-ascend/pull/26728) | @xiaobang2019 | 修 DSv4-Flash 教程的 Mooncake Store SSD offload 锚点 |

### B1 · 公共模块 · 已合入（精选）

**组件 / 基线版本更迭**

| PR | 要点 |
| --- | --- |
| [#26837](https://github.com/vllm-project/vllm-ascend/pull/26837) | v0.35.0rc：MemCache 与 MemFabric hybrid 回退到 1.3.1（稳定化；此前 bump 到 1.3.2.dev 见 [#26681](https://github.com/vllm-project/vllm-ascend/pull/26681)） |
| [#26791](https://github.com/vllm-project/vllm-ascend/pull/26791) / [#26673](https://github.com/vllm-project/vllm-ascend/pull/26673) | CANN 基线：9.3.0_20261217171500 bump / 9.2.5 切换 |
| [#26767](https://github.com/vllm-project/vllm-ascend/pull/26767) | FlashInfer Ascend 升级 0.1.0b2（v0.34.0） |
| [#26447](https://github.com/vllm-project/vllm-ascend/pull/26447) | torch-npu 升级 2.13.0.post1+dev20261216（main） |
| [#26808](https://github.com/vllm-project/vllm-ascend/pull/26808) | CANN 基础镜像从 quay.io 切换到 SWR |

**修复 / 重构**

| PR | 作者 | 要点 |
| --- | --- | --- |
| **[#26201](https://github.com/vllm-project/vllm-ascend/pull/26201)** | @zhiyu-wa | **Breakable ACLGraph 1/N：覆盖上游 Breakable Graph allowlist**（新系列起点） |
| [#26695](https://github.com/vllm-project/vllm-ascend/pull/26695) / [#26742](https://github.com/vllm-project/vllm-ascend/pull/26742) | @AJF-cmd | platform bootstrap 期导入 flashinfer 使服务能找到 QFA 算子（main + cherry-pick） |
| [#26686](https://github.com/vllm-project/vllm-ascend/pull/26686) | @zhenwenqi2024 | HiSparse：修 tuple-aware Triton Ascend 下的回收块 launch |
| [#26599](https://github.com/vllm-project/vllm-ascend/pull/26599) | @Lethobenthos20 | Scheduler：prefix caching 下防 Mamba 块对齐裁剪投机 padding 触发 decode graph 回退 |
| [#26254](https://github.com/vllm-project/vllm-ascend/pull/26254) | @Liamup777 | EPLB：950 降低 AllGather load counting 开销（昨日新提今日合入） |
| [#26256](https://github.com/vllm-project/vllm-ascend/pull/26256) | @Wyz-134 | 修 HIXL 发现并恢复 GLM-5.3 Flash PD 到 A5 套件 |
| [#25667](https://github.com/vllm-project/vllm-ascend/pull/25667) | @recky-c | KV Cache：迁移 GLM-5.3-Flash 并统一 GLM KV cache 分配（重构） |

### B2 · 公共模块 · 新提出（精选）

**🆕 MoonEP 专家负载均衡（950）**

**[#26722](https://github.com/vllm-project/vllm-ascend/pull/26722) MoonEP：Ascend 950 专家负载均衡**　`🆕`　`@RainyStone`

**EPLB / 专家卸载**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#26667](https://github.com/vllm-project/vllm-ascend/pull/26667) | @sokosad | EPLB：MRV2 上跨层分配专家副本 |
| [#26617](https://github.com/vllm-project/vllm-ascend/pull/26617) | @Arno-Barry | EPLB：降低 STAIR 搜索默认值加快规划 |
| [#26714](https://github.com/vllm-project/vllm-ascend/pull/26714) | @lqh-hh | 容错 scale-down 期间 EPLB worker 优雅停止 |
| 🚧 [#26729](https://github.com/vllm-project/vllm-ascend/pull/26729) / [#26618](https://github.com/vllm-project/vllm-ascend/pull/26618) | @xiaoxiaozhou33 | MoE：prefill 静态专家 offload（full layer buffers）/ 多设备 prefill 支持 |
| [#26736](https://github.com/vllm-project/vllm-ascend/pull/26736) | @pb19834141522-a11y | MoE：A3 fused MC2 的 W4A8 专家权重预打包 |

**HiSparse / KV Pool / Mooncake**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26653](https://github.com/vllm-project/vllm-ascend/pull/26653) | @Shichang-Zhang | HiSparse：经 RoCE 的 Mooncake PD 传输 |
| 🆕 [#26615](https://github.com/vllm-project/vllm-ascend/pull/26615) | @Shichang-Zhang | HiSparse：Decode Mooncake Host 分配 |
| 🚧 [#26612](https://github.com/vllm-project/vllm-ascend/pull/26612) / [#26611](https://github.com/vllm-project/vllm-ascend/pull/26611) | @LifeOfCoffee | HiSparse：per-rank MemFabric host pools 静态大页（main + v0.34.0） |
| [#26786](https://github.com/vllm-project/vllm-ascend/pull/26786) | @LifeOfCoffee | HiSparse：MemFabric pools 请求 host 共享内存 |
| [#26799](https://github.com/vllm-project/vllm-ascend/pull/26799) | @Zyang123123 | KV Pool：本地前缀缓存禁用时保留 AscendStore Mamba checkpoints |
| [#26698](https://github.com/vllm-project/vllm-ascend/pull/26698) / [#26676](https://github.com/vllm-project/vllm-ascend/pull/26676) / [#26682](https://github.com/vllm-project/vllm-ascend/pull/26682) | 多人 | AscendStore：失败存在检查后跳过 saves / 同步批量 load 期间 pin blobs 读租约 / qos_priority 走 HIXL dotted key |
| 🆕 [#26806](https://github.com/vllm-project/vllm-ascend/pull/26806) / [#26801](https://github.com/vllm-project/vllm-ascend/pull/26801) | @wangxiaoteng888 | 旧 Mooncake connector 用户迁移到 MooncakeConnectorV2 的警告（main + v0.35.0） |
| 🚧 [#26705](https://github.com/vllm-project/vllm-ascend/pull/26705) | @wangxiaoteng888 | MooncakeV2：pull round-robin 带 DP 起始偏移跨队列项保持 |

**Triton 算子 / Qwen4 / 新模型 / 版本**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26833](https://github.com/vllm-project/vllm-ascend/pull/26833) / [#26739](https://github.com/vllm-project/vllm-ascend/pull/26739) | @LostFox11 | Triton：高并发 decode 的 IndexPool 批选择（两份同题，注意收敛） |
| 🆕 [#26868](https://github.com/vllm-project/vllm-ascend/pull/26868) | @tgrhn | Ops：950 上 Triton 融合 tanh GELU 与乘法 |
| [#26775](https://github.com/vllm-project/vllm-ascend/pull/26775) | @yingyingzizi | Triton：A5 上 MiniMax-M3.1 QK norm/RoPE/cache 写 tiling |
| [#26680](https://github.com/vllm-project/vllm-ascend/pull/26680) / [#26678](https://github.com/vllm-project/vllm-ascend/pull/26678) | @Yunt1 | Qwen4Exp：hc_gate_mix+DynamicQuant 融合 / PLE n-gram context gather Triton 向量化 |
| [#26637](https://github.com/vllm-project/vllm-ascend/pull/26637) | @pbhfcycssjlmm | Qwen4Exp：A3 opt-in 4KB QSA KV slot 对齐 |
| [#26760](https://github.com/vllm-project/vllm-ascend/pull/26760) | @frankliee | HY4 Flash：A2 支持 BF16/FP16/动态 W8A8 |
| 🆕 [#26762](https://github.com/vllm-project/vllm-ascend/pull/26762) | @chenzhh69 | attention：支持 Step3.7 flash-attention（FA_v1） |
| 🆕 [#26874](https://github.com/vllm-project/vllm-ascend/pull/26874) | @do420 | 新模型：Mistral 5 Nano（NemoChonk）登陆 Ascend |
| 🆕 [#26800](https://github.com/vllm-project/vllm-ascend/pull/26800) | @do420 | Elephant-1 / Mammoth-1 启用 PrefixLM |
| [#26839](https://github.com/vllm-project/vllm-ascend/pull/26839) / [#26838](https://github.com/vllm-project/vllm-ascend/pull/26838) | @weiguihua2 | **v0.34.0 发布准备**（main + release 分支） |
| 🚧 [#26788](https://github.com/vllm-project/vllm-ascend/pull/26788) / [#26787](https://github.com/vllm-project/vllm-ascend/pull/26787) | @Angazenn | vLLM PR #61452 原生迁移 1B/1C：attention·TurboQuant·V2 metadata 与 310P·HiSparse·KV transfer 迁移到原生 KVCacheGroup |
| [#26658](https://github.com/vllm-project/vllm-ascend/pull/26658) | @wenshanchao | Worker：保留 eager dummy query shape 并 reland MRV2 sampler warm-up |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#26782](https://github.com/vllm-project/vllm-ascend/pull/26782) | MiniMax | M3 复用 GBSA 输出与序列并行 buffer |
| [#26775](https://github.com/vllm-project/vllm-ascend/pull/26775) | MiniMax | A5 上 QK norm/RoPE/cache 写 Triton tiling |
| [#26830](https://github.com/vllm-project/vllm-ascend/pull/26830) | Qwen4 | v0.35.0rc backport：QSA INT8 key/query 半步舍入修复（#26702） |
| [#26626](https://github.com/vllm-project/vllm-ascend/pull/26626) | Qwen4Exp | KV producers 原生 C8 Union GBSA prefill |
| [#26634](https://github.com/vllm-project/vllm-ascend/pull/26634) / [#26633](https://github.com/vllm-project/vllm-ascend/pull/26633) | Qwen4Exp | A3 BF16 prefill HC 残差更新融合 / BF16 专家分片合并单 all-gather |
| [#26711](https://github.com/vllm-project/vllm-ascend/pull/26711) / [#26710](https://github.com/vllm-project/vllm-ascend/pull/26710) | 验证 | Kanana-2-v-decide 3B / Nemotron 3.5 Decision 8B 上 Ascend 验证 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
