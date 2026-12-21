---
title: "sglang & vllm-ascend PR 日报 2026-12-21"
date: 2026-12-21 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-20 08:00 → 2026-12-21 08:00（UTC+8，周日）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 223 | 78 | 17 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 109 | 68 | 13 |

- **sgl-project/sglang（周日回落）**：DSv4.1-Flash 在 Hopper 的 verification 与 MXFP4 serving 提速合入；AMD gfx942 DeepSeek fused block-scale GEMM 系列连投（R1 qkv_a_proj 1.62–3.37×、MoE 路由 1.28× 等）；🚧 NPU 上 DSv4.1 图像输入支持；diffusion 子系统约 15 连融合/重构风暴（@nankingjing/@BBuf/@mickqian）。
- **vllm-project/vllm-ascend**：**DSv4 Hash-MoE 跨 pipeline stage token IDs 修复合入**；⚠️ v0.34.0 上 wo_a BF16 直接重载（#26410）**当日被回退**，分组 NZ storage 路线接续；KV Pool 三连修复与 Mooncake/Memcache 传输 QoS 默认 4；HiSparse A5 packed C8 decode refill 重叠落地。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（2）

**[#59930](https://github.com/sgl-project/sglang/pull/59930) [NVIDIA] dsv41-flash：Hopper 上加速 verification 与 MXFP4 serving**　`✅`　`@BBuf`

当日提出当日合入。

**[#59086](https://github.com/sgl-project/sglang/pull/59086) kernels：SM120 MLA dispatch 与投机验证 setup 共享**　`✅`　`@BBuf`

三个 SM120 MLA 后端重复传递相同十个 decode 参数、测试重复 batch/CUDA Graph 设置——统一后 16 文件净删 1,038 行（12-15 新提今日合入，重构）。

### A2 · DeepSeek 相关 · 新提出（15）

**AMD gfx942 DeepSeek fused block-scale GEMM 系列（@kevinwang-gfx9 连投）**

| PR | 要点 |
| --- | --- |
| 🆕 [#59969](https://github.com/sgl-project/sglang/pull/59969) | DeepSeek-V3/R1 MoE routing/sorting/FP8 quant 1-24 tokens（bit-identical，1 token 每层 1.28×） |
| 🚧 [#59949](https://github.com/sgl-project/sglang/pull/59949) | [AMD] dsa：GLM dense prefill indexer 用 FlyDSL fp8_mqa_logits 打分（gfx942） |
| 🚧 [#59785](https://github.com/sgl-project/sglang/pull/59785) | [AMD] dsa：k-pool prefill indexer 用 FlyDSL fp8_mqa_logits 打分（gfx942） |

#### NVIDIA dsv41 Hopper 系列（@zijiexia 连投）

| PR | 要点 |
| --- | --- |
| [#59797](https://github.com/sgl-project/sglang/pull/59797) | dsv41：Hopper verification stats 延迟到 sparse attention 阶段 |
| [#59795](https://github.com/sgl-project/sglang/pull/59795) | dsv41：小 Hopper WO-A 输出按 token-major 写出 |
| 🚧 [#59799](https://github.com/sgl-project/sglang/pull/59799) | dsv41：Hopper 逆 RoPE 与稀疏验证 merge 融合 |
| 🚧 [#59796](https://github.com/sgl-project/sglang/pull/59796) | dsv41：Hopper 中间 decoder SWA replay tails 裁剪 |

#### NPU / 修复 / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#59860](https://github.com/sgl-project/sglang/pull/59860) | @AkiYangDev | [NPU] deepseek_v41：支持图像输入（Ascend） |
| 🆕 [#59816](https://github.com/sgl-project/sglang/pull/59816) | @vstone-w | [NPU] deepseek-v4.1：prefill CP 下支持 decoder tail graphs 与 bounded replay |
| 🆕 [#59894](https://github.com/sgl-project/sglang/pull/59894) | @zhaoyizhang-ai | startup：DeepGEMM JIT 预编译提前到 FlashInfer autotune 之前 |
| 🆕 [#59945](https://github.com/sgl-project/sglang/pull/59945) | @Pranavv-dev | function_call：保留与 DeepSeek-V3 tool call 同 chunk 的流式文本 |
| 🚧 [#59825](https://github.com/sgl-project/sglang/pull/59825) | @amd-tianlwan | [AMD] GLM-5.3-Flash：KDA verify tile 收窄 + decode 期 MoE/MLP launch 削减（gfx942） |
| 🚧 [#59786](https://github.com/sgl-project/sglang/pull/59786) | @amd-tianlwan | [AMD] fp8：GLM-5.3 与 MiniMax-M3.1 decode 的 fp8 量化并入 block-scale GEMM |
| 🆕 [#59892](https://github.com/sgl-project/sglang/pull/59892) | @ix-48 | spec：path-less NEXTN 计入 bundled MTP draft KV（修复） |
| [#59834](https://github.com/sgl-project/sglang/pull/59834) | @hachimitu-6221 | [Doc] cookbook：Qwen4 在 H100/L20 的高并发 MTP 实测结果 |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59961](https://github.com/sgl-project/sglang/pull/59961) | @Oasis-Git | mem_cache：CUDA VMM 捕获后 mamba state pool sizing（post-capture sizing 系列收尾） |
| [#59853](https://github.com/sgl-project/sglang/pull/59853) | @mickqian | multimodal：削减 VLM pre-forward host 延迟（token 展开、特征哈希、IPC/VMM lease 回收） |
| [#59854](https://github.com/sgl-project/sglang/pull/59854) | @mickqian | vision：NeoX ViT RoPE Triton 融合并缓存不变网格几何 |
| [#59856](https://github.com/sgl-project/sglang/pull/59856) | @mickqian | linear_attn：CuteDSL GDN prefill 返回中间 chunk states 供 Mamba prefix 追踪 |
| [#59451](https://github.com/sgl-project/sglang/pull/59451) | @JustinTong0323 | scheduler：opt-in ignore_stop_in_reasoning（Anthropic 默认）+ 精确 stop 裁剪（12-14 新提今日合入） |
| [#59736](https://github.com/sgl-project/sglang/pull/59736) | @ch-wan | disaggregation：PD retraction 前先结算 pending decode 结果 |
| [#59641](https://github.com/sgl-project/sglang/pull/59641) | @ch-wan | scheduler：恢复 retracted 请求时保留输出历史 |
| [#59821](https://github.com/sgl-project/sglang/pull/59821) | @mickqian | disaggregation：恢复被 retract 请求时使用全新 KV transfer room（12-16 新提今日合入） |
| [#58401](https://github.com/sgl-project/sglang/pull/58401) | @Syan-lin | disaggregation：丢弃已清 room 的迟到 TransferInfo 防孤儿泄漏（12-15 新提今日合入） |
| [#59521](https://github.com/sgl-project/sglang/pull/59521) | @livingshade | pd：tv1 TRANSFER index 解析与 Mori 共享（重构） |

### B2 · 公共模块 · 新提出（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59896](https://github.com/sgl-project/sglang/pull/59896) | @zhaoyizhang-ai | attention：新增 cuDNN attention backend |
| 🆕 [#59810](https://github.com/sgl-project/sglang/pull/59810) | @ZhouYuxuanYX | spec：sampled EAGLE draft trees 支持 Tree block verification（Tree HSD） |
| 🆕 [#59809](https://github.com/sgl-project/sglang/pull/59809) | @ZhouYuxuanYX | spec：sampled EAGLE draft trees（topk>1）+ 拒绝采样 |
| 🆕 [#59807](https://github.com/sgl-project/sglang/pull/59807) | @akhilg-nv | hicache：独占 L3 新增 victim_l3 存储后端 |
| [#59874](https://github.com/sgl-project/sglang/pull/59874) | @rinceyuan | qsa：grouped 4-row decode MQA kernel 扩展到 SM80+ 与小 batch |
| [#59824](https://github.com/sgl-project/sglang/pull/59824) | @rinceyuan | kernels：小 batch 长行的 Multi-CTA 并行 fast_topk |
| [#59976](https://github.com/sgl-project/sglang/pull/59976) | @Oasis-Git | server_args：auto KV sizing 并行白名单按模型划分 |
| [#59829](https://github.com/sgl-project/sglang/pull/59829) | @zhengshuomm | constrained：grammar 只在 TP leader 执行，all_reduce(MIN) 换 broadcast |
| [#59978](https://github.com/sgl-project/sglang/pull/59978) 🚧 | debug_utils | 记录并用 Engine 回放单步 greedy decode |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#59929](https://github.com/sgl-project/sglang/pull/59929) / [#59918](https://github.com/sgl-project/sglang/pull/59918) / [#59917](https://github.com/sgl-project/sglang/pull/59917) | diffusion 融合风暴 | @nankingjing 单日 15+ 连：HunyuanVideo15 VAE、HunyuanImage3 RoPE、Magi2 TurboVAE、Kandinsky6、Sana/Sana-video2、Wan/Wan-animate、LTX2、Cosmos3、HunyuanVideo、Hidream-o1、Mova、Flux2/3、Krea2 等逐一 Triton/kernel 融合 |
| [#59951](https://github.com/sgl-project/sglang/pull/59951) | diffusion ✅ | MiniMax-H3 online AdaLN 默认开启 + 安全防护 |
| [#59897](https://github.com/sgl-project/sglang/pull/59897) / [#59895](https://github.com/sgl-project/sglang/pull/59895) | sensosenova ✅ | 引导高质量请求对回放 / 成对 CFG 投影直写输出 |
| [#59229](https://github.com/sgl-project/sglang/pull/59229) / [#59403](https://github.com/sgl-project/sglang/pull/59403) / [#59376](https://github.com/sgl-project/sglang/pull/59376) / [#59907](https://github.com/sgl-project/sglang/pull/59907) / [#56061](https://github.com/sgl-project/sglang/pull/56061) / [#55118](https://github.com/sgl-project/sglang/pull/55118) | diffusion/kernel ✅ | Wan NVFP4 大投影 bias tiling（SM103）/ Anima BF16 erf GELU 查找（SM103）/ Flux2 RoPE 载荷共享（SM103）/ Qwen-Image 单行文本 prefill 可捕获 / MAGI-2 Refiner Hopper 优化 / SM120 FA4 ldmatrix 相对偏置 |
| [#51672](https://github.com/sgl-project/sglang/pull/51672) | Hy4 ✅ | 模型与 DFly 投机解码支持 |
| [#52498](https://github.com/sgl-project/sglang/pull/52498) | XPU | topk>1 投机解码 + paged KV + XPU graphs（Intel） |
| [#59812](https://github.com/sgl-project/sglang/pull/59812) | Kimi ✅ | 共享视觉注意力后端选择与自动支持 |
| [#59943](https://github.com/sgl-project/sglang/pull/59943) | ARM64 | i8mm GEMM INT8 权重预打包 |
| [#59941](https://github.com/sgl-project/sglang/pull/59941) / [#57453](https://github.com/sgl-project/sglang/pull/57453) | rust | Rust 前端 crates 升级 HF tokenizers 1.0.0 / Dynamo 前端 crates 升级 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（10）

**[#26945](https://github.com/vllm-project/vllm-ascend/pull/26945) DeepSeek V4：Hash-MoE 后续 pipeline stage 保留 token IDs**　`✅`　`@Xuyzhen`

纯文本 DSv4 在首段之后的 stage 持有 Hash-MoE 层时启动即崩：MRV2 默认清空这些 stage 的 `input_ids`，而 Hash-MoE 的 `tid2eid` 行选择需要原始 token IDs。昨日新提今日合入。

**⚠️ v0.34.0：wo_a BF16 直接重载方案当日回退**

昨日合入的 #26410（BF16 直接重载保留 wo_a storage）今日在 v0.34.0 上被回退（[#27299](https://github.com/vllm-project/vllm-ascend/pull/27299)/[#27300](https://github.com/vllm-project/vllm-ascend/pull/27300)），改走分组 wo_a NZ storage 路线——🚧 [#27301](https://github.com/vllm-project/vllm-ascend/pull/27301)（#26487 的 v0.34.0 backport）已排队接续。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27235](https://github.com/vllm-project/vllm-ascend/pull/27235) | @rikakuhi | Engram：DeepEP 找不到本地域时回退 HostRegister UVA（v0.35.0rc） |
| [#27234](https://github.com/vllm-project/vllm-ascend/pull/27234) / [#27231](https://github.com/vllm-project/vllm-ascend/pull/27231) | @caozq99 | KV Pool：记录 layerwise KV 与 DSpark prefix 失败日志（main + v0.34.0） |
| [#27254](https://github.com/vllm-project/vllm-ascend/pull/27254) / [#27257](https://github.com/vllm-project/vllm-ascend/pull/27257) | @hechengkai | docs：解释 DCP 末块的局部前缀缓存未命中（main + v0.34.0） |
| [#27255](https://github.com/vllm-project/vllm-ascend/pull/27255) / [#27256](https://github.com/vllm-project/vllm-ascend/pull/27256) | @zouyida2052 | KV Pool：Mooncake 与 Memcache 传输 QoS 默认 4（main + v0.34.0） |
| [#27259](https://github.com/vllm-project/vllm-ascend/pull/27259) | @tangdafu | memfabric/memcache hybrid 升级 1.5.0.dev20261219 |

### A2 · DeepSeek 相关 · 新提出（3）

**🚧 [#27301](https://github.com/vllm-project/vllm-ascend/pull/27301) v0.34.0：保留分组 DSv4.1 wo_a NZ storage（backport #26487）**　`🚧`　`@GDzhu01`（接替被回退的 #26410，见 A1）

**🚧 [#27313](https://github.com/vllm-project/vllm-ascend/pull/27313) GLM-5.3-Flash：A2 上 MTP RMSNorm 权重跨 prefill 行复用**　`🚧`　`@WEIXILIN0307`

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#23973](https://github.com/vllm-project/vllm-ascend/pull/23973) | @LZZhang-HW | HiSparse：A5 packed C8 decode refill 与 attention 重叠 + follower KV 预取 |
| [#26919](https://github.com/vllm-project/vllm-ascend/pull/26919) | @bowgneo | KV Pool：跨 prefill chunk 免重复 Mooncake 前缀读（v0.34.0，main 版昨日已合入） |
| [#27309](https://github.com/vllm-project/vllm-ascend/pull/27309) | @zouyida2052 | KV Pool：未调度异步加载跳过 saves（v0.34.0 cherry-pick） |

### B2 · 公共模块 · 新提出（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27287](https://github.com/vllm-project/vllm-ascend/pull/27287) | @pbhfcycssjlmm | PD Proxy：decode 侧前缀亲和 + 均衡 LRU 放置 |
| [#27333](https://github.com/vllm-project/vllm-ascend/pull/27333) | @jiayaozhang | routed-experts 捕获的 TP all_gather 每步只批处理一次 |
| [#27330](https://github.com/vllm-project/vllm-ascend/pull/27330) | @WEIXILIN0307 | GLM-5.3-Flash：DFlash 辅助状态提前到序列并行 gather 之前投影 |
| [#27324](https://github.com/vllm-project/vllm-ascend/pull/27324) | @pbhfcycssjlmm | SpecDecode：剪枝不可达的 dynamic-K draft decode ACL graphs |
| [#27323](https://github.com/vllm-project/vllm-ascend/pull/27323) 🚧 | @YujianGuo | SFA：A2 上融合复制式 DCP indexer slot mapping |
| [#27315](https://github.com/vllm-project/vllm-ascend/pull/27315) / [#27314](https://github.com/vllm-project/vllm-ascend/pull/27314) 🚧 | @lcz479 | SpecDecode：Qwen4Exp DSpark/DFlash2 辅助状态跨 pipeline stage 中继 |
| [#27308](https://github.com/vllm-project/vllm-ascend/pull/27308) | @WEIXILIN0307 | GLM-5.3-Flash：KDA 输出 buffer 复用给 gated RMSNorm |
| [#27261](https://github.com/vllm-project/vllm-ascend/pull/27261) | @pbhfcycssjlmm | 2 MiB 对齐 KV cache 切片重定基零 storage_offset，静态 kernel 缓存可复用 |
| [#27250](https://github.com/vllm-project/vllm-ascend/pull/27250) | @pbhfcycssjlmm | Compilation：VLLM_DISABLE_COMPILE_CACHE 与 static_kernel_compile_jobs 接入 npugraph_ex |
| [#27306](https://github.com/vllm-project/vllm-ascend/pull/27306) | @tgrhn | Mistral 5：opt-in packed MXFP4 expert GMM |
| [#27298](https://github.com/vllm-project/vllm-ascend/pull/27298) | @wangyao-i | **A6（ascend960）build 脚手架**、自定义算子配置与 HardwareProfile 门控 |
| [#27295](https://github.com/vllm-project/vllm-ascend/pull/27295) | @anyayaan | 310P 支持 compressed-tensors（LLM-Compressor） |
| [#27292](https://github.com/vllm-project/vllm-ascend/pull/27292) – [#27294](https://github.com/vllm-project/vllm-ascend/pull/27294) | @joeqth | FLA 三连：chunk_o 网格 chunk-parallel / q·k L2 归一化双 launch 融合 / chunk_scaled_dot_kkt 短序列路径；另 [Qwen3-Next](https://github.com/vllm-project/vllm-ascend/pull/27294) 走 CANN rms_norm 快路径 |
| [#27310](https://github.com/vllm-project/vllm-ascend/pull/27310) | @CarterDuan | 修复 PD 分离下 EP rank 同时使用 MC2 与 AllToAllV 导致 decode 节点挂起 |
| [#27305](https://github.com/vllm-project/vllm-ascend/pull/27305) | @bupt-lxc | LoRA：跨 DP/PCP 聚合 MoE LoRA slots 并统一分布式 W8A8 dispatch |
| [#27277](https://github.com/vllm-project/vllm-ascend/pull/27277) / [#27276](https://github.com/vllm-project/vllm-ascend/pull/27276) | @bupt-lxc | Batch Invariance：beta=0 忽略输入张量 / 支持广播 matmul 与 bmm 校验 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#27265](https://github.com/vllm-project/vllm-ascend/pull/27265) | Muse Glimmer | 950DT text-only decode 的 FULL_DECODE_ONLY 验证（3/N） |
| [#27335](https://github.com/vllm-project/vllm-ascend/pull/27335) / [#27334](https://github.com/vllm-project/vllm-ascend/pull/27334) | Kimi | 非分片 GQA DSpark 跳过 host length 等待（main + v0.34.0） |
| [#27332](https://github.com/vllm-project/vllm-ascend/pull/27332) 🚧 | Kimi | DCP16 保留 FP32 local QLI scores |
| [#27286](https://github.com/vllm-project/vllm-ascend/pull/27286) 🚧 | DSpark | v0.34.0：DSpark graph replay 保持 FA3 tiling storage 稳定 |
| [#27329](https://github.com/vllm-project/vllm-ascend/pull/27329) – [#27327](https://github.com/vllm-project/vllm-ascend/pull/27327) | Kimi docs | K3.1 Pro A3 PD 对齐 16 节点 8P+8D 教程 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
