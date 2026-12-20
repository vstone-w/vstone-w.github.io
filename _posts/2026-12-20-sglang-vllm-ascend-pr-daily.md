---
title: "sglang & vllm-ascend PR 日报 2026-12-20"
date: 2026-12-20 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-19 08:00 → 2026-12-20 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 223 | 78 | 32 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 109 | 68 | 11 |

- **sglang 侧**：**@vstone-w 一天连投 9 条 Ascend DSv4.1 优化**（DSpark verify 输入融合、MegaMoE 输入准备融合、engram 残差门控/固定宽 verify hash、A3 BF16 cache 写融合等）；AMD gfx942 DeepSeek GEMM 系列五连（最高 8.5×）；🚧 SymmEP 零依赖 NVLink EP all-to-all 引擎；Live Update、FlashInfer MegaMoE on Rubin 与原生 web search 三路由全部落地。
- **vllm-ascend 侧**：**QFA flashinfer 导入修复闭环**（回退后 re-apply 今日合入）；FlashInfer Ascend 连升 **0.1.0b4**；🚧 Sleep Mode 跨睡眠恢复 ACL 图、AscendStore 直连 3FS；DeepSeek-V4.1 文档与配方批量收敛到 1017 checkpoint。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（5）

**[#58442](https://github.com/sgl-project/sglang/pull/58442) [Ascend] hicache：DeepSeek V4 页 slot indices 跨 H2D 层复用**　`✅`　`@xiedeyantu`

`load_to_device_per_layer()` 原先每层重复计算 host/device 页 slot 索引（页索引转换、torch.arange、逐元素运算）；物理传输索引整批不变，现跨层复用。昨日新提今日合入。

**[#58069](https://github.com/sgl-project/sglang/pull/58069) mistral-large-4：DSA indexer 融合、KV-sharing disagg transfer 精简、PCP NoPE 修复**　`✅`　`@vincentzed`

SM100 上 9 个共享 KV 消费层的 latent buffer 可省略（原先破坏 Mooncake/NIXL 传输与 host-pool offload）、18 个 NoPE 层跳过融合 indexer 与 MLA FP8 Q prep、q_input_norm 与 SSMax 融合——三问题一并修复（12-15 新提今日合入）。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#54891](https://github.com/sgl-project/sglang/pull/54891) | @wjinxu | pd：prefill EAGLE/MTP draft 输入与 DSA/Mamba state indices 改异步 D2H，消除调度线程阻塞同步 |
| [#52616](https://github.com/sgl-project/sglang/pull/52616) | @TamirBaydasov | [NPU] dcp：packed rank-major KV 读 + gather prime + 分块 context gathers |
| [#44129](https://github.com/sgl-project/sglang/pull/44129) | @bowenwan6 | mm：chunked prefill 每请求多模态项只编码一次 |

### A2 · DeepSeek 相关 · 新提出（25）

**Ascend DSv4.1 优化九连（@vstone-w）**

| PR | 要点 |
| --- | --- |
| 🆕 [#59754](https://github.com/sgl-project/sglang/pull/59754) | dspark：DSv4.1 统一 verify 输入准备融合（NPU） |
| 🆕 [#59769](https://github.com/sgl-project/sglang/pull/59769) | dspark：融合 V4.1 固定宽度 greedy acceptance |
| 🆕 [#59737](https://github.com/sgl-project/sglang/pull/59737) | moe：V4.1 MegaMoE 输入准备融合 |
| 🆕 [#59747](https://github.com/sgl-project/sglang/pull/59747) | moe：小 A3 graph 合并 scaled V4.1 routed experts |
| 🚧 [#59774](https://github.com/sgl-project/sglang/pull/59774) | moe：超大 DSv4.1 fused prefill 按 EP rank 分块 |
| 🆕 [#59742](https://github.com/sgl-project/sglang/pull/59742) | engram：V4.1 残差门控经模型算子融合 |
| 🆕 [#59741](https://github.com/sgl-project/sglang/pull/59741) | engram：NPU 使用 V4.1 固定宽度 verify hash |
| 🆕 [#59731](https://github.com/sgl-project/sglang/pull/59731) | dsv4：A3 融合 BF16 cache 写并清除 padded attention 行 |
| 🆕 [#59700](https://github.com/sgl-project/sglang/pull/59700) | dsv4：低压缩比 KV bounds 跨层复用 |
| 🆕 [#59776](https://github.com/sgl-project/sglang/pull/59776) | dspark：A3 draft MC2 padding 按 verified request limit 限界 |
| 🆕 [#59738](https://github.com/sgl-project/sglang/pull/59738) | dsv4：capture 页表纳入 DSpark verify block（修复） |

**AMD gfx942 DeepSeek fused block-scale GEMM 系列（@kevinwang-gfx9）**

| PR | 要点 |
| --- | --- |
| 🆕 [#59687](https://github.com/sgl-project/sglang/pull/59687) | deepseek：MLA decode prep TP8 每 GPU head 数，bit-identical（单次调用 7.6–8.5×） |
| 🆕 [#59661](https://github.com/sgl-project/sglang/pull/59661) | deepseek_v2：MLA v-absorb bmm M 1-64（含 o_proj 1.84–2.61×，bit-identical） |
| 🆕 [#59660](https://github.com/sgl-project/sglang/pull/59660) | deepseek_v2：DSv3/R1 MoE 层 64/128 token/GPU（1.19–1.26×，超 H100 SXM 物理极限） |
| 🆕 [#59759](https://github.com/sgl-project/sglang/pull/59759) | fp8：R1 qkv_a_proj 小 M（17-256）norm 量化输入 GEMM（1.62–3.37×，bit-identical） |
| 🆕 [#59597](https://github.com/sgl-project/sglang/pull/59597) | logits：BF16 lm_head decode M（1.11–1.35×；R1 M=1 达 MI300X 物理极限） |

#### NPU DSA / DCP 深化（@Sptbr 连投）

| PR | 要点 |
| --- | --- |
| 🚧 [#59659](https://github.com/sgl-project/sglang/pull/59659) | dsa：全生命周期跨层稀疏 top-k index 复用（opt-in） |
| 🚧 [#59657](https://github.com/sgl-project/sglang/pull/59657) | dsa：DCP 稀疏注意力的金字塔尾填充裁剪（opt-in） |
| 🆕 [#59655](https://github.com/sgl-project/sglang/pull/59655) | dcp：FP32 LSE 位打包进 BF16 all-to-all（MLA attention update） |
| 🆕 [#59654](https://github.com/sgl-project/sglang/pull/59654) | dcp：稀疏 index 重映射融合 Ascend Triton 与原生 sort |

#### 修复 / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59665](https://github.com/sgl-project/sglang/pull/59665) | @whybeyoung | deepseek：接受 DeepSeek API 拼写的 chat prefix completion |
| 🆕 [#59637](https://github.com/sgl-project/sglang/pull/59637) | @phphlio1 | deepseek-v4.1：prompt 已闭合 thinking 时也应用 grammar |
| 🚧 [#59645](https://github.com/sgl-project/sglang/pull/59645) | @weireweire | [WIP] DSv4.1-Flash GB300 AgentX 优化 bundle（sidebranch 集成） |
| 🆕 [#59642](https://github.com/sgl-project/sglang/pull/59642) | @fab4100 | [GH200] Flash-1214：MoE 权重暂存与 Engram 拷贝支持 pinned CPU 内存 |
| 🚧 [#59699](https://github.com/sgl-project/sglang/pull/59699) | @amd-tianlwan | [AMD] dsa：gfx942 上 GLM prefill indexer 行按 TP rank 切分 |
| 🚧 [#59583](https://github.com/sgl-project/sglang/pull/59583) | @xiuhu17 | [sglang-miles] r3：DSv4.1 强制 routed experts 并持入目录 |
| [#59649](https://github.com/sgl-project/sglang/pull/59649) | @sivajisj2 | docs：解释 FlashInfer autotuning 期间的 DeepGEMM 编译 |

### B1 · 公共模块 · 已合入（精选）

**web search 全家桶完成 / Live Update / Rubin**

**[#57388](https://github.com/sgl-project/sglang/pull/57388) / [#57387](https://github.com/sgl-project/sglang/pull/57387) entrypoints：/v1/messages 与 /v1/responses（全模型）启用原生 web_search/web_fetch**　`✅`　`@ihasdapie`（昨日 #57386 合入 chat completions，今日补齐三路由）

**[#57345](https://github.com/sgl-project/sglang/pull/57345) moe：FlashInfer MegaMoE 登陆 Rubin**　`✅`　`@akaashrp`

**[#56605](https://github.com/sgl-project/sglang/pull/56605) disagg：PP PD prefill 本地结果去 output ring 默认开启（AsyncPP 4/9）**　`✅`　`@YAMY1234`（12-15 新提今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#57508](https://github.com/sgl-project/sglang/pull/57508) | @Syan-lin | schedule_policies：批内 prefix caching 的模拟 RadixCache 换成 hash set |
| [#57942](https://github.com/sgl-project/sglang/pull/57942) | @Shunkangz | KVShard：extend 与 KV write 规划消除 host sync（12-15 新提今日合入） |
| [#55880](https://github.com/sgl-project/sglang/pull/55880) | @Ronnie-Rui | quantization：CUDA group-quant 快路径 + block INT8 linear 融合 bias |
| [#55305](https://github.com/sgl-project/sglang/pull/55305) | @Oasis-Git | server_args：KV 自动 sizing 统一进单模块 + 校验白名单（4/6） |
| [#59704](https://github.com/sgl-project/sglang/pull/59704) | @kpham-sgl | disagg：NIXL copy ranges 从 NumPy runs 构建 |
| [#59721](https://github.com/sgl-project/sglang/pull/59721) | @kpham-sgl | disagg：DCP 规划与打包归入 common/dcp（重构） |
| [#59533](https://github.com/sgl-project/sglang/pull/59533) | @metamergebot | small_copy：一个 Triton kernel 覆盖全部 batch size |

### B2 · 公共模块 · 新提出（精选）

**MoE 通信 / 布局新引擎（@007Taylor 系列扩展）**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#59594](https://github.com/sgl-project/sglang/pull/59594) | @007Taylor | moe：**SymmEP 零依赖 NVLink EP all-to-all 引擎** + 多 lane symm_workspace |
| 🚧 [#59593](https://github.com/sgl-project/sglang/pull/59593) | @007Taylor | moe：声明式 MoE 执行、权重布局与容量规划器 |
| 🚧 [#59576](https://github.com/sgl-project/sglang/pull/59576) | @007Taylor | moe：SM90 WGMMA Split-K FP8 block-128 GEMM1 + SwiGLU-quant 融合 epilogue |
| 🚧 [#59532](https://github.com/sgl-project/sglang/pull/59532) | @Li-Jicheng | moe：自动推导 DeepEP v2 dispatch token 容量默认值 |

**DP 注意力 / 通信**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#59588](https://github.com/sgl-project/sglang/pull/59588) | @yhyang201 | dp_attention：NVLink slot gather + 2-shot push slot reduce-scatter |
| [#59551](https://github.com/sgl-project/sglang/pull/59551) | @lnkerr | dp-attention：attention-TP2 对称内存 push 通信融进单双缓冲 CUDA kernel |
| 🆕 [#59606](https://github.com/sgl-project/sglang/pull/59606) | @znwang-gpu | distributed：非 P2P ROCm/CUDA 多卡的 HostShmAllreduce JIT 回退 |

**投机 / PD / 采样 / HiCache**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59568](https://github.com/sgl-project/sglang/pull/59568) | @hachimitu-6221 | speculative：跳过未读 mask 填充并限界 EAGLE zero-step mask 分配 |
| 🚧 [#59573](https://github.com/sgl-project/sglang/pull/59573) | @hachimitu-6221 | speculative：自适应 EAGLE 的 opt-in 成本感知步选择 |
| 🆕 [#59702](https://github.com/sgl-project/sglang/pull/59702) | @kpham-sgl | PD：重排分片 prefill KV 并批处理 Mooncake 扇出 |
| 🆕 [#59656](https://github.com/sgl-project/sglang/pull/59656) | @Sptbr | scheduler：Wave Prefill 调度支持时间分片 PD 隔离（opt-in） |
| 🆕 [#59750](https://github.com/sgl-project/sglang/pull/59750) | @hlFu | platforms：平台可提供 HiCache prefix cache factory |
| 🆕 [#59696](https://github.com/sgl-project/sglang/pull/59696) | @sll-coder | mem_cache：NVFP4 Mamba checkpoints 与 direct GDN 追踪 |
| [#59744](https://github.com/sgl-project/sglang/pull/59744) | @Dilrevx | beam_search：beam group 结束后缓存 prompt |

**diffusion 大重构系列（@mickqian 约 12 连，按职责拆分）**

draft：[#59712](https://github.com/sgl-project/sglang/pull/59712) runtime 并行/内存/媒体分组、[#59730](https://github.com/sgl-project/sglang/pull/59730) VLA 模块与 kernel 后端按家族分组、[#59729](https://github.com/sgl-project/sglang/pull/59729) checkpoint 读取器分组、[#59728](https://github.com/sgl-project/sglang/pull/59728) 并行执行/IPC/注意力路由分离、[#59727](https://github.com/sgl-project/sglang/pull/59727) 层传输与 offload 分离、[#59726](https://github.com/sgl-project/sglang/pull/59726) residency 规划与应用/回滚分离、[#59725](https://github.com/sgl-project/sglang/pull/59725) 视频编码移出 serving；✅ [#59723](https://github.com/sgl-project/sglang/pull/59723)/[#59724](https://github.com/sgl-project/sglang/pull/59724) 单测与 warmup/观测归组。

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#59492](https://github.com/sgl-project/sglang/pull/59492) / 🚧 [#59635](https://github.com/sgl-project/sglang/pull/59635) / 🚧 [#59636](https://github.com/sgl-project/sglang/pull/59636) | Muse Glimmer 1.5 | draft 变更合入 / Muse Glimmer 1.5 feat（draft）/ SM12x Glimmer window KV 保持 BF16 |
| [#59565](https://github.com/sgl-project/sglang/pull/59565) | mistral5 | Mistral 5 Flash Hopper 服务支持 |
| [#59536](https://github.com/sgl-project/sglang/pull/59536) / [#59534](https://github.com/sgl-project/sglang/pull/59534) / [#59763](https://github.com/sgl-project/sglang/pull/59763) / [#59762](https://github.com/sgl-project/sglang/pull/59762) | GLM-5.3-Flash (AMD) | KDA decode 1.23-1.64× / o_proj BF16 1.15-1.73× / KDA 输入投影 BF16 1.21-1.58× / shared expert FP8 GEMM |
| [#59685](https://github.com/sgl-project/sglang/pull/59685) | GLM mHC | gfx942 GLM-5.3-Flash mHC decode kernel（1.28-1.32×） |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（4）

**[#27065](https://github.com/vllm-project/vllm-ascend/pull/27065) / [#27066](https://github.com/vllm-project/vllm-ascend/pull/27066) QFA flashinfer 导入修复闭环（re-apply 合入）**　`✅`　`@AJF-cmd`

12-17 合入 → 12-18 回退 → 12-18 re-apply 排队 → **今日正式落地**（main + v0.34.0 cherry-pick），platform bootstrap 期导入 flashinfer 使服务能找到 QFA 算子。一日三折终闭环。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27211](https://github.com/vllm-project/vllm-ascend/pull/27211) | @tcure1111 | recipe：DSv4.1-Flash A2 presets 精简无用 env 并补 SSD 设备说明 |
| [#27182](https://github.com/vllm-project/vllm-ascend/pull/27182) | @rikakuhi | v0.34.0 部署指南与支持矩阵明确使用 Flash-1017 checkpoint |

### A2 · DeepSeek 相关 · 新提出（8）

**🚧 [#27124](https://github.com/vllm-project/vllm-ascend/pull/27124) MRV2：AscendDeepSeekMTP 支持 opt-in local argmax**　`🚧`　`@drslark`（配套说明 [#27123](https://github.com/vllm-project/vllm-ascend/pull/27123)）


其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27171](https://github.com/vllm-project/vllm-ascend/pull/27171) | @CJYLZS | DSv4.1：get_cos_and_sin_dsa 的 1D positions 改用 index_select |
| 🆕 [#27170](https://github.com/vllm-project/vllm-ascend/pull/27170) | @CJYLZS | DSv4.1：packed cache slot mapping 用 int32 slot 运算与 2 的幂移位 |
| 🆕 [#27168](https://github.com/vllm-project/vllm-ascend/pull/27168) | @CJYLZS | DSv4.1：DSA metadata builder 缓存 sentinel 张量与配置读取 |
| 🆕 [#27164](https://github.com/vllm-project/vllm-ascend/pull/27164) | @haley-osment | DSv4：A5 上 C128 prefix pages 从多状态降到 4 状态 |
| 🚧 [#27208](https://github.com/vllm-project/vllm-ascend/pull/27208) | @troubadourHUI | recipe：A2 presets 精简 env（v0.34.0 版 #27211） |

### B1 · 公共模块 · 已合入（精选）

**环境版本：FlashInfer Ascend 三天三级跳**

[#27132](https://github.com/vllm-project/vllm-ascend/pull/27132) / [#27133](https://github.com/vllm-project/vllm-ascend/pull/27133) **FlashInfer Ascend 升级 0.1.0b4**（main + v0.34.0）——b2（12-16）→ b3（12-17）→ **b4（今日）**。QFA 导入修复亦于今日闭环（见 A1）。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26432](https://github.com/vllm-project/vllm-ascend/pull/26432) | @hechengkai | KV Pool：AscendStore 跳过 null blocks 防假前缀命中 |
| [#25885](https://github.com/vllm-project/vllm-ascend/pull/25885) | @Hao-Yuan-He | Feature：NPU 支持 batch-invariant mean |
| [#25235](https://github.com/vllm-project/vllm-ascend/pull/25235) | @bupt-lxc | SpecDecode：build_fia_params decode replay 绑定 per-layer block tables（12-11 新提今日合入） |
| [#23971](https://github.com/vllm-project/vllm-ascend/pull/23971) | @LZZhang-HW | HiSparse：950 上 packed C8 attention 重叠 |
| [#26682](https://github.com/vllm-project/vllm-ascend/pull/26682) / [#27143](https://github.com/vllm-project/vllm-ascend/pull/27143) | @bowgneo | KV Pool：Mooncake Store qos_priority 走 HIXL dotted key（main + v0.34.0） |
| [#22162](https://github.com/vllm-project/vllm-ascend/pull/22162) | @shiyuan680 | 修 Engram cpu_offload 下权重更新被忽略 |

### B2 · 公共模块 · 新提出（精选）

**KV Pool / HiSparse / Sleep Mode**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#27210](https://github.com/vllm-project/vllm-ascend/pull/27210) | @weijinqian0 | KV Pool：AscendStore 直连 3FS + 并发 layerwise 读 |
| 🚧 [#27233](https://github.com/vllm-project/vllm-ascend/pull/27233) | @Au21ke-1 | HiSparse：DP 共享 host KV 用 mapped AIV 地址 |
| 🚧 [#27195](https://github.com/vllm-project/vllm-ascend/pull/27195) | @Annarine | Sleep Mode：MRV2 跨睡眠恢复 FULL/PIECEWISE ACL graphs |
| 🆕 [#27136](https://github.com/vllm-project/vllm-ascend/pull/27136) / [#27174](https://github.com/vllm-project/vllm-ascend/pull/27174) | @caozq99 | KV Pool：Mooncake layerwise GET 批处理 + 首层预取（main + v0.34.0） |
| [#27153](https://github.com/vllm-project/vllm-ascend/pull/27153) / [#27151](https://github.com/vllm-project/vllm-ascend/pull/27151) / [#27155](https://github.com/vllm-project/vllm-ascend/pull/27155) | @doubinfx | KV Pool：SSD 条目后读有效 MemCache 副本 / 单 key 失败保留其他 GET owner / unregister 出错后完成 buffer teardown |

**SpecDecode / 编译 / 修复**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27227](https://github.com/vllm-project/vllm-ascend/pull/27227) | @zhenwenqi2024 | SpecDecode：按 backend capabilities 选择 device-length attention（重构） |
| [#27199](https://github.com/vllm-project/vllm-ascend/pull/27199) | @pbhfcycssjlmm | 多组 seq_lens D2H 同步去重 + DFlash 尊重 supports_decode_metadata_update |
| [#27239](https://github.com/vllm-project/vllm-ascend/pull/27239) | @Liuchenbing-2026 | Compilation：reinplace functionalized slice_scatter + copy_ 尾段 |
| [#27248](https://github.com/vllm-project/vllm-ascend/pull/27248) | @pbhfcycssjlmm | 图捕获后冻结 npugraph_ex 静态 kernel 编译 |
| [#27190](https://github.com/vllm-project/vllm-ascend/pull/27190) | @ttxttx1111 | softmax_batch_invariant 用 fp32 累加防大词表 fp16 溢出 |
| 🆕 [#27156](https://github.com/vllm-project/vllm-ascend/pull/27156) | @pbhfcycssjlmm | Platform：部分 VLLM_PLUGINS 与 decode ACLGraph 上限的启动诊断 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#26522](https://github.com/vllm-project/vllm-ascend/pull/26522) | MiniMax ✅ | A5 融合 MXFP8 norm 与 QKV 投影（AGMM V3，昨日新提今日合入） |
| [#27169](https://github.com/vllm-project/vllm-ascend/pull/27169) | MiniMax | A5 prefill 融合 MXFP8 O 投影与 ReduceScatter |
| [#27237](https://github.com/vllm-project/vllm-ascend/pull/27237) 🚧 | Muse Glimmer | 950DT 上 30B text-only eager 推理验证（1/N） |
| [#26896](https://github.com/vllm-project/vllm-ascend/pull/26896) / [#26898](https://github.com/vllm-project/vllm-ascend/pull/26898) | Qwen3.8 ✅ | C8 INT8 KV cache 部署文档 + 教程命令现代化（含 cherry-pick） |
| [#27225](https://github.com/vllm-project/vllm-ascend/pull/27225) | Qwen4 ✅ | QSA cache 布局经 spec.is_draft 识别 DFlash draft 层（0.34.0） |
| [#27203](https://github.com/vllm-project/vllm-ascend/pull/27203) / [#27109](https://github.com/vllm-project/vllm-ascend/pull/27109) / [#27051](https://github.com/vllm-project/vllm-ascend/pull/27051) | overlay | Qwen3.8-27B / Qwen3.5-397B-A17B / Qwen3.6-35B-A3B Ascend overlay 落地 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
