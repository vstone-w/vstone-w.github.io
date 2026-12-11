---
title: "randgun/sglang 已合入优化 PR 全梳理（79 条）"
date: 2026-12-11 09:00:00 +0800
categories: [sglang]
tags: [sglang, DeepSeek, NPU, Ascend, PR梳理]
---

> **数据源：[randgun/sglang](https://github.com/randgun/sglang/pulls?q=is%3Apr+state%3Aclosed)（团队 DeepSeek-V4.1 × Ascend NPU 优化工作分支）**
> 已合入（closed + merged）PR 共 **79** 条，时间跨度 2026-02-06 → 2026-12-10。全部按技术主题归纳如下；⭐ 标记综合型大批次，⚠️ 标记已被回退或同题重复。

## 分类总览

| 类别 | 条数 | 代表工作 |
| --- | :-: | --- |
| MoE / DeepGEMM（MegaMoE · MegaGate · mega_mHC · 共享专家 · EP 扩展） | 10 | MegaMoE 上 prefill/decode/draft、MegaGate、共享专家融合 |
| mHC 与算子融合（TileKernels · Mega-mHC · clipped SwiGLU） | 9 | TileKernels mHC、Mega-mHC 写 MXFP8 输入、clipped SwiGLU |
| Attention：FlashMLA / MQSMLA / DeepSelect / SWA | 9 | FlashMLA target_verify、MQSMLA 纯 P 回退、DeepSelect topk |
| DSpark 投机解码链路 | 14 | draft/verify 全链路：单 launch 输入、BF16 WoA、EP32 decode |
| 图捕获与执行模式（prefill graph · bounded replay） | 4 | prefill graph 捕获、bounded replay、host/device 解耦 |
| Engram 存储与查找（offload · 预取 · 列交换） | 6 | MemFabric offload 集成、列查找直连、prefetch + 融合算子 |
| Prefill / Decode 执行综合优化 | 9 | host sync 削减、tail graph、元数据精简、大批次综合优化 |
| PCP 并行 / 调度与采样 | 4 | interleave/zigzag PCP、MoE 路由均衡、免 scalar 采样 |
| 基准测试与脚本 | 11 | 离线稳态 decode/prefill 基准、CPU 亲和、压测脚本 |
| 修复与杂项 | 3 | 小修与清理 |
| **合计** | **79** |  |

## MoE / DeepGEMM（MegaMoE · MegaGate · mega_mHC · 共享专家 · EP 扩展）（10）

**[#50 [NPU] Enable DeepGEMM MegaMoE for DeepSeek V4.1 target decode](https://github.com/randgun/sglang/pull/50)**　`✅`　`@BourneSun0527`

MegaMoE 首次落地 target decode　·　DeepSeek V4.1 target decode 启用 DeepGEMM MegaMoE（合入 2026-12-03）

**[#41 [Perf] [NPU] moe: Add DeepGEMM-Ascend MegaMoE for Prefill](https://github.com/randgun/sglang/pull/41)**　`✅`　`@AkiYangDev`

MegaMoE 首次上 prefill　·　MoE：DeepGEMM-Ascend MegaMoE 上 prefill（合入 2026-12-03）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#65](https://github.com/randgun/sglang/pull/65) | @BourneSun0527 | DSpark draft decode 启用 DeepGEMM MegaMoE |
| [#62](https://github.com/randgun/sglang/pull/62) | @Liwansi | DeepGEMM MegaGate 接入 |
| [#155](https://github.com/randgun/sglang/pull/155) | @AkiYangDev | DSpark draft FFN 融合进 MegaMoE |
| [#57](https://github.com/randgun/sglang/pull/57) | @AkiYangDev | 共享专家融合进 Ascend DeepGEMM prefill 与 decode |
| [#173](https://github.com/randgun/sglang/pull/173) | @BourneSun0527 | Ascend DeepGEMM decode 放开 EP16 |
| [#181](https://github.com/randgun/sglang/pull/181) | @vstone-w | chunk 8k 场景放宽 blocked-moe 限制 |
| [#26](https://github.com/randgun/sglang/pull/26) | @ClownBin | A5 DSV4 支持 MXFP8 DeepEP low-latency dispatch |
| [#51](https://github.com/randgun/sglang/pull/51) | @chenxu214 | mega_mHC 接入 |

## mHC 与算子融合（TileKernels · Mega-mHC · clipped SwiGLU）（9）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#48](https://github.com/randgun/sglang/pull/48) | @AndyLi429 | TileKernels 实现 DSv4.1 mHC expansion |
| [#44](https://github.com/randgun/sglang/pull/44) | @AndyLi429 | TileKernels 实现 DSv4.1 mHC tail mixing |
| [#139](https://github.com/randgun/sglang/pull/139) | @liupeng374 | Mega-mHC 直接写下一 sublayer 的 MXFP8 输入 |
| [#149](https://github.com/randgun/sglang/pull/149) | @AkiYangDev | Ascend 950 上 DSpark Draft mHC 边界融合 |
| [#21](https://github.com/randgun/sglang/pull/21) | @iforgetmyname | W4A4 MXFP MoE 路径改用融合 npu_clipped_swiglu |
| [#25](https://github.com/randgun/sglang/pull/25) | @iforgetmyname | 修复 A5 fused clipped swiglu　⚠️ 与 #29 同题 |
| [#29](https://github.com/randgun/sglang/pull/29) | @iforgetmyname | 修复 A5 fused clipped swiglu（与 #25 同题）　⚠️ 与 #25 同题 |
| [#66](https://github.com/randgun/sglang/pull/66) | @Liwansi | fp8 einsum 接入 |
| [#54](https://github.com/randgun/sglang/pull/54) | @Liwansi | v4.1 wv/o_proj 融合 |

## Attention：FlashMLA / MQSMLA / DeepSelect / SWA（9）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#107](https://github.com/randgun/sglang/pull/107) | @Liwansi | DSv4.1 FlashMLA attention 接入 |
| [#112](https://github.com/randgun/sglang/pull/112) | @Liwansi | FlashMLA 支持 target_verify |
| [#148](https://github.com/randgun/sglang/pull/148) | @AkiYangDev | 528B FlashMLA SWA 用于 DSpark drafts（Ascend 950） |
| [#109](https://github.com/randgun/sglang/pull/109) | @Liwansi | 去除 padding |
| [#123](https://github.com/randgun/sglang/pull/123) | @Liwansi | SGLANG_NPU_DSV41_MQSMLA：纯 P 场景回退旧 attention |
| [#33](https://github.com/randgun/sglang/pull/33) | @lilDss | DSpArk 改用 sgl-kernel-npu 量化稀疏注意力 |
| [#34](https://github.com/randgun/sglang/pull/34) | @lilDss | 重构：DSpArk 改用公开 shared-KV 算子 API（Ascend） |
| [#119](https://github.com/randgun/sglang/pull/119) | @kyrotiko | breakable prefill graph 支持 encoder SWA replay |
| [#86](https://github.com/randgun/sglang/pull/86) | @chenxu214 | DeepSelect topk 接入 |

## DSpark 投机解码链路（14）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#16](https://github.com/randgun/sglang/pull/16) | @2044145178 | DSpark NPU 性能集成 |
| [#142](https://github.com/randgun/sglang/pull/142) | @AkiYangDev | DSpark draft WoA 在 Ascend 950 保持 BF16 |
| [#143](https://github.com/randgun/sglang/pull/143) | @AkiYangDev | 单 launch 准备 DSpark verify-window 输入（Ascend 950） |
| [#144](https://github.com/randgun/sglang/pull/144) | @Liwansi | verify metadata 准备与延迟 draft KV 进入 graph 捕获 |
| [#153](https://github.com/randgun/sglang/pull/153) | @AkiYangDev | DSV4.1 verify metadata 提前到 model prelude 前准备 |
| [#167](https://github.com/randgun/sglang/pull/167) | @AkiYangDev | 528B DSpark Draft KV 与 SWA 准备精简 |
| [#159](https://github.com/randgun/sglang/pull/159) | @BourneSun0527 | greedy 投机 Top-5 logprobs 改用 DeepSelect（Ascend） |
| [#69](https://github.com/randgun/sglang/pull/69) | @BourneSun0527 | DSpark verification 启用融合 V4.1 输出投影 |
| [#40](https://github.com/randgun/sglang/pull/40) | @AndyLi429 | DSV4.1 DSpark verify metadata 捕获进 NPUGraph |
| [#188](https://github.com/randgun/sglang/pull/188) | @BourneSun0527 | DSpark draft 与 verify 在 Ascend 上的综合优化 |
| [#186](https://github.com/randgun/sglang/pull/186) | @BourneSun0527 | DSpark decode 在 Ascend 850E EP32 上的优化 |
| [#28](https://github.com/randgun/sglang/pull/28) | @HEX1A0A | 减少 DSV4 EAGLE decode 间隙 |
| [#20](https://github.com/randgun/sglang/pull/20) | @HEX1A0A | 修复 A5 PD MTP c4 精度 |
| [#172](https://github.com/randgun/sglang/pull/172) | @AkiYangDev | 528B draft commit RoPE 保持 opt-in 且兼容 forward 复用（修复） |

## 图捕获与执行模式（prefill graph · bounded replay）（4）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#81](https://github.com/randgun/sglang/pull/81) | @kyrotiko | prefill graph 捕获低压缩率 source 与 attention |
| [#37](https://github.com/randgun/sglang/pull/37) | @vstone-w | 支持 bounded replay（dsv4.1 · NPU） |
| [#39](https://github.com/randgun/sglang/pull/39) | @randgun | 重构：V4 host-mirror 与 V4.1 device-only replay 解耦 |
| [#130](https://github.com/randgun/sglang/pull/130) | @vstone-w | prefill-graph 只重建 capture 实际分配的 dispatch 表（修复） |

## Engram 存储与查找（offload · 预取 · 列交换）（6）

**[#36 [Feat] [NPU] Integrate Engram offload (MemFabric) with SGLang on Ascend A3](https://github.com/randgun/sglang/pull/36)**　`✅`　`@Serena2416`

Engram offload（MemFabric）与 SGLang 集成的起点　·　Engram offload（MemFabric）与 SGLang 在 Ascend A3 集成（合入 2026-11-27）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#38](https://github.com/randgun/sglang/pull/38) | @Serena2416 | 融合 Engram gather 下沉到 sgl-kernel-npu |
| [#46](https://github.com/randgun/sglang/pull/46) | @AndyLi429 | DSv4.1 decode 融合 Engram Gate |
| [#55](https://github.com/randgun/sglang/pull/55) | @AkiYangDev | Engram 列查找在 prefill/decode 直连路由 |
| [#174](https://github.com/randgun/sglang/pull/174) | @randgun | engram prefetch + encode/hash 融合算子 |
| [#125](https://github.com/randgun/sglang/pull/125) | @AkiYangDev | unified engine 内启用 Engram prefill 列交换 |

## Prefill / Decode 执行综合优化（9）

**[#85 [Perf][NPU] DeepSeek-V4.1: cut host syncs, add NPU tail graph, prune metadata, optimize Engram & Radix](https://github.com/randgun/sglang/pull/85)**　`✅`　`@vstone-w`

⭐ 单批综合优化之最：host sync 削减 + NPU tail graph + 元数据精简 + Engram/Radix 优化　·　综合优化：削减 host sync、新增 NPU tail graph、元数据精简、Engram/Radix 优化（合入 2026-12-06）

**[#194 [Perf][NPU] Optimize DSV4.1 decode compression, MegaGate routing and DSpark verify](https://github.com/randgun/sglang/pull/194)**　`✅`　`@BourneSun0527`

🆕 最新综合批次：decode 压缩 + MegaGate 路由 + DSpark verify　·　DSV4.1 decode 压缩、MegaGate 路由与 DSpark verify 综合优化（NPU）（合入 2026-12-10）

**[#193 [Perf][NPU] Optimize DSV4.1 SWA, Engram offload and DeepGEMM projections](https://github.com/randgun/sglang/pull/193)**　`✅`　`@BourneSun0527`

🆕 最新综合批次：SWA + Engram offload + DeepGEMM 投影　·　DSV4.1 SWA、Engram offload 与 DeepGEMM 投影综合优化（NPU）（合入 2026-12-10）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#140](https://github.com/randgun/sglang/pull/140) | @chenxu214 | DSv4.1 性能综合批次（1202） |
| [#175](https://github.com/randgun/sglang/pull/175) | @vstone-w | DSV4.1 prefill 执行优化（先合入，后被 #183 回退）　⚠️ 已被 #183 回退 |
| [#183](https://github.com/randgun/sglang/pull/183) | @ClownBin | 回退 #175（prefill 执行优化）——后续由 #176 的元数据/tail 方案替代　⚠️ 回退 #175 |
| [#176](https://github.com/randgun/sglang/pull/176) | @vstone-w | DSV4.1 prefill 元数据与 tail 执行优化 |
| [#138](https://github.com/randgun/sglang/pull/138) | @AkiYangDev | 大 DSv4.1 prefill batch 执行改进（Ascend） |
| [#128](https://github.com/randgun/sglang/pull/128) | @AkiYangDev | 大 DSv4.1 prefill batch 的 workspace 限界（Ascend） |

## PCP 并行 / 调度与采样（4）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#4](https://github.com/randgun/sglang/pull/4) | @AndyLi429 | PCP 公共基础 |
| [#23](https://github.com/randgun/sglang/pull/23) | @vstone-w | DSV4（NPU）支持 interleave / zigzag 两种 PCP |
| [#18](https://github.com/randgun/sglang/pull/18) | @Talantan1102 | prefill 期 MoE 路由均衡 |
| [#117](https://github.com/randgun/sglang/pull/117) | @kyrotiko | PyTorch 采样滤波避免 NPU scalar 同步读取 |

## 基准测试与脚本（11）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#42](https://github.com/randgun/sglang/pull/42) | @BourneSun0527 | DSv4.1 离线稳态 decode 基准 |
| [#67](https://github.com/randgun/sglang/pull/67) | @vstone-w | 性能测试脚本改用离线 benchmark |
| [#70](https://github.com/randgun/sglang/pull/70) | @BourneSun0527 | 基准：DSv4.1 CANN 9.3 离线 decode launcher |
| [#80](https://github.com/randgun/sglang/pull/80) | @AkiYangDev | 基准：steady prefill 应用 per-device CPU 亲和 |
| [#154](https://github.com/randgun/sglang/pull/154) | @BourneSun0527 | 基准：稳态 decode 默认 greedy target sampling |
| [#161](https://github.com/randgun/sglang/pull/161) | @BourneSun0527 | 基准：调度器 CPU 布局与稳态 decode 余量可配置 |
| [#59](https://github.com/randgun/sglang/pull/59) | @vstone-w | 新增测试 benchmark |
| [#184](https://github.com/randgun/sglang/pull/184) | @vstone-w | 新增纯 prefill 压测脚本 |
| [#122](https://github.com/randgun/sglang/pull/122) | @vstone-w | DSv4.1 性能脚本优化 |
| [#118](https://github.com/randgun/sglang/pull/118) | @vstone-w | 新增 encoder replay 脚本　⚠️ 与 #114 同题 |
| [#114](https://github.com/randgun/sglang/pull/114) | @vstone-w | 新增 encoder replay 脚本（与 #118 同题）　⚠️ 与 #118 同题 |

## 修复与杂项（3）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#24](https://github.com/randgun/sglang/pull/24) | @vstone-w | 修复缺逗号 |
| [#27](https://github.com/randgun/sglang/pull/27) | @vstone-w | 移除冗余算子调用 |
| [#15](https://github.com/randgun/sglang/pull/15) | @JiaruiChang5268 | 修复索引问题 |


---

*本文由自动化流程基于 GitHub API 抓取生成：枚举 randgun/sglang 全部 79 条已合入（closed+merged）PR，按技术主题归纳为 10 类；⭐ 为综合型大批次，⚠️ 为已回退或同题重复条目。合入时间以 API 返回的 merged_at 为准。*
