---
title: "sglang & vllm-ascend PR 日报 2026-12-30"
date: 2026-12-30 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-29 08:00 → 2026-12-30 08:00（UTC+8，周二）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 383 | 122 | 50 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 187 | 82 | 14 |

- **sgl-project/sglang**（量再创新高）：**DSA 在 SM120 上用 FlashInfer 融合 indexer**（logits+top-k 两步合一，长上下文免重读全部 logits）、FP8 TileLang 稀疏 MLA 掩蔽 KV 行中和、CuTe DSL `fp8_paged_mqa_logits` 退役换 FlashInfer；🆕 端：DSv4.1 Mooncake 复制读跨 CP 条带、PPU 支持 DSA [7/N]、A5 上 MXFP4 KV cache、GLM-5.3-Flash W4A4C8+HiF8 DSA；elastic-EP 活体扩容与 WeightCache VMM 迁移收官合入。
- **vllm-project/vllm-ascend**：**DSv4 MTP draft 注意力 padded 批修复——首位置接受率 63.28%→95.33%**（并撤掉 #28572 的两处残差拷贝）；GLM-5.4 三连合入（MTP / CP+EPLB / 分离 prefill+跨层 KV 复用）；🚧 端：原生 DSv4.1 FlashMLA 支持 PCP、compact circular KV、A5 peer DeepEP MegaMoE + FlashInfer MegaMHC、**上游 Inductor 编译后端登陆 NPU**；KVCacheGroup 迁移推进 [5]/[9]。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（18）

**[#49098](https://github.com/sgl-project/sglang/pull/49098) [NVIDIA] dsa：SM120 上运行 FlashInfer 融合 indexer**　`✅`　`@lucifer1004`

SM12x 家族的 DSA lightning indexer 原来分两步：DeepGEMM FP8 MQA logits 写出 `[rows, keys]` 张量，再由独立 top-k 变换重读全部 logits 选 2048 keys——长上下文时第二步要重读一遍。FlashInfer 新的融合 SM120 indexer 一趟完成。

**[#58103](https://github.com/sgl-project/sglang/pull/58103) dsa：FP8 TileLang 注意力中和掩蔽 KV 行**　`✅`　`@phphlio1`

FP8 TileLang 稀疏 MLA 把掩蔽索引映射到 KV row 0——若 row 0 含 NaN，仅掩蔽注意力分数挡不住它进入 QK 与 PV 矩阵乘（GLM-5.3-Flash FP8 KV 实测复现）。跟进 #44541 的同类问题，本次从 kernel 内中和。

**[#61564](https://github.com/sgl-project/sglang/pull/61564) dsa：CuTe DSL `fp8_paged_mqa_logits` 退役，换 FlashInfer 官方实现**　`✅`　`@b8zhong`

FlashInfer 已为 Blackwell 提供 `fp8_paged_mqa_logits`，树内 CuTe DSL 拷贝不再需要；`--dsa-paged-mqa-logits-backend` 新增 `flashinfer` 选项，调度经 `compute_paged_mqa_logits_schedule`。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62400](https://github.com/sgl-project/sglang/pull/62400) ✅ + [#62363](https://github.com/sgl-project/sglang/pull/62363) ✅ | @mingfeima / @JustinTong0323 | Intel CPU 稀疏 MLA 与 paged FP8 DSA KV 反量化 [7/N] / Ling CSA + DSpark 验证（均为昨日 🆕 卡片今日合入） |
| [#62621](https://github.com/sgl-project/sglang/pull/62621) ✅ | @ShangmingCai | DSA request-tail provider 类型化 + index 页防护收紧（昨日 🆕） |
| [#60191](https://github.com/sgl-project/sglang/pull/60191) ✅ | @phphlio1 | DSv4.1：连续 text parts 拼接为答案（12-22 🆕） |
| [#60068](https://github.com/sgl-project/sglang/pull/60068) ✅ | @zhaoan12-prc | [AMD] dsv4：DP-attention EP 的融合 MegaMoE router 前端（12-22 🆕） |
| [#61779](https://github.com/sgl-project/sglang/pull/61779) ✅ | @leoliujunlin | 紧凑 DeepGEMM EP scatter 尾部索引写并行（12-26 🆕） |
| [#62551](https://github.com/sgl-project/sglang/pull/62551) | @b8zhong | dsv4：池化 padded query 缓冲、LPM 保 128 等待请求、JIT loader GC 崩溃修复（昨日 🆕） |
| [#53073](https://github.com/sgl-project/sglang/pull/53073) | @phphlio1 | DSV3.2：`tool_choice=none` 时从 prompt 丢掉 message 级 tools |
| [#58826](https://github.com/sgl-project/sglang/pull/58826) / [#58821](https://github.com/sgl-project/sglang/pull/58821) | @phphlio1 | DSML 在声明工具被禁用时抑制 / standalone 解析器尊重 unknown tool 转发开关 |
| [#58690](https://github.com/sgl-project/sglang/pull/58690) | @phphlio1 | DSv4.1：字符串 stop 前保留被切分的 Unicode 字符（🧪END 案例） |
| [#60361](https://github.com/sgl-project/sglang/pull/60361) ✅ | @stellaxcpeng | [NPU] megamoe 融合 shared experts，GLM-5.3-Flash prefill 用 FlashKDA（12-25 🆕） |
| [#60994](https://github.com/sgl-project/sglang/pull/60994) ✅ | @ChenYuHo | PD 分离：对齐的 DCP KV 行按 8 字节打包（12-24 🆕） |
| [#60388](https://github.com/sgl-project/sglang/pull/60388) ✅ | @dengyx21 | sgl-router 聊天渲染与分词切换到共享 sglang-processor 管线（12-25 🆕） |

### A2 · DeepSeek 相关 · 新提出（32）

**🆕 [#62979](https://github.com/sgl-project/sglang/pull/62979) linker：DeepSeek-V4.1 Mooncake 复制读跨 CP rank 条带**　`@YaoleWu`

**🆕 [#62951](https://github.com/sgl-project/sglang/pull/62951) sail：PPU 上支持 DeepSeek Sparse Attention [7/N]**　`@Vinsmoke86`

**🚧 [#62880](https://github.com/sgl-project/sglang/pull/62880) [NPU] Engram：950 上融合 DeepSeek V4.1 gate**　`@BourneSun0527`

**🆕 [#62666](https://github.com/sgl-project/sglang/pull/62666) [NPU] GLM-5.3-Flash：W4A4C8 量化 + HiF8 DSA 上 Ascend 950**　`@stellaxcpeng`

**🆕 [#62780](https://github.com/sgl-project/sglang/pull/62780) [NPU] dsa：A5 上支持 MXFP4 KV cache**　`@wanerlee`

#### NVIDIA / 核心 / Intel

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62793](https://github.com/sgl-project/sglang/pull/62793) | @QasimKhan5x | deepseek_v2：e4m3fn 权重融合 clamped SiLU+FP8 down_proj |
| 🆕 [#62797](https://github.com/sgl-project/sglang/pull/62797) | @wjinxu | dsv4：FP4 index-K cache 反量化并入单个 Triton kernel |
| 🆕 [#62675](https://github.com/sgl-project/sglang/pull/62675) | @sam123456598 | 无 RoPE DSA 路径融合 FP8 query 打包 |
| 🆕 [#62905](https://github.com/sgl-project/sglang/pull/62905) | @wenba0 | dsv4：启用 batch-invariant 确定性推理 |
| 🆕 [#62950](https://github.com/sgl-project/sglang/pull/62950) / [#62753](https://github.com/sgl-project/sglang/pull/62753) | @YaoleWu / @torpedo-leaf | 交错 CP prefill 索引用 rank 本地 query 长度 / interleave CP 下 cold-cache fresh KV 压缩到 rank-local bs_idx |
| 🆕 [#62994](https://github.com/sgl-project/sglang/pull/62994) | @David-mXu | dsa：保留 attention sinks 并为 Hy4 FP8 KV 定容 KV 计数器 |
| 🆕 [#62804](https://github.com/sgl-project/sglang/pull/62804) | @mingfeima | [Intel] CPU：GDN/KDA prefill、decode 与 MTP verify 优化 + intel_amx linear attention 后端 |
| 🆕 [#62840](https://github.com/sgl-project/sglang/pull/62840) | @phphlio1 | dspark：SPS profiler 每次扫描把 verify 成本拟合为线段 |

#### AMD / NPU / EPLB

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#63028](https://github.com/sgl-project/sglang/pull/63028) | @tnguyeng | [AMD] dsa：gfx942 BF16 KV pool 稀疏 MLA prefill kernel |
| 🚧 [#62924](https://github.com/sgl-project/sglang/pull/62924) / [#62923](https://github.com/sgl-project/sglang/pull/62923) | @chushic | [AMD] dsa：GLM-5.3 FP8 KV 行走 AITER gfx950 稀疏注意力 / k-pool indexer prefill 行跨 TP 分片（gfx950） |
| 🚧 [#62922](https://github.com/sgl-project/sglang/pull/62922) | @chushic | GLM-5.3-Flash：LayerNorm 序列并行下支持 MTP |
| 🚧 [#62851](https://github.com/sgl-project/sglang/pull/62851) | @WangX0111 | [NPU] hunyuan_v4_flash：950 上融合大 BF16 MLA 投影 |
| 🆕 [#62894](https://github.com/sgl-project/sglang/pull/62894) | @iwantknow1 | [NPU] GLM-5.3-Flash：融合 shared expert、routed scale 折入 gate、捕获前预建 DeepEP |
| 🚧 [#62651](https://github.com/sgl-project/sglang/pull/62651) | @AkiYangDev | [NPU] 950 上处理 DSv4.1 padded queries |
| 🆕 [#62652](https://github.com/sgl-project/sglang/pull/62652) | @wutaosang | qwen-mtp：KV-only draft prefill 跨后端泛化 |
| 🆕 [#62637](https://github.com/sgl-project/sglang/pull/62637) / [#62732](https://github.com/sgl-project/sglang/pull/62732) / [#62717](https://github.com/sgl-project/sglang/pull/62717) | @ClaireIsShi / @Rockyeast | eplb：分层 prefill 组跨层批量放置 / flat placement 负载界内减少专家迁移 / replication 只更新选中专家负载 |

#### processor / GLM-5.4 / lora / mem_cache

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62984](https://github.com/sgl-project/sglang/pull/62984) | @numanvalorent | rust：解析 DSv4/V4.1 thinking 别名与 `reasoning_effort="none"` |
| 🚧 [#63032](https://github.com/sgl-project/sglang/pull/63032) / 🆕 [#63031](https://github.com/sgl-project/sglang/pull/63031) / [#63030](https://github.com/sgl-project/sglang/pull/63030) | @dengyx21 | processor：openai 复用同步 dynamo-parsers-v2 工具解析器 / OrFormat 组合 JSON response_format / Kimi-K3 forced/strict/none 降为 xgrammar tags |
| 🆕 [#62705](https://github.com/sgl-project/sglang/pull/62705) | @yueming-yuan | r3：目录化强制路由存储 + sqrtsoftplus/vision_topk 强制 |
| 🚧 [#62750](https://github.com/sgl-project/sglang/pull/62750) / [#62742](https://github.com/sgl-project/sglang/pull/62742) / [#62689](https://github.com/sgl-project/sglang/pull/62689) | @shiyang814-cpu | GLM-5.4：DCP 与分片 PD KV 传输 / Q8 prefill node-local ShardQ / Hopper dual-bank Q8KV8 prefill |

### B1 · 公共模块 · 已合入（精选）

**[#45560](https://github.com/sgl-project/sglang/pull/45560) elastic-EP：活体扩容支持在线 serving 与 CUDA graph 复用**　`✅`　`@zackyoray`

**[#60007](https://github.com/sgl-project/sglang/pull/60007) WeightCache：本地 Qwen3 VMM 加载迁移到 WeightSnapshotLoader**　`✅`　`@Shunkangz`（12-22 🆕 highest-priority，今日合入）

**@dengyx21 sglang-processor 五连合入**：[#59034](https://github.com/sgl-project/sglang/pull/59034) `/v1/chat/completions`、`/v1/tokenize` 与推理起始态统一到 PreparedChat / [#59030](https://github.com/sgl-project/sglang/pull/59030) DSv4/V4.1 消息级 tools 在 tool_choice 过滤前校验 / [#59031](https://github.com/sgl-project/sglang/pull/59031) Kimi-K3/K3.1 渲染与 effort 输出对齐 / [#59032](https://github.com/sgl-project/sglang/pull/59032) Hunyuan 与 Nemotron reasoning_effort 归一化 / [#59029](https://github.com/sgl-project/sglang/pull/59029) PreparedChat/ValidatedChat host API 与热路径借用

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62669](https://github.com/sgl-project/sglang/pull/62669) / [#62616](https://github.com/sgl-project/sglang/pull/62616) / [#62390](https://github.com/sgl-project/sglang/pull/62390) ✅ | @hnyls2002 | NewTokenRatioTracker 并入 DecodeTokenEstimator / DecodeTokenEstimator 抽取并封装 running budget / draft KV 直接从活跃 draft runner 定容（均昨日 🆕 今日 ✅） |
| [#62202](https://github.com/sgl-project/sglang/pull/62202) ✅ / [#62552](https://github.com/sgl-project/sglang/pull/62552) ✅ / [#60231](https://github.com/sgl-project/sglang/pull/60231) ✅ | 昨日/12-22 🆕 今日 ✅ | FP32 LiteTopK 3×2048 TMA ring / trtllm-gen workspace NVFP4/FP8/BF16 复用 / ep_scatter relaxed atomics |
| [#62699](https://github.com/sgl-project/sglang/pull/62699) | @YAMY1234 | qwen4：serving 前预编译 prefill kernels |
| [#62631](https://github.com/sgl-project/sglang/pull/62631) / [#62647](https://github.com/sgl-project/sglang/pull/62647) | @YAMY1234 / @Jiminator | PD 分离：最后一次 KV 发送等待首 token metadata 行 / autotune 缓存键按 PD 分离模式隔离 |
| [#61344](https://github.com/sgl-project/sglang/pull/61344) / [#58154](https://github.com/sgl-project/sglang/pull/58154) / [#55526](https://github.com/sgl-project/sglang/pull/55526) | @lizhongliang1031 / @DarkSharpness / @huaiyu-jiang | Blackwell 小-M W8A8 UE8M0 GEMV / FP4 LiteTopK 双组每 SM / SM90 tile-union 稀疏 prefill（Qwen4-35B-A3B） |
| [#50570](https://github.com/sgl-project/sglang/pull/50570) | @cognaiger9 | FA4 SM90 FP8 WGMMA 支持 head_dim-512 FP8 KV（Gemma-4） |
| [#55896](https://github.com/sgl-project/sglang/pull/55896) / [#55285](https://github.com/sgl-project/sglang/pull/55285) | @Kh4L / @ninjazwen | hicache：MambaPoolHost int8 时序状态存储 / device pool 声明自己的 host mirror 包装 |
| [#62772](https://github.com/sgl-project/sglang/pull/62772) | @Ankit847234 | prefill replay 期间恢复原 layer_model.forward |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#62727](https://github.com/sgl-project/sglang/pull/62727) [AMD] mem_cache：mori-io XGMI/Fabric 共享对端 L1 KV**　`@maning00`

**🆕 [#62739](https://github.com/sgl-project/sglang/pull/62739) mem_cache：混合 Mamba/线性注意力模型的 Flash-GDSF 逐出策略**　`@haowangjiao123`

**🆕 [#62635](https://github.com/sgl-project/sglang/pull/62635) DCP：可配置 KV 交错与 layout-aware PD 传输**　`@dlal-sgl`

**🆕 [#62782](https://github.com/sgl-project/sglang/pull/62782) mem_cache：统一 Mooncake MM 存储 + DRAM donor + 注册缓冲池**　`@nufukim`

**🆕 [#62824](https://github.com/sgl-project/sglang/pull/62824) streaming-session：二进制 WebSocket `/ws/session` 端点与会话治理**　`@mickqian`

**🚧 @alphabetc1 KV 生命周期三连**：[#62855](https://github.com/sgl-project/sglang/pull/62855) 端到端 KV PageChainSeal + opt-in 物理生命周期校验和 / [#62854](https://github.com/sgl-project/sglang/pull/62854) HiCache 层等待顺序、非 radix Mamba 泄漏与 MLA kv_canary 防护 / [#62856](https://github.com/sgl-project/sglang/pull/62856) RSI 策略沙箱与形式化验证门

#### scheduler @Rockyeast 性能潮 / PD 分离

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62885](https://github.com/sgl-project/sglang/pull/62885) / [#62883](https://github.com/sgl-project/sglang/pull/62883) / [#62892](https://github.com/sgl-project/sglang/pull/62892) / [#62779](https://github.com/sgl-project/sglang/pull/62779) / [#62775](https://github.com/sgl-project/sglang/pull/62775) / [#62755](https://github.com/sgl-project/sglang/pull/62755) / [#62721](https://github.com/sgl-project/sglang/pull/62721) / [#62746](https://github.com/sgl-project/sglang/pull/62746) / [#62747](https://github.com/sgl-project/sglang/pull/62747) / [#62738](https://github.com/sgl-project/sglang/pull/62738) / [#62718](https://github.com/sgl-project/sglang/pull/62718) | @Rockyeast | scheduler 11 连：decode/retract 免重复 KV 需求扫描 / 预留够时跳过 KV 长度暂存 / 单遍过滤在飞行程 / 满队拒客免重复 victim 扫描 / 准入上限处停止计数 held 行 / 准入期免等待队列探测 / prefill pass 内复用抢占序 / abort 突发免重复队列扫描 / 在飞结果将提交 abort 时跳过冗余 decode / 复用未变准入队列状态 / 未变队列免重建 ID 集合 |
| 🆕 [#62819](https://github.com/sgl-project/sglang/pull/62819) / [#62805](https://github.com/sgl-project/sglang/pull/62805) / [#62876](https://github.com/sgl-project/sglang/pull/62876) / [#62811](https://github.com/sgl-project/sglang/pull/62811) | @Rockyeast | attention DP 节点交错轮询 / 共享前缀 leader 免全排序 / dp-controller 短轮询按 worker 合并 / 复用 token 负载堆跨突发分发 |
| 🆕 [#62800](https://github.com/sgl-project/sglang/pull/62800) / [#62801](https://github.com/sgl-project/sglang/pull/62801) | @Gwatermelon | PD 分离：prefill KV 传输准备去剩余 CPU/GPU 同步 / mid-forward 握手即触发早缓存前缀 KV 传输 |
| 🆕 [#62634](https://github.com/sgl-project/sglang/pull/62634) / [#62791](https://github.com/sgl-project/sglang/pull/62791) / [#62898](https://github.com/sgl-project/sglang/pull/62898) | @Sal1y4 / @yzk1989 / @metamergebot | Mooncake tv2 dual（device+host）KV 目的地 / NIXL 支持异构 TP 的 Mamba 与 QSA 状态传输 / decode 无 retract 备份时按整窗口 hold back |

#### multimodal / kernel / Rust 预处理

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62831](https://github.com/sgl-project/sglang/pull/62831) / [#62828](https://github.com/sgl-project/sglang/pull/62828) / [#62817](https://github.com/sgl-project/sglang/pull/62817) / [#62849](https://github.com/sgl-project/sglang/pull/62849) / [#62720](https://github.com/sgl-project/sglang/pull/62720) / [#62816](https://github.com/sgl-project/sglang/pull/62816) | @mickqian / @ShangmingCai | 多轮视频预处理缓存（MediaArtifactCacheMixin）/ 固定分辨率多摄像头快路径 / 缓存与 ViT 去重按 cache_salt 作用域 / StreamingSession 注意力逐出启用 overlap 调度 / `/model_info` 广播 has_video_understanding / router 按模型判读拒绝不可读视频输入 |
| 🆕 [#62695](https://github.com/sgl-project/sglang/pull/62695) / [#62776](https://github.com/sgl-project/sglang/pull/62776) / [#62761](https://github.com/sgl-project/sglang/pull/62761) / [#62760](https://github.com/sgl-project/sglang/pull/62760) / [#62715](https://github.com/sgl-project/sglang/pull/62715) / [#62679](https://github.com/sgl-project/sglang/pull/62679) | @Lei9Yang / @Muqi1029 / @riversky0014 / @under-stand | FP4-MX KV 反量化融入 Triton target verify / SM8x Triton split-K paged decode / fa4 长度感知 CompactWide Split-KV 三连（SM90/SM120 verify 图）/ backend init 预热 cascade merge_state |
| 🆕 [#62900](https://github.com/sgl-project/sglang/pull/62900) / [#62999](https://github.com/sgl-project/sglang/pull/62999) / [#62642](https://github.com/sgl-project/sglang/pull/62642) / [#62649](https://github.com/sgl-project/sglang/pull/62649) | @Julian-Zhu-Coder / @LinQi0777 / @QiQiGitH / @sugeladi2450 | EAGLE retrieval 初始化并入树构建 / DFlash 连续 decode 步独立 pinned 长度输入 / dflash_candidates 去重与非 2 幂 TP 修复 / Triton KV 读索引跟随选中 draft 父节点 |
| 🚧 [#62702](https://github.com/sgl-project/sglang/pull/62702) / [#62701](https://github.com/sgl-project/sglang/pull/62701) / [#62703](https://github.com/sgl-project/sglang/pull/62703) | @potato9898 | glm5_next 位精确 Rust/Rayon 预处理器 / PreparedRgbResize + 分块并行 / opt-in Rust 视频后处理 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#62990](https://github.com/sgl-project/sglang/pull/62990) / [#62989](https://github.com/sgl-project/sglang/pull/62989) / [#62942](https://github.com/sgl-project/sglang/pull/62942) / [#62745](https://github.com/sgl-project/sglang/pull/62745) | MAGI-2 | 无损 30s 激活分块 + BF16 直出 linear / 单 rank attention sink/pad/perm/head gate 融合 / INT4+NVFP4 expert 流式与配对配方 / 跨节点 Ring×Ulysses（NVIDIA+AMD） |
| [#62700](https://github.com/sgl-project/sglang/pull/62700) 🚧 / [#62691](https://github.com/sgl-project/sglang/pull/62691) 🚧 / [#62857](https://github.com/sgl-project/sglang/pull/62857) | diffusion | MAGI-2 GQA 启用 SSA2 / SM120 SSA2 零拷贝 DeCo 后端 / MiniMax H3 prepared Sage 扩展 |
| [#62987](https://github.com/sgl-project/sglang/pull/62987) / [#62802](https://github.com/sgl-project/sglang/pull/62802) / [#62656](https://github.com/sgl-project/sglang/pull/62656) / [#62639](https://github.com/sgl-project/sglang/pull/62639) / [#62664](https://github.com/sgl-project/sglang/pull/62664) | AMD muse-spark @tnguyeng | 短 prefill 图重放 / MXFP4 专家放置 / 小行 kernel 免逐行数编译 / decode 槽单遍排序 / expert placement |
| [#62693](https://github.com/sgl-project/sglang/pull/62693) / [#62928](https://github.com/sgl-project/sglang/pull/62928) 🚧 / [#62927](https://github.com/sgl-project/sglang/pull/62927) 🚧 | AMD gfx950 | 逐行 scale MXFP8 linear 单 launch decode kernel / GLM-5.3-Flash mHC 层边界单 launch / FP8 prefill 走 gate/up+down kernel |
| [#62929](https://github.com/sgl-project/sglang/pull/62929) / [#62842](https://github.com/sgl-project/sglang/pull/62842) / [#62719](https://github.com/sgl-project/sglang/pull/62719) 🚧 | 平台 | x86_64 shm_allreduce 每线程同步 + AVX-512 / ROCm sgl-kernel C++20 构建 / MUSA 多 arch 与 S6000 |
| [#62888](https://github.com/sgl-project/sglang/pull/62888) / [#62965](https://github.com/sgl-project/sglang/pull/62965) / [#62970](https://github.com/sgl-project/sglang/pull/62970) / [#62897](https://github.com/sgl-project/sglang/pull/62897) | 其他 | 工具调用完成结果 opt-in schema 校验 / MOBIUS-1 Flash（Qwen3.5）/ NomicBERT 跨请求批编码 / NomicBERT 全输入编码 |
| [#62430](https://github.com/sgl-project/sglang/pull/62430) | diffusion | 声明式 HTTP 媒体准入、本地化与严格请求字段校验（已合入 ✅） |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（3）

**[#28662](https://github.com/vllm-project/vllm-ascend/pull/28662) DeepSeek V4：MTP draft 注意力 padded 批修复——首位置接受率 63.28% → 95.33%**　`✅`　`@faceItCalmly`

首个 MTP draft 步复用 target 的注意力元数据，FULL target 图会 pad decode 批导致越界写与接受率崩塌；修复后 A3 TP2+PCP2 首位置 draft 接受率从 63.28% 升到 95.33%，并顺带撤掉 #28572 恢复的两处残差拷贝。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27968](https://github.com/vllm-project/vllm-ascend/pull/27968) ✅ | @shuomaster | DSv4.1：静态 kernel 捕获前等待 pending metadata events——修 A5 Breakable+FULL_AND_PIECEWISE+SuperKernel 首请求挂起（12-26 🚧） |
| [#27445](https://github.com/vllm-project/vllm-ascend/pull/27445) ✅ | @lijiahang226 | 950 上 MLA NoPE decode 预处理 TileLang 融合：Q/KV RMSNorm + packed FP8 KV slot 写 + 可选 MXFP8（12-24 🚧） |

### A2 · DeepSeek 相关 · 新提出（11）

**🆕 [#29180](https://github.com/vllm-project/vllm-ascend/pull/29180) [Attention] 原生 DeepSeek V4.1 FlashMLA 在 950 上支持 prefill context parallelism**　`@LXX1122`

**🚧 [#29255](https://github.com/vllm-project/vllm-ascend/pull/29255) [KV Cache] DSv4.1 opt-in 紧凑循环 KV**　`@rikakuhi`

**🚧 [#29347](https://github.com/vllm-project/vllm-ascend/pull/29347) [A5] FlashInfer mqsfm 融合 O-RoPE + MXFP8 输出，DeepGEMM FP8 Wo 分发**　`@zyz111222`

**🆕 [#29286](https://github.com/vllm-project/vllm-ascend/pull/29286) [A2] W8A8 target 与 GLM-5.4 MTP 启用 INT8 Indexer caches**　`@panther-zhu`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29346](https://github.com/vllm-project/vllm-ascend/pull/29346) | @zabr1314 | DSA V4.1 cache slot builder 处理短 slot_mapping 切片 |
| 🆕 [#29340](https://github.com/vllm-project/vllm-ascend/pull/29340) | @Likyliang | worker cast 前归一化异常 uint8 图像 patch |
| 🆕 [#29283](https://github.com/vllm-project/vllm-ascend/pull/29283) | @shuomaster | PIECEWISE 图中 Engram 查找以 eager break 重放 |
| 🆕 [#29271](https://github.com/vllm-project/vllm-ascend/pull/29271) | @wenxy233 | EPLB：DSv4/V4.1 按 pipeline stage 统计本地 MoE 层 |
| 🚧 [#29267](https://github.com/vllm-project/vllm-ascend/pull/29267) | @jwkkkkkkdada | A2/A3 上分离 prefill 与 decode 的 HcPostPreNorm 优化 |
| 🚧 [#29302](https://github.com/vllm-project/vllm-ascend/pull/29302) | @xiaogan1998-dafeiyu | 950 上接入 FlashInfer QLI 与 QSLI |
| 🆕 [#29317](https://github.com/vllm-project/vllm-ascend/pull/29317) | @aaaakai | MTP support（描述待完善的首投） |

### B1 · 公共模块 · 已合入（精选）

**GLM-5.4 三连合入**：[#28443](https://github.com/vllm-project/vllm-ascend/pull/28443) MTP 支持 / [#28312](https://github.com/vllm-project/vllm-ascend/pull/28312) context parallelism + EPLB（12-26 🚧）/ [#28254](https://github.com/vllm-project/vllm-ascend/pull/28254) 分离 prefill 与跨层 KV 复用（12-26 🚧）

**[#28040](https://github.com/vllm-project/vllm-ascend/pull/28040) HiSparse：Decode DRAM pooling 接入 MemCache 与 Mooncake Store**　`✅`　`@real-CLiang`（12-25 🆕 卡片，今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27781](https://github.com/vllm-project/vllm-ascend/pull/27781) ✅ / [#27476](https://github.com/vllm-project/vllm-ascend/pull/27476) ✅ / [#28350](https://github.com/vllm-project/vllm-ascend/pull/28350) ✅ | 昨日/12-26 🆕 今日 ✅ | KVCacheGroup [8] Kimi K3/K3.1 cache planners / DFlash device-side FA3 调度 / DyntraLB 批 token 预算计入 draft slots |
| [#27498](https://github.com/vllm-project/vllm-ascend/pull/27498) / [#27489](https://github.com/vllm-project/vllm-ascend/pull/27489) / [#27458](https://github.com/vllm-project/vllm-ascend/pull/27458) | 修复 | Qwen MXFP4 expert 量化跨 batch 与 KV 类型 / 310P FP16 shared expert 放宽启动校验 / xlite dtype 格式化 removeprefix |
| [#28432](https://github.com/vllm-project/vllm-ascend/pull/28432) | Engram | 同 pod HIXL 连接修复（A2）并清理失败 reader |
| [#27749](https://github.com/vllm-project/vllm-ascend/pull/27749) ✅ / [#27202](https://github.com/vllm-project/vllm-ascend/pull/27202) ✅ / [#28158](https://github.com/vllm-project/vllm-ascend/pull/28158) ✅ / [#27885](https://github.com/vllm-project/vllm-ascend/pull/27885) | KV Pool | 拒绝不可整除 TP 布局 / 隔离堆叠 PCP+DCP 分片 / 末块免新分配保存 / PCP AllGather 后 packed C8 KV 行只写一次 |
| [#28522](https://github.com/vllm-project/vllm-ascend/pull/28522) / [#27002](https://github.com/vllm-project/vllm-ascend/pull/27002) / [#29211](https://github.com/vllm-project/vllm-ascend/pull/29211) | 适配 | MemCache 1.5 配置解析 / HiSparse auto_total_host_mem_gib 校验与排序 / v0.34.0 验证 RoPE 余量按活跃容量收窄 |
| [#29169](https://github.com/vllm-project/vllm-ascend/pull/29169) ⚠️ | 依赖 | FlashInfer Ascend 0.1.0 正式版升级当日被回退 |

### B2 · 公共模块 · 新提出（精选）

**🚧 [#29189](https://github.com/vllm-project/vllm-ascend/pull/29189) [A5] peer DeepEP MegaMoE 与 FlashInfer MegaMHC 后端登陆 Ascend 950**　`@zyz111222`

**🆕 [#29210](https://github.com/vllm-project/vllm-ascend/pull/29210) [Compilation] NPU 支持上游 Inductor 编译后端**　`@Hanya001`

**🆕 [#29241](https://github.com/vllm-project/vllm-ascend/pull/29241) [Attention] dense Qwen3 路由：A3 走 FA3、A5 走 CANN FlashAttn**　`@U1stRsouland`

**🆕 [#29196](https://github.com/vllm-project/vllm-ascend/pull/29196) GLM-5.4：loop stages 间以 pipeline parallelism 运行**　`@706031126-boop`

**🚧 [#29311](https://github.com/vllm-project/vllm-ascend/pull/29311) [GLM-5.4] C1 TurboQuant 4-bit KV cache（单调用 unified-pool forward_window）**　`@liuyao0`

#### KVCacheGroup 迁移收官段 / Qwen / HiSparse / KV Pool

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29220](https://github.com/vllm-project/vllm-ascend/pull/29220) / [#29217](https://github.com/vllm-project/vllm-ascend/pull/29217) / 🚧 [#29280](https://github.com/vllm-project/vllm-ascend/pull/29280) / 🚧 [#29349](https://github.com/vllm-project/vllm-ascend/pull/29349) | @Angazenn | KVCacheGroup [5]：Step5/MiniMax-M3/HY-V4-Flash/GLM-5-Next/Qwen4-Exp / [9]：Qwen4-Exp caches 与 planner / 统一走上游 allocate_kv_cache / KV config builder 走模型注册表分发 |
| 🆕 [#29250](https://github.com/vllm-project/vllm-ascend/pull/29250) / [#29239](https://github.com/vllm-project/vllm-ascend/pull/29239) / 🚧 [#29209](https://github.com/vllm-project/vllm-ascend/pull/29209) / [#29193](https://github.com/vllm-project/vllm-ascend/pull/29193) / [#29242](https://github.com/vllm-project/vllm-ascend/pull/29242) | Qwen | Qwen4Exp：MoE hc_gate_mix+DynamicQuant+shared expert gate 融合 / QSA 输出 sigmoid_mul+DynamicQuant（W8A8 o_proj）/ 小 compiled HC Mix 批自适应 Split-K / Qwen3.5 非打包 GDN qkvz/ba 并单 GEMM / 注册 Ascend 模型与 Qwen GDN 替代 patch worker |
| 🆕 [#29205](https://github.com/vllm-project/vllm-ascend/pull/29205) / [#29201](https://github.com/vllm-project/vllm-ascend/pull/29201) / [#29200](https://github.com/vllm-project/vllm-ascend/pull/29200) | @zhang-hj01 | Qwen3.5-VL 三连：合并非相邻同尺寸 resize / 预分配 patchify 输出 / 按源-目标尺寸批设备端 resize |
| 🆕 [#29252](https://github.com/vllm-project/vllm-ascend/pull/29252) / [#29291](https://github.com/vllm-project/vllm-ascend/pull/29291) / [#29316](https://github.com/vllm-project/vllm-ascend/pull/29316) | Mistral | Large 4 QSFA prefill 查询跨 TP 重分配 / FP8 prefill 索引跨 TP 分片 / Nano 上 A2 serving |
| 🆕 [#29214](https://github.com/vllm-project/vllm-ascend/pull/29214) / [#29195](https://github.com/vllm-project/vllm-ascend/pull/29195) / [#29168](https://github.com/vllm-project/vllm-ascend/pull/29168) / [#29154](https://github.com/vllm-project/vllm-ascend/pull/29154) / 🚧 [#29330](https://github.com/vllm-project/vllm-ascend/pull/29330) | HiSparse | URMA 模块归入 hisparse/urma / A5 URMA 预取改 opt-in / 池化 AscendStore 前缀复用 / GLM-5.3-Flash 直注册包络 / Kimi K3.1 DSpark draft KV 页打包 |
| 🆕 [#29322](https://github.com/vllm-project/vllm-ascend/pull/29322) / [#29219](https://github.com/vllm-project/vllm-ascend/pull/29219) / [#29240](https://github.com/vllm-project/vllm-ascend/pull/29240) / [#29227](https://github.com/vllm-project/vllm-ascend/pull/29227) / [#29222](https://github.com/vllm-project/vllm-ascend/pull/29222) / [#29173](https://github.com/vllm-project/vllm-ascend/pull/29173) / [#29156](https://github.com/vllm-project/vllm-ascend/pull/29156) | KV | PCP 临时分配前复用有效页 / KVPP 活跃块广播降通信 / Decode 写回按 cache group 对齐 Prefill PP rank / DFlash FIA 与图重放交错 KV 寻址修复 / 批量 completion 逐 prompt 路由 decode / 元组 KV 适配 v0.36 connectors / 张量 KV 视图暴露给上游 connector |
| 🚧 [#29245](https://github.com/vllm-project/vllm-ascend/pull/29245) / 🚧 [#29244](https://github.com/vllm-project/vllm-ascend/pull/29244) / 🚧 [#29243](https://github.com/vllm-project/vllm-ascend/pull/29243) / 🚧 [#29246](https://github.com/vllm-project/vllm-ascend/pull/29246) / 🚧 [#29235](https://github.com/vllm-project/vllm-ascend/pull/29235) | @kitaikuyo421esfj-hub 等 | DFlash 单池压实 + 整块前缀匹配 / 免冗余 MXFP8 V-scale 页填充 / MXFP8 QFA 验证表批处理 + 按步计划共享 / A3 INT8 QFA prefill KV 量化+peer scatter 融合 / GLM-5.3-Flash W8A8 MXFP8 DeepGEMM MegaMoE |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#29212](https://github.com/vllm-project/vllm-ascend/pull/29212) / [#29230](https://github.com/vllm-project/vllm-ascend/pull/29230) / [#29215](https://github.com/vllm-project/vllm-ascend/pull/29215) ⚠️ | UVA 拉锯 | 「退役 Ascend UVA buffer patch」先被回退、再回退其回退（恢复补丁）；另加运行时 UVA 可用性探测 |
| [#29165](https://github.com/vllm-project/vllm-ascend/pull/29165) | 工具 | VeriFlow：YAML 驱动的 LLM serving 验证流水线 |
| [#29229](https://github.com/vllm-project/vllm-ascend/pull/29229) / [#29145](https://github.com/vllm-project/vllm-ascend/pull/29145) | 修复 | Qwen4 A3 W4A8 临时启动 workaround / GLM-5.3-Flash 跳过 ChunkFwdH 静态编译避免 AI Core 错误 |
| [#29275](https://github.com/vllm-project/vllm-ascend/pull/29275) 🚧 / [#29162](https://github.com/vllm-project/vllm-ascend/pull/29162) | EPLB | auto 模式跳过不必要再均衡 / peer 错误定位失败 HIXL 组 rank |
| [#29186](https://github.com/vllm-project/vllm-ascend/pull/29186) 🚧 / 🚧 [#29297](https://github.com/vllm-project/vllm-ascend/pull/29297) / 🚧 [#29187](https://github.com/vllm-project/vllm-ascend/pull/29187) | 重构 | 共置 PD 可扩展 KV cache / PP 复用上游批传输 + fused HCCL / O 投影分片跨 TP/PCP/DP 复用上游 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
