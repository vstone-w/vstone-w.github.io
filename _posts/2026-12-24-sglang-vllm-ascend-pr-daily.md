---
title: "sglang & vllm-ascend PR 日报 2026-12-24"
date: 2026-12-24 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-23 08:00 → 2026-12-24 08:00（UTC+8，周三）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 289 | 103 | 49 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 219 | 100 | 31 |

- **sgl-project/sglang**：**DSv4.1 A5 编码器+解码器 SWA bounded replay 合入**（@vstone-w）；**deterministic DSA 静默不确定性修复**（2048 token 阈值处内核切换所致）与 DeepGEMM contiguous MoE 的 SiLU+mul+FP8 量化融合落地；GLM-5.3-Flash 登陆 sglang-NPU（DSA 路径）；@ch-wan 单日双系列 15 连（PD 分离解码侧重构 6 连 + session/checkpoint 修复 9 连）全部当日合入；@BBuf diffusion 融合风暴 17 连新提。
- **vllm-project/vllm-ascend**：DSv4.1 **paged MQA main 分支合入**（1 小时 chunked prefill 产生 5,610 个内核二进制的首用编译问题根治）；Breakable ACLGraph 迁移推进到 **[4/N] Qwen4 + Kimi-K3**；🆕 端：head_dim=512 MTP 混合 paged-verify 后端、DSv4-Flash 上 Ascend 960（A6）、HiFloat4 量化、HiSparse Host pool 跨 MLA TP rank 共享；Step3.7 flash-attention（FA_v1）后端支持合入。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（13）

**[#53720](https://github.com/sgl-project/sglang/pull/53720) [NPU] deepseek-v4.1：A5 上支持编码器与解码器 SWA bounded replay**　`✅`　`@vstone-w`

DSv4.1-Flash 在 Ascend A5 上的 bounded replay 覆盖扩展到视觉编码器与解码器两侧，prefill 图像路径与 decode 路径都能在受限重放窗口内运行。

**[#59563](https://github.com/sgl-project/sglang/pull/59563) dsa：deterministic DSA 静默错误结果修复**　`✅`　`@msaroufim`

`--enable-deterministic-inference` 下 DSA 会随 batch 形状切换内核与归约顺序而静默不确定：`set_dsa_prefill_impl` 在 2048 token 阈值切换 dense MHA/稀疏 MLA、按 batch 选 `flashmla_sparse`/`flashmla_kv`——短 prompt 测试全绿、长序列才暴露。

**[#56503](https://github.com/sgl-project/sglang/pull/56503) moe：DeepGEMM contiguous 路径融合 SiLU+mul 与 FP8 分组量化**　`✅`　`@Ronnie-Rui`

prefill/contiguous MoE 路径原来分配全量 BF16 `down_input`、跑 legacy silu_and_mul 后再单独读回做 per-group FP8 量化——融合后消除一整轮 HBM 往返。

**[#57060](https://github.com/sgl-project/sglang/pull/57060) [NPU] GLM-5.3-Flash 模型支持 + Ascend DSA attention 路由**　`✅`　`@chx96642264`

GLM-5.3-Flash 在 sglang-NPU 上跑通并接入 DSA 注意力路径。

**[#60659](https://github.com/sgl-project/sglang/pull/60659) mem_cache：post-capture MLA backed views 修复 + DSv3 FP4 MTP 自动 KV sizing**　`✅`　`@Oasis-Git`

PyTorch 2.15/CUDA 13.4 升级后 DSv3 FP4 MTP 周测 OOM：分数制 KV sizing 在图捕获前就分配约 50 GB，捕获 draft decode 图时只剩 22 GB——修复 post-capture MLA 视图并启用 auto KV sizing。

**[#47193](https://github.com/sgl-project/sglang/pull/47193) [AMD] gfx1250 MLA decode 切换 Aiter**　`✅`　`@mqhc2020`

gfx1250 上启用 AITER 非持久 ASM decode kernel（fp8 Q + fp8 KV、page 64）为 opt-in 路径，输入准备并入既有融合 RoPE/KV-cache kernel，不新增每层 kernel。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#48923](https://github.com/sgl-project/sglang/pull/48923) | @OrangeRedeng | [NPU] A5 原生 MegaMoE 支持 W4A4 与 1M 上下文 |
| [#60336](https://github.com/sgl-project/sglang/pull/60336) ✅ | @JackZeng0208 | 多模态 Qwen3.5/Qwen4 MTP 传 M-RoPE 位置（昨日 🆕 今日合入） |
| [#53202](https://github.com/sgl-project/sglang/pull/53202) | @dlal-sgl | megakernel：树外平台 provider 选择 |
| [#56749](https://github.com/sgl-project/sglang/pull/56749) | @chenxb002 | [MLU] 投机解码支持 |
| [#55170](https://github.com/sgl-project/sglang/pull/55170) | @blzheng | [Intel] CPU W8A8 FP8 GEMM 与 linear 路径 |
| [#54950](https://github.com/sgl-project/sglang/pull/54950) | @mingfeima | [Intel] GLM-5.3-Flash silu_and_mul_clamp |
| [#49167](https://github.com/sgl-project/sglang/pull/49167) | @lihaokun-2026 | cookbook：DeepSeek-v3.2 Ascend A3 2P2D 部署场景 |

### A2 · DeepSeek 相关 · 新提出（36）

**🆕 [#60873](https://github.com/sgl-project/sglang/pull/60873) [NPU] hicache：MLA host-memory TP 去重 + HCCS 广播**　`@xuhuan51`

**🆕 [#60692](https://github.com/sgl-project/sglang/pull/60692) [NPU] deepseek-v4：Ascend 950 上支持 BF16 rollouts**　`@HEX1A0A`

**🆕 [#60888](https://github.com/sgl-project/sglang/pull/60888) [NPU] DSpine 投机解码登陆 Ascend NPU**　`@leedongkun30-arch`

#### NVIDIA DSA / DSv4

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60992](https://github.com/sgl-project/sglang/pull/60992) | @doge-rgb | Triton sparse-MLA 在 <128 KiB 共享内存 GPU 上限界 BLOCK_K |
| 🆕 [#60936](https://github.com/sgl-project/sglang/pull/60936) | @doge-rgb | DSv4 稀疏 MLA SM120 优化 |
| 🆕 [#60937](https://github.com/sgl-project/sglang/pull/60937) | @doge-rgb | V4.1 dense block indexer prefill 跨 TP 分片 |
| 🆕 [#60976](https://github.com/sgl-project/sglang/pull/60976) | @zianglih | dsa：融合 FlashInfer top-k 支持紧凑页表与压缩行起点 |
| 🚧 [#60991](https://github.com/sgl-project/sglang/pull/60991) | @Johnsonms | top-k v2 后续：B200 上 34+ decode 行用 FlashInfer gvr_2、最长行优先放置、SM103 中行 split |
| 🆕 [#61004](https://github.com/sgl-project/sglang/pull/61004) | @Johnsonms | dsv4：EAGLE verify 每请求只读一次 C4 indexer keys |
| 🆕 [#60827](https://github.com/sgl-project/sglang/pull/60827) | @Johnsonms | dsv4：deterministic top-k v2 pool 顺序、Blackwell pool 准入与 cluster floor |
| 🚧 [#60957](https://github.com/sgl-project/sglang/pull/60957) | @syang-genai | dsa：k-pool indexer MQA logits 的 Triton 后端 |
| 🆕 [#60967](https://github.com/sgl-project/sglang/pull/60967) | @Kylinny | 启动时拒绝 FlashInfer MLA DCP 与投机解码组合 |
| 🆕 [#60851](https://github.com/sgl-project/sglang/pull/60851) | @zzzhaoxin | DeepGEMM masked mn-major |
| 🆕 [#60758](https://github.com/sgl-project/sglang/pull/60758) | @qhy991 | dsv4：plan_compress_decode 与 decode 侧 seq_len<=0 防护 |

#### AMD DeepSeek 系列（@kevinwang-gfx9 等）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60891](https://github.com/sgl-project/sglang/pull/60891) | @kevinwang-gfx9 | AITER 关闭时不再误调 FP8 absorb kernel |
| 🆕 [#60885](https://github.com/sgl-project/sglang/pull/60885) | @kevinwang-gfx9 | GLM-5.3-Flash 的 dsa 在 ROCm 上默认 TileLang |
| 🆕 [#60875](https://github.com/sgl-project/sglang/pull/60875) | @kevinwang-gfx9 | AITER MLA decode 对无 RoPE 层给 fp8 q（gfx950） |
| 🚧 [#60889](https://github.com/sgl-project/sglang/pull/60889) | @aarnetalman | DSv4.1 token 并行 prefill MoE 各 rank 只算自己的行（opt-in，gfx950） |
| 🆕 [#60837](https://github.com/sgl-project/sglang/pull/60837) | @lixiufei-leo | dsv41：融合 shared expert 时 routed MXFP8 DP gather 照常生效 |
| 🆕 [#60769](https://github.com/sgl-project/sglang/pull/60769) | @kevinwang-gfx9 | 无 AITER 时 routed_scaling_factor 只乘一次 |

#### NPU / DSpark / 多模态 / CPU

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#60970](https://github.com/sgl-project/sglang/pull/60970) | @BourneSun0527 | [NPU] DSv4.1 融合 Index-Q 与压缩 RoPE |
| 🚧 [#60946](https://github.com/sgl-project/sglang/pull/60946) | @ShaqG | [Ascend] TileLang Engram gate 与融合权重算子 |
| 🆕 [#60942](https://github.com/sgl-project/sglang/pull/60942) | @feng397 | mhc：SM100 TMA HC-mix + Sinkhorn 归约并行 |
| 🆕 [#60834](https://github.com/sgl-project/sglang/pull/60834) | @qybnb | [NPU] longcat：MLA/MoE/LM head/NextN 全链 Block FP8 decode 优化 |
| 🆕 [#60687](https://github.com/sgl-project/sglang/pull/60687) | @Damon1934 | [NPU] 只 gather 交错的 NextN seed 候选 |
| 🚧 [#60796](https://github.com/sgl-project/sglang/pull/60796) | @vstone-w | DSv4.1：共享 bounded replay 窗口分配与 sizing（#53720 的后续重构） |
| 🆕 [#60939](https://github.com/sgl-project/sglang/pull/60939) / [#60938](https://github.com/sgl-project/sglang/pull/60938) | @feng397 | DSv4.1 视觉 MLP 激活融合 + aligner patch 直打包 / 图像像素保持 HWC 直到物化 |
| 🆕 [#60856](https://github.com/sgl-project/sglang/pull/60856) | @feng397 | PD 分离：图像 prefill 与 CP breakable CUDA graph 重叠 |
| 🚧 [#60784](https://github.com/sgl-project/sglang/pull/60784) | @RuiningWANG | glm5_next：BF16 prefill/decode 确定性对齐（Ascend） |
| 🆕 [#60759](https://github.com/sgl-project/sglang/pull/60759) / [#60722](https://github.com/sgl-project/sglang/pull/60722) / [#60691](https://github.com/sgl-project/sglang/pull/60691) | @htzo | CPU 上 DSPARK / DFLASH / GDN 混合模型投机解码三连 |
| 🆕 [#60679](https://github.com/sgl-project/sglang/pull/60679) | @yueming-yuan | routed_experts_forcing：DSPARK 投机解码支持 |
| 🚧 [#60854](https://github.com/sgl-project/sglang/pull/60854) / [#60831](https://github.com/sgl-project/sglang/pull/60831) | @HF-001 | Qwen4-DSpine2 GPU 支持 / [NPU] Qwen4 DMTP |

### B1 · 公共模块 · 已合入（精选）

**[#59322](https://github.com/sgl-project/sglang/pull/59322) eplb：FlashRebalance——专家权重拷贝融合 + 分组并行传输**　`✅`　`@yz-wqf`

**[#49474](https://github.com/sgl-project/sglang/pull/49474) mem_cache：跨引擎经 NVLink 读取 KV 页**　`✅`　`@zhengd-nv`（EGM 体系延伸：从对端引擎直接读 KV）

**[#58644](https://github.com/sgl-project/sglang/pull/58644) moe：Mooncake Elastic EP 缩容与故障轮询**　`✅`　`@niwehao`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#60932](https://github.com/sgl-project/sglang/pull/60932) / [#60931](https://github.com/sgl-project/sglang/pull/60931) / [#60930](https://github.com/sgl-project/sglang/pull/60930) / [#60929](https://github.com/sgl-project/sglang/pull/60929) / [#60928](https://github.com/sgl-project/sglang/pull/60928) / [#60927](https://github.com/sgl-project/sglang/pull/60927) | @ch-wan | PD 分离解码侧重构 6 连（当日提出当日合入）：KV 所有权检查与预构建 checkpoint 共享 / host 接收缓冲含窗口尾 / decode 接收设备分配下沉 memory 层 / 准入与回收分离 / 队列扫描与预算分离 / 预分配需求与容量检查集中化 |
| [#60702](https://github.com/sgl-project/sglang/pull/60702) / [#60701](https://github.com/sgl-project/sglang/pull/60701) / [#60700](https://github.com/sgl-project/sglang/pull/60700) / [#60699](https://github.com/sgl-project/sglang/pull/60699) / [#60698](https://github.com/sgl-project/sglang/pull/60698) / [#60697](https://github.com/sgl-project/sglang/pull/60697) / [#60696](https://github.com/sgl-project/sglang/pull/60696) / [#60695](https://github.com/sgl-project/sglang/pull/60695) / [#60694](https://github.com/sgl-project/sglang/pull/60694) | @ch-wan | session/checkpoint 修复 9 连（当日提出当日合入）：流式轮次仅从可读状态+KV 恢复 / dflash 语法终止即停逐出 / 覆写 checkpoint 失效+重放游标重置 / 前缀未命中后重申 SWA 重放上限 / parked 行保留至准入接受私有命中 / 前缀选择与行变更分离 / parked 前缀独立追踪 / 写入只计价一次 / retraction 全程保持流式轮次私有 |
| [#60640](https://github.com/sgl-project/sglang/pull/60640) / [#60632](https://github.com/sgl-project/sglang/pull/60632) / [#60608](https://github.com/sgl-project/sglang/pull/60608) ✅ | @lizhongliang1031 | B300 AC block-FP8 MoE/GEMM 配置 + Triton 分段 mean pooling（昨日 🆕） |
| [#60545](https://github.com/sgl-project/sglang/pull/60545) | @mvbakulin | [NPU] Indexer 支持 MXFP4/MXFP8 量化 |
| [#60234](https://github.com/sgl-project/sglang/pull/60234) ✅ | @CaoE | XPU：prefill full/breakable 图 + 上下文感知 decode 图补完（昨日 🆕） |
| [#60853](https://github.com/sgl-project/sglang/pull/60853) | @metamergebot | decode CUDA graph replay 清零 padded input_ids 尾部 |
| [#60800](https://github.com/sgl-project/sglang/pull/60800) | @kpham-sgl | pp：prefill 期把多模态 embedding 中继给投机 draft |
| [#54706](https://github.com/sgl-project/sglang/pull/54706) / [#60845](https://github.com/sgl-project/sglang/pull/60845) | @mileschintw | kv-events：ZmqEventPublisher 可选 snapshot endpoint |
| [#57991](https://github.com/sgl-project/sglang/pull/57991) | @rynwang | SM120 HPC-Ops fuse_moe_mxfp8 支持 W8A8/W4A8 |
| [#49681](https://github.com/sgl-project/sglang/pull/49681) / [#49667](https://github.com/sgl-project/sglang/pull/49667) | @acisseJZhong | 外部模型公共 attention-layer 查找 + FA kernel 钩子 / scheduler 进程内 output sink |
| [#60004](https://github.com/sgl-project/sglang/pull/60004) | @Shunkangz | WeightCache：SnapshotLoader 组合可插拔 source/publisher + VMM transport（highest-priority） |
| [#48627](https://github.com/sgl-project/sglang/pull/48627) / [#51060](https://github.com/sgl-project/sglang/pull/51060) | @tianyu-l / @YAMY1234 | mixed chunked prefill 支持 return_logprob / 完成请求停泊追踪槽免等 host checkpoint 拷贝 |

### B2 · 公共模块 · 新提出（精选）

**🚧 [#60813](https://github.com/sgl-project/sglang/pull/60813) int_exact：整数精确推理（`quantization="int_exact"` + 配套 attention backend，dense TP1）**　`@aarnetalman`

**🆕 [#60997](https://github.com/sgl-project/sglang/pull/60997) kernels：Q/K RMSNorm + RoPE + BF16/FP8 KV 写入单 PDL CUDA kernel**　`@lizhongliang1031`

**🆕 [#60977](https://github.com/sgl-project/sglang/pull/60977) flashinfer：extend 拆 ragged/paged 双 pass（fresh/prefixed 变体），全 prefill CUDA graph 下重组**　`@lizhongliang1031`

**🚧 [#60822](https://github.com/sgl-project/sglang/pull/60822) distributed：TopoAlign 多级拓扑感知 rank 放置**　`@yz-wqf`

**🆕 [#60832](https://github.com/sgl-project/sglang/pull/60832) / [#60863](https://github.com/sgl-project/sglang/pull/60863) / [#60895](https://github.com/sgl-project/sglang/pull/60895) rust-server TLS 三连**：`--ssl-port` 上 TLS + 客户端证书认证 / 后台按内容热加载证书 / 证书到期与重载结果导出为 metrics

#### mem_cache / HiCache / 调度

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60986](https://github.com/sgl-project/sglang/pull/60986) | @dini-decagon | hybrid-cache：每请求定向 prefix checkpoint 提示 |
| 🆕 [#60828](https://github.com/sgl-project/sglang/pull/60828) | @metamergebot | 中段 prompt chunk checkpoint 的 SWA 窗口在 L1-only 内部点下保持 device-only |
| 🆕 [#60814](https://github.com/sgl-project/sglang/pull/60814) / [#60820](https://github.com/sgl-project/sglang/pull/60820) | @xuxianghong12 / @siju-samuel | Rust UnifiedTreeCore 消除 O(N) 逐出堆重建 / TreeCore 上 XPU |
| 🆕 [#60791](https://github.com/sgl-project/sglang/pull/60791) / [#60917](https://github.com/sgl-project/sglang/pull/60917) | hicache | 状态回载准入原子性 / nixl L3 改 LRU 逐出 |
| 🆕 [#60866](https://github.com/sgl-project/sglang/pull/60866) | @gtt116 | metrics：按阶段测量远端 KV 拉取延迟 |
| 🆕 [#61010](https://github.com/sgl-project/sglang/pull/61010) / [#61003](https://github.com/sgl-project/sglang/pull/61003) / [#61002](https://github.com/sgl-project/sglang/pull/61002) / [#61001](https://github.com/sgl-project/sglang/pull/61001) | @adenzhou1350 / @Rockyeast | 混合批 decode hidden states 保持扁平 / 负载快照读取时过期命中率样本 / dp-controller 计入 pinned 请求 / 生成分发前计入 embedding 行 |
| 🆕 [#60838](https://github.com/sgl-project/sglang/pull/60838) / [#60782](https://github.com/sgl-project/sglang/pull/60782) | @lixiufei-leo / @cognaiger9 | prefill_delayer：fcfs 下缓存前缀不计入 pending / 拒绝匹配代价过高的 grammar |

#### kernel / 量化 / 投机

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60995](https://github.com/sgl-project/sglang/pull/60995) / [#60981](https://github.com/sgl-project/sglang/pull/60981) / [#60974](https://github.com/sgl-project/sglang/pull/60974) | @dini-decagon | inkling2 三连：2CTA cluster + 64 行 tile + L2 hint NVFP4 GEMM / routed NVFP4+MXFP8 量化 kernel 优化 / EP routed_partial 融合 Lamport push all-reduce |
| 🆕 [#60985](https://github.com/sgl-project/sglang/pull/60985) | @lizhongliang1031 | Blackwell 上 RMSNorm+1x128 UE8M0 FP8 量化融合，SwiGLU FP8 融合扩到 prefill 与 TP>1 |
| 🆕 [#60994](https://github.com/sgl-project/sglang/pull/60994) / [#60861](https://github.com/sgl-project/sglang/pull/60861) / [#60879](https://github.com/sgl-project/sglang/pull/60879) | @ChenYuHo / @Kylinny / @liangkw16 | PD DCP KV 行按 8 字节打包 / LSE combine 对空 shard NaN 防护 ×2 |
| 🆕 [#61006](https://github.com/sgl-project/sglang/pull/61006) / [#60858](https://github.com/sgl-project/sglang/pull/60858) | @dini-decagon / @timethink | Hopper/Blackwell FP8 batch invariance 修复 / deterministic Triton row tile 跨批固定 |
| 🆕 [#60722](https://github.com/sgl-project/sglang/pull/60722) 已列 A2 / [#60750](https://github.com/sgl-project/sglang/pull/60750) / [#60775](https://github.com/sgl-project/sglang/pull/60775) | @Maekfei / @Manitchahar | 混合 GDN opt-in ReSink-Skip 边界重建 / 跨 await 对齐累计流式采样 mask |
| 🚧 [#60801](https://github.com/sgl-project/sglang/pull/60801) | @wookjeHan | muse-spark：预调优 FlashInfer MoE tactics 直接携带 |
| 🚧 [#60717](https://github.com/sgl-project/sglang/pull/60717) / [#60718](https://github.com/sgl-project/sglang/pull/60718) / [#60719](https://github.com/sgl-project/sglang/pull/60719) / [#60720](https://github.com/sgl-project/sglang/pull/60720) | @Jiminator | Muse Glimmer 4 连：sandwich RMSNorm+SiLU NVFP4 量化融合 / DFlash verify 设备端规划 / verify query heads 按 KV 组内拆分 / QKVG 投影打包 + W4A16 Humming 分发门控 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#60922](https://github.com/sgl-project/sglang/pull/60922) / [#60943](https://github.com/sgl-project/sglang/pull/60943) / 🚧 [#60975](https://github.com/sgl-project/sglang/pull/60975) | **GLM-5.4 Day-0** | 当日发布当日支持（NVIDIA/AMD/TPU7x/Zhenwu PPU 配方齐发）；🚧 逻辑页 KV cache 分片（`--enable-kv-cache-sharding`）跟进 |
| [#60914](https://github.com/sgl-project/sglang/pull/60914) / [#60906](https://github.com/sgl-project/sglang/pull/60906) / [#60903](https://github.com/sgl-project/sglang/pull/60903) / [#60901](https://github.com/sgl-project/sglang/pull/60901) / [#60900](https://github.com/sgl-project/sglang/pull/60900) / [#60899](https://github.com/sgl-project/sglang/pull/60899) | diffusion ✅ | @BBuf 融合风暴首批 6 连合入：UMT5 encoder 融合+CFG 批编码 / ulysses 多 peer IPC 流并行 / Wan2.2 双专家 14B 塞进 80 GiB / Qwen-Image BCG 捕获期暂停 GC / MiniMax-H3 SM100 QK-Norm+RoPE / KL VAE conv-bias epilogue（另 11 连新提进行中） |
| [#60877](https://github.com/sgl-project/sglang/pull/60877) / [#60887](https://github.com/sgl-project/sglang/pull/60887) / [#60882](https://github.com/sgl-project/sglang/pull/60882) / [#60881](https://github.com/sgl-project/sglang/pull/60881) / [#60876](https://github.com/sgl-project/sglang/pull/60876) / [#60883](https://github.com/sgl-project/sglang/pull/60883) / [#60884](https://github.com/sgl-project/sglang/pull/60884) | AMD 修复潮 @kevinwang-gfx9 | 权重更新不触碰的 block-FP8 保留 / Step-3.5 与 Ling-3 专家激活限值传 AITER / BF16 专家跨部分更新保持 / gfx942 dense block-FP8 decode 修复 / MoE expert LoRA 走 Triton runner / LoRA 与 shared expert 分离 |
| [#60926](https://github.com/sgl-project/sglang/pull/60926) / [#60925](https://github.com/sgl-project/sglang/pull/60925) / [#60817](https://github.com/sgl-project/sglang/pull/60817) / [#60815](https://github.com/sgl-project/sglang/pull/60815) / [#60764](https://github.com/sgl-project/sglang/pull/60764) | AMD W4A16 | 48-255 prefill 行路由 WMMA GEMM / K=11008 覆盖 / gfx1151 Qwen4 E=256 INT4 配置 / quark 对称 INT4 W4A16 scheme / gfx1250 Gluon FP8 MoE |
| [#60857](https://github.com/sgl-project/sglang/pull/60857) / [#60752](https://github.com/sgl-project/sglang/pull/60752) / [#60886](https://github.com/sgl-project/sglang/pull/60886) / [#60944](https://github.com/sgl-project/sglang/pull/60944) / [#60959](https://github.com/sgl-project/sglang/pull/60959) / [#60789](https://github.com/sgl-project/sglang/pull/60789) | 模型 | PaddleOCR-VL 1.8 / gemma4 量化 checkpoint 加载 / OLMo 3 Transformers v5 RoPE / llama mlp_bias / LongRoPE 全请求共享因子 / MiniCPM-o 4.5 Qwen3 底座 |
| [#60574](https://github.com/sgl-project/sglang/pull/60574) | nemotron ✅ | decision 模型 FA4 读取共享全量 state KV 页 |
| [#60923](https://github.com/sgl-project/sglang/pull/60923) 🚧 / [#60771](https://github.com/sgl-project/sglang/pull/60771) | gpt-oss | 启动时拒绝 Triton decode CP / MI300X 上 MXFP4 checkpoint 按 BF16 服务 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（14）

**[#27408](https://github.com/vllm-project/vllm-ascend/pull/27408) DeepSeek-V4.1：paged MQA 行特化限界 + 服务前预热（main 分支）**　`✅`　`@dragondream-chen`

1 小时 chunked prefill 产生 5,610 个 `_paged_mqa_rows_kernel` 新二进制——保留缓存仍会让新 chunk 形状暴露给首用编译；此 PR 把行特化数量设界并在服务前预热（v0.35.0rc 版 #27531 已于 12-22 合入，今日补齐 main）。

**[#27773](https://github.com/vllm-project/vllm-ascend/pull/27773) DeepSeek V2 pipeline gather 修复 backport 到 v0.35.0rc**　`✅`　`@zhao-stack`（昨日 🆕 #27642 的发布分支版，A3 上 GLM-5.3 prefill 因此失败）

其余 DeepSeek 相关合入（以文档/配方为主）：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25906](https://github.com/vllm-project/vllm-ascend/pull/25906) / [#25116](https://github.com/vllm-project/vllm-ascend/pull/25116) | @eeeeeio | **DeepSeek-R1 / V3.2 首个 Ascend 官方 recipe overlay**（此前上游 recipe 仅 NVIDIA/AMD 配置） |
| [#27855](https://github.com/vllm-project/vllm-ascend/pull/27855) / [#27856](https://github.com/vllm-project/vllm-ascend/pull/27856) | @pgzddxx | DSv4.1-Flash 950DT 与 950PR 部署统一：优化版 DP8 模板设为默认，decode 默认 `deep_gemm_mega_moe` |
| [#27836](https://github.com/vllm-project/vllm-ascend/pull/27836) | @pgzddxx | 950DT DP8 重复预设合并（1214 checkpoint） |
| [#27878](https://github.com/vllm-project/vllm-ascend/pull/27878) | @pgzddxx | DSv4-Pro A3 W4A8 PD preset（v0.34.0rc1） |
| [#27859](https://github.com/vllm-project/vllm-ascend/pull/27859) / [#27891](https://github.com/vllm-project/vllm-ascend/pull/27891) | @pgzddxx | A3 支持矩阵更新：EPLB 与 Memcache SSD pooling 标记为支持 |
| [#27796](https://github.com/vllm-project/vllm-ascend/pull/27796) / [#27797](https://github.com/vllm-project/vllm-ascend/pull/27797) | @GDzhu01 | 950PR 与 950DT 单机配置相同（tab 更名 950 products） |
| [#28019](https://github.com/vllm-project/vllm-ascend/pull/28019) / [#27973](https://github.com/vllm-project/vllm-ascend/pull/27973) | @ZYY76 / @CeruleanRaven | A3 prefill 示例禁用 DSpark draft EPLB / A3 1P1D `weight_nz_mode=1` |

### A2 · DeepSeek 相关 · 新提出（17）

**🆕 [#27823](https://github.com/vllm-project/vllm-ascend/pull/27823) head_dim=512 MTP 层的混合 paged-verify 后端**　`@JinGuoju001`

**🆕 [#27897](https://github.com/vllm-project/vllm-ascend/pull/27897) HiSparse：colocated MLA TP ranks 间共享 Host pool**　`@Esir98`

**🆕 [#27913](https://github.com/vllm-project/vllm-ascend/pull/27913) Mistral 5 Nano：Ascend 原生 MTP 支持**　`@do420`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27832](https://github.com/vllm-project/vllm-ascend/pull/27832) | @wzx0726 | GLM-5.2 / Kimi-K3.1-Pro MLA DSpark + DCP 用 device lengths |
| 🆕 [#27837](https://github.com/vllm-project/vllm-ascend/pull/27837) | @Dancekey | DeepseekV2 保留 layer-0 辅助 hidden states |
| 🚧 [#27864](https://github.com/vllm-project/vllm-ascend/pull/27864) | @u626cyale | DSv4.1 Flash A3 P/D 上 pcp+dcp 组合 |
| 🚧 [#27895](https://github.com/vllm-project/vllm-ascend/pull/27895) / [#27896](https://github.com/vllm-project/vllm-ascend/pull/27896) | @zyz111222 | DSv4.1：短 bounded decoder replay 用低延迟 MegaMoE / 大型未旋转 prefill 批复用 HBM Engram gate |
| 🆕 [#28032](https://github.com/vllm-project/vllm-ascend/pull/28032) | @XiaolongShen1888 | DSv4-Flash decode 削减 HcPre 与 A8W4 MoE 延迟 |
| 🚧 [#27968](https://github.com/vllm-project/vllm-ascend/pull/27968) | @shuomaster | DSv4.1：静态 kernel 捕获前等待 pending metadata events |
| 🆕 [#27965](https://github.com/vllm-project/vllm-ascend/pull/27965) / [#27984](https://github.com/vllm-project/vllm-ascend/pull/27984) | @HustCGX | dspark draft fc 的 MX FP8 量化钩子 + opt-in 开关（950DT） |
| 🆕 [#27829](https://github.com/vllm-project/vllm-ascend/pull/27829) | @qhy991 | Engram gate kernel token index 扩到 int64 |
| 🚧 [#28070](https://github.com/vllm-project/vllm-ascend/pull/28070) / [#28068](https://github.com/vllm-project/vllm-ascend/pull/28068) / [#28057](https://github.com/vllm-project/vllm-ascend/pull/28057) / [#28051](https://github.com/vllm-project/vllm-ascend/pull/28051) | @lcz479 | GLM-5.4 DFlash2/DSpark target 捕获与 KV 规划 / DFlash2 prefill 投影 workspace 限界 / DFlash2 relay 保留 Qwen4 DSpine2 pipeline / Mooncake pull 重放三个 DSpine2 prompt token |

### B1 · 公共模块 · 已合入（精选）

**[#27961](https://github.com/vllm-project/vllm-ascend/pull/27961) Step3.7 flash-attention（FA_v1）后端支持**　`✅`　`@chenzhh69`

**[#27375](https://github.com/vllm-project/vllm-ascend/pull/27375) Scheduler：ShortRequestFirst 短队列 opt-in SJF 排序**　`✅`　`@Wwwtrrr`（昨日 🆕 今日合入）

**[#27089](https://github.com/vllm-project/vllm-ascend/pull/27089) Mistral 5 Nano：稀疏 MQA + 1M 上下文（2/N）**　`✅`　`@do420`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27710](https://github.com/vllm-project/vllm-ascend/pull/27710) / [#27709](https://github.com/vllm-project/vllm-ascend/pull/27709) / [#27647](https://github.com/vllm-project/vllm-ascend/pull/27647) ✅ | @Angazenn | KVCacheGroup [3B/3C/3A] AscendStore 核心/共享 pool/leaf helpers 迁移（昨日 🆕） |
| [#27421](https://github.com/vllm-project/vllm-ascend/pull/27421) ✅ | @baolongsun | EPLB：STAIR validate_plan 向量化（昨日 🆕） |
| [#27655](https://github.com/vllm-project/vllm-ascend/pull/27655) | @NingLee | Sparse FlashDecode split-merge 对零有效 KV 行防护 |
| [#27556](https://github.com/vllm-project/vllm-ascend/pull/27556) / [#27555](https://github.com/vllm-project/vllm-ascend/pull/27555) | @tyy0829 / @jiangyinzuo | KV Pool：容量型 Decode 共享 AscendStore cache 策略 / `_global_group_alloc_size` 移入 GvaDataPlane |
| [#27470](https://github.com/vllm-project/vllm-ascend/pull/27470) | @q664171689 | QFA INT8 保留逐层 KV cache dtype |
| [#27370](https://github.com/vllm-project/vllm-ascend/pull/27370) / [#27003](https://github.com/vllm-project/vllm-ascend/pull/27003) | @Esir98 / @hoyoho | HiSparse：Qwen3.8-Flash-Next 不等 TP Pull/layerwise Push / A5 residency resolver 支持 14336 热槽与非 2 幂哈希表 |
| [#26934](https://github.com/vllm-project/vllm-ascend/pull/26934) / [#26978](https://github.com/vllm-project/vllm-ascend/pull/26978) | @dogeByte / @SkychenLee | GLM：KDA 投影与 PCP token 重排融合 / DFlash2 分组卷积优化 |
| [#27079](https://github.com/vllm-project/vllm-ascend/pull/27079) / [#26563](https://github.com/vllm-project/vllm-ascend/pull/26563) | @haley-osment / @jiajinzhu2 | HY4：C8 IndexPool 批处理+跳过空 decode tile / DFly paged C8 历史直读 |
| [#26319](https://github.com/vllm-project/vllm-ascend/pull/26319) | @caozuoba | MooncakeV2：pull 副本 round-robin 跨批保持 + 拓扑感知相位错峰 |
| [#26258](https://github.com/vllm-project/vllm-ascend/pull/26258) / [#26531](https://github.com/vllm-project/vllm-ascend/pull/26531) | @q664171689 / @lilillian | Qwen DFlash 权重对齐 QuaRot targets / C2 自适应校准 scratch 页修复 |
| [#27341](https://github.com/vllm-project/vllm-ascend/pull/27341) | @slippersss | platform.py 模块化 + check_and_update_config 管道化 |
| [#24186](https://github.com/vllm-project/vllm-ascend/pull/24186) / [#24213](https://github.com/vllm-project/vllm-ascend/pull/24213) | @wang6788 / @recky-c | Kimi K3.1：KDA attention metadata 跨 KV cache group 复用 / KVPP descriptor 分配复用 |
| [#27928](https://github.com/vllm-project/vllm-ascend/pull/27928) | @tangdafu | v0.30.0 分支回退 MemFabric/MemCache 到 1.3.1 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#27835](https://github.com/vllm-project/vllm-ascend/pull/27835) [Breakable ACLGraph 4/N] Qwen4 与 Kimi-K3 迁离 torch.compile**　`@zhiyu-wa`

**🆕 [#27926](https://github.com/vllm-project/vllm-ascend/pull/27926) A6：DSv4-Flash 经 HardwareProfile 上 Ascend 960**　`@wangyao-i`

**🆕 [#27997](https://github.com/vllm-project/vllm-ascend/pull/27997) / [#27991](https://github.com/vllm-project/vllm-ascend/pull/27991) [A6] HiFloat4（HiF4）量化支持**　`@ksiyuan`

**🆕 [#28075](https://github.com/vllm-project/vllm-ascend/pull/28075) MemFabric 传输引擎支持 kv_role=kv_both**　`@pbhfcycssjlmm`（接昨日 MooncakePull 同款）

**🆕 [#27949](https://github.com/vllm-project/vllm-ascend/pull/27949) Mooncake KV 传输在 KV-cache UCE 后可复用**　`@WZN-JJB`（接昨日 UCE 请求重算系列）

**🆕 [#27945](https://github.com/vllm-project/vllm-ascend/pull/27945) AscendStore KV pool 内容校验（kv_fp，opt-in shadow/enforce）**　`@Mr-qiji`

#### Mistral 5 系列 / Qwen4 内核 8 连

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27834](https://github.com/vllm-project/vllm-ascend/pull/27834) / [#28043](https://github.com/vllm-project/vllm-ascend/pull/28043) / 🚧 [#28049](https://github.com/vllm-project/vllm-ascend/pull/28049) / [#28072](https://github.com/vllm-project/vllm-ascend/pull/28072) / [#28073](https://github.com/vllm-project/vllm-ascend/pull/28073) | Mistral 5 冲刺 | Mistral Small 4 支持 / Nano GDP 加速+前缀缓存 (4/N) / Flash 文本生成 (6/N 🚧) / 图像输入 (7/N 🚧) / breakable piecewise graphs (8/N 🚧) |
| 🚧 [#27844](https://github.com/vllm-project/vllm-ascend/pull/27844) – [#27853](https://github.com/vllm-project/vllm-ascend/pull/27853) | @Karryking3 | Qwen4 内核 8 连：56 核 persistent dense QKV split RMSNorm mRoPE / fused_gdn_prepare 行向量化 / QSA group pooling + index packing 向量化 / Indexer RMSNorm mRoPE 多行 tile / PLE lookup 4 行 tile / MoE gate add 4 行 / paired-row RMSNorm+sigmoid kernel / Direct-ELF Union GBSA C8 (MXFP8) bypass |

#### KVCacheGroup / KV Transfer / MoE / Qwen

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28063](https://github.com/vllm-project/vllm-ascend/pull/28063) / [#27952](https://github.com/vllm-project/vllm-ascend/pull/27952) / [#27942](https://github.com/vllm-project/vllm-ascend/pull/27942) / [#27954](https://github.com/vllm-project/vllm-ascend/pull/27954) / [#28042](https://github.com/vllm-project/vllm-ascend/pull/28042) | @Angazenn 等 | KVCacheGroup 迁移继续：routing gate 简化 + 多组 pool sizing 入 config builder / Mooncake P2P V2、SFA、HiSparse PD、V1 connectors [2] / KVPP 入 KVCacheLayerConfig / Step-5 planner 统一分配 / Gemma 4 统一 KV 分配 |
| 🆕 [#28044](https://github.com/vllm-project/vllm-ascend/pull/28044) / [#28040](https://github.com/vllm-project/vllm-ascend/pull/28040) / [#28067](https://github.com/vllm-project/vllm-ascend/pull/28067) / [#27948](https://github.com/vllm-project/vllm-ascend/pull/27948) | KV 基础设施 | MooncakeConnectorV2 合并字节相邻 packed KV 页组件 / HiSparse 原生 cache planning 支持 Decode MemCache 容量 / Engram host-offload 行改 preadv 读取 / EC Transfer 按模型 similarity layout |
| 🚧 [#28050](https://github.com/vllm-project/vllm-ascend/pull/28050) / [#27944](https://github.com/vllm-project/vllm-ascend/pull/27944) / [#27927](https://github.com/vllm-project/vllm-ascend/pull/27927) | KV Offload | PreemptOffloadWorker 批量 NPU DMA（`swap_blocks_batch`）/ MiniMax M3.1 FP8 KV 在 Mooncake V2 转换 🚧 / HiSparse next layer prefetch |
| 🆕 [#28041](https://github.com/vllm-project/vllm-ascend/pull/28041) / [#27899](https://github.com/vllm-project/vllm-ascend/pull/27899) / [#27863](https://github.com/vllm-project/vllm-ascend/pull/27863) / [#27956](https://github.com/vllm-project/vllm-ascend/pull/27956) | MoE | A3 小-M W4A8 GMM2 MC2 decode 加速 / A2 纯 AIV 免 permute 小-M W4A8 内核 / A5 上 CANN MegaMoE 支持 BF16 routed experts / AllGather routing 后显式 MXFP8 量化 🚧 |
| 🆕 [#27888](https://github.com/vllm-project/vllm-ascend/pull/27888) / [#27887](https://github.com/vllm-project/vllm-ascend/pull/27887) / [#27869](https://github.com/vllm-project/vllm-ascend/pull/27869) | MoE 修复 | router 权重三处重复施加修复：All2AllV 输入加权 / AllGather combine / apply_router_weight_on_input 时跳过 re-weight |
| 🆕 [#27953](https://github.com/vllm-project/vllm-ascend/pull/27953) / [#27903](https://github.com/vllm-project/vllm-ascend/pull/27903) / [#27886](https://github.com/vllm-project/vllm-ascend/pull/27886) / [#27885](https://github.com/vllm-project/vllm-ascend/pull/27885) / [#27826](https://github.com/vllm-project/vllm-ascend/pull/27826) / [#27902](https://github.com/vllm-project/vllm-ascend/pull/27902) | Qwen/attention | MegaGDN prefill + 投机解码上 Qwen3.8-27B TP2 / BF16 Qwen3 融合 QK RMSNorm+RoPE / GLM 稀疏 attention 跨批 PCP 均衡 / PCP AllGather 后 packed C8 KV 行只写一次 / GBSA decode 缓冲按请求布局复用 / LightningIndexer block ID 复用 |
| 🚧 [#27909](https://github.com/vllm-project/vllm-ascend/pull/27909) / [#27907](https://github.com/vllm-project/vllm-ascend/pull/27907) / [#27959](https://github.com/vllm-project/vllm-ascend/pull/27959) / [#27958](https://github.com/vllm-project/vllm-ascend/pull/27958) | @HXL0024 等 | Kimi KDA/Qwen GDN/PLE 免重复 decode AllGather / 统一 recurrent PCP metadata + packed ReduceScatter / Qwen4Exp DFlash2 自适应验证 / A3 动态 INT4 QSA indexing |
| 🆕 [#28038](https://github.com/vllm-project/vllm-ascend/pull/28038) 🚧 / [#28046](https://github.com/vllm-project/vllm-ascend/pull/28046) / [#28039](https://github.com/vllm-project/vllm-ascend/pull/28039) 🚧 | GDN | FlashQLA-NPU 零拷贝 packed GDN prefill 后端（A3）/ Dory 2.0 fused_recurrent_gated_delta_product / Qwen4 标准 decode 实验性 GDN replay |
| 🆕 [#27879](https://github.com/vllm-project/vllm-ascend/pull/27879) / [#27867](https://github.com/vllm-project/vllm-ascend/pull/27867) / [#28017](https://github.com/vllm-project/vllm-ascend/pull/28017) | EPLB | workspace 行拷贝批处理 / STAIR 负载统计按层 shard reduce-scatter / HY4 Flash target 模型 EPLB 上 950DT |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#27955](https://github.com/vllm-project/vllm-ascend/pull/27955) | attention 重构 | GLM / Kimi / Qwen 共享头并行投影与权重分片 |
| [#27935](https://github.com/vllm-project/vllm-ascend/pull/27935) | Qwen3.6 | v0.34.0：RecoverSSM + INT8 QFA 优化 A3 投机解码 |
| [#27900](https://github.com/vllm-project/vllm-ascend/pull/27900) / [#28053](https://github.com/vllm-project/vllm-ascend/pull/28053) | Triton | softplus 负尾下流修复铺开 / QKNormRope fusion split 尺寸不匹配防护 |
| [#27898](https://github.com/vllm-project/vllm-ascend/pull/27898) / [#27963](https://github.com/vllm-project/vllm-ascend/pull/27963) | 运行时 | 加载 NPU 权重前冻结启动堆 / `enable_op_early_start` 开关 |
| [#28003](https://github.com/vllm-project/vllm-ascend/pull/28003) / [#28005](https://github.com/vllm-project/vllm-ascend/pull/28005) / [#28028](https://github.com/vllm-project/vllm-ascend/pull/28028) | 修复 | 融合 categorical 采样尊重 masked token IDs / SFA 清零稀疏 kernel 未写查询行 / FCFS 缓存重排保留长请求等待时间 |
| [#28016](https://github.com/vllm-project/vllm-ascend/pull/28016) / [#28015](https://github.com/vllm-project/vllm-ascend/pull/28015) / [#28022](https://github.com/vllm-project/vllm-ascend/pull/28022) | 量化 | 310P W8A8 静态权重保留 FP32 deq_scale 位 / FP8 attention 不支持时给出可行动报错 / FRACTAL_NZ 权重按原始 host 字节预取保 ACL 图捕获 |
| [#27986](https://github.com/vllm-project/vllm-ascend/pull/27986) / [#27985](https://github.com/vllm-project/vllm-ascend/pull/27985) / [#28024](https://github.com/vllm-project/vllm-ascend/pull/28024) | Mooncake | 空闲 scheduler completion socket 限界 / 拒绝不完整 full-attention KV block mapping / 传输失败与端点变更时失效陈旧 pull metadata |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
