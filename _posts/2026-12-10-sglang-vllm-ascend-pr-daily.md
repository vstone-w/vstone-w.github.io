---
title: "sglang & vllm-ascend PR 日报 2026-12-10"
date: 2026-12-10 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-09 08:00 → 2026-12-10 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 338 | 104 | 57 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 144 | 61 | 16 |

- **sglang 侧**：DeepSeek-V4.1 全栈推进——SM103（B300 级）性能大系列一天 5 连 draft（DSA FP8 稀疏 decode / BF16 decode GEMM / MNNVL Lamport+MLA 通信融合 / host KV 预算 / FC1 预取），CAKE NVFP4 稀疏 MLA 上 SM120，EPLB 的 LPLB 正式对 DSv4/V4.1 启用，非 MLA（GQA & Hybrid-Linear）PD 分离支持 DCP；公共侧 @nvjullin 一人连投 HiCache L3（8 条）与 disagg/PP 异步（10+ 条）两个系列。
- **vllm-ascend 侧**：**DeepSeek V4.1 FlashMLA 后端登陆 Ascend 950**（合入）+ **A2 prefill 大优化合入**（EP 集合通信拍平 + W4A8 预量化）；新提出聚焦 KV Transfer 异构 P/D 导出（GLM 稀疏注意力 + DSv4.1）与 HiSparse×PD/PCP2 组合；容错重试 + MC2 降级、HBM UCE 原地恢复两项可靠性特性合入。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（11）

**[#55088](https://github.com/sgl-project/sglang/pull/55088) [AMD] deepseek-v4.1：ROCm PD prefill 默认开启 decoder SWA bounded replay**　`✅`　`@Arist12`

此前 ROCm 的 PD prefill 端对 late layers 逐 token 全量计算，预填充速率只有开启有界回放时的一半；现与 CUDA 对齐默认开启（延续昨日新提出的 #56437 方向）。

**[#50111](https://github.com/sgl-project/sglang/pull/50111) HiCache：page_unified 支持 DeepSeek V4/V4.1 与 DSA pools**　`✅`　`@huangtingwei9988`

覆盖 DSv4/v4.1 的 SWA、C1/C2/C4/C128 压缩 KV、indexer payload/scale、RoPE buffer 与持久 compressor checkpoint；普通 DSA（MLA KV + indexer owner-layer pools）以 GLM-5.2 验证。完整原生页按 pool 角色存为独立 L3 对象。

**[#51313](https://github.com/sgl-project/sglang/pull/51313) dsa：FP8 paged MQA logits kernel 修 PDL 读取竞态**　`✅`　`@YAMY1234`

`FP8MQALogitsKernel` 默认开 PDL，但 prologue 在 `griddepcontrol_wait` 之前就读了调度元数据与上下文长度——现改为等待后读取。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56455](https://github.com/sgl-project/sglang/pull/56455) | @hnyls2002 | qsa：MTP draft-decode 行 valid-first 重排，packed decode 才能真正 attend 到被起草的 token |
| [#56450](https://github.com/sgl-project/sglang/pull/56450) | @kpham-sgl | dsa：prefill lite top-k 只在本 rank 的 ShardQ 行上打分（昨日新提今日合入） |
| [#54827](https://github.com/sgl-project/sglang/pull/54827) | @dmtri35 | kda-dwdp：Kimi-K3 的 MLA/latent 投影与 MoE gate 按 DP 分片（`--kda-dwdp-size`，N=4 时再省数十 GB/卡） |
| [#48893](https://github.com/sgl-project/sglang/pull/48893) | @mqhc2020 | [AMD] attention：gfx1250 用 ASM FMHA 融合 prefix-K 组装与 FP8 MLA prefill |
| [#56615](https://github.com/sgl-project/sglang/pull/56615) | @and-landy | [NVIDIA] moe：BF16 Mixtral / Qwen2-MoE / DeepSeek-V2 在 SM100 默认走 flashinfer_trtllm |
| [#56607](https://github.com/sgl-project/sglang/pull/56607) | @chilltongx | moe：FlashInfer TRT-LLM runner 中 DeepSeekV3 非 FP32 路由 logits 统一 cast BF16（#56022 的后续补齐） |
| [#53084](https://github.com/sgl-project/sglang/pull/53084) | @dqh1900013087-tech | [Ascend] hicache：DeepSeek-V4 的 AiCPU kernel 预热提前到 Mooncake L3 注册之前（修复启动顺序依赖） |
| [#56514](https://github.com/sgl-project/sglang/pull/56514) | @EdwardXuy | [Test][NPU] deepseek_v4：A3 16P 精度用例临时关 breakable prefill graph（HDK 25.5.x 驱动 507018） |

### A2 · DeepSeek 相关 · 新提出（46）

**🚧 SM103（B300 级）DeepSeek 性能大系列（@mattteochen，一天 5 连 draft）**

| PR | 要点 |
| --- | --- |
| 🚧 [#56724](https://github.com/sgl-project/sglang/pull/56724) | dsa/spec：opt-in SM103 FP8 稀疏 MLA decode、GVR/GVR2 top-k、CAP8 MQA logits、verify Q-prep 重叠、并行 AIR top-p |
| 🚧 [#56719](https://github.com/sgl-project/sglang/pull/56719) | sm103：opt-in BF16 decode GEMM 分发、CTA-capped shared experts、2-slice router GEMM、BF16 draft MoE 回退 |
| 🚧 [#56725](https://github.com/sgl-project/sglang/pull/56725) | SM103：hybrid attn_tp+EP 的 MNNVL Lamport 集合通信与 MLA 通信融合 |
| 🚧 [#56722](https://github.com/sgl-project/sglang/pull/56722) | prefill/hicache：PP 加权 host KV 预算、持久 Triton UVA KV swap、2-CTA union 稀疏 MLA prefill |
| 🚧 [#56723](https://github.com/sgl-project/sglang/pull/56723) | moe：opt-in SM103 FC1 权重预取、warp-specialized FC1 调度、FC2-epilogue Lamport combine push |

**🚧 [#56726](https://github.com/sgl-project/sglang/pull/56726) [NVIDIA] deepseek-v4.1：SM120 上的 CAKE NVFP4 稀疏 MLA**　`🚧`　`@dqxlzlz`

**🆕 [#56671](https://github.com/sgl-project/sglang/pull/56671) EPLB：DeepSeek-V4/V4.1 启用 LPLB**　`🆕`　`@xuebwang`

路由时负载均衡（LPLB）正式接入 DSv4/v4.1（ascend 侧同名特性 #25114 的 sglang 落地）。

**🆕 [#56772](https://github.com/sgl-project/sglang/pull/56772) disaggregation：非 MLA（GQA & Hybrid-Linear）PD 分离支持 DCP**　`🆕`　`@xuhuan51`

**🆕 [#56831](https://github.com/sgl-project/sglang/pull/56831) processor：DeepSeek-V4/V4.1 forced tool calls / strict tools 降级到 xgrammar model tags**　`🆕`　`@0x412e42`

#### DSA / MLA 内核与 CUDA graph（NVIDIA）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56569](https://github.com/sgl-project/sglang/pull/56569) | @kpham-sgl | dsa：DCP prefill 的 KV / index-K 采集改走对称内存 |
| [#56661](https://github.com/sgl-project/sglang/pull/56661) | @nvjullin | dsa：prefill 稀疏 MLA 直接写入调用方的 attention output buffer |
| [#56644](https://github.com/sgl-project/sglang/pull/56644) | @Wangyuaneee123 | DSA：Hopper TileLang attention 按 live KPool slots 限界 |
| [#56653](https://github.com/sgl-project/sglang/pull/56653) | @nvjullin | dsa：draft steps 按批大小共享同一 graph metadata 对象 |
| [#56652](https://github.com/sgl-project/sglang/pull/56652) | @nvjullin | dsa：投机解码 CUDA graph 移除 page_size=1 表 |
| [#56622](https://github.com/sgl-project/sglang/pull/56622) | @nvjullin | dsa：decode / draft-extend 页表 metadata grid 限界 |
| [#56648](https://github.com/sgl-project/sglang/pull/56648) | @nvjullin | spec：draft-extend graph 直接写 top-1 proposal 与 DSA seed rows |
| [#56657](https://github.com/sgl-project/sglang/pull/56657) | @nvjullin | megakernel：暴露 KV write slots 与 DSA KV row layout，构建期可重排权重 |
| [#56632](https://github.com/sgl-project/sglang/pull/56632) | @weireweire | mhc：SM103a early-PDL post-combine-norm decode kernel |
| [#56577](https://github.com/sgl-project/sglang/pull/56577) | @weireweire | mhc：SM103a TMA HC-mix + Sinkhorn decode kernel |
| [#56621](https://github.com/sgl-project/sglang/pull/56621) | @luoroger37 | dsv41：Hopper 小行数 mHC statistics 预热 |

#### AMD gfx950/1250 DSA·MLA 系列（@kevin-mii 领投）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56627](https://github.com/sgl-project/sglang/pull/56627) | @kevin-mii | dsa：gfx950 DCP decode paged logits 改 8-waves/EU、128-key grid |
| [#56547](https://github.com/sgl-project/sglang/pull/56547) | @kevin-mii | dsa：gfx950 稀疏 MLA KV 行改 64-bit 偏移 |
| [#56537](https://github.com/sgl-project/sglang/pull/56537) | @kevin-mii | dsa：DCP top-k 的 localize-compact 折叠进 global select（gfx950） |
| 🚧 [#56546](https://github.com/sgl-project/sglang/pull/56546) | @kevin-mii | dsa：fp8_ds_mla KV store 融进 gfx950 indexer front |
| 🚧 [#56538](https://github.com/sgl-project/sglang/pull/56538) | @kevin-mii | dsa：gfx950 DCP decode indexer 的 LL top-k（K3.1 runtime master） |
| [#56746](https://github.com/sgl-project/sglang/pull/56746) | @radwivedula | dsa/indexer：gfx950 top-k refinement 保留并列 2048th score 的全部 key（Hyperloom） |
| [#56745](https://github.com/sgl-project/sglang/pull/56745) | @akao-amd | dsv4：breakable prefill-graph metadata 行跨 captured buckets 共享 |
| [#56663](https://github.com/sgl-project/sglang/pull/56663) | @bingxche | aiter：DSv4 TP4 shared-expert down_proj（M=177..192）改用接受列主序 x_scale 的 CK kernel |
| 🚧 [#56549](https://github.com/sgl-project/sglang/pull/56549) | @kevin-mii | kimi_k3：opt-in 合并 MLA front GEMM（gfx950） |

#### NPU / 存储链路

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#56741](https://github.com/sgl-project/sglang/pull/56741) | @OrangeRedeng | [NPU] MegaMoE：A3 窄 DSA exchange + rank-local attention 投影 |
| 🚧 [#56669](https://github.com/sgl-project/sglang/pull/56669) | @ChongHu1123 | HiSparse：经 UMBP 回填 shared-index MLA miss |
| [#56611](https://github.com/sgl-project/sglang/pull/56611) | @luoroger37 | linker：复制 MLA 的 Mooncake lookup 去重 |
| [#56494](https://github.com/sgl-project/sglang/pull/56494) | @stellaxcpeng | [NPU] MTP prefill 消除两次 seq-len D2H 传输 |
| [#56495](https://github.com/sgl-project/sglang/pull/56495) | @weireweire | dsv4：early-verify 与 draft-block attention metadata 刷新融合 |

#### 投机解码 / MTP 采样捕获系列（@SeaAsters）

| PR | 要点 |
| --- | --- |
| [#56524](https://github.com/sgl-project/sglang/pull/56524) | spec：Qwen4 QSA MTP 非 last token 走 KV-only 快路径（@maocheng23） |
| 🚧 [#56796](https://github.com/sgl-project/sglang/pull/56796) | speculative：为 Frozen-KV MTP 捕获已提交采样行 |
| 🚧 [#56795](https://github.com/sgl-project/sglang/pull/56795) | eagle：多层树的已提交采样行捕获 |
| 🚧 [#56794](https://github.com/sgl-project/sglang/pull/56794) | eagle：经典链式拒绝的采样 mask 捕获 |
| 🚧 [#56799](https://github.com/sgl-project/sglang/pull/56799) | [NPU] eagle：固定 Ascend verifier 的采样 mask 捕获 |
| 🚧 [#56791](https://github.com/sgl-project/sglang/pull/56791) | dspark：有界 top-p-only 采样 mask 捕获 |
| 🚧 [#56790](https://github.com/sgl-project/sglang/pull/56790) | sampling：无有限 top-k 时的普通 min-p 支持 |

#### 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56503](https://github.com/sgl-project/sglang/pull/56503) | @Ronnie-Rui | moe：DeepGEMM contiguous runner 融合 SiLU+mul 与 FP8 group 量化 |
| [#56734](https://github.com/sgl-project/sglang/pull/56734) | @shangrilar | [SM100] fp8：per-tensor FP8 MoE 权重重量化为 UE8M0 供 DeepGEMM |
| [#56533](https://github.com/sgl-project/sglang/pull/56533) | @phphlio1 | glm-5.3-flash：融合前保留流式 MLA 投影 |
| 🚧 [#56754](https://github.com/sgl-project/sglang/pull/56754) | @nvjullin | megakernel：step-scoped slots，被覆盖的 step 可在 SGLang forward 内跑自家 kernel |
| [#56588](https://github.com/sgl-project/sglang/pull/56588) | @chenyang08056032 | [Test][NPU] A5 精度用例新增 DeepSeek-V3.1-Terminus 与 Qwen3.6 |

### B1 · 公共模块 · 已合入（精选）

#### 会话 / 服务端

**[#55135](https://github.com/sgl-project/sglang/pull/55135) session：按引用 fork 流式会话**　`✅`　`@dywsjtu`

配套 [#55134](https://github.com/sgl-project/sglang/pull/55134) 流式会话每轮共享历史——会话树/多分支场景的基础设施。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56463](https://github.com/sgl-project/sglang/pull/56463) | @metamergebot | entrypoints：/metrics 由独立 helper 进程服务，抓取不再阻塞 token 流 |
| [#55774](https://github.com/sgl-project/sglang/pull/55774) | @mickqian | http_server：tokenizer 进程限制 torch intra-op 线程数 |
| [#51952](https://github.com/sgl-project/sglang/pull/51952) | @Oasis-Git | scheduler：先发 finished 请求的最终输出、再释放其 KV |
| [#55990](https://github.com/sgl-project/sglang/pull/55990) | @colman08 | sampling：跳过恒等的 top_p/top_k renorm，sorted probs 原地过滤 |
| [#56593](https://github.com/sgl-project/sglang/pull/56593) | @metamergebot | logprob：由 forward spans 直接构建扁平 prompt top-logprobs |
| [#56827](https://github.com/sgl-project/sglang/pull/56827) | @hnyls2002 | server_args：移除 --schedule-policy 未实现的 priority 选项 |
| [#55910](https://github.com/sgl-project/sglang/pull/55910) | @JustinTong0323 | parser：识别 chat template 中受保护的 thinking 默认值 |

#### PD 分离 / 通信

**[#50742](https://github.com/sgl-project/sglang/pull/50742) [NVIDIA] 统一内存 PD + DFLASH draft 进入 target window 子池**　`✅`　`@shyeh25`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56434](https://github.com/sgl-project/sglang/pull/56434) | @ShangmingCai | sgl-router：连接关闭后不再原样重发 PD leg |
| [#56594](https://github.com/sgl-project/sglang/pull/56594) | @YAMY1234 | disagg：PP prefill 结果与 parked sends 等待更早启动的 forward |
| [#55239](https://github.com/sgl-project/sglang/pull/55239) | @dlal-sgl | disagg：调大 Python bootstrap listener backlog |
| [#56125](https://github.com/sgl-project/sglang/pull/56125) | @jndevanshu | disaggregation：decode 预分配前回收可驱逐 radix 页 |
| [#52198](https://github.com/sgl-project/sglang/pull/52198) | @YAMY1234 | pp：AsyncPP 3/9——线程提前接收 PP host 消息、拆分 recv_tensor_dict 的 host 半 |

#### KV 缓存 / HiCache / 内存池

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56466](https://github.com/sgl-project/sglang/pull/56466) | @metamergebot | kv-shard：存储后端可设置新链的页 owner；分片迁移整池搬运非交错池 |
| [#56459](https://github.com/sgl-project/sglang/pull/56459) | @metamergebot | mem_cache：KVCacheConfigurator 子类可提供 hybrid SWA pool 类 |
| [#52940](https://github.com/sgl-project/sglang/pull/52940) | @Kh4L | mem-cache：SWA 保留在 replay 裁剪前缀边界之后 |
| [#52660](https://github.com/sgl-project/sglang/pull/52660) | @YAMY1234 | hicache：被拒的 Mamba host 回读从 device anchor state 续接，而非已清空 slot |
| [#51061](https://github.com/sgl-project/sglang/pull/51061) | @YAMY1234 | hicache：运行中请求的空 tracking slot 直接读 host flag |
| [#56460](https://github.com/sgl-project/sglang/pull/56460) | @metamergebot | scheduler：prefill step 结束 hook 接入 busy 计数器 |

#### Attention / 投机解码 / 线性注意力

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56491](https://github.com/sgl-project/sglang/pull/56491) | @giansha | qsa：cached-prefix extend 用 in-place paged 稀疏 prefill |
| [#55679](https://github.com/sgl-project/sglang/pull/55679) | @Qiaolin-Yu | qsa：SM121 KDA varlen kernel 回退 + SM120 放行 FP8 indexer |
| [#55678](https://github.com/sgl-project/sglang/pull/55678) | @Qiaolin-Yu | qsa：为多行投机 step 预留 pending index-key ring |
| [#54361](https://github.com/sgl-project/sglang/pull/54361) | @YAMY1234 | speculative：DSpark round 绑定 plugin runtime |
| [#55681](https://github.com/sgl-project/sglang/pull/55681) | @Qiaolin-Yu | qwen4：为 EAGLE3 与 DFlash draft 捕获 aux hidden states |
| [#55462](https://github.com/sgl-project/sglang/pull/55462) | @Oasis-Git | DFlash：启动时按 decode bucket 捕获 aux draft-KV append graphs |
| [#51052](https://github.com/sgl-project/sglang/pull/51052) | @YAMY1234 | spec：EAGLE draft top-1 复用 sampler 的 argmax |
| [#56609](https://github.com/sgl-project/sglang/pull/56609) / [#56623](https://github.com/sgl-project/sglang/pull/56623) | @ch-wan | linear-attn：verify kernel 写 strided request scratch（重构）+ Mamba2/LFM2/Lightning 在 PP 稳定行写 verify scratch |
| [#53919](https://github.com/sgl-project/sglang/pull/53919) | @lauthu | beam-search：任意 beam 宽度组合复用 decode graphs |
| [#55756](https://github.com/sgl-project/sglang/pull/55756) | @jybsuper | lora：Blackwell 上提速 NVFP4 W4A16 MoE LoRA 并削减 block-scale 显存 |

### B2 · 公共模块 · 新提出（精选）

#### HiCache L3 系列（@nvjullin 一天 8 连，成体系重构）

| PR | 要点 |
| --- | --- |
| [#56675](https://github.com/sgl-project/sglang/pull/56675) | hicache：reload 时 opt-in 独占 L3 move |
| [#56665](https://github.com/sgl-project/sglang/pull/56665) | hicache：write_back 下 host eviction 时写入 opt-in 独占 L3 |
| [#56674](https://github.com/sgl-project/sglang/pull/56674) | hicache：PP0 自身 L3 lookup miss 推迟到下一 tick 结算（opt-in） |
| [#56658](https://github.com/sgl-project/sglang/pull/56658) | hicache：cache-mode L3 write_back + 乐观 prefill，opt-in device-anchor L3 查找 |
| [#56659](https://github.com/sgl-project/sglang/pull/56659) | hicache：按实测 host 余量选取显式 host pool 大小 |
| [#56676](https://github.com/sgl-project/sglang/pull/56676) | hicache：独占 L3 下 prefill 驱逐备份与在途 forward 重叠 |
| [#56660](https://github.com/sgl-project/sglang/pull/56660) | hicache：direct_kernel page_row grid 封顶 16 CTA（Blackwell） |
| [#56639](https://github.com/sgl-project/sglang/pull/56639) | hicache：buffer_only PP 准入状态各 rank 严格一致 |

#### PD 分离 / PP 异步系列（@YAMY1234 / @nvjullin / @metamergebot）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#56605](https://github.com/sgl-project/sglang/pull/56605) | @YAMY1234 | AsyncPP 4/9：PP PD prefill 本地结果、去 output ring、带 prefill_complete |
| 🚧 [#56628](https://github.com/sgl-project/sglang/pull/56628) | @YAMY1234 | disagg：解耦 PP prefill stages 的 host progress（默认关） |
| [#56606](https://github.com/sgl-project/sglang/pull/56606) | @YAMY1234 | pd：PP prefill 请求在 stage 0 自己的 KV transfer 上释放（默认关） |
| [#56618](https://github.com/sgl-project/sglang/pull/56618) | @YAMY1234 | disaggregation：PP linker load 判定结果改走 host 消息 |
| [#56651](https://github.com/sgl-project/sglang/pull/56651) | @YAMY1234 | disagg：Mamba state 提前搭上 PP prefill 的 early send |
| [#56590](https://github.com/sgl-project/sglang/pull/56590) | @YAMY1234 | disagg：prefill PP stage 不均时 MHA KV 保持在各自层 |
| [#56578](https://github.com/sgl-project/sglang/pull/56578) | @Kylinny | disagg：注册时拒绝 attention TP 不匹配的统一内存对端 |
| [#56662](https://github.com/sgl-project/sglang/pull/56662) | @nvjullin | disaggregation：decode DP-rank 推迟到 KV 就绪时放置 |
| [#56624](https://github.com/sgl-project/sglang/pull/56624) | @nvjullin | pd/pp：prefill 结果经 copy stream 拷回主机 |
| [#56649](https://github.com/sgl-project/sglang/pull/56649) | @nvjullin | pp：PP tensor 消息改走 copy engine 而非 NCCL |
| [#56608](https://github.com/sgl-project/sglang/pull/56608) | @metamergebot | pd：decode 端 TTFT 从 prefill 回执时间起算 |
| [#56462](https://github.com/sgl-project/sglang/pull/56462) | @metamergebot | disagg：每个 decode 请求独立的 prefill 并行信息重试预算 |

#### Attention / CUDA graph / 采样

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56804](https://github.com/sgl-project/sglang/pull/56804) | @xuhuan51 | attention/flashinfer：**支持 GQA decode 上下文并行（DCP）** |
| [#56807](https://github.com/sgl-project/sglang/pull/56807) | @and-landy | [NVIDIA] attention：滑窗 target verify 路由到 grouped-head split-KV kernel |
| [#56815](https://github.com/sgl-project/sglang/pull/56815) | @LDD19 | qsa：SM80–SM89 上 split-K in-place 稀疏 decode |
| [#56583](https://github.com/sgl-project/sglang/pull/56583) | @Shadowell | attention：QSA 增加 CUDA Triton decode 回退与零 normalizer 防护 |
| [#56516](https://github.com/sgl-project/sglang/pull/56516) | @dini-decagon | [NVIDIA] attention：block-bidirectional extends 跑 FlashAttention（FA3/FA4）+ shared-state 分组 |
| [#56592](https://github.com/sgl-project/sglang/pull/56592) | @dini-decagon | cuda_graph：bidir_prefix_len 批次启用 breakable prefill graphs |
| 🚧 [#56484](https://github.com/sgl-project/sglang/pull/56484) | @Monstertail | plugins：forward 热重载中重捕 FULL/BREAKABLE prefill graphs（实验） |
| [#56677](https://github.com/sgl-project/sglang/pull/56677) | @nvjullin | spec：top-p verify 采样链免去 TP broadcast（opt-in） |
| [#56655](https://github.com/sgl-project/sglang/pull/56655) | @nvjullin | spec：sampled verify 的 top-p renorm apply 按 CTA 切分 |
| [#56654](https://github.com/sgl-project/sglang/pull/56654) | @nvjullin | spec：target-verify CUDA graph token 行 pad 到 attention TP 尺寸 |
| [#56816](https://github.com/sgl-project/sglang/pull/56816) | @maocheng23 | spec：DMTP post-verify 的 CUDA graph 与多流重叠 |
| [#56843](https://github.com/sgl-project/sglang/pull/56843) | @maocheng23 | spec：DMTP / DFlash2 的 FP8 candidate lm_head 投影 |
| [#56571](https://github.com/sgl-project/sglang/pull/56571) | @pollow | sampling：opt-in --enable-teacher-forced-decode + per-step token_ids_logprob |
| [#56519](https://github.com/sgl-project/sglang/pull/56519) / [#56517](https://github.com/sgl-project/sglang/pull/56517) | @weireweire | dspark：降低 decode 主机 CPU 开销与图间 GPU 气泡 / draft 采样参数按 slot 单 Triton launch 解析 |

#### 内存 / Mamba / 调度

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56513](https://github.com/sgl-project/sglang/pull/56513) | @dmtri35 | mem_cache：host-only checkpoint 下 device Mamba 紧凑 sizing，新增 --hicache-mamba-full-memory-ratio |
| [#56511](https://github.com/sgl-project/sglang/pull/56511) | @dmtri35 | mem_cache：匹配时刷新 host Mamba LRU，state_cost 驱逐扩展到 host 层 |
| [#56507](https://github.com/sgl-project/sglang/pull/56507) | @colman08 | mem_cache：SWA 与 HiSparse 分配器设置 frees_act_at_once |
| [#56591](https://github.com/sgl-project/sglang/pull/56591) | @dini-decagon | mamba：融合 temporal slot COW 拷贝，prefill-only bidir 问题只读借用 SSM |
| [#56696](https://github.com/sgl-project/sglang/pull/56696) | @decajoin | scheduler：prefill 准入提前让路时释放 Mamba COW slot |
| [#56711](https://github.com/sgl-project/sglang/pull/56711) | @lviy | scheduler：_retract_batches 重排队时传 is_retracted=True |
| [#56647](https://github.com/sgl-project/sglang/pull/56647) | @G-haoyu | scheduler：chunked prefill 续段保持页对齐 |
| [#56835](https://github.com/sgl-project/sglang/pull/56835) | @ziqifan617 | hicache：从 KVCR 对端拉取带提示的 SWA/Mamba state |

#### 量化 / 内核 / 平台

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56673](https://github.com/sgl-project/sglang/pull/56673) | @rynwang | [NVIDIA] moe/hpc_ops：SM120 经 HPC-Ops fuse_moe_mxfp8 支持 W8A8/W4A8 MoE |
| [#56809](https://github.com/sgl-project/sglang/pull/56809) | @JackZeng0208 | [SAIL] quantization：支持 compressed-tensors W8A8 INT8 linear |
| [#56763](https://github.com/sgl-project/sglang/pull/56763) | @Ronnie-Rui | fp8：分组 UE8M0 权重有界批内就地重量化 |
| [#56585](https://github.com/sgl-project/sglang/pull/56585) | @Shadowell | quantization：GPTQ/AutoRound Marlin MoE 启用 128-tile 中间 padding |
| [#56738](https://github.com/sgl-project/sglang/pull/56738) | @xuhuan51 | [NPU] dflash：DFlash/DFlash2 登陆 Ascend（ModelSlim QuaRot、双向 SWA、DCP、Triton/融合 KV 加速） |
| [#56496](https://github.com/sgl-project/sglang/pull/56496) | @zwqgkd | [NPU] KDA：新增 Ascend FlashKDA prefill 并复用 metadata |
| 🚧 [#56765](https://github.com/sgl-project/sglang/pull/56765) | @AnuSajikumar6264 | [CPU] attention：KDA 线性注意力跑上 CPU |
| [#56650](https://github.com/sgl-project/sglang/pull/56650) | @blzheng | [CPU] int4：bf16 AMX W4A16 路径 + VNNI 小 M 扩展到 int4 GEMM/MoE |
| [#56758](https://github.com/sgl-project/sglang/pull/56758) | @Ronnie-Rui | fla：GDN/KDA chunk forward 就地复用 u 并尽早释放中间量 |
| [#56515](https://github.com/sgl-project/sglang/pull/56515) | @Shunkangz | RSI：在线更新接口 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#55378](https://github.com/sgl-project/sglang/pull/55378) / [#55376](https://github.com/sgl-project/sglang/pull/55376) / [#55375](https://github.com/sgl-project/sglang/pull/55375) | qwen4/SM120 ✅ | 昨日三连 draft 今日合入：HC 层边界融合 / 1..16 token indexed BF16 routed MoE / gated HC mix |
| [#55190](https://github.com/sgl-project/sglang/pull/55190) – [#55193](https://github.com/sgl-project/sglang/pull/55193) | AMD Qwen4 Day0 ✅ | Day0-1..4 四连：Split-K 稀疏 decode verify、HC combine+norm 融合、fused M-RoPE、BF16 GDN 输入投影打包 |
| [#56792](https://github.com/sgl-project/sglang/pull/56792) | Kimi-K3 | [AMD] gfx950 融合 post-MoE all-reduce、latent RMSNorm 与流式 all-gather（Hyperloom） |
| [#56556](https://github.com/sgl-project/sglang/pull/56556) / [#56551](https://github.com/sgl-project/sglang/pull/56551) | Kimi-K3 ✅ | [AMD] gfx950 行分片 prefill 开关默认化 / A8W4 路由改在树计数排序；另有 4 条 draft（#56553/#56554/#56555/#56549） |
| [#56474](https://github.com/sgl-project/sglang/pull/56474) – [#56478](https://github.com/sgl-project/sglang/pull/56478) / [#56803](https://github.com/sgl-project/sglang/pull/56803) | muse-spark | [AMD] gfx950 五连：单 kernel SWA verify、full verify 分段 reduce、TP4 列切分 finalize、HIP FFN 边界、40–96 行 FP8 verify GEMM |
| [#55095](https://github.com/sgl-project/sglang/pull/55095) / [#55234](https://github.com/sgl-project/sglang/pull/55234) | minimax-m3 ✅ | SM107（Rubin）MSA-v1 NVFP4 decode / SM90 FP8-KV 稀疏 prefill block 选择 kernel |
| [#56833](https://github.com/sgl-project/sglang/pull/56833) | minimax | attention：GB300 上融合 MSA prefill Index-K 准备 |
| [#53685](https://github.com/sgl-project/sglang/pull/53685) | hunyuan ✅ | [NVIDIA] hunyuan_v4_flash：SM90 小 batch iHC post+pre+RMSNorm 集群 kernel |
| [#54660](https://github.com/sgl-project/sglang/pull/54660) | inkling2 ✅ | Hopper DSpark verify 远端 key 免 mask + bias 预取（MXFP8 KV） |
| [#56565](https://github.com/sgl-project/sglang/pull/56565) | mistral-large-4 | 模型 fast path、tiled SSMax、KV-sharing PP stages、混合 NVFP4/FP8 experts |
| [#56757](https://github.com/sgl-project/sglang/pull/56757) / [#56742](https://github.com/sgl-project/sglang/pull/56742) / [#56532](https://github.com/sgl-project/sglang/pull/56532) | diffusion | 图像生成与有序多图编辑服务 / RDT2-FM 支持 / ABot-World Iris 离线动作条件视频生成 |
| [#56415](https://github.com/sgl-project/sglang/pull/56415) | diffusion ✅ | Ulysses head group 压到两波 attention tiles |
| [#44563](https://github.com/sgl-project/sglang/pull/44563) / [#46874](https://github.com/sgl-project/sglang/pull/46874) | 新格式 ✅ | modelopt 支持打包 GGML 混合精度权重 / gguf 支持 Bolt E4B Q4_K_M |
| [#56629](https://github.com/sgl-project/sglang/pull/56629) / [#56477](https://github.com/sgl-project/sglang/pull/56477) / [#56744](https://github.com/sgl-project/sglang/pull/56744) | 新模型 | Nex-N3（NPU）/ iquest_q1 aux hidden-state 捕获 / mlx MiniCPM5-15B-A2.5B |
| [#56636](https://github.com/sgl-project/sglang/pull/56636) / [#56635](https://github.com/sgl-project/sglang/pull/56635) / [#56634](https://github.com/sgl-project/sglang/pull/56634) / [#56756](https://github.com/sgl-project/sglang/pull/56756) / [#56492](https://github.com/sgl-project/sglang/pull/56492) | kernel 修复 | @qhy991 等连投 int32 溢出/同步发散修复：CuTe L2 swizzle、_situ_and_mul、moe_align、token_bitmask、softcap 1-D grid |
| [#56698](https://github.com/sgl-project/sglang/pull/56698) / [#56541](https://github.com/sgl-project/sglang/pull/56541) | kda/线性注意力 | FlashInfer KDA 拒绝无法寻址的 state pool / conv-state 位置按 host token 数限界 |
| [#56047](https://github.com/sgl-project/sglang/pull/56047) / [#56499](https://github.com/sgl-project/sglang/pull/56499) / [#56785](https://github.com/sgl-project/sglang/pull/56785) / [#56735](https://github.com/sgl-project/sglang/pull/56735) | moe 修复 | SM100 MXFP4 不可达分支清理 / Triton-Marlin 就地输出禁用 / Marlin workspace 就近分配 / NIXL 低延迟 dispatch 上限对齐 |
| [#56601](https://github.com/sgl-project/sglang/pull/56601) | trtllm_mla | decode/verify CUDA graph metadata 在图内刷新（Blackwell） |
| [#56565](https://github.com/sgl-project/sglang/pull/56566) | gemma4 | 图像预处理走共享 artifact cache 复用 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（5）

**[#24599](https://github.com/vllm-project/vllm-ascend/pull/24599) DeepSeek V4.1 FlashMLA 登陆 Ascend 950**　`✅`　`@GDzhu01`

实现 950 上的 DSv4.1 FlashMLA attention 后端（hidden states 到 WoB 全链路），按路线图 #24571 拆分合入：收编 #24598 的输入投影与 #24480 的 WoA/WoB；LMHead 与 QLI→DeepGEMM MQA/DeepSelect 替换单独评审。用 `--attention-backend` 选择。

**[#24351](https://github.com/vllm-project/vllm-ascend/pull/24351) DeepSeek V4.1 Flash prefill 在 A2 上的大优化**　`✅`　`@QwertyJack`

MRV2（`enable_fused_mc2=0` / ALLGATHER）路径：把符合条件的 DP/PCP EP AllGather 与 ReduceScatter 拍平成单 EP 集合通信；W4A8 token 按 owner rank 路由并在 EP gather 前预量化 hidden states（FP32 scale 随 top-k 路由打包）。昨日新提的 backport（#25089）即出自此 PR。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25050](https://github.com/vllm-project/vllm-ascend/pull/25050) / [#25246](https://github.com/vllm-project/vllm-ascend/pull/25246) | @chenlongxiao | sparse_flash_mla_metadata → _vllm 重命名落地 main 与 v0.30.0 |
| [#25199](https://github.com/vllm-project/vllm-ascend/pull/25199) | @vllm-ascend-ci | cherry-pick：Engram 辅助流在 Breakable PIECEWISE 的修复进 v0.34.0（DSv4.1 host 内存子系统） |

### A2 · DeepSeek 相关 · 新提出（11）

**🆕 [#25380](https://github.com/vllm-project/vllm-ascend/pull/25380) KV Transfer：通用异构 P/D KV 导出（GLM 稀疏注意力 + DeepSeek-V4.1）**　`🆕`　`@yancqiang`

**🚧 [#25317](https://github.com/vllm-project/vllm-ascend/pull/25317) [A5] DeepSeek V4.1 Flash HiSparse 与 PD、PCP2、Prefill pooling 组合**　`🚧`　`@EnsoleileMMR`

**🚧 [#25265](https://github.com/vllm-project/vllm-ascend/pull/25265) [A5] DS V4.1 Flash 支持 prefill 侧 DCP 与 PCP+DCP**　`🚧`　`@real-CLiang`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#25257](https://github.com/vllm-project/vllm-ascend/pull/25257) | @real-CLiang | [Attention] 稳定 A5 V4.1 producer 页读取并减少 DCP gathers |
| 🚧 [#25258](https://github.com/vllm-project/vllm-ascend/pull/25258) | @real-CLiang | [KV Pool] V4.1 producer cache 身份与 PCP+DCP 有界回放保持 |
| [#25311](https://github.com/vllm-project/vllm-ascend/pull/25311) / [#25375](https://github.com/vllm-project/vllm-ascend/pull/25375) | @caozq99 | MLA/SFA：Mooncake layerwise pooling 支持堆叠 PCP+DCP（main 与 v0.34.0 两份，注意收敛） |
| 🚧 [#25399](https://github.com/vllm-project/vllm-ascend/pull/25399) | @YujianGuo | DeepSeek vision prefill 的分页 SWA index 展开融合 |
| [#25250](https://github.com/vllm-project/vllm-ascend/pull/25250) | @WEIXILIN0307 | GLM-5.3-Flash MTP：shared_head norm 提前到 SP all-gather 前并复用紧凑 scratch |
| [#25339](https://github.com/vllm-project/vllm-ascend/pull/25339) | @menogrey | refactor：移除 `_deepseek_v2_mla_attention_init` patch |
| [#25256](https://github.com/vllm-project/vllm-ascend/pull/25256) | @beHappyWei | [Test] DeepSeek nightly 增加投机解码验收基线 |

### B1 · 公共模块 · 已合入（精选）

**可靠性 / 容错（本期亮点）**

**[#22274](https://github.com/vllm-project/vllm-ascend/pull/22274) KV-cache HBM UCE 原地恢复**　`✅`　`@WZN-JJB`

**[#24398](https://github.com/vllm-project/vllm-ascend/pull/24398) 容错：重试 + MC2 降级（v0.34.0 cherry-pick，出自 #16145）**　`✅`　`@zWaNg3`

**PD / KV Pool / Mooncake**

**[#21000](https://github.com/vllm-project/vllm-ascend/pull/21000) 实验性新 PD connector：KV pooling 与 PD 共享 Ascend Store 对象**　`✅`　`@Yuli-yx`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25135](https://github.com/vllm-project/vllm-ascend/pull/25135) / [#25136](https://github.com/vllm-project/vllm-ascend/pull/25136) | @nwpu-zxr | KV Transfer：Mooncake 对端缓存扩容 + Push 分区访问隔离（含 v0.34.0 backport） |
| [#24493](https://github.com/vllm-project/vllm-ascend/pull/24493) | @dwoai22 | Mooncake Push 的 DONE ACK 移出 prefill step |
| [#23941](https://github.com/vllm-project/vllm-ascend/pull/23941) | @CoralX7 | Mooncake layerwise 远端 block 索引修复 |
| [#25285](https://github.com/vllm-project/vllm-ascend/pull/25285) | @zhao-stack | AscendStore shared layout 注册在 verified vLLM main 上修复 |
| [#25022](https://github.com/vllm-project/vllm-ascend/pull/25022) / [#25023](https://github.com/vllm-project/vllm-ascend/pull/25023) | @li1how | refactor：KV Pool 使用上游 PP layer ranges（PCP）/ MRV2 继承上游 block ID 写入 |

**Kernel / 量化 / 性能**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25127](https://github.com/vllm-project/vllm-ascend/pull/25127) | @drslark | FA3 GQA 支持 PCP device tiling（昨日新提今日合入） |
| [#24990](https://github.com/vllm-project/vllm-ascend/pull/24990) | @bzncu | 950 上 MX 量化 MoE 模型消除独立 padding 初始化步骤 |
| [#24799](https://github.com/vllm-project/vllm-ascend/pull/24799) | @bzncu | A5 减少 MXFP8 SwiGLU kernel 启动次数 |
| [#24905](https://github.com/vllm-project/vllm-ascend/pull/24905) | @AJF-cmd | QFA INT8-GQA KV cache 重新落地（cherry-pick，#24872 回退后重放） |
| [#24547](https://github.com/vllm-project/vllm-ascend/pull/24547) | @huangxinV587 | W4A8 MXFP4 MoE input projection 未融合修复 |
| [#24784](https://github.com/vllm-project/vllm-ascend/pull/24784) | @Esir98 | HiSparse：Prefill gather kernel 跨 staging 尺寸复用 |
| [#23488](https://github.com/vllm-project/vllm-ascend/pull/23488) | @AngWang7000 | refactor：自定义 situ_mx_quant 替换为 CANN 实现 |
| [#25358](https://github.com/vllm-project/vllm-ascend/pull/25358) | @Eric-dot | NPU 预热后冻结 Python GC heap |

**调度 / 观测 / 投机解码 / 其他特性**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#20854](https://github.com/vllm-project/vllm-ascend/pull/20854) | @dianWang325 | SpecDecode：MRV2 支持 suffix decoding |
| [#23804](https://github.com/vllm-project/vllm-ascend/pull/23804) | @lcf0428 | Expert Offload：新增 LRC 缓存策略 |
| [#22722](https://github.com/vllm-project/vllm-ascend/pull/22722) | @changan593 | Profiler：torch_npu 支持 opt-in 算子调用栈 |
| [#22718](https://github.com/vllm-project/vllm-ascend/pull/22718) | @alex7092 | PRIORITY 抢占时保持调度游标正确 |
| [#25108](https://github.com/vllm-project/vllm-ascend/pull/25108) | @alex7092 | 观测：上报指标框架看不到的 preemption 结局 |
| [#21643](https://github.com/vllm-project/vllm-ascend/pull/21643) | @Akine-Ko | EC Connector：支持 encoder cache 分层卸载 |

### B2 · 公共模块 · 新提出（精选）

#### KV Pool / Transfer / Mooncake

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#25353](https://github.com/vllm-project/vllm-ascend/pull/25353) | @ckeyever | HiSparse：Ascend 上新增全局 Hot KV pool |
| [#25397](https://github.com/vllm-project/vllm-ascend/pull/25397) | @Liuchenbing-2026 | [KV] v0.34.0 mixed-page compact KV cache 布局登陆 Ascend |
| [#25274](https://github.com/vllm-project/vllm-ascend/pull/25274) | @ckeyever | MooncakeHybridConnector 支持 virtual prefill |
| [#25271](https://github.com/vllm-project/vllm-ascend/pull/25271) | @CConory | A2/A3 分离式服务支持 AVSG Host KV decode |
| [#25351](https://github.com/vllm-project/vllm-ascend/pull/25351) | @bwhetl | Mooncake 组内 pull 复用 attention block 切分 |
| [#25316](https://github.com/vllm-project/vllm-ascend/pull/25316) | @LeeonDaa | Qwen3.8-flash-next 支持 PP × layerwise Mooncake pooling |
| 🚧 [#25280](https://github.com/vllm-project/vllm-ascend/pull/25280) | @Q1uqh | MemCache layerwise lookup 异步化，减少 SSD promotion 期调度停顿 |
| 🚧 [#25238](https://github.com/vllm-project/vllm-ascend/pull/25238) | @weijinqian0 | eager Memcache loads 派发不再等 host |
| 🚧 [#25292](https://github.com/vllm-project/vllm-ascend/pull/25292) / 🚧 [#25371](https://github.com/vllm-project/vllm-ascend/pull/25371) | @weijinqian0 | MemCache/Mooncake 非独立部署快速失败（main + backport） |
| [#25287](https://github.com/vllm-project/vllm-ascend/pull/25287) | @Yuli-yx | shared layout 适配上游 Mooncake 与 GDN specs |
| 🚧 [#25343](https://github.com/vllm-project/vllm-ascend/pull/25343) | @yFeng-dev | KV Transfer：从 pool PD handoff 参数取 producer topology |
| [#25305](https://github.com/vllm-project/vllm-ascend/pull/25305) | @MAyang38 | DecodeBench hybrid fills 与 prefix lookup 修复 |

#### PCP / GDN / Attention / Kernel

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#25302](https://github.com/vllm-project/vllm-ascend/pull/25302) | @RainyStone | PCP：v2 model runner 增加 decode 负载均衡 |
| 🚧 [#25327](https://github.com/vllm-project/vllm-ascend/pull/25327) | @CaimYin3 | PCP token 跨 GDN blocks 保留 |
| 🚧 [#25347](https://github.com/vllm-project/vllm-ascend/pull/25347) | @Jingluo-nan | A3 集成 FlashInfer Mega GDN prefill + decode |
| [#25282](https://github.com/vllm-project/vllm-ascend/pull/25282) / [#25384](https://github.com/vllm-project/vllm-ascend/pull/25384) | @Nothing-98 | AscendC GDN RecoverSSM 算子（A3 BF16）及其后端接线 |
| [#25406](https://github.com/vllm-project/vllm-ascend/pull/25406) | @iKeybot-code | GDN copy-on-write 限定到 owning cache group |
| 🚧 [#25405](https://github.com/vllm-project/vllm-ascend/pull/25405) | @linfeng-yuan | FlashMLA：prefill 页 plan 移到 device 构建并融合 index 打包 |
| 🚧 [#25404](https://github.com/vllm-project/vllm-ascend/pull/25404) | @linfeng-yuan | DSpark：native FlashMLA 的 context KV 写融合 |
| [#25398](https://github.com/vllm-project/vllm-ascend/pull/25398) | @kunpengW-code | sparse_mla：SMLA core-split plan 每 forward 只构建一次 |
| [#25324](https://github.com/vllm-project/vllm-ascend/pull/25324) | @Memory-cq-arch | FIA decode 跳过冗余 attn mask（#17682 重新落地，昨日 revert 今日重提） |
| [#25389](https://github.com/vllm-project/vllm-ascend/pull/25389) / [#25390](https://github.com/vllm-project/vllm-ascend/pull/25390) | @wzx0726 | SFA O-projection 权重 gather 按 PCP/DCP 排序（含 backport） |
| 🚧 [#25254](https://github.com/vllm-project/vllm-ascend/pull/25254) | @lamsumchat | arch22 BF16 SFA 页表查找与小 M s2=512 Cube 数据流优化 |
| [#25279](https://github.com/vllm-project/vllm-ascend/pull/25279) / [#25277](https://github.com/vllm-project/vllm-ascend/pull/25277) | @zhangct456 / @CZT0 | V2 prefill/decode Triton kernel 图捕获前预热 / apply_grammar_bitmask 启动 JIT 预编译 |
| [#25373](https://github.com/vllm-project/vllm-ascend/pull/25373) | @Leetrytry | 静态 kernel 编译跨 shape、跨 worker 批处理 |
| [#25372](https://github.com/vllm-project/vllm-ascend/pull/25372) / [#25363](https://github.com/vllm-project/vllm-ascend/pull/25363) | @qhy991 | MC2 dispatch_ffn_combine 工作区偏移拓宽 64-bit / triton_rms 改 FP32 累加防 FP16 溢出 |

#### MoE / LoRA / EPLB / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25261](https://github.com/vllm-project/vllm-ascend/pull/25261) | @Liamup777 | refactor：简化 Ascend TopK routing dispatch |
| [#25248](https://github.com/vllm-project/vllm-ascend/pull/25248) / [#25247](https://github.com/vllm-project/vllm-ascend/pull/25247) | @WEIXILIN0307 | _native_grouped_topk 全组选中时短路 / W8A8 dynamic MoE 支持 swiglu_limit + 融合 Triton swiglu_quant |
| [#25391](https://github.com/vllm-project/vllm-ascend/pull/25391) | @Liuchenbing-2026 | LoRA：Punica 静态 shape 回退 + 变长 slice wrappers |
| [#25392](https://github.com/vllm-project/vllm-ascend/pull/25392) | @Liuchenbing-2026 | LoRA：MoE shared-expert/EP 检测与 ACLGraph capture 防护修复 |
| 🚧 [#25355](https://github.com/vllm-project/vllm-ascend/pull/25355) | @liuruijin17 | LoRA：rank 超过分片输出切片宽时回退 matmul 路径 |
| [#25387](https://github.com/vllm-project/vllm-ascend/pull/25387) | @bupt-lxc | EPLB：动态默认策略在 A2/A3 标记 fresh load |
| 🚧 [#25385](https://github.com/vllm-project/vllm-ascend/pull/25385) | @SijieFu | xlite：前端适配器支持 EPLB |
| [#25266](https://github.com/vllm-project/vllm-ascend/pull/25266) | @z00995494 | Ascend MMRS 接入融合 GEMM-comm Linear 层 |
| [#25237](https://github.com/vllm-project/vllm-ascend/pull/25237) | @bupt-lxc | Runtime Guard 报告与 KV dump 路径段清洗 |
| [#25235](https://github.com/vllm-project/vllm-ascend/pull/25235) | @bupt-lxc | SpecDecode：build_fia_params decode replay 绑定 per-layer block tables |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#24922](https://github.com/vllm-project/vllm-ascend/pull/24922) | Qwen ✅ | 已发布的 Qwen4-35B-A3B checkpoint 登陆 Ascend |
| [#25046](https://github.com/vllm-project/vllm-ascend/pull/25046) / [#25183](https://github.com/vllm-project/vllm-ascend/pull/25183) / [#25142](https://github.com/vllm-project/vllm-ascend/pull/25142) | Qwen ✅ | Qwen4 QSA HND KV 布局端到端 / GDN metadata reuse 恢复 / Qwen3 Q·K RMSNorm+RoPE 显式融合 |
| [#25267](https://github.com/vllm-project/vllm-ascend/pull/25267) / [#25323](https://github.com/vllm-project/vllm-ascend/pull/25323) | Qwen4Exp | PLE lookup 与 LightningV2 prepare Triton 预热 / QSA 融合路径容忍纯文本 rotary |
| [#25264](https://github.com/vllm-project/vllm-ascend/pull/25264) / [#25263](https://github.com/vllm-project/vllm-ascend/pull/25263) | Qwen4 🚧 | batch-invariant 模式：prefill index 选择隔离 / HC 分解 |
| [#25099](https://github.com/vllm-project/vllm-ascend/pull/25099) / [#25159](https://github.com/vllm-project/vllm-ascend/pull/25159) | Kimi ✅ | 共享 GMM1 MXFP8 布局隔离到私有子类（含 v0.34.0 backport） |
| [#25338](https://github.com/vllm-project/vllm-ascend/pull/25338) / [#25377](https://github.com/vllm-project/vllm-ascend/pull/25377) | Kimi 🚧 | A3 融合 KDA RecoverSSM Verify / A3·A5 O-projection rank 上的 gated RMSNorm |
| [#25394](https://github.com/vllm-project/vllm-ascend/pull/25394) / [#25393](https://github.com/vllm-project/vllm-ascend/pull/25393) / [#25341](https://github.com/vllm-project/vllm-ascend/pull/25341) / [#25340](https://github.com/vllm-project/vllm-ascend/pull/25340) | Kimi backport | v0.34.0 四连：RecoverSSM Verify 并行 / KDA beta+卷积重叠 / KDA Conv1d 融合 / MoE expert add 并入 AttnResFwd |
| [#25396](https://github.com/vllm-project/vllm-ascend/pull/25396) | Kimi backport | Kimi GQA DSpark cache planning 修复（v0.34.0） |
| [#25334](https://github.com/vllm-project/vllm-ascend/pull/25334) / [#25333](https://github.com/vllm-project/vllm-ascend/pull/25333) / [#25336](https://github.com/vllm-project/vllm-ascend/pull/25336) / [#25330](https://github.com/vllm-project/vllm-ascend/pull/25330) | Kimi 🚧 | A5 expert 组合 replica 一致 / BF16 NoPE cache key 序 / KDA·shared expert BF16 更新保留 / K3.1 text adapter 映射 |
| [#25309](https://github.com/vllm-project/vllm-ascend/pull/25309) | GLM 🚧 | KDA prefill checkpointing 与 PCP 输出优化 |
| [#25354](https://github.com/vllm-project/vllm-ascend/pull/25354) | MiniMax 🚧 | MiniMax-M3 expert mapping 加载冗余 EPLB slots |
| [#25379](https://github.com/vllm-project/vllm-ascend/pull/25379) | 新模型 🚧 | Inkling 2 Mini 登陆 Ascend 950DT |
| [#25299](https://github.com/vllm-project/vllm-ascend/pull/25299) | 新模型 🚧 | HY4 Flash 在 Atlas A2 支持 BF16/FP16/动态 W8A8 |
| [#18373](https://github.com/vllm-project/vllm-ascend/pull/18373) | 修复 ✅ | 拒绝细粒度 TP 与流水线并行组合 |
| [#25383](https://github.com/vllm-project/vllm-ascend/pull/25383) | 修复 backport | Mooncake Push DONE executor 按 decoder 隔离（v0.34.0） |
| [#25344](https://github.com/vllm-project/vllm-ascend/pull/25344) | CI | AI Review 升级为三阶段多智能体增量评审流水线 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
