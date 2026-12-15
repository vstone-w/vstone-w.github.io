---
title: "sglang & vllm-ascend PR 日报 2026-12-15"
date: 2026-12-15 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-14 08:00 → 2026-12-15 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 324 | 101 | 53 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 219 | 93 | 17 |

- **sglang 侧**：🚧 DeepSeek-V4.1 DSpark 全新 decode 路径与 megakernel hooks 冲击 Rubin；🆕 Ascend 上 DSv2/V4/V4.1 的 attention-FFN 分离（AFBD）；DeepGEMM MegaMoE 适配器登陆 Amazon Ergo（Blackwell）；DMTP（原生 MTP T1 + dual-anchor DFlash2）合入 Qwen4；PP PD prefill early last-chunk send 放开 MLA 模型；公共侧 PD 角色切换四连、KV token-origin 元数据五连、平台化与启动提速两个 draft 系列。
- **vllm-ascend 侧**：FlashMLA prefill 路径优化合入（KV 索引 / Q 量化 / SWA 写）；DSv4.1 连发 slot 坐标融合、O-proj padding、encoder 数据并行；MoE 新特性「缺席 decode 专家用常驻替补」；Engram 存储三路并进（SSD offload / INT8 host 压缩 / DeepEP host storage）；HiSparse 与 Mooncake 连接器大重构。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（15）

**[#55074](https://github.com/sgl-project/sglang/pull/55074) DeepGEMM MegaMoE 适配器登陆 Amazon Ergo（Blackwell）**　`✅`　`@JustinTong0323`

`--moe-a2a-backend megamoe`：Ergo（ErgoForCausalLM）的 MXFP4/MXFP8 routed experts 走 DeepGEMM MegaMoE（SM100 级），基于 sgl-deep-gemm 0.3.0（含 ReLU2 MegaMoE）。

**[#55468](https://github.com/sgl-project/sglang/pull/55468) spec：DMTP（原生 MTP T1 + dual-anchor DFlash2）合入 Qwen4**　`✅`　`@Qiaolin-Yu`

目标模型原生 MTP 层出首 token T1，dual-anchor DFlash2 从 `[A, T1, MASK×6]` 续写整个 block；#50270 的重写版，支持 HC/QSA target，checkpoint 已放出。

**[#53821](https://github.com/sgl-project/sglang/pull/53821) disagg：PP prefill early last-chunk send 放开 MLA 模型**　`✅`　`@YAMY1234`

MLA（DeepSeek 系注意力）是 PP prefill 常见目标，其 KV hold 时间随 pp_size−1 增长；补齐 token-exact 校验后移除 MLA 排除，提前发送末段 KV。

**[#53155](https://github.com/sgl-project/sglang/pull/53155) [sglang-miles] DeepSeek-V4.1 token-space 策略与 serving spec**　`✅`　`@Andision`

`image_token_id` 占位按 `get_image_feature` 的 span 自展开，其余 ID（Engram 哈希对象）原样透传；CPU 侧 legacy PIL patchify，Inkling 保持参考路径。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58047](https://github.com/sgl-project/sglang/pull/58047) | @yz-wqf | qwen4：SM120 MTP draft 配专用 NVFP4 lm_head（原每 draft 步全词表读 1.02GB×3 ≈ 2.1ms/步） |
| [#57701](https://github.com/sgl-project/sglang/pull/57701) | @xiedeyantu | [Ascend] dsv4：RoPE 表构建降低内存占用 |
| [#57117](https://github.com/sgl-project/sglang/pull/57117) / [#57118](https://github.com/sgl-project/sglang/pull/57118) / [#56859](https://github.com/sgl-project/sglang/pull/56859) | @xiuhu17 | sglang-miles：DSv4.1 peer shards dummy 权重初始化 / memory-saver 下禁 peer_read / dummy FP8 权重初始化内存限界（RL 共置启动三件套） |
| [#54787](https://github.com/sgl-project/sglang/pull/54787) | @JustinTong0323 | ergo：显式 all-reduce EP、BF16 router GEMM、breakable prefill CUDA graphs |
| [#54381](https://github.com/sgl-project/sglang/pull/54381) | @YAMY1234 | dspark：移除已由 NVIDIA megakernel 接管的优化（重构） |
| [#53065](https://github.com/sgl-project/sglang/pull/53065) | @phphlio1 | function_call：DeepSeek DSML string 参数保留空白（修复 write_file 丢尾换行） |
| [#51486](https://github.com/sgl-project/sglang/pull/51486) | @Shunkangz | WeightCache：snapshot/loader 接口 |
| [#58108](https://github.com/sgl-project/sglang/pull/58108) | @ispobock | cookbook：DeepSeek-V4.1-Flash-1214 变体（复用现有配方） |
| [#56186](https://github.com/sgl-project/sglang/pull/56186) | @phphlio1 | cookbook：DSv4.1 PD decode 命令移除 HiCache（与 SWA 校验冲突） |

### A2 · DeepSeek 相关 · 新提出（38）

**🚧 [#58130](https://github.com/sgl-project/sglang/pull/58130) DeepSeek-V4.1：DSpark decode steps、PD admission 与 megakernel hooks（Rubin）**　`🚧`　`@trevor-m`

**🚧 [#58070](https://github.com/sgl-project/sglang/pull/58070) [Ascend] deepseek：attention-FFN 分离（AFBD）支持 V2 / V4 / V4.1**　`🚧`　`@qybnb`

**🆕 [#58069](https://github.com/sgl-project/sglang/pull/58069) mistral-large-4：DSA indexer 融合、KV-sharing disagg transfer 精简、统一 pool host、PCP NoPE 修复**　`🆕`　`@vincentzed`

**🆕 [#58071](https://github.com/sgl-project/sglang/pull/58071) mistral-large-4：DSpark MLA draft 优化、fused QKV/RoPE/pad、draft KV ring、静态 verify epilogue**　`🆕`　`@vincentzed`

**🆕 [#57896](https://github.com/sgl-project/sglang/pull/57896) DeepSeek-V4.1：PP PD prefill 启用 prefix caching 与 HiCache**　`🆕`　`@Ell1fun`

#### AMD gfx950 DSA 系列（@yuychang 三连）

| PR | 要点 |
| --- | --- |
| [#57955](https://github.com/sgl-project/sglang/pull/57955) | dsa：gfx950 FP4 decode scorer 与 top-k selector |
| [#57954](https://github.com/sgl-project/sglang/pull/57954) | dsa：split-K reduce 与 gated W_UV absorb 融合（gfx950） |
| [#57953](https://github.com/sgl-project/sglang/pull/57953) | dsa：MLA KV store 融进 gfx950 FP4 indexer front |

#### NPU / DeepSeek 路径

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#57840](https://github.com/sgl-project/sglang/pull/57840) | @tzh-xs | [NPU] dsa：indexer Q/K 预处理与 early TP query sharding 融合 |
| 🚧 [#57868](https://github.com/sgl-project/sglang/pull/57868) | @cl-vv-h | [NPU] DSA 与投机解码路径综合优化（draft） |
| [#57933](https://github.com/sgl-project/sglang/pull/57933) | @qybnb | [NPU] dcp：dense MLA 与 DSA decode/verification 复制 Q |
| [#57866](https://github.com/sgl-project/sglang/pull/57866) | @AndyLi429 | npu：遵循 DSv4 BF16 expert clipping，流式加载 BF16 wo_a 权重 |
| [#57922](https://github.com/sgl-project/sglang/pull/57922) | @SuperGoodGame | deepseek_v4：修复 presharded load 的 meta pass 与 post-load 状态 |
| [#57836](https://github.com/sgl-project/sglang/pull/57836) | @zijiexia | deepseek-v4.1：prefill Indexer 请求行改从 host lengths 获取 |

#### DSA / MLA / KV 正确性与内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#57898](https://github.com/sgl-project/sglang/pull/57898) | @kstanghere | dsa：transform_index 边界检查 + int64 偏移 |
| [#58103](https://github.com/sgl-project/sglang/pull/58103) | @phphlio1 | dsa：FP8 TileLang attention 屏蔽 KV 行中性化 |
| [#57972](https://github.com/sgl-project/sglang/pull/57972) | @guosh996 | attention：MLA E5M2 KV packing 软件路径做饱和处理 |
| [#57847](https://github.com/sgl-project/sglang/pull/57847) | @Chosen-David | attention：FlashInfer MLA prefill/decode 处理零宽 RoPE |
| [#58037](https://github.com/sgl-project/sglang/pull/58037) / [#58006](https://github.com/sgl-project/sglang/pull/58006) | @Ronnie-Rui | kernels：fused MLA KV scatter·Q concat / fused_rope_store 跳过保留 slot 0 |
| [#58008](https://github.com/sgl-project/sglang/pull/58008) | @ziru-Chen | dsv4/topk_v2：确定性模式下 KPool 组先排序后展开 |
| [#57842](https://github.com/sgl-project/sglang/pull/57842) | @soaringk | kvcache：DSv4 KV store 偏移溢出与非法写防护 |
| [#57926](https://github.com/sgl-project/sglang/pull/57926) / [#57927](https://github.com/sgl-project/sglang/pull/57927) | @Doublrest | kvcache：dsv4_main_kv_store 的 int64 寻址·负 locs·strided views / request window copy 的别名拷贝·负 sentinel·commit strides |
| [#57903](https://github.com/sgl-project/sglang/pull/57903) | @pgqihere | dsv4：request window copy 跳过负 slot、尊重 strides |

#### DSV4 CP / 视觉 / 性能

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58134](https://github.com/sgl-project/sglang/pull/58134) | @feng397 | dsv4：投机 verify window 的 RoPE 行越上下文边界时保留 |
| [#58129](https://github.com/sgl-project/sglang/pull/58129) / [#58131](https://github.com/sgl-project/sglang/pull/58131) | @feng397 | dsv4：CP BCG attention breaks 按 rank-local live token 数切片 / BCG MegaMoE active rows 与非 tail gather 限界 |
| [#58133](https://github.com/sgl-project/sglang/pull/58133) | @feng397 | cp：aux hidden states 已捕获时跳过冗余 pre-norm CP all-gather |
| [#58118](https://github.com/sgl-project/sglang/pull/58118) / [#58117](https://github.com/sgl-project/sglang/pull/58117) | @feng397 | dsv4：多图 ViT 编码跨 CP/TP 分片 / vision tower FP32 RMSNorm 与 2D QK rotary 融合 |
| [#58099](https://github.com/sgl-project/sglang/pull/58099) | @feng397 | dsv4：dense_blocks prefill tile 候选 TopK 跨请求向量化 |
| [#58127](https://github.com/sgl-project/sglang/pull/58127) / [#58125](https://github.com/sgl-project/sglang/pull/58125) | @YangXu1990uiuc | dsa：FlashInfer 可用时并行预编译 prims_ts 稀疏 MLA / PD decode worker 跳过 ShardQ 预编译 |

#### 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58072](https://github.com/sgl-project/sglang/pull/58072) | @0x412e42 | [Test] DSv4-Flash-0731 forced/strict tool calls 的 OpenAI parity fixture |
| [#57977](https://github.com/sgl-project/sglang/pull/57977) | @PohpeDJH | [Doc] moe：DeepGEMM eager prefill layout 选择说明 |
| [#58124](https://github.com/sgl-project/sglang/pull/58124) | @airMeng | openai：caller 文本中的控制 token 拼写按普通文本编码 |
| [#58101](https://github.com/sgl-project/sglang/pull/58101) | @phphlio1 | deepseek-v4.1：用 committed lengths 选择 compact verify graphs |

### B1 · 公共模块 · 已合入（精选）

**调度与准入**

**[#57834](https://github.com/sgl-project/sglang/pull/57834) scheduler：running-request 上限支持运行时调整**　`✅`　`@hnyls2002`

**[#54313](https://github.com/sgl-project/sglang/pull/54313) scheduler：shortest-prefill-first 优先级调度**　`✅`　`@phphlio1`

**mem_cache window 记账体系（@ch-wan 一天 7 连，重构+修复）**

| PR | 要点 |
| --- | --- |
| [#57655](https://github.com/sgl-project/sglang/pull/57655) | window retirement 与其定价收敛到单一 owner（重构） |
| [#57654](https://github.com/sgl-project/sglang/pull/57654) | unified 并发按「无状态计划」等价 sizing（重构） |
| [#57621](https://github.com/sgl-project/sglang/pull/57621) | fused drafts 按声明部件布局（重构） |
| [#57830](https://github.com/sgl-project/sglang/pull/57830) | padded verify scratch 不占用其他子池的 sink 行 |
| [#57686](https://github.com/sgl-project/sglang/pull/57686) | 运行中请求持有的 window 行计入其 decode 上限 |
| [#57687](https://github.com/sgl-project/sglang/pull/57687) | 流式 turn 只记自己 record 的 window 行 |
| [#57692](https://github.com/sgl-project/sglang/pull/57692) | prefill window lag 只在实际应用 retirement 处定价 |

**HiCache / KV / 权重 / 采样**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56252](https://github.com/sgl-project/sglang/pull/56252) | @Shunkangz | hicache：page-unified direct-linker 的 GPU 页 staging（昨日新提今日合入） |
| [#40363](https://github.com/sgl-project/sglang/pull/40363) | @alphabetc1 | hicache：write-through 备份离开请求结束路径，队列化批处理 |
| [#55935](https://github.com/sgl-project/sglang/pull/55935) | @Shunkangz | kv-shard：按 rotation phase 释放树持有的 KV 页 |
| [#56602](https://github.com/sgl-project/sglang/pull/56602) | @YAMY1234 | disagg：失败/中止 prefill 请求的 KV 在 transfer 排空后释放 |
| [#42163](https://github.com/sgl-project/sglang/pull/42163) | @YAMY1234 | disagg：Mooncake 传输按 bootstrap room 分片 |
| [#57653](https://github.com/sgl-project/sglang/pull/57653) | @ch-wan | attention：linear-attention kernel 用 sequence-heads 作 grid 轴 0 |
| [#57971](https://github.com/sgl-project/sglang/pull/57971) | @BBuf | [NVIDIA] gemm：SM103 上 Qwen3.6 block-FP8 投影复用小 M W8A16 |
| [#56906](https://github.com/sgl-project/sglang/pull/56906) | @leejnau | 依赖：FlashInfer 升级 0.7.7 |
| [#57920](https://github.com/sgl-project/sglang/pull/57920) | @whybeyoung | sampling：坏 top_k 按请求拒绝，不再崩调度器 |
| [#57918](https://github.com/sgl-project/sglang/pull/57918) | @hnyls2002 | lora：adapter 运行时加载/卸载干净失败 |
| [#54560](https://github.com/sgl-project/sglang/pull/54560) | @torpedo-leaf | tokenizer_manager：PD decode 派发前剥离无用多模态像素张量 |
| [#57252](https://github.com/sgl-project/sglang/pull/57252) / [#57967](https://github.com/sgl-project/sglang/pull/57967) | @zhuzi-z / @hzh0425 | simulator：支持 BLOCKING prefill/decode + sgl-router / CPU paged alloc_extend 页级向量化 |

### B2 · 公共模块 · 新提出（精选）

**PD 角色切换系列（@lixiufei-leo 四连，成体系特性）**

| PR | 要点 |
| --- | --- |
| 🆕 [#57872](https://github.com/sgl-project/sglang/pull/57872) | 带投机解码的引擎切换 PD 角色并保留前缀树 |
| 🆕 [#57873](https://github.com/sgl-project/sglang/pull/57873) | `/migrate_requests`：把 decode 引擎的运行中请求交给其他 decode 引擎 |
| 🆕 [#57874](https://github.com/sgl-project/sglang/pull/57874) | PD 角色在两种 MoE 形状间切换，GPU 内重切权重 |
| [#57871](https://github.com/sgl-project/sglang/pull/57871) | 角色切换时从 bootstrap server 注销 prefill 引擎 ranks |

**KV token-origin 元数据系列（@Jiminator 五连 feat）**

| PR | 要点 |
| --- | --- |
| [#57826](https://github.com/sgl-project/sglang/pull/57826) | KV token-origin 元数据打通 device pool / L2 / Mooncake L3 |
| [#57827](https://github.com/sgl-project/sglang/pull/57827) | 经 Mooncake 与 NIXL 传输可选 KV token-origin 元数据 |
| [#57825](https://github.com/sgl-project/sglang/pull/57825) | unified KV storage 增加派生 per-page 部件 |
| [#57824](https://github.com/sgl-project/sglang/pull/57824) | residual capture 消费协议与辅助输出前向管道 |
| [#57828](https://github.com/sgl-project/sglang/pull/57828) | rust-server：score-owner 请求 ID 与保留 RID 校验 |

**平台化系列（@dlal-sgl 八连 draft）**

| PR | 要点 |
| --- | --- |
| 🚧 [#58018](https://github.com/sgl-project/sglang/pull/58018) | 平台可 opt-in 解码上下文并行（DCP） |
| 🚧 [#58017](https://github.com/sgl-project/sglang/pull/58017) | decode graph runner 自持 bucket 对齐 |
| 🚧 [#58020](https://github.com/sgl-project/sglang/pull/58020) | hybrid 模型自持 eager linear metadata |
| 🚧 [#58016](https://github.com/sgl-project/sglang/pull/58016) | spec：尊重外部平台的 DSpark 支持 |
| 🚧 [#58024](https://github.com/sgl-project/sglang/pull/58024) | graph capture 走平台 profiling |
| 🚧 [#58022](https://github.com/sgl-project/sglang/pull/58022) / [#58021](https://github.com/sgl-project/sglang/pull/58021) / [#58019](https://github.com/sgl-project/sglang/pull/58019) | disagg：缺失 decode metadata 等待限界 / NIXL 写轮询可配 / hybrid decode 状态经 storage 重置 |

**启动提速系列（@xenshinu 六连 draft）**

| PR | 要点 |
| --- | --- |
| 🚧 [#58000](https://github.com/sgl-project/sglang/pull/58000) | 每 scheduler 只加载一次 tokenizer |
| 🚧 [#58003](https://github.com/sgl-project/sglang/pull/58003) | imports/参数/tokenizer 就绪后再启动 schedulers |
| 🚧 [#58001](https://github.com/sgl-project/sglang/pull/58001) / [#57999](https://github.com/sgl-project/sglang/pull/57999) | 持久化启动：缩短 graph phase 与首请求 / 持久化 Muse Spark breakable prefill·verify graphs |
| 🚧 [#58002](https://github.com/sgl-project/sglang/pull/58002) / [#58004](https://github.com/sgl-project/sglang/pull/58004) | GPU-free checkpoint 停点（Muse Spark）/ NCCL per-process setup 提前到 rendezvous 前 |

**WeightCache / 内存 / 调度 / 其他**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#57978](https://github.com/sgl-project/sglang/pull/57978) | @Shunkangz | WeightCache：快照选择、加载校验与发布跨 rank 协调 |
| 🚧 [#58064](https://github.com/sgl-project/sglang/pull/58064) / 🚧 [#58068](https://github.com/sgl-project/sglang/pull/58068) | @Shunkangz | daemon 权重经 SnapshotLoader 发布 / IPC 传输 pin 到选定 publication |
| 🆕 [#58137](https://github.com/sgl-project/sglang/pull/58137) | @lucasgadani | mem_cache：hybrid SWA MHA pool 按分配它的 pool class 定价 |
| 🚧 [#58073](https://github.com/sgl-project/sglang/pull/58073) | @MartinKarp | mem_cache：--radix-cache-prompt-only 只缓存已完成请求的 prompt |
| [#57942](https://github.com/sgl-project/sglang/pull/57942) | @Shunkangz | KVShard：extend 与 KV write 计划消除 host sync |
| 🆕 [#58078](https://github.com/sgl-project/sglang/pull/58078) | @LouisUltra | scheduler：交互式请求 opt-in 保留运行槽位 |
| 🆕 [#58077](https://github.com/sgl-project/sglang/pull/58077) | @LouisUltra | distributed：CustomAllReduceV2 增加 NVLink multicast reduce-scatter |
| 🆕 [#58031](https://github.com/sgl-project/sglang/pull/58031) | @feih-nv | [NVIDIA] moe：确定性 BF16 MoE 跑 FlashInfer batch-invariant MoELayer |
| [#57991](https://github.com/sgl-project/sglang/pull/57991) | @rynwang | [NVIDIA] moe/hpc_ops：SM120 W8A8/W4A8 经 HPC-Ops fuse_moe_mxfp8（同题重新提交） |
| 🆕 [#58158](https://github.com/sgl-project/sglang/pull/58158) | @guapisolo | ergo：Hopper（SM90）MXFP4 Marlin W4A16 + DP attention all-reduce EP |
| 🆕 [#58010](https://github.com/sgl-project/sglang/pull/58010) | @zhouziyu-cn | paged-experts：pre-copy 扩展到带偏置 sigmoid 路由、多 token 批与磁盘层 host 行 |
| 🚧 [#57976](https://github.com/sgl-project/sglang/pull/57976) | @wes-lyu | spec：面向结构化输出的 XGrammar draft planner |
| 🚧 [#58161](https://github.com/sgl-project/sglang/pull/58161) | @aaronlinear | speculative：所有 draft KDA 层单次融合 verify launch 更新 |
| [#58053](https://github.com/sgl-project/sglang/pull/58053) | @slimyo | speculative：KV pool 尺寸计算前共享 draft embed_tokens 与 lm_head |
| [#58039](https://github.com/sgl-project/sglang/pull/58039) | @Chen-0210 | pd：parked Mooncake KV sends 按 transfer info 排队越过 decode 前缀 |
| 🆕 [#58168](https://github.com/sgl-project/sglang/pull/58168) | @YouNeedCryDear | multimodal：可插拔视频解码后端 |
| [#58151](https://github.com/sgl-project/sglang/pull/58151) | @DarkSharpness | attention：移除 JIT top-k v1，CUDA 稀疏注意力 top-k 统一走 v2（重构） |
| 🆕 [#58154](https://github.com/sgl-project/sglang/pull/58154) | @DarkSharpness | [NVIDIA] attention：FP4 LiteTopK prefill indexer 每 SM 两组 + banked 候选发射 |
| [#58126](https://github.com/sgl-project/sglang/pull/58126) | @QiaoK | elastic-ep：retiree 排空期间预置孤儿专家，scale-down 不阻塞服务 |
| [#58162](https://github.com/sgl-project/sglang/pull/58162) | @ch-wan | disaggregation：摘要 PD transfer 携带的状态行 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#52816](https://github.com/sgl-project/sglang/pull/52816) / [#58147](https://github.com/sgl-project/sglang/pull/58147) | muse-spark | dense GEMM 提速合入后当日被 revert（#58153/#58062/#58060 修复其测试） |
| [#52812](https://github.com/sgl-project/sglang/pull/52812) / [#52811](https://github.com/sgl-project/sglang/pull/52811) | muse-spark ✅ | prefill 宽度 QKV/O 与 BF16 expert GEMM 提速 / gfx950 MXFP4 专家放置 |
| [#57864](https://github.com/sgl-project/sglang/pull/57864) – [#57865](https://github.com/sgl-project/sglang/pull/57865) | kimi-k3 | MoonViT3d token-block 切分 / ViT 数据并行跨 TP/CP / InterleaveCPBCG replay / 非 PP 首 rank 跳过 vision tower 初始化 / MoE residual tail-add 融合（@potato9898 五连） |
| [#57844](https://github.com/sgl-project/sglang/pull/57844) | ergo | [SM90] 1.1T MXFP4 推理优化（Humming W4A16 MoE + 图/核融合） |
| [#56011](https://github.com/sgl-project/sglang/pull/56011) | kimi-k3 ✅ | PD-prefill token 上限处 autotune routed MoE |
| [#58067](https://github.com/sgl-project/sglang/pull/58067) | pixtral | --mm-enable-dp-encoder 与分离式 encoder（EPD）支持 Mistral-Large-4 |
| [#58066](https://github.com/sgl-project/sglang/pull/58066) / [#57989](https://github.com/sgl-project/sglang/pull/57989) | 新模型 | [NPU] xllm 支持 Jais-3 dense/MoVA / [Ascend] Intern-S2-Mobius BF16 推理（A2） |
| [#57496](https://github.com/sgl-project/sglang/pull/57496) | 新模型 ✅ | Zaya1.5 AR 支持 + zyphra_xml parser |
| [#58051](https://github.com/sgl-project/sglang/pull/58051) / [#58050](https://github.com/sgl-project/sglang/pull/58050) | Apple | MPS 上 eager Qwen 稀疏注意力 / mlx 四流 gated residual 走 torch.export |
| [#58144](https://github.com/sgl-project/sglang/pull/58144) / [#58143](https://github.com/sgl-project/sglang/pull/58143) / [#58112](https://github.com/sgl-project/sglang/pull/58112) / [#58141](https://github.com/sgl-project/sglang/pull/58141) / [#57906](https://github.com/sgl-project/sglang/pull/57906) | kernel 修复 | int64 行偏移五连：fused QK Gemma RMSNorm / SiTU-and-mul / act_quant / xai 温度缩放与零分母 NaN / context_attention_fwd |
| [#57962](https://github.com/sgl-project/sglang/pull/57962) – [#57964](https://github.com/sgl-project/sglang/pull/57964) | iquest_q1 | @HyperbolicCurve 三连：bit-exact RMSNorm 融合 / QK-Norm+部分 RoPE 融合 / BF16-MMA 分精度 MoE router kernel |
| [#57980](https://github.com/sgl-project/sglang/pull/57980) / [#56981](https://github.com/sgl-project/sglang/pull/56981) / [#58146](https://github.com/sgl-project/sglang/pull/58146) | qwen 性能 | Hopper FP8 GDN QKVZ 投影 / H20-3e Triton MoE 配置 / H200 block-FP8 E=256 N=512 配置 |
| [#57993](https://github.com/sgl-project/sglang/pull/57993) / [#57988](https://github.com/sgl-project/sglang/pull/57988) | qwen4 | PLE target-verify 短卷积单 Triton 融合 / PLE decode+varlen prefill 短卷积与 SiLU·残差融合 |
| [#53989](https://github.com/sgl-project/sglang/pull/53989) | vision ✅ | 消费级 Blackwell（SM120）视觉优先 FA4 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（2）

**[#25405](https://github.com/vllm-project/vllm-ascend/pull/25405) FlashMLA：prefill KV 索引、Q 量化与 SWA 写优化**　`✅`　`@linfeng-yuan`

DSv4.1 FlashMLA 后端的 prefill 路径三处优化（KV 索引构建、Q 量化、SWA 写回）；后续 #26090（draft）继续复用 prefill index tiles 间的 request offsets。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25470](https://github.com/vllm-project/vllm-ascend/pull/25470) | @beHappyWei | [Test] DeepSeek nightly 增加投机解码验收基线 |

### A2 · DeepSeek 相关 · 新提出（20）

**🆕 [#25935](https://github.com/vllm-project/vllm-ascend/pull/25935) DSv4.1：A3 融合非 packed cache slot 坐标**　`🆕`　`@zzt93`

**🚧 [#25936](https://github.com/vllm-project/vllm-ascend/pull/25936) DSv4.1：V2 decode replay 批处理 A3 非 packed KV slot 更新**　`🚧`　`@zzt93`

**🆕 [#26070](https://github.com/vllm-project/vllm-ascend/pull/26070) DSv4.1：O-proj padding 改用 F.pad**　`🆕`　`@zzy-6666`

**🆕 [#26059](https://github.com/vllm-project/vllm-ascend/pull/26059) DSv4.1：TP rank 间启用 image-level encoder 数据并行**　`🆕`　`@Dunnn-Smith`

**🚧 [#26072](https://github.com/vllm-project/vllm-ascend/pull/26072) KV Transfer：支持 DeepSeek V4-Flash 的异构 PD KV 布局**　`🚧`　`@ltdo111`

**🚧 [#26078](https://github.com/vllm-project/vllm-ascend/pull/26078) / [#26079](https://github.com/vllm-project/vllm-ascend/pull/26079) KV Transfer：MTP lookahead 哈希跨 P/D 与 KV pool 保持一致（main + v0.34.0）**　`🚧`　`@Dwight2458`

**🚧 [#26154](https://github.com/vllm-project/vllm-ascend/pull/26154) DSA：Atlas A2 上融合 DSv4 cache slot formatting**　`🚧`　`@YujianGuo`

**🚧 [#26129](https://github.com/vllm-project/vllm-ascend/pull/26129) DSv4.1：远端 prefill chunk 跳过 decoder replay 层**　`🚧`　`@wenshanchao`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25941](https://github.com/vllm-project/vllm-ascend/pull/25941) | @365614318 | Spec Decode：padded target decode 批重建 eager MTP DSA metadata |
| [#25934](https://github.com/vllm-project/vllm-ascend/pull/25934) 🚧 | @YujianGuo | Vision：RoPE cast 阶段打包 DSv4.1 QK |
| [#26103](https://github.com/vllm-project/vllm-ascend/pull/26103) | @pgzddxx | MRv2：eager DeepGEMM MegaMoE 跳过 batch metadata 交换 |
| [#26146](https://github.com/vllm-project/vllm-ascend/pull/26146) | @QwertyJack | [A5] 集成预构建 deep-gemm-pod wheel |
| [#25966](https://github.com/vllm-project/vllm-ascend/pull/25966) / [#25967](https://github.com/vllm-project/vllm-ascend/pull/25967) | @shiyuan680 | CI：DSv4.1 weight-transfer layout 改读已同步 checkpoint（解除 #25421 的临时跳过） |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25973](https://github.com/vllm-project/vllm-ascend/pull/25973) | @kunpengW-code | 量化：HIF8 C8 KV cache 支持 PCP |
| [#25817](https://github.com/vllm-project/vllm-ascend/pull/25817) / [#25932](https://github.com/vllm-project/vllm-ascend/pull/25932) | @zhenwenqi2024 | HiSparse：batched 回收块失效打通 A3/A5（main + v0.34.0 backport） |
| [#25280](https://github.com/vllm-project/vllm-ascend/pull/25280) | @Q1uqh | KV Pool：MemCache layerwise lookup 异步化，减少 SSD promotion 期调度停顿（昨日新提今日合入） |
| [#25024](https://github.com/vllm-project/vllm-ascend/pull/25024) | @li1how | KV：connectors 使用原生 DCP group（昨日新提今日合入，重构） |
| [#24940](https://github.com/vllm-project/vllm-ascend/pull/24940) | @ethan686 | P/D：恢复 layerwise 重算并清理失败请求 |
| [#24102](https://github.com/vllm-project/vllm-ascend/pull/24102) | @saltyfishlbl-boop | KV Pool：DCP block-write ownership 跨副本组轮转，恢复 PCP+DCP 前缀命中 |
| [#25870](https://github.com/vllm-project/vllm-ascend/pull/25870) | @li1how | MRV2：复用上游 PCPManager 状态，block table 绑定时对齐 slot dtype（重构） |
| [#25584](https://github.com/vllm-project/vllm-ascend/pull/25584) | @lilillian | V2：恢复上游 prepare_dummy_attn 契约，移除 skip_ring_state_update ContextVar（重构） |
| [#23671](https://github.com/vllm-project/vllm-ascend/pull/23671) | @zhiyu-wa | 移除原路径的 host 侧参数更新 |
| [#24937](https://github.com/vllm-project/vllm-ascend/pull/24937) | @wei-yubo | 量化：process_weights_after_loading 后保持已删除/重命名参数注册 |
| [#24757](https://github.com/vllm-project/vllm-ascend/pull/24757) | @baolongsun | SpecDecode：EPLB 关闭时 EAGLE draft 冗余专家清零 |
| [#24615](https://github.com/vllm-project/vllm-ascend/pull/24615) | @do420 | FT：MC2 scale-down 恢复前校验 MoE drafters |
| [#25904](https://github.com/vllm-project/vllm-ascend/pull/25904) | @pjh456 | Worker：所有 rank 使用同一 warmup token 预算 |
| [#25882](https://github.com/vllm-project/vllm-ascend/pull/25882) / [#25776](https://github.com/vllm-project/vllm-ascend/pull/25776) | @wenshanchao | A5：RopeRegBaseTilingClass 补虚析构修堆泄漏（main + v0.34.0） |

### B2 · 公共模块 · 新提出（精选）

**MoE / EPLB**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26162](https://github.com/vllm-project/vllm-ascend/pull/26162) | @shuaiqi361 | MoE：缺席的 decode 专家用常驻替补专家服务 |
| 🆕 [#26005](https://github.com/vllm-project/vllm-ascend/pull/26005) / 🆕 [#26004](https://github.com/vllm-project/vllm-ascend/pull/26004) | @wlei1715 | 单主机多 HCCS ring EP 布局自动回退 ALLGATHER / moe_comm_method 覆盖项绕过未验证 MC2 拓扑 |
| [#25975](https://github.com/vllm-project/vllm-ascend/pull/25975) 🚧 | @lamsumchat | MoE：All2AllV dispatch 中量化与专家索引生成流水线化 |
| [#25921](https://github.com/vllm-project/vllm-ascend/pull/25921) | @AndyHjj | MoE：A3 上配合 EPLB 加速 Top-K 路由 |
| [#26017](https://github.com/vllm-project/vllm-ascend/pull/26017) / [#26001](https://github.com/vllm-project/vllm-ascend/pull/26001) / [#25965](https://github.com/vllm-project/vllm-ascend/pull/25965) | @fandadi | EPLB：mapped-ids buffer 跨层复用（三份重复，注意收敛） |
| [#25925](https://github.com/vllm-project/vllm-ascend/pull/25925) | @XuMinhan | EPLB：按源 EP rank 选择静态专家副本 |

**HiSparse / Engram 存储**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26131](https://github.com/vllm-project/vllm-ascend/pull/26131) | @LinQinLiang | [A5] HiSparse：pure-DP PD 分离 follower URMA prefetch（SHARED+AICPU） |
| 🆕 [#26029](https://github.com/vllm-project/vllm-ascend/pull/26029) | @linkunfei | HiSparse：新增 host-CPU gather_row 算子与 opt-in prefill 路径 |
| 🆕 [#25943](https://github.com/vllm-project/vllm-ascend/pull/25943) | @wzihao07 | HiSparse：卸载稀疏注意力 decode 的融合 LIM / Copy-SFA 原生路径 |
| 🚧 [#26024](https://github.com/vllm-project/vllm-ascend/pull/26024) | @zhenwenqi2024 | HiSparse：A3 上 INT8 C8 host KV refill 与稀疏注意力重叠 |
| 🚧 [#26049](https://github.com/vllm-project/vllm-ascend/pull/26049) / [#26123](https://github.com/vllm-project/vllm-ascend/pull/26123) | @LifeOfCoffee | HiSparse：Mooncake Push/Pull 异步恢复 imported KV 页（main + v0.34.0） |
| 🚧 [#25980](https://github.com/vllm-project/vllm-ascend/pull/25980) / [#25979](https://github.com/vllm-project/vllm-ascend/pull/25979) | @Abstrey | 950 Host writer 分段暂存碎片化 C8 恢复 / 小 decode 批加宽直写 slot 扫描 |
| 🆕 [#26164](https://github.com/vllm-project/vllm-ascend/pull/26164) | @jamesjxliu | Engram：950 上经 MemFabric + MFlashKV 只读 SSD offload |
| 🚧 [#26106](https://github.com/vllm-project/vllm-ascend/pull/26106) | @brandonRong | Engram：A3 无损 INT8 host 表压缩 |
| 🆕 [#26025](https://github.com/vllm-project/vllm-ascend/pull/26025) / 🆕 [#25951](https://github.com/vllm-project/vllm-ascend/pull/25951) | @dragondream-chen / @DHX98 | Engram：A5 支持 DeepEP host storage（MXFP8 表）/ AscendStoreConnector 新增零 DRAM 单·多 SSD MFlashKVBackend |

**KV Pool / Mooncake / 连接器重构**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26147](https://github.com/vllm-project/vllm-ascend/pull/26147) | @fgyeu | KVPool：Mooncake store 快速失败熔断 + 可配 RPC 超时 |
| 🆕 [#26064](https://github.com/vllm-project/vllm-ascend/pull/26064) / [#25981](https://github.com/vllm-project/vllm-ascend/pull/25981) | @GDzhu01 | KV：MooncakeConnector(V2/Hybrid) 支持 local_decode_benchmark 模式 |
| [#26028](https://github.com/vllm-project/vllm-ascend/pull/26028) / [#26027](https://github.com/vllm-project/vllm-ascend/pull/26027) | @bowgneo | KV Pool：layerwise Memcache 块范围复用给 device SDMA / GVA 读取跨 PCP rank 错峰 |
| 🚧 [#26082](https://github.com/vllm-project/vllm-ascend/pull/26082) / 🚧 [#26052](https://github.com/vllm-project/vllm-ascend/pull/26052) | @konfan12345678 | Mooncake layerwise：GET row-index 分配延到首次失败 / 批量请求 PUT 清理降本 |
| [#26116](https://github.com/vllm-project/vllm-ascend/pull/26116) / [#26110](https://github.com/vllm-project/vllm-ascend/pull/26110) | @cn-sys | PD：layerwise 重算限界与 D2RH 复用修复 / Mooncake 传输失败·重试处理 |
| [#25945](https://github.com/vllm-project/vllm-ascend/pull/25945) | @wangxiaoteng888 | 退役 MooncakeLayerwiseConnector 与 MooncakeHybridConnector |
| [#26076](https://github.com/vllm-project/vllm-ascend/pull/26076) / [#26137](https://github.com/vllm-project/vllm-ascend/pull/26137) | @floatlibai / @jiangyinzuo | Mooncake KV buffer 注册移入 connector sleep hooks / Push 页计算移入 LayerTransferRequest（重构） |
| [#25917](https://github.com/vllm-project/vllm-ascend/pull/25917) | @caozuoba | MooncakeV2：GPU block 分配排序减少碎片化 KV 传输 |
| [#25982](https://github.com/vllm-project/vllm-ascend/pull/25982) | @lihaoyu37 | 新增 disable_heterogeneous_kv_align，可退出上游异构 KV block-size 对齐 |

**ACLGraph / SpecDecode / 调度 / 其他**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#26135](https://github.com/vllm-project/vllm-ascend/pull/26135) / 🚧 [#26148](https://github.com/vllm-project/vllm-ascend/pull/26148) | @pbhfcycssjlmm / @jiangkuaixue123 | ACLGraph(V2)：主模型 FULL_DECODE_ONLY graph 释放与重捕 API 及 speculator 接线 |
| [#26036](https://github.com/vllm-project/vllm-ascend/pull/26036) | @365614318 | 唤醒前释放 target 与 speculator 的 ACL graphs |
| [#26032](https://github.com/vllm-project/vllm-ascend/pull/26032) | @Zbcc0826 | Scheduler：高预算下短队列保持 shortest-first |
| [#26080](https://github.com/vllm-project/vllm-ascend/pull/26080) | @nijitasogare-blip | Sample：temperature tile 按 logits dtype 取尺寸（fp16/bf16 UB 溢出） |
| [#25976](https://github.com/vllm-project/vllm-ascend/pull/25976) | @NingLee | Scheduler：spec tokens clamp 到 max_model_len |
| [#26157](https://github.com/vllm-project/vllm-ascend/pull/26157) / [#26156](https://github.com/vllm-project/vllm-ascend/pull/26156) | @xiuyang611-coder | 拒绝非有限 dyntra_lb_config.bubble_threshold / rejection_sampler_config.posterior_alpha |
| [#26010](https://github.com/vllm-project/vllm-ascend/pull/26010) | @shuomaster | 移除 Norm+RoPE FX 融合 pass（重构） |
| [#25930](https://github.com/vllm-project/vllm-ascend/pull/25930) | @millerluo18 | PP 通信对齐上游 PPTransport 接口（重构） |
| [#26114](https://github.com/vllm-project/vllm-ascend/pull/26114) | @NingLee | NoPE padded prefill 保持 token-sharded O-projection 对齐 |
| [#25938](https://github.com/vllm-project/vllm-ascend/pull/25938) | @436and251 | Ascend 进程组透传 CPU group 超时 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#25927](https://github.com/vllm-project/vllm-ascend/pull/25927) – [#25926](https://github.com/vllm-project/vllm-ascend/pull/25926) / [#25924](https://github.com/vllm-project/vllm-ascend/pull/25924) / [#25923](https://github.com/vllm-project/vllm-ascend/pull/25923) | MiniMax | @XuMinhan 四连：A3 融合 prefill、投影与 DSpark 通信削减、DSpark decode 复用本地 BF16 页、稀疏索引与 DCP 通信削减 |
| [#26081](https://github.com/vllm-project/vllm-ascend/pull/26081) | MiniMax | FP8 Union GBSA 直接写入 prefill 输出 |
| [#26126](https://github.com/vllm-project/vllm-ascend/pull/26126) / [#26125](https://github.com/vllm-project/vllm-ascend/pull/26125) | Kimi | TileLang KDA Verify kernels 跨 decode 批大小共享（main + v0.34.0） |
| [#26124](https://github.com/vllm-project/vllm-ascend/pull/26124) / [#25957](https://github.com/vllm-project/vllm-ascend/pull/25957) | Kimi | A3 投机解码优化 + KV/验证状态处理修复（main + 同题） |
| [#25441](https://github.com/vllm-project/vllm-ascend/pull/25441) | Qwen4Exp ✅ | A2/A3 INT8 C8 KV cache、Union prefill 与 P/D 传输（昨日新提今日合入） |
| [#26086](https://github.com/vllm-project/vllm-ascend/pull/26086) / [#26033](https://github.com/vllm-project/vllm-ascend/pull/26033) | Qwen4Exp | Ascend 启用 Triton QSA metadata builder / BF16 QSA cache slots 128 字节对齐 |
| [#26139](https://github.com/vllm-project/vllm-ascend/pull/26139) / [#26142](https://github.com/vllm-project/vllm-ascend/pull/26142) | Qwen3.5 🚧 | A5 融合 GDN AllGather+QKVZ / attention 输出投影+ReduceScatter |
| [#26015](https://github.com/vllm-project/vllm-ascend/pull/26015) | GLM ✅ | A5 为 GLM-5.3-Flash KDA prefill 启用 chunk32 |
| [#25970](https://github.com/vllm-project/vllm-ascend/pull/25970) / [#25971](https://github.com/vllm-project/vllm-ascend/pull/25971) | GLM | A3 为 Commit 保留 FP32 KDA Verify records（main + v0.34.0） |
| [#26100](https://github.com/vllm-project/vllm-ascend/pull/26100) 🚧 / [#26121](https://github.com/vllm-project/vllm-ascend/pull/26121) | GLM-5.3 | PCP prefill 期本地压缩 KPool keys（draft）/ 950 EP16 |
| [#26151](https://github.com/vllm-project/vllm-ascend/pull/26151) | Qwen3-ASR | audio tower 的 encoder ACL/NPU graph 捕获 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
