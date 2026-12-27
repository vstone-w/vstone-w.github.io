---
title: "sglang & vllm-ascend PR 日报 2026-12-27"
date: 2026-12-27 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-26 08:00 → 2026-12-27 08:00（UTC+8，周日）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 259 | 83 | 43 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 206 | 77 | 24 |

- **sgl-project/sglang**（周日回落）：**DSv4.1 RoPE 表按 req_to_token 行宽取尺寸**（投机 verify 越界读修复）、**AMD gfx950 FP4 indexer 前端融合 MLA KV store**（5 kernel → 1）、TileLang BF16 稀疏 MLA 零掩蔽 KV 载入（row-0 NaN 污染根治）、**dspark accept 折入 NPU 图**（@vstone-w）合入；🆕 端：**GLM LoopLM 全家桶 8 连**（dual-bank DSA + NextN MTP、1M DSA indexer 分块、MXFP8/MegaMoE kernels）、**统一延迟 GPU 图像预处理协议**（Qwen-VL/GLM-V/Kimi-K3/DSv4.1）、@randgun 950 上 DSv4.1 适配 FlashMLA。
- **vllm-project/vllm-ascend**：**DSv4 残差 clone 恢复修 MTP 接受率归零**、**Qwen4Exp MTP 只在每请求末 token 跑 attention+MoE** 合入；Mistral 5 Nano/Flash **breakable piecewise graphs (8/N) 收官**；wo_a 分组 NZ storage 修复 backport 到 v0.35.0rc。🆕 端：**CANN 交付的 mHC + packed attention 接入 DSv4.1**、`enable_kv_nz` 弃用（内部 NZ 路径退役）、KVCacheGroup 迁移推进 [6]/[7]；@tahffo68hk-hash 单日 40+ 连 shutdown/race 加固潮。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（13）

**[#55349](https://github.com/sgl-project/sglang/pull/55349) deepseek-v4：RoPE 表按 req_to_token 行宽取尺寸**　`✅`　`@whybeyoung`

DSv4/V4.1 的 `freqs_cis` 与 flashmla_mega cos/sin 缓存按 `max_position_embeddings` 精确建行且索引无 clamp——投机 verify 会把 draft token 放到 `seq_len..seq_len+num_draft_tokens-1`，overlap 调度下越界读相邻请求内存。改为按 req_to_token 行宽（预留 speculative 槽位）取尺寸。

**[#57953](https://github.com/sgl-project/sglang/pull/57953) [AMD] dsa：MLA KV store 融合进 gfx950 FP4 indexer 前端**　`✅`　`@yuychang`

gfx950 上 FP4 DSA indexer 前端与 MLA KV store 对同一批行要发 5 个 kernel，decode/verify 属 launch-bound——`indexer_fp4_front_prenorm` 单 launch 内完成 k_norm、MXFP4 index-K store 与 query/gate 打包。

**[#44541](https://github.com/sgl-project/sglang/pull/44541) [AMD] tilelang：BF16 稀疏 MLA decode 对掩蔽 KV 载入清零**　`✅`　`@yuankaichen-amd`

无效 top-k 索引（-1）原来载入 KV row 0 靠 `-inf` 掩蔽：CUDA 图 padded 行把 K/V 写进 row 0，一旦 row 0 出现非有限值，后续所有请求 `-inf + q·k` 与 `0 * v` 全变 NaN。

**[#53224](https://github.com/sgl-project/sglang/pull/53224) [Ascend] dspark：accept 折入 NPU 图**　`✅`　`@vstone-w`

**[#59676](https://github.com/sgl-project/sglang/pull/59676) dsa：Triton kernel 中动态 stride/token 数不再标 `tl.constexpr`**　`✅`　`@potato9898`

三颗 DSA Triton kernel 把运行时变化的标量标成 `constexpr`（如 decode 页表的 `page_table_row_stride` 随上下文长度变化）——每个观测到的形状都触发一次重编译。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#60182](https://github.com/sgl-project/sglang/pull/60182) ✅ | @AndyLi429 | [NPU] DSv4.1 replay 序列长度留在 device（12-22 🚧 今日合入） |
| [#60028](https://github.com/sgl-project/sglang/pull/60028) ✅ | @Johnsonms | DSv2-Lite H100 Triton MoE 配置：prefill 1.3–1.95×、TTFT -14~-31%（12-22 🆕 今日合入） |
| [#59477](https://github.com/sgl-project/sglang/pull/59477) | @Johnsonms | SM10x 上 >32 heads/rank 的 BF16 TileLang 稀疏注意力用 32 行 KV tile |
| [#59116](https://github.com/sgl-project/sglang/pull/59116) | @zqzten | bailing（Ling-3.x）：breakable prefill 图内 trtllm_mla 层改 eager break，免整池 FP8→BF16 转换 |
| [#55954](https://github.com/sgl-project/sglang/pull/55954) | @chushic | [AMD] dsa：DCP local top-k 行只读一次、LDS 内完成选择 |
| [#54991](https://github.com/sgl-project/sglang/pull/54991) | @Muqi1029 | model-loader：经 RunAI 远端 header 探测 DSv4 routed-expert dtype |
| [#32795](https://github.com/sgl-project/sglang/pull/32795) | @YAMY1234 | attention：TRTLLM MHA 支持 DCP decode |
| [#51752](https://github.com/sgl-project/sglang/pull/51752) | @YAMY1234 | spec：DSpark 模拟接受修正强制 draft token 的 stop token |

### A2 · DeepSeek 相关 · 新提出（30）

**🆕 [#61927](https://github.com/sgl-project/sglang/pull/61927) [VLM] 统一延迟 GPU 图像预处理协议（Qwen-VL / GLM-V / Kimi-K3 / DeepSeek-V4.1）**　`@mickqian`

**🆕 [#61837](https://github.com/sgl-project/sglang/pull/61837) [NPU] 在 Ascend 950 上为 DeepSeek-V4.1 适配 FlashMLA**　`@randgun`

**🆕 [#61681](https://github.com/sgl-project/sglang/pull/61681) [NPU] moe：AscendOps 增加可选 DeepGEMM MegaGate 与 shared-expert MegaMoE**　`@AkiYangDev`

**🆕 [#61911](https://github.com/sgl-project/sglang/pull/61911) mem_cache：跨层融合 MLA KV slot 搬移（含 FP4 scales）**　`@colman08`

**🆕 GLM LoopLM / ML5 全家桶（@JustinTong0323，8 连）**

| PR | 要点 |
| --- | --- |
| 🚧 [#61884](https://github.com/sgl-project/sglang/pull/61884) | GlmLoopForConditionalGeneration：dual-bank DSA + NextN MTP |
| 🚧 [#61885](https://github.com/sgl-project/sglang/pull/61885) | moe/dsa：MXFP8/NVFP4/MegaMoE MoE、CP/DP 集合通信、GLM LoopLM decode 优化 |
| 🚧 [#61883](https://github.com/sgl-project/sglang/pull/61883) | 1M DSA indexer 分块、breakable prefill CG、MRoPE/MTP 修复 |
| 🆕 [#61882](https://github.com/sgl-project/sglang/pull/61882) | kernels：GLM LoopLM dual-bank 稀疏 MLA、DSA indexer、MXFP8 GEMM、MoE |
| 🆕 [#61881](https://github.com/sgl-project/sglang/pull/61881) | mem_cache/disagg：混合 SWA KV pools、PD SWA 准入、KV-events DP hosts |
| 🆕 [#61873](https://github.com/sgl-project/sglang/pull/61873) | spec：DSpark MLA、KDA verify 裁剪、draft SWA window |
| 🆕 [#61875](https://github.com/sgl-project/sglang/pull/61875) | kernels：Ling CSA FP8 paged MQA 与 DSpark verify kernels |
| 🆕 [#61874](https://github.com/sgl-project/sglang/pull/61874) | hicache：Mooncake linker 与 PD 支持复制 CSA index 页 |

#### NVIDIA / DSA

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#61867](https://github.com/sgl-project/sglang/pull/61867) | @vincentzed | dsa：SM100+ FlashInfer MQA Throwaway TopK 接入 ML5 与 DSv4.1 |
| 🆕 [#61756](https://github.com/sgl-project/sglang/pull/61756) | @BBuf | dsa：SM103 单请求验证用原生 FlashMLA queries |
| 🆕 [#61758](https://github.com/sgl-project/sglang/pull/61758) | @BBuf | dsv4：SM103 确定性 prefill 融合 BF16 top-512 与 block maxima |
| 🆕 [#61753](https://github.com/sgl-project/sglang/pull/61753) | @BBuf | fp8：DeepGEMM UE8M0 逐 tensor MoE 权重重量化 |
| 🆕 [#61779](https://github.com/sgl-project/sglang/pull/61779) | @leoliujunlin | moe：紧凑 DeepGEMM EP scatter 尾部索引写并行化 |
| 🆕 [#61749](https://github.com/sgl-project/sglang/pull/61749) / [#61745](https://github.com/sgl-project/sglang/pull/61745) / [#61741](https://github.com/sgl-project/sglang/pull/61741) | @BBuf | 重叠 FlashInfer MLA plan 独立 pinned 输入 / 稀疏 MLA decode gather 防护 / DSA 页表索引与大 prefill 网格防护 |
| 🆕 [#61940](https://github.com/sgl-project/sglang/pull/61940) | @Merci306 | MLA 模型上拒绝 Triton 后端 + DCP>1 |
| 🆕 [#61708](https://github.com/sgl-project/sglang/pull/61708) | @wyh1309 | split prefill MLA backend 按基础后端同等校验 |
| 🆕 [#61719](https://github.com/sgl-project/sglang/pull/61719) | @Kylinny | absorbed-MLA KV-B LoRA step-A 尊重 `SGLANG_OPT_LORA_OVERLAP_MAIN_ALLOC` |
| 🆕 [#61810](https://github.com/sgl-project/sglang/pull/61810) | @dingsheng758 | 紧凑 verify 下禁用 DSPARK STS 采集 |
| 🆕 [#61817](https://github.com/sgl-project/sglang/pull/61817) | @ykakade | PD 分离：拒绝不匹配的 DSA index-K 布局 |

#### AMD / NPU / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61777](https://github.com/sgl-project/sglang/pull/61777) | @HEX1A0A | A5 上接通 BF16 DSV4 融合算子 |
| 🚧 [#61696](https://github.com/sgl-project/sglang/pull/61696) | @YAMY1234 | glm-5.4：允许单卡 pipeline stage 裁剪 loop 区域 |
| 🚧 [#61735](https://github.com/sgl-project/sglang/pull/61735) | @wutaosang | [NPU] DSpark Paged MTP 图跳过 FIA host 更新 |
| 🆕 [#61908](https://github.com/sgl-project/sglang/pull/61908) | @VegetoG | deepseek-v4：提升的 Engram KV 在 gate 期间保持存活 |
| 🆕 [#61922](https://github.com/sgl-project/sglang/pull/61922) | @mickqian | 多模态缓存：消除 VLM processor 间的冗余双重哈希 |

### B1 · 公共模块 · 已合入（精选）

**[#61950](https://github.com/sgl-project/sglang/pull/61950) model_runner：draft runner 原生借用 target KV pool**　`✅`　`@hnyls2002`（+ [#61825](https://github.com/sgl-project/sglang/pull/61825) 移除 `EagleDraftWorkerBase`、统一 draft runner metrics）

**[#43419](https://github.com/sgl-project/sglang/pull/43419) quantization：NVFP4/MXFP4 Marlin MoE 原地重排——逐层峰值载入显存 1.56 → 0.39 GiB**　`✅`　`@SSHdotCodes`

**[#61214](https://github.com/sgl-project/sglang/pull/61214) quantization：compressed-tensors W4A8 FP8 与混合精度 MoE scheme**　`✅`　`@JustinTong0323`（昨日 🆕 今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#60832](https://github.com/sgl-project/sglang/pull/60832) / [#60863](https://github.com/sgl-project/sglang/pull/60863) / [#60895](https://github.com/sgl-project/sglang/pull/60895) ✅ | @metamergebot | rust-server TLS 三连（昨日 🆕）：`--ssl-port` + 客户端证书认证 / 后台按内容热加载 / 证书到期 metrics |
| [#60652](https://github.com/sgl-project/sglang/pull/60652) / [#60653](https://github.com/sgl-project/sglang/pull/60653) / [#60828](https://github.com/sgl-project/sglang/pull/60828) ✅ | @metamergebot | SWA resume 点三连（昨日 🆕）：跨 chunk 与乐观 prefill 保留 / L3 备份期间 device-only / 中段 chunk checkpoint SWA 窗口 device-only |
| [#61540](https://github.com/sgl-project/sglang/pull/61540) / [#61539](https://github.com/sgl-project/sglang/pull/61539) | @Shunkangz | Supernode 对端读取失败可从存储重试 / 部分逐出时保护 pinned KV 槽 |
| [#61694](https://github.com/sgl-project/sglang/pull/61694) | @metamergebot | PD 分离：HiCache 预取轮询完成后恢复 prefill 批创建 |
| [#61698](https://github.com/sgl-project/sglang/pull/61698) | @metamergebot | rust-server：运行时 `/configure_logging` + 可重放请求转储（保留媒体） |
| [#61879](https://github.com/sgl-project/sglang/pull/61879) | @ch-wan | layers：统一原生与 training-free decoder loop 执行 |
| [#61465](https://github.com/sgl-project/sglang/pull/61465) | @hnyls2002 | HiCacheDraftPlan 移入 mem_cache，BaseSpecWorker 瘦身 |
| [#61327](https://github.com/sgl-project/sglang/pull/61327) ✅ | @metamergebot | 负载快照计入 prefill attention 对与 attention-DP gang decode 时刻（12-24 🆕） |
| [#61144](https://github.com/sgl-project/sglang/pull/61144) ✅ / [#61177](https://github.com/sgl-project/sglang/pull/61177) / [#60812](https://github.com/sgl-project/sglang/pull/60812) | @mickqian / @kangwangamd / @Catherinecttt | 共置 IPC /dev/shm 特征缓存（昨日 🆕）/ aiter pin 升至 a889e0668 / [NPU] Qwen4 压缩 KV 融合 FP4 fake 量化 |
| [#54949](https://github.com/sgl-project/sglang/pull/54949) | @nvpohanh | scheduler：prefill chunk 共享 + SPF 小类与年龄上限 |
| [#56936](https://github.com/sgl-project/sglang/pull/56936) / [#55740](https://github.com/sgl-project/sglang/pull/55740) / [#50829](https://github.com/sgl-project/sglang/pull/50829) | @CaoE / @siju-samuel / @kpjeeja | XPU：默认启用完整 decode 图 / Intel paged experts / Intel PD 增量 KV 传输 |
| [#53787](https://github.com/sgl-project/sglang/pull/53787) / [#53405](https://github.com/sgl-project/sglang/pull/53405) / [#41992](https://github.com/sgl-project/sglang/pull/41992) | @akao-amd / @SeaAsters / @YAMY1234 | [AMD] AITER 统一 prefill opt-in 静态 FP8 Q / 有界 top-p-only mask / PD 分离异构 TP 下混合 draft KV 切片 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#61951](https://github.com/sgl-project/sglang/pull/61951) model_executor：CUDA graph 用量统一进 `GraphUsageLedger`**　`@hnyls2002`

**🆕 [#61778](https://github.com/sgl-project/sglang/pull/61778) weight_cache：打包 4 GiB slab store 传输 + pinned 异步 H2D**　`@weiyan-creatify`

**🆕 [#61730](https://github.com/sgl-project/sglang/pull/61730) attention：Blackwell 上 TRT-LLM MHA 支持全 prefill CUDA graphs**　`@BBuf`

**🆕 [#61763](https://github.com/sgl-project/sglang/pull/61763) compile：消除 FA3 / layer_boundary / AuxHiddenStateList 的 Dynamo 图断点**　`@0xtoward`

**🆕 [#61862](https://github.com/sgl-project/sglang/pull/61862) muse_glimmer：支持流水线并行**　`@spetr`

#### @BBuf 内核潮（选摘）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61854](https://github.com/sgl-project/sglang/pull/61854) | @Lei9Yang | attention：Triton extend 融合整池 FP4-MX K/V 反量化 |
| 🆕 [#61828](https://github.com/sgl-project/sglang/pull/61828) | @Noridom1 | hc_mix：SM90 上 33–256 行 Qwen4 verify 批三次 launch 完成 |
| 🆕 [#61727](https://github.com/sgl-project/sglang/pull/61727) / [#61747](https://github.com/sgl-project/sglang/pull/61747) / [#61746](https://github.com/sgl-project/sglang/pull/61746) | @BBuf | FA4 ring attention 输出+LSE 更新融合（Blackwell）/ NVFP4 SwiGLU GEMM 削部分 wave / Blackwell KDA prefill 与分组 FP8 GEMM 用 device SM 数 |
| 🚧 [#61773](https://github.com/sgl-project/sglang/pull/61773) | @cognaiger9 | flash-attn：SM90 FP8 KV decode 为 head_dim 512 特化 |
| 🆕 [#61892](https://github.com/sgl-project/sglang/pull/61892) / [#61838](https://github.com/sgl-project/sglang/pull/61838) | @EddieTzy / @Butterfingrz | SM120 短 verify 16 行 query tile / SM120 FA4 wide-Q 按 wave ratio 选择 |
| 🆕 [#61782](https://github.com/sgl-project/sglang/pull/61782) / [#61868](https://github.com/sgl-project/sglang/pull/61868) | @EddieTzy / @Super262 | 因果 SWA extend 跳过冗余 tile-mask 归约 / SM80 score_mod 消寄存器溢出 |

#### 基础设施 / NPU /hicache

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61966](https://github.com/sgl-project/sglang/pull/61966) / [#61956](https://github.com/sgl-project/sglang/pull/61956) / [#61955](https://github.com/sgl-project/sglang/pull/61955) | @hnyls2002 / @fromthelogo | scheduler：leader 单调钟进 RequestReceiver 头 / 等待前缀刷新期 bootstrap 队列迭代限界 / 超时自动中止只针对过期请求 ID |
| 🆕 [#61912](https://github.com/sgl-project/sglang/pull/61912) | @Rockyeast | eplb：FlashRebalance 规划限定在各 rank 持有或请求的专家 |
| 🆕 [#61798](https://github.com/sgl-project/sglang/pull/61798) | @zanes-ops | live_update：跨 rank 协调 CUDA graph 复用与回滚（9/9 收官） |
| 🆕 [#61823](https://github.com/sgl-project/sglang/pull/61823) | @Shunkangz | WeightDaemon：终态校验器 |
| 🆕 [#61775](https://github.com/sgl-project/sglang/pull/61775) / [#61802](https://github.com/sgl-project/sglang/pull/61802) | @dini-decagon / @kathy1207 | 前缀发布后重开 batch_is_full / PD decode host 接收只逐出 host 短缺 |
| 🆕 [#61783](https://github.com/sgl-project/sglang/pull/61783) / [#61784](https://github.com/sgl-project/sglang/pull/61784) / [#61729](https://github.com/sgl-project/sglang/pull/61729) | @warrenzhu25 | hicache：matched_prefix_len 与 host_hit_length 分离追踪 / FastFile 重验证+LRU+元数据在逐出锁下串行化 / Mamba 内部逐出 load-back 防护收窄到自身 |
| 🆕 [#61695](https://github.com/sgl-project/sglang/pull/61695) / [#61757](https://github.com/sgl-project/sglang/pull/61757) / [#61701](https://github.com/sgl-project/sglang/pull/61701) | @AndyLi429 | [NPU] paged allocator 优化 + Triton SWA 页释放 / LM-head VP HCCL 预热 + VocabParallelEmbedding Triton / Rust TreeCore 上 Ascend NPU |
| 🆕 [#61844](https://github.com/sgl-project/sglang/pull/61844) / [#61793](https://github.com/sgl-project/sglang/pull/61793) | @nickfast2025 / @susheelg1197 | kv-events 默认连具体 IPv6 订阅者 / router 缓存感知排序计入快照后分派数 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#61954](https://github.com/sgl-project/sglang/pull/61954) – [#61973](https://github.com/sgl-project/sglang/pull/61973) | @nankingjing 修复潮 | 单日 20+ 连：rust-server 参数校验、diffusion 调度器/VAE/CLI 修复、tokenizer/logprob/observability 修正、server_args YAML/端口校验等 |
| [#61865](https://github.com/sgl-project/sglang/pull/61865) / [#61859](https://github.com/sgl-project/sglang/pull/61859) / [#61857](https://github.com/sgl-project/sglang/pull/61857) / [#61849](https://github.com/sgl-project/sglang/pull/61849) / [#61835](https://github.com/sgl-project/sglang/pull/61835) | diffusion ✅🆕 @BBuf | Hunyuan3D-2 Paint / JoyAI-Echo（-23~-29% E2E）/ MAGI-2（-20.66% E2E）/ HunyuanImage-3.0 VAE / HunyuanImage-3.0 SM90（TMA MoE+FA3） |
| [#61785](https://github.com/sgl-project/sglang/pull/61785) / [#61797](https://github.com/sgl-project/sglang/pull/61797) / [#61815](https://github.com/sgl-project/sglang/pull/61815) / [#61821](https://github.com/sgl-project/sglang/pull/61821) / [#61861](https://github.com/sgl-project/sglang/pull/61861) | diffusion 🆕 @BBuf | Hunyuan3D-2 ShapeVAE+DiT（SM100）/ LingBot-VLA-2.0 / Pi0.5 多步动作图 / Hy-Nomas 8B PixelUMM / Vidu-S3 条件 KV cache |
| [#61700](https://github.com/sgl-project/sglang/pull/61700) / [#61684](https://github.com/sgl-project/sglang/pull/61684) / [#61751](https://github.com/sgl-project/sglang/pull/61751) / [#61754](https://github.com/sgl-project/sglang/pull/61754) / [#61726](https://github.com/sgl-project/sglang/pull/61726) / [#61725](https://github.com/sgl-project/sglang/pull/61725) | diffusion 🆕 @BBuf | LTX-2 VAE NDHWC / Kandinsky6 SR / SANA-Video SM103 / Anima+FLUX.2 cuDNN 捕获 / Z-Image 单图捕获 / Vidu-S3 W4A8+GELU 融合 |
| [#61692](https://github.com/sgl-project/sglang/pull/61692) / [#61682](https://github.com/sgl-project/sglang/pull/61682) | diffusion 🆕 @BBuf | Hunyuan3D paint QEM 抽稀+GPU MeshRender / wan-animate2 融合 / 其余 VAE/DiT 融合连载 |
| [#61855](https://github.com/sgl-project/sglang/pull/61855) / [#61712](https://github.com/sgl-project/sglang/pull/61712) / [#61706](https://github.com/sgl-project/sglang/pull/61706) / 🚧 [#61709](https://github.com/sgl-project/sglang/pull/61709) | AMD | carv2 gfx1250 只推拥有 DP slot / aiter paged decode 长请求独立 launch / mori XGMI 单机 PD 数据面 / MI350X n-gram verify 采样 |
| [#61811](https://github.com/sgl-project/sglang/pull/61811) / [#61896](https://github.com/sgl-project/sglang/pull/61896) | Apple | MPS 标准 overlap 调度 / mlx 尊重 `SGLANG_RETURN_ORIGINAL_LOGPROB` |
| [#61860](https://github.com/sgl-project/sglang/pull/61860) / [#61856](https://github.com/sgl-project/sglang/pull/61856) / [#61848](https://github.com/sgl-project/sglang/pull/61848) / [#61693](https://github.com/sgl-project/sglang/pull/61693) | CPU kernel | MXFP4 scaled_mm 拒绝非正 K / build_tree 校验 / extend attention 头数校验 / int4 拒绝欠尺寸 packed weight |
| [#61824](https://github.com/sgl-project/sglang/pull/61824) / [#61761](https://github.com/sgl-project/sglang/pull/61761) / [#61832](https://github.com/sgl-project/sglang/pull/61832) | benchmark | decision 基准客户端 / 音频输入 serving 基准 / 结果记录 workload seed |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（8）

**[#28572](https://github.com/vllm-project/vllm-ascend/pull/28572) DeepSeek V4：恢复残差 clone 以修复 MTP 接受率归零**　`✅`　`@drslark`

DSv4 Flash 三个 MTP draft token 时输出前缀检查通过但 decode 期停止接受 draft——A3 四卡 no-pool 场景连续三个上报窗口 3,033 个验证 token 零接受。恢复 attention 与 FFN `hc_pre` 调用前的两处残差拷贝。

**[#26765](https://github.com/vllm-project/vllm-ascend/pull/26765) Qwen4Exp：MTP prefill 的 attention 与 MoE 只在每请求末 token 运行**　`✅`　`@Nothing-98`

MTP 只消费每请求最后一个调度行，但此前全部 prefill token 都完整跑 QSA 选择、attention 与下游 MoE——现在保留完整 cache 更新、仅末行执行计算（P01.13）。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28251](https://github.com/vllm-project/vllm-ascend/pull/28251) ✅ | @QwertyJack | DSv4.1 前端 leading system prompt 渲染修复（昨日 🆕：仅 system 消息时漏 `<｜Assistant｜>` 导致乱码） |
| [#28575](https://github.com/vllm-project/vllm-ascend/pull/28575) | @underfituu | v0.35.0rc cherry-pick：`weight_nz_mode=2` 保留分组 wo_a storage（#26487 修复进发布分支） |
| [#28298](https://github.com/vllm-project/vllm-ascend/pull/28298) | @slipfre | v0.30.0rc1 发布说明纠正：TurboQuant INT4 KV 并不支持 DSv4.1 |
| [#28600](https://github.com/vllm-project/vllm-ascend/pull/28600) / [#28601](https://github.com/vllm-project/vllm-ascend/pull/28601) | @zyz111222 | DSv4.1-Flash 28-Cube-core 950 指引改用 openEuler preview 镜像 |
| [#28420](https://github.com/vllm-project/vllm-ascend/pull/28420) | @Zhaocen | DSv4.1-Flash SWA replay 参数名随版本差异说明 |

### A2 · DeepSeek 相关 · 新提出（16）

**🆕 [#28608](https://github.com/vllm-project/vllm-ascend/pull/28608) DeepSeek-V4.1：接入 CANN 交付的 mHC 与 packed attention**　`@ksiyuan`

**🚧 [#28580](https://github.com/vllm-project/vllm-ascend/pull/28580) 弃用 `enable_kv_nz`——移除内部 NZ 路径**　`@Angazenn`（NZ 特化路线开始退役，向 KVCacheGroup 统一）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28687](https://github.com/vllm-project/vllm-ascend/pull/28687) | @FengkunYang1999 | [A5] DSv4.1 PCP replay window 索引跨 cache group 复用 |
| 🆕 [#28688](https://github.com/vllm-project/vllm-ascend/pull/28688) | @tanjiangshan | packed-cache 硬件上启动即拒绝 DSv4.1 TP>1 |
| 🆕 [#28662](https://github.com/vllm-project/vllm-ascend/pull/28662) | @faceItCalmly | DSv4：MTP query offset 钳位 + 复用 PCP tiling |
| 🆕 [#28661](https://github.com/vllm-project/vllm-ascend/pull/28661) | @KeyanHu-git | DSv4.1：opt-in 非 BOS 专家防护 |
| 🆕 [#28683](https://github.com/vllm-project/vllm-ascend/pull/28683) | @YZYY95K | Step5 及其 MTP draft 尊重 embedding TP |
| 🆕 [#28583](https://github.com/vllm-project/vllm-ascend/pull/28583) | @haidiniao | 0.35.0 上 pin DSv2 residual SP 与 ShardQ 开关 |
| 🆕 [#28698](https://github.com/vllm-project/vllm-ascend/pull/28698) | @yaya159456 | Sparse Flash MLA workspace 查询前先应用确定性级别 |
| 🆕 [#28584](https://github.com/vllm-project/vllm-ascend/pull/28584) | @ASH-XING | Qwen4Exp MTP 融合两个 pre-FC Gemma RMSNorm |
| 🆕 [#28673](https://github.com/vllm-project/vllm-ascend/pull/28673) / [#28663](https://github.com/vllm-project/vllm-ascend/pull/28663) | @Angazenn | KVCacheGroup 迁移 [7]：DSv4.1 cache 层与 planner / [6]：DSv4 + TurboQuant caches |
| 🚧 [#28670](https://github.com/vllm-project/vllm-ascend/pull/28670) | @wangxiaoteng888 | 复制式 MLA 写分摊到 prefill TP ranks |
| 🚧 [#28694](https://github.com/vllm-project/vllm-ascend/pull/28694) | @u626cyale | DSv4.1 Flash P/D 上 pcp+dcp 支持 Mooncake（#27864 重提） |
| 🚧 [#28582](https://github.com/vllm-project/vllm-ascend/pull/28582) | @Mouse27-bit | Mooncake PD pull 交接间保留多模块 MTP 历史 |
| 🚧 [#28693](https://github.com/vllm-project/vllm-ascend/pull/28693) | @Orla-see | greedy DFlash opt-in prompt lookup |

### B1 · 公共模块 · 已合入（精选）

**[#28073](https://github.com/vllm-project/vllm-ascend/pull/28073) Mistral 5 Nano/Flash：breakable piecewise graphs（8/N 收官）**　`✅`　`@tgrhn`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28309](https://github.com/vllm-project/vllm-ascend/pull/28309) ✅ / [#28295](https://github.com/vllm-project/vllm-ascend/pull/28295) ✅ / [#28282](https://github.com/vllm-project/vllm-ascend/pull/28282) ✅ / [#27952](https://github.com/vllm-project/vllm-ascend/pull/27952) ✅ / [#28063](https://github.com/vllm-project/vllm-ascend/pull/28063) ✅ | 昨日/前日 🆕 今日 ✅ | packed MXFP4 可选 A4/A8/A16 / MiniMax M3 NZ 权重策略扩到 shared experts/LM head/DSpark Markov W2 / AscendStore 强制 KVCacheConfig / KVCacheGroup [2] 四类 connector 迁移 / KV routing gate 简化 + 多组 pool sizing 入 config builder |
| [#28576](https://github.com/vllm-project/vllm-ascend/pull/28576) | @Angazenn | KVCacheGroup [4B]：kv_offload connectors 迁移 |
| [#28387](https://github.com/vllm-project/vllm-ascend/pull/28387) | @Jingluo-nan | FlashInfer AddRmsNormMoe 按 Qwen prefill 层绑定（A3） |
| [#28451](https://github.com/vllm-project/vllm-ascend/pull/28451) / [#28441](https://github.com/vllm-project/vllm-ascend/pull/28441) / [#28506](https://github.com/vllm-project/vllm-ascend/pull/28506) | @do420 | Mistral 5：950 上 Flash 宽残差读取提速 / 免重复 FP32 词表权重 cast / Nano 稀疏页映射复用 |
| [#26251](https://github.com/vllm-project/vllm-ascend/pull/26251) / [#26461](https://github.com/vllm-project/vllm-ascend/pull/26461) | @dianWang325 / @zsponly | A5 MXFP8 GQA QuantFlashAttn 支持 PCP / Qwen4 RecoverSSM 在 Memcache+Mooncake 下的校验修复 |
| [#28490](https://github.com/vllm-project/vllm-ascend/pull/28490) | @Arno-Barry | EPLB：专家迁移用 stream event 加栅栏（v0.35.0rc） |
| [#27714](https://github.com/vllm-project/vllm-ascend/pull/27714) ✅ | @yeyida | DSpark 示例修正无效 indexer dtype（昨日 🆕） |
| [#28329](https://github.com/vllm-project/vllm-ascend/pull/28329) / [#26654](https://github.com/vllm-project/vllm-ascend/pull/26654) | @tangdafu / @zhangxinyuehfad | triton-ascend 升 3.6.0.post3（v0.34.0）/ 清理全部 23 个 CodeQL 告警 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#28749](https://github.com/vllm-project/vllm-ascend/pull/28749) 为 Ascend Qwen4 backbone 启用 torch.compile**　`@Lethobenthos20`

**🆕 [#28668](https://github.com/vllm-project/vllm-ascend/pull/28668) embedding 与 LM head TP 走 vLLM vocabulary groups**　`@joy-oung`

**🚧 [#28793](https://github.com/vllm-project/vllm-ascend/pull/28793) MoE：A5 EP4 prefill 的 opt-in Ascend DeepEP MegaMoE**　`@muziyuhui666`

**🚧 [#28630](https://github.com/vllm-project/vllm-ascend/pull/28630) attention：INT8 GQA PCP + Qwen3.5 stage-local SP + packed GDN**　`@qijiajin`

#### Qwen / MoE / spec / HiSparse

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28557](https://github.com/vllm-project/vllm-ascend/pull/28557) / [#28778](https://github.com/vllm-project/vllm-ascend/pull/28778) / [#28773](https://github.com/vllm-project/vllm-ascend/pull/28773) / [#28607](https://github.com/vllm-project/vllm-ascend/pull/28607) | Qwen4Exp | INT8 C8 PCP + QLI 与 TP=1 GDN 集合通信优化 / QSA pre-indexer 准备融合 + 内联 Q/KV store / 复用 INT8 C8 GBSA schedule 分组 prefill / 免 spec decode QSA metadata 融合 + indexer 缓冲共享 |
| 🆕 [#28719](https://github.com/vllm-project/vllm-ascend/pull/28719) / [#28612](https://github.com/vllm-project/vllm-ascend/pull/28612) 🚧 / [#28721](https://github.com/vllm-project/vllm-ascend/pull/28721) / [#28770](https://github.com/vllm-project/vllm-ascend/pull/28770) | MoE/算子 | A3 dispatch-FFN-combine 复制权重走 shared expert overlap / W4A8 GMM1 选 CANN WeightNzV2 / A3 Top-K/Top-P 候选紧凑化+有序 ACLNN 恢复 / FatreluAndMul+MulAndSilu Triton 融合 |
| 🆕 [#28690](https://github.com/vllm-project/vllm-ascend/pull/28690) / [#28597](https://github.com/vllm-project/vllm-ascend/pull/28597) / [#28594](https://github.com/vllm-project/vllm-ascend/pull/28594) / [#28593](https://github.com/vllm-project/vllm-ascend/pull/28593) / 🚧 [#28598](https://github.com/vllm-project/vllm-ascend/pull/28598) | spec | KDA RecoverSSM commit 折入 TileLang 融合 verify / DFlash2 候选边评分折入顺序选择器遍历 / DFlash2 TP gather 保 FP32 候选分延后 INT64 cast / balanced_indexer_row_shard 闭式前缀求逆 / MRV2 自回归 drafter 支持 draft 提前退出 |
| 🆕 [#28695](https://github.com/vllm-project/vllm-ascend/pull/28695) / [#28665](https://github.com/vllm-project/vllm-ascend/pull/28665) / 🚧 [#28595](https://github.com/vllm-project/vllm-ascend/pull/28595) | HiSparse/索引 | 分片 indexer 候选打包与 owner merge 加速 / Kimi K3.1 打包 C8 Indexer 页降 KV padding / receive-only Mooncake layerwise Push 允许 Host mirror 重叠 |
| 🚧 [#28658](https://github.com/vllm-project/vllm-ascend/pull/28658) / [#28559](https://github.com/vllm-project/vllm-ascend/pull/28559) / 🚧 [#28623](https://github.com/vllm-project/vllm-ascend/pull/28623) | HY4 | HY4.1 Flash 七 DFly 提议 / paged QSFA 与 IndexPool 分发简化 / A5 prefill 复用 SWA query buffer 与 IndexPool rotary 表 |
| 🚧 [#28626](https://github.com/vllm-project/vllm-ascend/pull/28626) / [#28627](https://github.com/vllm-project/vllm-ascend/pull/28627) / [#28628](https://github.com/vllm-project/vllm-ascend/pull/28628) | Qwen3.5 | GDN 序列并行 AllGather 与 QKVZ 投影融合 / 输出投影与 ReduceScatter 融合（A5 PP4/TP2）/ 序列并行保持在 PP stage 内 |

#### 修复 / 重构

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28747](https://github.com/vllm-project/vllm-ascend/pull/28747) / [#28753](https://github.com/vllm-project/vllm-ascend/pull/28753) / [#28569](https://github.com/vllm-project/vllm-ascend/pull/28569) / [#28561](https://github.com/vllm-project/vllm-ascend/pull/28561) | 修复 | Qwen4 MoE 启动挂起 + HDK 版本检查 / piecewise prefill 窗口恢复 unquantized_gemm 形状不变性（K≥4096, 8<M≤64）/ Qwen4 INT8 C8 prefill 跨 block size 稳定 / eager 预热期收集静态 kernel 算子 |
| 🆕 [#28640](https://github.com/vllm-project/vllm-ascend/pull/28640) / [#28679](https://github.com/vllm-project/vllm-ascend/pull/28679) / [#28678](https://github.com/vllm-project/vllm-ascend/pull/28678) | scheduler | 自定义 scheduler 与 KVCacheManager 内部解耦 / BatchJobAwareScheduler 失效 peek 与重复计数 / AscendGroupedTopKRouter 偏置路由权重与掩蔽组填充值修复 |
| 🆕 [#28574](https://github.com/vllm-project/vllm-ascend/pull/28574) / [#28571](https://github.com/vllm-project/vllm-ascend/pull/28571) 🚧 / [#28570](https://github.com/vllm-project/vllm-ascend/pull/28570) 🚧 / [#28750](https://github.com/vllm-project/vllm-ascend/pull/28750) | A2/310P | A2 greedy categorical 行跳过 mass 计算 / A2 直读单 token KV slot / GDN INT8 ssm-state 量化 + 融合 decode recurrent 算子 / 310P FP16 GDN 内部 prefill checkpoint |
| 🆕 [#28560](https://github.com/vllm-project/vllm-ascend/pull/28560) / [#28580](https://github.com/vllm-project/vllm-ascend/pull/28580) 已列 A2 / [#28699](https://github.com/vllm-project/vllm-ascend/pull/28699) / [#28631](https://github.com/vllm-project/vllm-ascend/pull/28631) | KV | 连续 cache 组件钩子标准化 / KVPP 分配前拒绝 block-outermost 布局 / buffer 注册后才发布 MemCache 就绪 |
| 🆕 [#28790](https://github.com/vllm-project/vllm-ascend/pull/28790) / [#28791](https://github.com/vllm-project/vllm-ascend/pull/28791) / [#28771](https://github.com/vllm-project/vllm-ascend/pull/28771) / [#28754](https://github.com/vllm-project/vllm-ascend/pull/28754) | KV Pool/Transfer | 共享读会话 SSD 条目后选内存副本 / 释放空闲远端端口后清理 proc_not_transfer_request / 统一 AscendStore attention 预取门控 / MooncakeConnectorV2 稠密 DP 下防 scheduler-worker 端口冲突 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#28702](https://github.com/vllm-project/vllm-ascend/pull/28702) / [#28715](https://github.com/vllm-project/vllm-ascend/pull/28715) | GLM-5.3 ✅ | 950 上 135K PD 四机 fused MC2 mode 3 / 1M pooling 更新并禁用 Decode MC2 |
| [#28629](https://github.com/vllm-project/vllm-ascend/pull/28629) / [#28573](https://github.com/vllm-project/vllm-ascend/pull/28573) ⚠️ | 回退 | ops-transformer 12-24 刷新回退 / FlashInfer Ascend A3/A5 pin 回退 |
| [#28668](https://github.com/vllm-project/vllm-ascend/pull/28668) 已列 B2 / [#28780](https://github.com/vllm-project/vllm-ascend/pull/28780) | xlite | RoPE 频率缓存裁到 max_model_len |
| [#28755](https://github.com/vllm-project/vllm-ascend/pull/28755) | 可观测 | 记录 worker→rank→NPU 设备绑定辅助崩溃归因 |
| [#28596](https://github.com/vllm-project/vllm-ascend/pull/28596) 🚧 | main2main | 升级 vLLM release tag 至 v0.36.0 的尝试 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
