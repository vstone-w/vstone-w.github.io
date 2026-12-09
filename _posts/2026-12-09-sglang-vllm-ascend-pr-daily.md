---
title: "sglang & vllm-ascend PR 日报 2026-12-09"
date: 2026-12-09 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-08 08:00 → 2026-12-09 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 320 | 89 | 40 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 190 | 73 | 21 |

- **sglang 侧**：DeepSeek-V4.1 生态集中爆发——SM80（A100）内核融合与 AMD gfx950 DSA/MLA 链路当天合入；公共侧值得跟踪 Weight Cache VMM 热交换系列（4 连 draft）与优雅 sleep mode。
- **vllm-ascend 侧**：主战场转向 DeepSeek V4.1 Flash（A5 构建+MegaMHC、prefill 重叠、INT8 MLA KV cache）；PCP 一口气向四条注意力路径铺开；KV Pool / MemCache layerwise 是最密集的公共方向。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（15）

**[#54322](https://github.com/sgl-project/sglang/pull/54322) SM80 deepseek_v4：索引器 head scores 融合为单 kernel**　`✅`　`@syang-genai`

SM80 没有 DeepGEMM prefill 路径，原先每个 prefill chunk 读写约 1 GiB 中间张量并多次 launch；融合后消除中间张量与启动开销。

**[#54279](https://github.com/sgl-project/sglang/pull/54279) SM80 deepseek_v4：decode 侧 mHC 三连 launch 融合**　`✅`　`@syang-genai`

mHC post + combine + RMSNorm 三次 launch 合一（原先该融合仅限 Blackwell），补齐 A100 解码路径。

**[#54069](https://github.com/sgl-project/sglang/pull/54069) B200 moe：DeepSeek-V3/R1 与 Qwen3-MoE 的 Triton TMA FP8 MoE 配置**　`✅`　`@jiayaozhang`

针对 Triton 3.8.0 FP8 block-quant（128×128）MoE 的三处复合性能问题；不动权重布局、不加显存。

**[#54621](https://github.com/sgl-project/sglang/pull/54621) mem_cache：MTP draft pools 接入混合 linker assembler**　`✅`　`@hzh0425`

Supernode L1 KV Sharing 拆分系列的一环：打包 MTP draft KV / Mamba / DSA indexer 装配 + state-slot admission 预算（对现有路径 no-op）。

**[#56022](https://github.com/sgl-project/sglang/pull/56022) moe：DeepSeekV3 路由保留 FP32 router logits**　`✅`　`@leejnau`

FlashInfer TRT-LLM FP8 per-tensor 路径原先先 cast BF16，相近分数会改变专家选择（Nemotron-H 场景暴露）。

#### 其余合入：DSV4 修复 + AMD gfx950 DSA/MLA 系列

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#50272](https://github.com/sgl-project/sglang/pull/50272) | @zijiexia | DSV4：prefill-graph DP vote 统计折叠 encoder-SWA replay rows |
| [#55520](https://github.com/sgl-project/sglang/pull/55520) | @yctseng0211 | dsa：Triton 3.9 上 DCP 稀疏 MLA decode 改两级 pipeline，绕过 gfx950 链式 MFMA 编译器 bug |
| [#53054](https://github.com/sgl-project/sglang/pull/53054) | @tnguyeng | attention：DSpark（MLA+TP）CUDA-graph verify 的 custom_mask None 防护 |
| [#50099](https://github.com/sgl-project/sglang/pull/50099) | @aarnetalman | deterministic：gfx950 固定 KV split 数启用 AITER MLA decode，摆脱最慢的 Triton MLA |
| [#53023](https://github.com/sgl-project/sglang/pull/53023) | @kkHuang-amd | dsv41：prefill 小 kernel 提速（SwiGLU MXFP8 / indexer top-k / MXFP8 量化） |
| [#52770](https://github.com/sgl-project/sglang/pull/52770) | @kkHuang-amd | dsv41：scheduler 侧 engram row HIP staging |
| [#51268](https://github.com/sgl-project/sglang/pull/51268) | @kkHuang-amd | dsv41：aiter opus 稀疏注意力适配 V41_NEW KV 布局（4/5） |
| [#51267](https://github.com/sgl-project/sglang/pull/51267) | @kkHuang-amd | dsv41：gfx950 mHC 边界合并为单次 FlyDSL mega-mHC launch（3/5） |
| [#49563](https://github.com/sgl-project/sglang/pull/49563) | @kkHuang-amd | dsv4：HIP decoder tail graphs + 任意上下文可打断 prefill graph |
| [#56062](https://github.com/sgl-project/sglang/pull/56062) | @June24-Wu | 文档：DeepSeek-V4.1-Flash-1017（原生 FP4）补 Vera Rubin（4× VR200 单节点）部署配方 |

### A2 · DeepSeek 相关 · 新提出（25）

**[#56372](https://github.com/sgl-project/sglang/pull/56372) H200 deepseek-v4.1：SM90 DSpark 开箱即用**　`🆕`　`@jxz-xx`

DSpark 投机解码服务开箱即用 + session-sticky DP 路由 + mHC/ConfidenceHead 融合，H200/SM90 一套参数直出。

**[#56437](https://github.com/sgl-project/sglang/pull/56437) deepseek-v4.1：encoder SWA bounded replay 默认开启**　`🚧`　`@Oasis-Git`

在支持的平台上把 encoder SWA 有界回放从 opt-in 转为默认，降低 prefill 重放成本。

**[#56180](https://github.com/sgl-project/sglang/pull/56180) deepseek-v4.1：Torch prefill indexer 峰值内存优化**　`🆕`　`@phphlio1`

**[#56413](https://github.com/sgl-project/sglang/pull/56413) deepseek-v4.1：为 torch.compile 绑定 mHC Sinkhorn 残差**　`🆕`　`@phphlio1`

**[#56388](https://github.com/sgl-project/sglang/pull/56388) AMD deepseek-v4.1：attention DP 下按 live rows 构建 HIP prefill graph replay metadata**　`🆕`　`@amd-pedghazi`

#### DSA / MLA 内核与正确性（含 4 条 draft）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56450](https://github.com/sgl-project/sglang/pull/56450) | @kpham-sgl | dsa：prefill lite top-k 只在本 rank ShardQ rows 上打分 |
| [#56446](https://github.com/sgl-project/sglang/pull/56446) | @kevin-mii | [AMD] dsa/mla：gfx950 dsa_pre/merged MLA front、fused index-K/KV store、64-bit 稀疏 MLA、KDA replay 折叠、HIP RoPE |
| [#56443](https://github.com/sgl-project/sglang/pull/56443) | @kevin-mii | [AMD] dsa：gfx950 prefill indexer top-k 免 logits 矩阵 |
| [#56114](https://github.com/sgl-project/sglang/pull/56114) | @Ronnie-Rui | dsa：decode metadata Triton grid 按页步进 striding |
| 🚧 [#56192](https://github.com/sgl-project/sglang/pull/56192) | @kevin-mii | [AMD] dsa：fp8_ds_mla KV store 与 indexer front launch 融合 |
| 🚧 [#56187](https://github.com/sgl-project/sglang/pull/56187) | @yuychang | [AMD] dsa：gfx950 opt-in 单 tile 稀疏 MLA prefill |
| 🚧 [#56411](https://github.com/sgl-project/sglang/pull/56411) | @matthewygf | [AMD] dsa：原生 MXFP4 latent KV 写入融合进 DSA verify front |
| [#56440](https://github.com/sgl-project/sglang/pull/56440) | @Johnsonms | attention：SM100/SM110 之外的 MLA 模型启动即拒绝 fa4 decode（提前失败） |
| [#56280](https://github.com/sgl-project/sglang/pull/56280) | @YaoleWu | hicache：区分 raw 与 scaled FP8 MLA keys（缓存正确性） |
| 🚧 [#56327](https://github.com/sgl-project/sglang/pull/56327) | @YeBug | attention：DSA indexer 不再经过 Q-LoRA |
| [#56423](https://github.com/sgl-project/sglang/pull/56423) | @hmalgewatta | dsa：out-of-tree 平台跳过 in-tree CUDA/ROCm kernel 规则 |

#### DSA 生态外溢与其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56204](https://github.com/sgl-project/sglang/pull/56204) | @phphlio1 | glm-5.3-flash：TRT-LLM MHA draft 下保持 DSA page size |
| 🚧 [#56259](https://github.com/sgl-project/sglang/pull/56259) | @chushic | [AMD] GLM-5.3-Flash：DSA k-pool split top-k（长上下文 MTP target verify） |
| 🚧 [#56257](https://github.com/sgl-project/sglang/pull/56257) | @chushic | [AMD] GLM-5.3-Flash：DSA target-verify 稀疏注意力单次 launch 打包 |
| 🚧 [#56391](https://github.com/sgl-project/sglang/pull/56391) | @amd-pedghazi | [AMD] deepseek-v4.1：HIP decoder tail 采用 Mega-mHC 的 seam 选择 |
| [#56422](https://github.com/sgl-project/sglang/pull/56422) | @aditya3799 | deepseek_vl2：identity projector 初始化 self.layers（修复） |
| 🚧 [#56176](https://github.com/sgl-project/sglang/pull/56176) | @ychu824 | deepseek_ocr：SAM global-block relative-position attention 融合 |
| [#56357](https://github.com/sgl-project/sglang/pull/56357) | @jamesjxliu | engram fetch overlap 支持 |
| [#56203](https://github.com/sgl-project/sglang/pull/56203) | @phphlio1 | deepseek-v4.1：DP graph vote 覆盖 per-request SWA replay（测试补齐） |
| [#56186](https://github.com/sgl-project/sglang/pull/56186) | @phphlio1 | cookbook：DeepSeek V4.1 PD decode 命令移除 HiCache |

### B1 · 公共模块 · 已合入（精选）

#### 调度与会话

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#53218](https://github.com/sgl-project/sglang/pull/53218) | @thanhhao98 | scheduler：min-free-slots 阈值与 admission cap 对齐 |
| [#51644](https://github.com/sgl-project/sglang/pull/51644) | @lkhun9311 | scheduler：bounded-LPM gate prefix 比转向量化 |
| [#56245](https://github.com/sgl-project/sglang/pull/56245) | @hnyls2002 | session：spec decoding 下从 tracked state 恢复流式 turn |

#### KV 缓存 / HiCache / 内存池

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56368](https://github.com/sgl-project/sglang/pull/56368) | @ch-wan | mem_cache：reservation 阶段按原始 prompt 长度给 window bound 定价 |
| [#56009](https://github.com/sgl-project/sglang/pull/56009) | @ch-wan | mem_cache：decode window rows 以 retirement 保留量为界 |
| [#45488](https://github.com/sgl-project/sglang/pull/45488) | @Andy365-365 | kvcache：FP8 prefix-valid commit 融合 kernel 限 SM89+ |
| [#48600](https://github.com/sgl-project/sglang/pull/48600) | @kpjeeja | [Intel] HiCache：XPU 统一内存 HiCache 支持 |
| [#55384](https://github.com/sgl-project/sglang/pull/55384) | @Shunkangz | kv-shard：请求释放时传递 row 的 rotation base |

#### Attention backend

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56160](https://github.com/sgl-project/sglang/pull/56160) / [#56157](https://github.com/sgl-project/sglang/pull/56157) / [#56015](https://github.com/sgl-project/sglang/pull/56015) | @ch-wan | linear-attn KDA 三连修：连续 q/k/v、fused-accept scratch 按 request row 键控、padded verify 条目隔离 |
| [#55443](https://github.com/sgl-project/sglang/pull/55443) | @huaiyu-jiang | [NVIDIA] qsa：SM90 稀疏 decode 走 FA3 paged attention（直接复用 KV pool） |
| [#55377](https://github.com/sgl-project/sglang/pull/55377) | @yz-wqf | [NVIDIA] qsa：SM120 稀疏 GQA prefill |

#### 投机解码（已合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#55374](https://github.com/sgl-project/sglang/pull/55374) | @yz-wqf | dflash：DFlash2 draft 候选限制在 --speculative-token-map |
| [#53205](https://github.com/sgl-project/sglang/pull/53205) | @Qiaolin-Yu | nemotron_h：FlashInfer 上 Mamba2 层 ReplaySSM spec verify |
| [#42688](https://github.com/sgl-project/sglang/pull/42688) | @aurickq | GDN：checkpoint 运算前屏蔽未使用的 ReplaySSM history |

#### 并行 / 通信 / PD 分离

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#55669](https://github.com/sgl-project/sglang/pull/55669) | @zcnrex | custom-all-reduce：重调 SM90（H200）CARv2 表并启用 2shot_push |
| [#55237](https://github.com/sgl-project/sglang/pull/55237) | @dlal-sgl | disaggregation：prefill bootstrap 路由使用 dispatch DP rank |

#### 权重 / checkpoint / 量化 / kernel

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#45769](https://github.com/sgl-project/sglang/pull/45769) | @galletas1712 | checkpoint：prepare/status/restore 路由管理 checkpoint 生命周期 |
| [#53081](https://github.com/sgl-project/sglang/pull/53081) | @Shunkangz | WeightCache：权重快照协议、schema 与配置定义（标签 deepseek/npu） |
| [#52696](https://github.com/sgl-project/sglang/pull/52696) | @bkryu | deterministic：SM107 上 MXFP8 dense 路径 batch-invariant |
| [#55373](https://github.com/sgl-project/sglang/pull/55373) | @yz-wqf | [NVIDIA] moe：SM120 NVFP4 Marlin MoE 融合（2..8 token verify） |
| [#55372](https://github.com/sgl-project/sglang/pull/55372) | @yz-wqf | [NVIDIA] gemm：SM120 低 M 投影 PDL BF16 GEMV |

#### 重构 / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56117](https://github.com/sgl-project/sglang/pull/56117) | @hnyls2002 | gdn：use_state_pool 拆为 per-use 条件（重构） |
| [#56126](https://github.com/sgl-project/sglang/pull/56126) | @Oasis-Git | kernel_plugins：Kimi K3.1 DFlash runtime binding 补 round 方法（重构） |
| [#55386](https://github.com/sgl-project/sglang/pull/55386) | @0x412e42 | processor：无 tool parser 的 forced tool calls 降级为 JSON-schema 约束 |
| [#51065](https://github.com/sgl-project/sglang/pull/51065) | @YAMY1234 | ple：PLE host 表改用透明大页 |
| [#54346](https://github.com/sgl-project/sglang/pull/54346) | @lauthu | beam-search：去掉 trie 的更快 beam search |

### B2 · 公共模块 · 新提出（精选）

**[#56188](https://github.com/sgl-project/sglang/pull/56188) srt：优雅 sleep mode**　`🆕`　`@yafeiaa`

in-flight 请求排空 + HTTP 503 准入门控，睡眠/唤醒不再打断在途请求。

#### Weight Cache / 权重热交换系列（成体系 draft，值得跟踪）

| PR | 要点 |
| --- | --- |
| 🚧 [#56386](https://github.com/sgl-project/sglang/pull/56386) | 跨 stage world-atomic VMM 热交换 + Sleep/Wake + PP>1 serving 锁 |
| 🚧 [#56367](https://github.com/sgl-project/sglang/pull/56367) | DP-attention 本地控制广播下的 VMM hot-swap、Sleep/Wake、动态 EPLB |
| 🚧 [#56340](https://github.com/sgl-project/sglang/pull/56340) | VMM zero-copy RL ingest + verl/Slime RL 客户端 |
| 🚧 [#56228](https://github.com/sgl-project/sglang/pull/56228) | CuTe-DSL/DCP q_rep 原位刷新 + changed-only 标量 ops 热交换 |
| [#56458](https://github.com/sgl-project/sglang/pull/56458) | weight-sync：/pull_weights 指向不同 stream 时重置 host-local checkpoint（@yueming-yuan） |

#### PD 分离 / Mooncake / HiCache

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56237](https://github.com/sgl-project/sglang/pull/56237) | @shangrilar | dwdp：支持 --pp-size > 1 与 dense-only PP stage |
| [#56271](https://github.com/sgl-project/sglang/pull/56271) | @zijiexia | disaggregation：prefill 完成后重新选择 decode DP rank |
| [#56244](https://github.com/sgl-project/sglang/pull/56244) | @zijiexia | dspark：PD decode server 的 draft KV 用 per-request tail ring |
| [#56269](https://github.com/sgl-project/sglang/pull/56269) / [#56268](https://github.com/sgl-project/sglang/pull/56268) / [#56242](https://github.com/sgl-project/sglang/pull/56242) | @zijiexia | mooncake direct linker：draft KV 只存 prompt 末窗口、页打包选项、request-owned loads |
| 🚧 [#56298](https://github.com/sgl-project/sglang/pull/56298) | @jimmy-yilong-li | scheduler：HiCache opt-in 分离 prefill 准入 |
| [#56252](https://github.com/sgl-project/sglang/pull/56252) | @Shunkangz | hicache：page-unified direct-linker 的 GPU 页 staging |

#### 投机解码（新提出）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56294](https://github.com/sgl-project/sglang/pull/56294) | @baichui2 | speculative：分布感知自适应切换策略（opt-in） |
| [#56290](https://github.com/sgl-project/sglang/pull/56290) | @xuhuan51 | dspark：从 ragged verify CUDA graphs 自动生成 SPS cost table |
| [#56177](https://github.com/sgl-project/sglang/pull/56177) | @Arnav0400 | speculative：支持 LAFA drafts |
| [#56155](https://github.com/sgl-project/sglang/pull/56155) | @Merle-Zhang | speculative：split hidden states 穿越 DP padding |
| [#56129](https://github.com/sgl-project/sglang/pull/56129) / [#56130](https://github.com/sgl-project/sglang/pull/56130) | @Merle-Zhang | speculative：EAGLE tree build/greedy verify 与 target-only verify sampling 的平台 kernel |
| [#56441](https://github.com/sgl-project/sglang/pull/56441) | @Kh4L | dflash：在线 NVFP4 Marlin / FP8 draft lm_head 量化 |
| [#56417](https://github.com/sgl-project/sglang/pull/56417) | @neilkg | sampling：投机验证采样支持 watermark |

#### QSA / attention backend 新系列

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56398](https://github.com/sgl-project/sglang/pull/56398) | @Kh4L | qsa：HiSparseGlobalLRUBuffer 接入 QwenSparseAttnBackend 与 QSATokenToKVPool |
| [#56305](https://github.com/sgl-project/sglang/pull/56305) | @Lidarker | qsa：Ada（SM89）Triton QSA MQA prefill/decode kernels |
| [#56426](https://github.com/sgl-project/sglang/pull/56426) | @Kwizii | [NVIDIA] attention：SM120 tile-union BF16 稀疏 GQA prefill（QSA） |
| [#56286](https://github.com/sgl-project/sglang/pull/56286) | @Woody-Hu | attention：pre-Hopper QSA decode 路由到 Triton |

#### 调度 / 内存 / CUDA graph / 量化 / 加载 / 服务端

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56407](https://github.com/sgl-project/sglang/pull/56407) | @zhixingchen0629 | scheduler：retract 暂停时驱逐未锁定的 RadixCache KV |
| [#56430](https://github.com/sgl-project/sglang/pull/56430) | @dini-decagon | scheduler：全缓存 block-bidirectional prefill 免 forward 完成 |
| [#56213](https://github.com/sgl-project/sglang/pull/56213) | @AgainstEntropy | mem_cache：KV cache 尺寸计算前预留 req_to_token pool 内存 |
| [#56254](https://github.com/sgl-project/sglang/pull/56254) / [#56253](https://github.com/sgl-project/sglang/pull/56253) | @Jialin | mem_cache：host-backed node 的 GPU-only SWA rows 备份 / leaf host KV 备份期间保持 |
| [#56258](https://github.com/sgl-project/sglang/pull/56258) | @xuhuan51 | mem_cache：Mamba state cache reservation 计入 KV budget hint |
| [#56424](https://github.com/sgl-project/sglang/pull/56424) | @QasimKhan5x | mem_cache：Mamba state 保持在下一 turn 恢复点（配套 #56425 模板探测） |
| [#56316](https://github.com/sgl-project/sglang/pull/56316) | @weireweire | cuda_graph：初始化时预捕获 MetadataGlueGraph 并预上传完整 CUDA graphs |
| [#56309](https://github.com/sgl-project/sglang/pull/56309) | @Sal1y4 | cuda-graph：<20 GiB 显存 GPU 的 decode graph 上限默认提到 64 |
| [#56438](https://github.com/sgl-project/sglang/pull/56438) / [#56376](https://github.com/sgl-project/sglang/pull/56376) | @leejnau | flashinfer-autotune：per-rank managed v2 stores（pipeline stages / 跨节点） |
| [#56390](https://github.com/sgl-project/sglang/pull/56390) | @Shadowell | quantization：AutoRound GPTQ opt-in 在线 FP8 |
| [#56359](https://github.com/sgl-project/sglang/pull/56359) | @xueminchi | quantization：ModelOpt FP8 MoE W13 调整为 [Up, Gate] 适配 FlashInfer CUTLASS |
| [#56282](https://github.com/sgl-project/sglang/pull/56282) | @viktorkou | model_loader：runai_streamer 权重单 rank 流式上 GPU |
| [#56256](https://github.com/sgl-project/sglang/pull/56256) | @dean-akrivia | model_loader：从对象存储路径读 Qwen3.5 checkpoint |
| 🚧 [#56148](https://github.com/sgl-project/sglang/pull/56148) | @zijiexia | torch_symm_mem：all-reduce 大小上限 + two-shot 开关 |
| [#56217](https://github.com/sgl-project/sglang/pull/56217) | @shangrilar | pp：EagleDraftInput 张量跨 pipeline stage 通用中继 |
| [#56314](https://github.com/sgl-project/sglang/pull/56314) | @renning22 | tokenizer_manager：logprob token id 无法反解码时不再崩溃 server |
| [#56318](https://github.com/sgl-project/sglang/pull/56318) | @the0cp | observability：防并发 tokenizer worker 破坏 metrics JSONL |
| [#56308](https://github.com/sgl-project/sglang/pull/56308) | @Hert4 | openai：流在首 token 前 abort 时返回 HTTP 错误状态 |
| [#56281](https://github.com/sgl-project/sglang/pull/56281) | @pollow | platform：新增 SRTPlatform.validate_generate_request 钩子并迁移 MLX 检查（重构） |
| 🚧 [#56147](https://github.com/sgl-project/sglang/pull/56147) | @zijiexia | entrypoints：/metrics 移出事件循环 |
| [#56307](https://github.com/sgl-project/sglang/pull/56307) | @junguanghe | observability：/metrics 支持 name[] 过滤（多进程） |
| [#56194](https://github.com/sgl-project/sglang/pull/56194) | @hzh0425 | mem_cache：移除 state-slot admission 防御性 getattr（重构） |

另：session 稳定性系列（@hnyls2002）：[#56449](https://github.com/sgl-project/sglang/pull/56449) 空闲流式会话回收、[#56442](https://github.com/sgl-project/sglang/pull/56442) spec turn 未写 bonus-token KV 隔离、[#56427](https://github.com/sgl-project/sglang/pull/56427) 跨 LoRA/缓存盐读取防护、[#56353](https://github.com/sgl-project/sglang/pull/56353) retract 流式 turn 保活、[#56351](https://github.com/sgl-project/sglang/pull/56351) 缓存节点查询应答。

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#56454](https://github.com/sgl-project/sglang/pull/56454) / [#56453](https://github.com/sgl-project/sglang/pull/56453) / [#56452](https://github.com/sgl-project/sglang/pull/56452) / [#56451](https://github.com/sgl-project/sglang/pull/56451) | minimax_m3 性能四连 | CuTe DSL 低 batch 稀疏 decode attention、TP4 融合 attention front、one-shot Lamport all-reduce+norm、低 batch o_proj MXFP8 GEMM（@zijiexia） |
| [#56428](https://github.com/sgl-project/sglang/pull/56428) / [#56306](https://github.com/sgl-project/sglang/pull/56306) / [#56302](https://github.com/sgl-project/sglang/pull/56302) / [#56299](https://github.com/sgl-project/sglang/pull/56299) / [#56297](https://github.com/sgl-project/sglang/pull/56297) | muse-spark 提速 | AMD gfx950 EP4 verify / hipBLASLt FP8·BF16 GEMM / FlyDSL 滑窗 prefill 系列 |
| [#56444](https://github.com/sgl-project/sglang/pull/56444) | Kimi-K3.1 | [AMD] 预填充优化：row-sharded 默认、chunked o_proj RS、2-chunk A8W4/latent overlap |
| [#55249](https://github.com/sgl-project/sglang/pull/55249) | kimi_k3 | attention-TP shared-expert 集合通信侧流重叠 ✅ |
| [#56383](https://github.com/sgl-project/sglang/pull/56383) | qwen4 | 多模态 target batch 复用 breakable prefill CUDA graph |
| 🚧 [#56235](https://github.com/sgl-project/sglang/pull/56235) / [#56233](https://github.com/sgl-project/sglang/pull/56233) | qwen4 | SM120 超连接层边界融合 / gated HC mix（1..16 rows） |
| [#56379](https://github.com/sgl-project/sglang/pull/56379) | 新平台 ✅ | [CPU] Xeon 支持 Step-3.5-Flash / Step-3.7-Flash |
| [#56208](https://github.com/sgl-project/sglang/pull/56208) | 新模型 | ernie55：NVIDIA megakernel 低延迟 decode binding |
| [#56369](https://github.com/sgl-project/sglang/pull/56369) | 新模型 | diffusion：LingBot-VLA-2.0 TP 支持 |
| [#55987](https://github.com/sgl-project/sglang/pull/55987) | diffusion ✅ | Vidu S3 Avatar 与 Editing 支持 |
| [#53336](https://github.com/sgl-project/sglang/pull/53336) | minimax ✅ | minimax_m3_vl：--language-model-only |
| [#56181](https://github.com/sgl-project/sglang/pull/56181) | glm4v ✅ | 接受预计算多模态 embeddings |
| [#56343](https://github.com/sgl-project/sglang/pull/56343) / [#56415](https://github.com/sgl-project/sglang/pull/56415) | diffusion | 全块 CAKE 稠密注意力 / Ulysses head group 两波 attention tiles |
| [#55159](https://github.com/sgl-project/sglang/pull/55159) / [#44018](https://github.com/sgl-project/sglang/pull/44018) | diffusion ✅ | 视频任务 latent 预览流式输出 / 每请求可选 TAESD/TAEHV 轻量解码器 |
| [#55649](https://github.com/sgl-project/sglang/pull/55649) | 修复 ✅ | gpt-oss：流水线并行专家权重加载 |
| [#53219](https://github.com/sgl-project/sglang/pull/53219) | minimax-m3 ✅ | MSA-v1 页表改用一次 2-D gather 构建 |
| [#56410](https://github.com/sgl-project/sglang/pull/56410) | 修复 | [AMD] qwen3_5：在线 MXFP4 GDN 只作用于量化 checkpoint |
| [#54733](https://github.com/sgl-project/sglang/pull/54733) | 性能 ✅ | minimax-m3：decode radix top-k 提前释放实例化 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（9）

**[#25181](https://github.com/vllm-project/vllm-ascend/pull/25181) 恢复 A5 构建，MegaMHC 改为从外部 DeepGEMM 加载**　`✅`　`@linfeng-yuan`

DeepSeek V4.1 合格层在 A5 上启用 MegaMHC；DeepGEMM-Ascend / DeepSelect / FlashMLA 将由共享构建仓库发每日 wheel 供消费。

**[#24437](https://github.com/vllm-project/vllm-ascend/pull/24437) [A3] DeepSeek V4.1 PCP SWA KV AllGather 重叠**　`✅`　`@li1how`

辅助流上提前发起 SWA KV AllGather，与主流 wq_b 投影重叠，再回填 SWA cache；空 PCP rank 保持同序参与。

#### 其余合入

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#24129](https://github.com/vllm-project/vllm-ascend/pull/24129) | @brandonRong | DeepSeek V4.1：DP/PCP > 1 时拒绝私有 CPU Engram 表（原先 API 传 false 会被 worker 静默共享） |
| [#25083](https://github.com/vllm-project/vllm-ascend/pull/25083) / [#25084](https://github.com/vllm-project/vllm-ascend/pull/25084) | @zzzzwwjj | 两轮 revert-of-revert：恢复「Qwen/GLM/DeepSeek weight reload」与「DSV4 KV admission 计入 MTP tuple slots」两条 vLLM main 同步修复 |
| [#25082](https://github.com/vllm-project/vllm-ascend/pull/25082) | @zzzzwwjj | sparse_flash_mla → sparse_flash_mla_vllm 重命名恢复（MLA 算子命名对齐上游） |
| [#25033](https://github.com/vllm-project/vllm-ascend/pull/25033) | @li1how | 修复 vLLM main pin 下 hybrid MTP lookahead UT（pcp_world_size 构造参数变化） |
| [#24733](https://github.com/vllm-project/vllm-ascend/pull/24733) / [#24734](https://github.com/vllm-project/vllm-ascend/pull/24734) | @zouyida2052 | 文档：950DT DeepSeek V4.1 Flash + Mooncake KV pooling 部署指南（DP8 P/D + MooncakeConnectorV2 + AscendStoreConnector） |

### A2 · DeepSeek 相关 · 新提出（12）

**🚧 [#25191](https://github.com/vllm-project/vllm-ascend/pull/25191) DeepSeek-V4.1-Flash prefill TP AllReduce 与 mHC 重叠**　`🚧`　`@zzy-6666`

**🚧 [#25096](https://github.com/vllm-project/vllm-ascend/pull/25096) MoE：DeepSeek-V4.1 与 GLM 常驻专家池化（resident expert pooling）**　`🚧`　`@pb19834141522-a11y`

**🚧 [#25087](https://github.com/vllm-project/vllm-ascend/pull/25087) A3 上 DeepSeek V4.1 INT8 MLA KV cache**　`🚧`　`@elvisqy`

#### 其余新提出

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25089](https://github.com/vllm-project/vllm-ascend/pull/25089) | @QwertyJack | [Backport v0.34.0] A2 上 DeepSeek V4.1 Flash prefill 优化 |
| [#25058](https://github.com/vllm-project/vllm-ascend/pull/25058) | @MAyang38 | attention：Prolog V3 准备前解包 native MLA 权重 |
| 🚧 [#25052](https://github.com/vllm-project/vllm-ascend/pull/25052) | @mazifan0120 | [KV Pool] GLM DSA prefill buffers 复用 Mooncake Store |
| [#25116](https://github.com/vllm-project/vllm-ascend/pull/25116) | @eeeeeio | [Recipe] ascend_910c W8A8 MTP overlay for DeepSeek-V3.2 |
| [#25040](https://github.com/vllm-project/vllm-ascend/pull/25040) / [#25133](https://github.com/vllm-project/vllm-ascend/pull/25133) | @xiaogan1998-dafeiyu | CI：DeepSeek_V4_Flash K5 DSpark A5 nightly（新增与时序调整） |
| 🚧 [#25122](https://github.com/vllm-project/vllm-ascend/pull/25122) | @xujiaz2000 | [CI] A5 DeepSeek V4.1 PCP2/PP2 精度门禁 |
| [#25203](https://github.com/vllm-project/vllm-ascend/pull/25203) / [#25197](https://github.com/vllm-project/vllm-ascend/pull/25197) | 两人 | [Recipe] 选择 910B 时落地 DeepSeek A2 default variants（两份重复 PR，注意收敛） |

### B1 · 公共模块 · 已合入（精选）

#### 投机解码 / KV 传输 / 缓存

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#21738](https://github.com/vllm-project/vllm-ascend/pull/21738) | @dianWang325 | DSpine 投机解码支持 Ascend MRV2 |
| [#24987](https://github.com/vllm-project/vllm-ascend/pull/24987) | @cocobronie2333-dot | layerwise KV saves 重叠执行、buffer 复用时再等待 |
| [#24984](https://github.com/vllm-project/vllm-ascend/pull/24984) | @luoxiaolin712 | 回收 KV blocks 的 C8 V-scale 向量化 refill |
| [#24963](https://github.com/vllm-project/vllm-ascend/pull/24963) / [#24624](https://github.com/vllm-project/vllm-ascend/pull/24624) | @zhouyunfeier | QSFA：单调用内复用反量化 KV |
| [#24299](https://github.com/vllm-project/vllm-ascend/pull/24299) | @Eric-dot | HiSparse：Host/Indexer buffer 直接注册 Mooncake MemFabric |
| [#24894](https://github.com/vllm-project/vllm-ascend/pull/24894) / [#25069](https://github.com/vllm-project/vllm-ascend/pull/25069) | @Yuli-yx | AscendStore lookup 禁用时允许 divergent Decode hits |
| [#24578](https://github.com/vllm-project/vllm-ascend/pull/24578) | @MarinaMiao | Mooncake hybrid KV page mapping 修复 |

#### 平台 / 引擎

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#24642](https://github.com/vllm-project/vllm-ascend/pull/24642) | @huapingzhang | 保留用户 compilation_config.custom_ops |
| [#23492](https://github.com/vllm-project/vllm-ascend/pull/23492) | @Gokouneko | MRV2 prepare_inputs 的 seq-lens CPU mirror 向量化 |
| [#21725](https://github.com/vllm-project/vllm-ascend/pull/21725) | @zss-hp | AscendStore metadata 解耦重构 |
| [#24868](https://github.com/vllm-project/vllm-ascend/pull/24868) | @Angazenn | 310P：移除 standalone bind_kv_cache patch helper |
| [#24073](https://github.com/vllm-project/vllm-ascend/pull/24073) | @floatlibai | Sleep Mode：CaMem 精确尺寸 pinned CPU 备份 |
| [#24931](https://github.com/vllm-project/vllm-ascend/pull/24931) | @xiayingqing | operator-counted MoE 路径保持 idle-DP dispatch 计数 |
| [#24361](https://github.com/vllm-project/vllm-ascend/pull/24361) | @pcb1990 | W8A8/W4A8 shared-expert SwiGLU 融合在非对齐 TP 宽度上加防护 |
| [#22900](https://github.com/vllm-project/vllm-ascend/pull/22900) + [#25167](https://github.com/vllm-project/vllm-ascend/pull/25167) | 两人 | FIA decode 冗余 attn mask 跳过的 backport 与回退（一进一出） |

### B2 · 公共模块 · 新提出（精选）

#### KV Pool / MemCache / Mooncake（本期最密集方向）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25043](https://github.com/vllm-project/vllm-ascend/pull/25043) | @Au21ke-1 | batch 内共享前缀 DRAM 读取用 NPU D2D 广播去重 |
| [#25037](https://github.com/vllm-project/vllm-ascend/pull/25037) | @Au21ke-1 | 消除 block-key layerwise AscendStore 的重复 PUT 与冗余 per-layer load gates |
| [#25041](https://github.com/vllm-project/vllm-ascend/pull/25041) | @Au21ke-1 | layerwise CPU 控制面开销削减 + worker GC heap 冻结 |
| 🚧 [#25094](https://github.com/vllm-project/vllm-ascend/pull/25094) | @iKeybot-code | Memcache/Mooncake layerwise 支持部分前缀命中 |
| [#25035](https://github.com/vllm-project/vllm-ascend/pull/25035) | @weijinqian0 | layerwise Memcache loads 在 NPU 上等待 |
| [#25029](https://github.com/vllm-project/vllm-ascend/pull/25029) | @konfan12345678 | Mooncake layerwise block IDs 转换前先切片 |
| [#25212](https://github.com/vllm-project/vllm-ascend/pull/25212) | @zhachuanchuan02-jpg | KVPool：统一 layerwise 支持矩阵、严格 prefetch 解析、非 GVA prefetch 默认 |
| [#25208](https://github.com/vllm-project/vllm-ascend/pull/25208) | @zhachuanchuan02-jpg | HBM 前缀 hash 从 ZMQ lookup payload 裁剪 |
| [#25185](https://github.com/vllm-project/vllm-ascend/pull/25185) | @Carrilog | MooncakePullConnector 实现 has_pending_block_frees |
| [#25169](https://github.com/vllm-project/vllm-ascend/pull/25169) | @Dwight2458 | AscendStore async load 忽略未选中的 MultiConnector 请求 |
| [#25155](https://github.com/vllm-project/vllm-ascend/pull/25155) | @wangyuqi0429 | AscendStore metadata 拆分 + backend capabilities 定义（重构） |
| 🚧 [#25218](https://github.com/vllm-project/vllm-ascend/pull/25218) | @sadlavaarsc | 确定性 compact MemCache keys |
| 🚧 [#25205](https://github.com/vllm-project/vllm-ascend/pull/25205) | @Lethobenthos20 | 非均匀 PP 分区的物理缓存 ownership |
| [#25193](https://github.com/vllm-project/vllm-ascend/pull/25193) / [#25187](https://github.com/vllm-project/vllm-ascend/pull/25187) | 两人 | HiSparse：Decode 保留被动 MemCache 容量（同题 PR，注意收敛） |

#### PCP / DCP（上下文并行，重点关注）

**PCP device tiling 一口气铺开四条注意力路径**（@drslark）：[#25127](https://github.com/vllm-project/vllm-ascend/pull/25127) FA3 GQA、[#25128](https://github.com/vllm-project/vllm-ascend/pull/25128) A5 CANN FlashAttn、🚧 [#25129](https://github.com/vllm-project/vllm-ascend/pull/25129) A3 split-Q MLA、🚧 [#25130](https://github.com/vllm-project/vllm-ascend/pull/25130) A5 FlashMLA。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25125](https://github.com/vllm-project/vllm-ascend/pull/25125) | @li1how | PCP indexer gathers 与 query projection 重叠 |
| [#25165](https://github.com/vllm-project/vllm-ascend/pull/25165) / [#25164](https://github.com/vllm-project/vllm-ascend/pull/25164) / [#25140](https://github.com/vllm-project/vllm-ascend/pull/25140) | @mateng8364 | A2/A3 DCP decode LSE Combine / Pack / owner-prefix merge 提速 |
| [#25104](https://github.com/vllm-project/vllm-ascend/pull/25104) | @Sunny66888 | DCP：单 token prefill 走 decode attention |
| [#25024](https://github.com/vllm-project/vllm-ascend/pull/25024) | @li1how | KV connectors 使用原生 DCP group（重构） |

#### MoE / 量化

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25114](https://github.com/vllm-project/vllm-ascend/pull/25114) | @aKiii017 | EPLB：LPLB——路由时对重复专家做负载均衡 |
| 🚧 [#25093](https://github.com/vllm-project/vllm-ascend/pull/25093) | @danziheng1024 | 实验性 W4A4 MegaMoE backend |
| [#25124](https://github.com/vllm-project/vllm-ascend/pull/25124) | @U1stRsouland | A5 FP8 MegaMoe 专家权重按 FRACTAL_NZ 加载 |
| [#25090](https://github.com/vllm-project/vllm-ascend/pull/25090) | @QwertyJack | A2 bounded eager-prefill MoE NPU graphs |
| 🚧 [#25219](https://github.com/vllm-project/vllm-ascend/pull/25219) | @diaochengxi | W8A8 decode 激活+量化融合 |
| 🚧 [#25217](https://github.com/vllm-project/vllm-ascend/pull/25217) | @diaochengxi | packed compressed-tensors W8A16 |
| [#25171](https://github.com/vllm-project/vllm-ascend/pull/25171) | @danziheng1024 | PCP 下 MXFP8 O-projection 权重保持 ND 布局 |

#### Attention / 平台 / 代理 / 发布工程

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25180](https://github.com/vllm-project/vllm-ascend/pull/25180) | @turkmenbeyza | decode graphs 中滑窗层固定 KV 长度 |
| [#25174](https://github.com/vllm-project/vllm-ascend/pull/25174) | @turkmenbeyza | PagedAttention 512 维层在 HND KV 布局下保持 token-major |
| [#25162](https://github.com/vllm-project/vllm-ascend/pull/25162) | @zhenwenqi2024 | V2 attn_utils 对齐上游 + 统一 KV cache 视图（重构） |
| [#25109](https://github.com/vllm-project/vllm-ascend/pull/25109) | @recky-c | SFA 量化 cache packing 收敛到 AscendSFABackend.customize_spec（重构） |
| [#25108](https://github.com/vllm-project/vllm-ascend/pull/25108) | @alex7092 | 观测框架上报 preemption 结果 |
| [#25100](https://github.com/vllm-project/vllm-ascend/pull/25100) | @floatlibai | Sleep Mode pool lifecycle 对齐 torch_npu 2.13 |
| [#25039](https://github.com/vllm-project/vllm-ascend/pull/25039) | @UnifiedCacheManager | UCM 集成 vLLM Ascend 运行时镜像 + KV cache CI 覆盖 |
| [#25036](https://github.com/vllm-project/vllm-ascend/pull/25036) / [#25034](https://github.com/vllm-project/vllm-ascend/pull/25034) | @xieyuantao7 | proxy：prefill 负载按真实 prompt tokens 评分 / 空闲后端轮换而非固定首端点 |
| [#25220](https://github.com/vllm-project/vllm-ascend/pull/25220) | @QwertyJack | A5 预构建 deep-build wheels + JIT cache |
| [#25216](https://github.com/vllm-project/vllm-ascend/pull/25216) / [#25072](https://github.com/vllm-project/vllm-ascend/pull/25072) | @submitter-dev 等 | Main2Main：适配 vLLM main（05574f85 / 025fef08） |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#25207](https://github.com/vllm-project/vllm-ascend/pull/25207) / 🚧 [#25204](https://github.com/vllm-project/vllm-ascend/pull/25204) | Kimi | 融合 decode 算子合并 / A5 集成 FlashInfer Ascend 算子（draft） |
| [#25077](https://github.com/vllm-project/vllm-ascend/pull/25077) / 🚧 [#25170](https://github.com/vllm-project/vllm-ascend/pull/25170) | Kimi | latent MoE stages 重叠 / KDA Conv1d 融合移植 A3 |
| [#25064](https://github.com/vllm-project/vllm-ascend/pull/25064) / [#24834](https://github.com/vllm-project/vllm-ascend/pull/24834) | Kimi ✅ | KDA+shared-expert token padding 融合（A3 backport）/ KDA 输出 pad_rows 后再 SP reduce-scatter |
| [#24916](https://github.com/vllm-project/vllm-ascend/pull/24916) | Kimi ✅ | Kimi-K3 reasoning 抽取与 token 计数 backport（v0.30.0） |
| [#25183](https://github.com/vllm-project/vllm-ascend/pull/25183) / [#25175](https://github.com/vllm-project/vllm-ascend/pull/25175) | Qwen4Exp | GDN metadata reuse 恢复 / AscendC ChunkGDN prefill（A3） |
| [#25214](https://github.com/vllm-project/vllm-ascend/pull/25214) | Qwen4Exp | Qwen3.8-27B FIA + MTP E2E 覆盖 |
| [#25161](https://github.com/vllm-project/vllm-ascend/pull/25161) / [#25160](https://github.com/vllm-project/vllm-ascend/pull/25160) | Qwen4Exp | RecoverSSM 绑定与同步恢复图 / TileLang GDN RecoverSSM 算子（A5） |
| [#25152](https://github.com/vllm-project/vllm-ascend/pull/25152) / [#25046](https://github.com/vllm-project/vllm-ascend/pull/25046) / [#25028](https://github.com/vllm-project/vllm-ascend/pull/25028) | Qwen4Exp | QSA cache/GBSA/rotary 优化 / QSA HND KV 布局端到端 / QSA indexer metadata 融合 |
| [#25142](https://github.com/vllm-project/vllm-ascend/pull/25142) / [#22567](https://github.com/vllm-project/vllm-ascend/pull/22567) ✅ | Qwen | Qwen3 Q/K RMSNorm+RoPE 显式融合 / norm+quant 编译融合显式化 |
| [#25119](https://github.com/vllm-project/vllm-ascend/pull/25119) / [#25118](https://github.com/vllm-project/vllm-ascend/pull/25118) / [#25113](https://github.com/vllm-project/vllm-ascend/pull/25113) / [#25112](https://github.com/vllm-project/vllm-ascend/pull/25112) / [#25111](https://github.com/vllm-project/vllm-ascend/pull/25111) | 算子防护 | @qhy991 连投 rms_norm_dynamic_quant、add_rms_norm_bias、swiglu_quant、split_qkv_rmsnorm_rope 零行/溢出/mask 防护修复 |
| [#25150](https://github.com/vllm-project/vllm-ascend/pull/25150) | 修复 | A3 跨机 MRV2 PP 采样广播走 AI CPU |
| [#24914](https://github.com/vllm-project/vllm-ascend/pull/24914) ✅ | 修复 | Engram 辅助流 Breakable PIECEWISE 修复 |
| [#25117](https://github.com/vllm-project/vllm-ascend/pull/25117) / [#25144](https://github.com/vllm-project/vllm-ascend/pull/25144) | 修复 | idle DP dummy batch 上限 / V2 warmup 后清理 masked draft SWA KV pages |
| [#25085](https://github.com/vllm-project/vllm-ascend/pull/25085) | 修复 | Mooncake hybrid KV receive 失败上报 scheduler |
| [#24402](https://github.com/vllm-project/vllm-ascend/pull/24402) | 修复 ✅ | ThreadedWatchDog dump_stack patch（v0.34.0） |
| [#25166](https://github.com/vllm-project/vllm-ascend/pull/25166) / [#25156](https://github.com/vllm-project/vllm-ascend/pull/25156) / [#25051](https://github.com/vllm-project/vllm-ascend/pull/25051) | LoRA | 图捕获避免索引展开 / A5 用 PyTorch LoRA backend / projection layouts 修复 |
| [#23331](https://github.com/vllm-project/vllm-ascend/pull/23331) / [#23881](https://github.com/vllm-project/vllm-ascend/pull/23881) | LoRA ✅ | LoRA/ops 循环导入 / 310P 恢复 AscendC LoRA kernels |
| [#24529](https://github.com/vllm-project/vllm-ascend/pull/24529) ✅ | 同步 | Main2Main 1204 |
| [#25019](https://github.com/vllm-project/vllm-ascend/pull/25019) / [#24998](https://github.com/vllm-project/vllm-ascend/pull/24998) ✅ | 依赖 | MemFabric/MemCache hybrid 1.5.0.dev20261207 / mindie-motor-coord 3.3.0.dev20261207 |
| [#25049](https://github.com/vllm-project/vllm-ascend/pull/25049) / [#25102](https://github.com/vllm-project/vllm-ascend/pull/25102) ✅ | 发布 | v0.30.0.post2 发布准备与 release notes 同步 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
