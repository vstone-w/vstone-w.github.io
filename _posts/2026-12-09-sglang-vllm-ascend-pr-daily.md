---
title: "sglang & vllm-ascend PR 日报 2026-12-09"
description: "窗口 12-08 08:00 → 12-09 08:00 (+0800)：新提出 510 条、合入 162 条，其中 DeepSeek 相关 61 条"
date: 2026-12-09 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-08 08:00 → 2026-12-09 08:00（UTC+8）**
> 新提出 PR **510** 条（sglang 320 / vllm-ascend 190），合入 PR **162** 条（sglang 89 / vllm-ascend 73）。
> 其中 **DeepSeek 相关 61 条**（新提出 37 / 合入 24）。数据来自 GitHub API 实时抓取；🆕=新提出，✅=已合入，🚧=草稿（draft）。

#### 当日焦点

- sglang：DeepSeek-V4.1 生态大爆发——SM80（A100/A800）索引器与 mHC 内核融合合入，AMD gfx950 上 DSA/MLA 内核链持续提速，多个 DSpark/MTP 相关新 PR 排队；公共侧 HiCache/Mooncake direct linker 与 Weight Cache VMM 热交换系列值得跟踪。
- vllm-ascend：DeepSeek V4.1 Flash 成为主战场（prefill 重叠、INT8 MLA KV cache、MegaMHC），PCP（Prefill Context Parallel）一口气向 FA3 GQA / CANN FlashAttn / split-Q MLA / FlashMLA 四条注意力路径铺开，KV Pool/MemCache layerwise 是最密集的公共方向。

## sgl-project/sglang

### A. DeepSeek 相关

#### 已合入（15）

#### 内核与性能（NVIDIA）：

- ✅ [#54322](https://github.com/sgl-project/sglang/pull/54322) **[SM80] deepseek_v4：索引器 head scores 融合为单 kernel**——SM80 没有 DeepGEMM prefill 路径，原先每个 prefill chunk 读写约 1 GiB 中间张量并多次 launch，现消除中间物（@syang-genai）
- ✅ [#54279](https://github.com/sgl-project/sglang/pull/54279) **[SM80] deepseek_v4：decode 侧 mHC post + combine + RMSNorm 三次 launch 融合为一次**（原先该融合仅限 Blackwell）（@syang-genai）
- ✅ [#54069](https://github.com/sgl-project/sglang/pull/54069) **[B200] moe：DeepSeek-V3/R1 与 Qwen3-MoE 的 Triton 3.8.0 TMA FP8 block-quant MoE 配置**——不动权重布局、不加显存（@jiayaozhang）
- ✅ [#56022](https://github.com/sgl-project/sglang/pull/56022) moe：DeepSeekV3 路由在 FlashInfer TRT-LLM FP8 per-tensor 路径保留 **FP32 router logits**，避免 BF16 cast 导致相近分数专家选择漂移（@leejnau）

#### KV 共享 / MTP：

- ✅ [#54621](https://github.com/sgl-project/sglang/pull/54621) mem_cache：混合 linker assembler 支持 **MTP draft pools** 与 state-slot admission 预算——Supernode L1 KV Sharing 大型拆分系列的一环，落地打包 MTP draft KV / Mamba / DSA indexer 装配（@hzh0425）
- ✅ [#50272](https://github.com/sgl-project/sglang/pull/50272) DSV4：prefill-graph DP vote 统计折叠 encoder-SWA replay rows（@zijiexia）

#### AMD / gfx950 DSA·MLA 系列（8 条合入）：

- ✅ [#55520](https://github.com/sgl-project/sglang/pull/55520) dsa：Triton 3.9 上 DCP 稀疏 MLA decode 改两级 pipeline，绕过 gfx950 链式 MFMA 编译器 bug（@yctseng0211）
- ✅ [#53054](https://github.com/sgl-project/sglang/pull/53054) attention：DSpark（MLA+TP）CUDA-graph verify 的 custom_mask None 防护（@tnguyeng）
- ✅ [#50099](https://github.com/sgl-project/sglang/pull/50099) deterministic：gfx950 以固定 KV split 数启用 **AITER MLA decode**，确定性模式不再落到最慢的 Triton MLA（@aarnetalman）
- ✅ [#53023](https://github.com/sgl-project/sglang/pull/53023) dsv41：prefill 小 kernel 提速——SwiGLU MXFP8、indexer top-k、MXFP8 量化（@kkHuang-amd）
- ✅ [#52770](https://github.com/sgl-project/sglang/pull/52770) dsv41：scheduler 侧 engram row HIP staging（@kkHuang-amd）
- ✅ [#51268](https://github.com/sgl-project/sglang/pull/51268) dsv41：aiter opus 稀疏注意力适配 V41_NEW KV 布局（4/5）（@kkHuang-amd）
- ✅ [#51267](https://github.com/sgl-project/sglang/pull/51267) dsv41：gfx950 mHC 边界合并为单次 FlyDSL mega-mHC launch（3/5）（@kkHuang-amd）
- ✅ [#49563](https://github.com/sgl-project/sglang/pull/49563) dsv4：HIP decoder tail graphs + 任意上下文可打断 prefill graph（@kkHuang-amd）

文档：✅ [#56062](https://github.com/sgl-project/sglang/pull/56062) 为 DeepSeek-V4.1-Flash-1017（原生 FP4）补上 Vera Rubin（4× VR200 单节点）部署配方（@June24-Wu）

#### 新提出（25）

#### 亮点特性：

- 🆕 [#56372](https://github.com/sgl-project/sglang/pull/56372) **[H200] deepseek-v4.1：开箱即用的 SM90 DSpark 服务** + session-sticky DP 路由 + mHC/ConfidenceHead 融合（@jxz-xx）
- 🚧 [#56437](https://github.com/sgl-project/sglang/pull/56437) deepseek-v4.1：在支持的平台上**默认开启 encoder SWA bounded replay**（@Oasis-Git）
- 🆕 [#56180](https://github.com/sgl-project/sglang/pull/56180) deepseek-v4.1：Torch prefill indexer 峰值内存优化（@phphlio1）
- 🆕 [#56413](https://github.com/sgl-project/sglang/pull/56413) deepseek-v4.1：为 torch.compile 绑定 mHC Sinkhorn 残差（@phphlio1）
- 🆕 [#56388](https://github.com/sgl-project/sglang/pull/56388) [AMD] deepseek-v4.1：attention DP 下按 live rows 构建 HIP prefill graph replay metadata（@amd-pedghazi）
- 🚧 [#56391](https://github.com/sgl-project/sglang/pull/56391) [AMD] deepseek-v4.1：HIP decoder tail 采用 Mega-mHC 的 seam 选择（@amd-pedghazi）

#### DSA / MLA 内核与正确性：

- 🆕 [#56450](https://github.com/sgl-project/sglang/pull/56450) dsa：prefill lite top-k 只在本 rank 的 ShardQ rows 上打分（@kpham-sgl）
- 🆕 [#56446](https://github.com/sgl-project/sglang/pull/56446) [AMD] dsa/mla：gfx950 dsa_pre/merged MLA front、fused index-K/KV store、64-bit 稀疏 MLA、KDA replay 折叠与 HIP RoPE（@kevin-mii）
- 🆕 [#56443](https://github.com/sgl-project/sglang/pull/56443) [AMD] dsa：gfx950 prefill indexer top-k 免 logits 矩阵（@kevin-mii）
- 🆕 [#56114](https://github.com/sgl-project/sglang/pull/56114) dsa：decode metadata Triton grid 按页步进 striding（@Ronnie-Rui）
- 🚧 [#56192](https://github.com/sgl-project/sglang/pull/56192) [AMD] dsa：fp8_ds_mla 的 KV store 与 indexer front launch 融合（@kevin-mii）
- 🚧 [#56187](https://github.com/sgl-project/sglang/pull/56187) [AMD] dsa：gfx950 opt-in 单 tile 稀疏 MLA prefill（@yuychang）
- 🚧 [#56411](https://github.com/sgl-project/sglang/pull/56411) [AMD] dsa：原生 MXFP4 latent KV 写入融合进 DSA verify front（@matthewygf）
- 🆕 [#56440](https://github.com/sgl-project/sglang/pull/56440) attention：SM100/SM110 之外的 MLA 模型启动即拒绝 fa4 decode，提前失败（@Johnsonms）
- 🆕 [#56280](https://github.com/sgl-project/sglang/pull/56280) hicache：区分 raw 与 scaled FP8 MLA keys（缓存正确性）（@YaoleWu）
- 🚧 [#56327](https://github.com/sgl-project/sglang/pull/56327) attention：DSA indexer 不再经过 Q-LoRA（@YeBug）
- 🆕 [#56423](https://github.com/sgl-project/sglang/pull/56423) dsa：out-of-tree 平台跳过 in-tree CUDA/ROCm kernel 规则（@hmalgewatta）

#### DSA 生态外溢（GLM 也用 DSA）：

- 🆕 [#56204](https://github.com/sgl-project/sglang/pull/56204) glm-5.3-flash：TRT-LLM MHA draft 下保持 DSA page size（@phphlio1）
- 🚧 [#56259](https://github.com/sgl-project/sglang/pull/56259) / 🚧 [#56257](https://github.com/sgl-project/sglang/pull/56257) [AMD] GLM-5.3-Flash：DSA k-pool split top-k（长上下文 MTP target verify）/ target-verify 稀疏注意力单次 launch 打包（@chushic）

#### 其他：

- 🆕 [#56422](https://github.com/sgl-project/sglang/pull/56422) deepseek_vl2：identity projector 初始化 self.layers（修复）（@aditya3799）
- 🚧 [#56176](https://github.com/sgl-project/sglang/pull/56176) deepseek_ocr：SAM global-block relative-position attention 融合（@ychu824）
- 🆕 [#56357](https://github.com/sgl-project/sglang/pull/56357) engram fetch overlap 支持（@jamesjxliu）
- 🆕 [#56203](https://github.com/sgl-project/sglang/pull/56203) deepseek-v4.1：DP graph vote 覆盖 per-request SWA replay（测试补齐）（@phphlio1）
- 🆕 [#56186](https://github.com/sgl-project/sglang/pull/56186) cookbook：DeepSeek V4.1 PD decode 命令移除 HiCache（@phphlio1）

### B. 公共模块重构 / 特性

#### 已合入（精选）

#### 调度与会话：

- ✅ [#53218](https://github.com/sgl-project/sglang/pull/53218) scheduler：min-free-slots 阈值与 admission cap 对齐（@thanhhao98）
- ✅ [#51644](https://github.com/sgl-project/sglang/pull/51644) scheduler：bounded-LPM gate prefix 比转向量化（@lkhun9311）
- ✅ [#56245](https://github.com/sgl-project/sglang/pull/56245) session：spec decoding 下从 tracked state 恢复流式 turn（@hnyls2002）

#### KV 缓存 / HiCache / 内存池：

- ✅ [#56368](https://github.com/sgl-project/sglang/pull/56368) mem_cache：reservation 阶段按原始 prompt 长度给 window bound 定价（@ch-wan）
- ✅ [#56009](https://github.com/sgl-project/sglang/pull/56009) mem_cache：decode window rows 以 retirement 保留量为界（@ch-wan）
- ✅ [#45488](https://github.com/sgl-project/sglang/pull/45488) kvcache：FP8 prefix-valid commit 融合 kernel 限 SM89+（@Andy365-365）
- ✅ [#48600](https://github.com/sgl-project/sglang/pull/48600) [Intel] HiCache：XPU 统一内存 HiCache 支持（@kpjeeja）
- ✅ [#55384](https://github.com/sgl-project/sglang/pull/55384) kv-shard：请求释放时传递 row 的 rotation base（@Shunkangz）

#### Attention backend：

- ✅ [#56160](https://github.com/sgl-project/sglang/pull/56160) / [#56157](https://github.com/sgl-project/sglang/pull/56157) / [#56015](https://github.com/sgl-project/sglang/pull/56015) linear-attn：FlashInfer KDA verify kernel 连续 q/k/v、fused-accept scratch 按 request row 键控、padded verify 条目隔离——KDA 路径三连修（@ch-wan）
- ✅ [#55443](https://github.com/sgl-project/sglang/pull/55443) [NVIDIA] qsa：SM90 稀疏 decode 走 FA3 paged attention（直接复用 KV pool）（@huaiyu-jiang）
- ✅ [#55377](https://github.com/sgl-project/sglang/pull/55377) [NVIDIA] qsa：SM120 稀疏 GQA prefill（@yz-wqf）

#### 投机解码：

- ✅ [#55374](https://github.com/sgl-project/sglang/pull/55374) dflash：DFlash2 draft 候选限制在 --speculative-token-map（@yz-wqf）
- ✅ [#53205](https://github.com/sgl-project/sglang/pull/53205) nemotron_h：FlashInfer 上 Mamba2 层 ReplaySSM spec verify（@Qiaolin-Yu）
- ✅ [#42688](https://github.com/sgl-project/sglang/pull/42688) GDN：checkpoint 运算前屏蔽未使用的 ReplaySSM history（@aurickq）

#### 并行 / 通信 / PD 分离：

- ✅ [#55669](https://github.com/sgl-project/sglang/pull/55669) custom-all-reduce：重调 SM90（H200）CARv2 表并启用 2shot_push（@zcnrex）
- ✅ [#55237](https://github.com/sgl-project/sglang/pull/55237) disaggregation：prefill bootstrap 路由使用 dispatch DP rank（@dlal-sgl）

#### 权重 / checkpoint：

- ✅ [#45769](https://github.com/sgl-project/sglang/pull/45769) checkpoint：prepare/status/restore 路由管理 checkpoint 生命周期（@galletas1712）
- ✅ [#53081](https://github.com/sgl-project/sglang/pull/53081) WeightCache：权重快照协议、schema 与配置定义（标签 deepseek/npu）（@Shunkangz）
- ✅ [#52696](https://github.com/sgl-project/sglang/pull/52696) deterministic：SM107 上 MXFP8 dense 路径 batch-invariant（FlashInfer batch-invariant quantizer/GEMM）（@bkryu）

#### 量化 / kernel：

- ✅ [#55373](https://github.com/sgl-project/sglang/pull/55373) [NVIDIA] moe：SM120 NVFP4 Marlin MoE 融合（2..8 token verify）（@yz-wqf）
- ✅ [#55372](https://github.com/sgl-project/sglang/pull/55372) [NVIDIA] gemm：SM120 低 M 投影 PDL BF16 GEMV（@yz-wqf）

#### 重构 / 其他：

- ✅ [#56117](https://github.com/sgl-project/sglang/pull/56117) gdn：use_state_pool 拆为 per-use 条件（@hnyls2002）
- ✅ [#56126](https://github.com/sgl-project/sglang/pull/56126) kernel_plugins：Kimi K3.1 DFlash runtime binding 补 round 方法（@Oasis-Git）
- ✅ [#55386](https://github.com/sgl-project/sglang/pull/55386) processor：无 tool parser 的 forced tool calls 降级为 JSON-schema 约束（@0x412e42）
- ✅ [#51065](https://github.com/sgl-project/sglang/pull/51065) ple：PLE host 表改用透明大页（@YAMY1234）
- ✅ [#54346](https://github.com/sgl-project/sglang/pull/54346) beam-search：去掉 trie 的更快 beam search（@lauthu）

#### 新提出（精选）

#### 服务端可用性：

- 🆕 [#56188](https://github.com/sgl-project/sglang/pull/56188) srt：**优雅 sleep mode**——in-flight 排空 + HTTP 503 准入门控（@yafeiaa）
- 🚧 [#56147](https://github.com/sgl-project/sglang/pull/56147) entrypoints：/metrics 移出事件循环（@zijiexia）

#### Weight Cache / 权重热交换系列（draft，成体系，值得跟踪）：

- 🚧 [#56386](https://github.com/sgl-project/sglang/pull/56386) 跨 stage world-atomic VMM 热交换 + Sleep/Wake + PP>1 serving 锁（@zanes-ops）
- 🚧 [#56367](https://github.com/sgl-project/sglang/pull/56367) DP-attention 本地控制广播下的 VMM hot-swap、Sleep/Wake、动态 EPLB（@zanes-ops）
- 🚧 [#56340](https://github.com/sgl-project/sglang/pull/56340) VMM zero-copy RL ingest + verl/Slime RL 客户端（@zanes-ops）
- 🚧 [#56228](https://github.com/sgl-project/sglang/pull/56228) CuTe-DSL/DCP q_rep 原位刷新 + changed-only 标量 ops 热交换（@zanes-ops）
- 🆕 [#56458](https://github.com/sgl-project/sglang/pull/56458) weight-sync：/pull_weights 指向不同 stream 时重置 host-local checkpoint（@yueming-yuan）

#### PD 分离 / Mooncake / HiCache：

- 🆕 [#56237](https://github.com/sgl-project/sglang/pull/56237) dwdp：支持 --pp-size > 1 与 dense-only PP stage（@shangrilar）
- 🆕 [#56271](https://github.com/sgl-project/sglang/pull/56271) disaggregation：prefill 完成后重新选择 decode DP rank（@zijiexia）
- 🆕 [#56244](https://github.com/sgl-project/sglang/pull/56244) dspark：PD decode server 的 draft KV 用 per-request tail ring（@zijiexia）
- 🆕 [#56269](https://github.com/sgl-project/sglang/pull/56269) / [#56268](https://github.com/sgl-project/sglang/pull/56268) / [#56242](https://github.com/sgl-project/sglang/pull/56242) mooncake direct linker：draft KV 只存 prompt 末窗口、页打包选项、request-owned loads（@zijiexia）
- 🚧 [#56298](https://github.com/sgl-project/sglang/pull/56298) scheduler：HiCache opt-in 分离 prefill 准入（@jimmy-yilong-li）
- 🆕 [#56252](https://github.com/sgl-project/sglang/pull/56252) hicache：page-unified direct-linker 的 GPU 页 staging（@Shunkangz）

#### 投机解码：

- 🆕 [#56294](https://github.com/sgl-project/sglang/pull/56294) speculative：**分布感知自适应切换策略**（opt-in）（@baichui2）
- 🆕 [#56290](https://github.com/sgl-project/sglang/pull/56290) dspark：从 ragged verify CUDA graphs 自动生成 SPS cost table（@xuhuan51）
- 🆕 [#56177](https://github.com/sgl-project/sglang/pull/56177) speculative：支持 LAFA drafts（@Arnav0400）
- 🆕 [#56155](https://github.com/sgl-project/sglang/pull/56155) speculative：split hidden states 穿越 DP padding（@Merle-Zhang）
- 🆕 [#56129](https://github.com/sgl-project/sglang/pull/56129) / [#56130](https://github.com/sgl-project/sglang/pull/56130) speculative：EAGLE tree build/greedy verify 与 target-only verify sampling 的平台 kernel（@Merle-Zhang）
- 🆕 [#56441](https://github.com/sgl-project/sglang/pull/56441) dflash：在线 NVFP4 Marlin / FP8 draft lm_head 量化（@Kh4L）
- 🆕 [#56417](https://github.com/sgl-project/sglang/pull/56417) sampling：投机验证采样支持 watermark（@neilkg）

#### QSA / attention backend 新系列：

- 🆕 [#56398](https://github.com/sgl-project/sglang/pull/56398) qsa：HiSparseGlobalLRUBuffer 接入 QwenSparseAttnBackend 与 QSATokenToKVPool（@Kh4L）
- 🆕 [#56305](https://github.com/sgl-project/sglang/pull/56305) qsa：Ada（SM89）Triton QSA MQA prefill/decode kernels（@Lidarker）
- 🆕 [#56426](https://github.com/sgl-project/sglang/pull/56426) [NVIDIA] attention：SM120 tile-union BF16 稀疏 GQA prefill（QSA）（@Kwizii）
- 🆕 [#56286](https://github.com/sgl-project/sglang/pull/56286) attention：pre-Hopper QSA decode 路由到 Triton（@Woody-Hu）

#### 调度 / 内存：

- 🆕 [#56407](https://github.com/sgl-project/sglang/pull/56407) scheduler：retract 暂停时驱逐未锁定的 RadixCache KV（@zhixingchen0629）
- 🆕 [#56430](https://github.com/sgl-project/sglang/pull/56430) scheduler：全缓存 block-bidirectional prefill 免 forward 完成（@dini-decagon）
- 🆕 [#56213](https://github.com/sgl-project/sglang/pull/56213) mem_cache：KV cache 尺寸计算前预留 req_to_token pool 内存（@AgainstEntropy）
- 🆕 [#56254](https://github.com/sgl-project/sglang/pull/56254) / [#56253](https://github.com/sgl-project/sglang/pull/56253) mem_cache：host-backed node 的 GPU-only SWA rows 备份 / leaf host KV 在备份期间保持（@Jialin）
- 🆕 [#56258](https://github.com/sgl-project/sglang/pull/56258) mem_cache：Mamba state cache reservation 计入 KV budget hint（@xuhuan51）
- 🆕 [#56424](https://github.com/sgl-project/sglang/pull/56424) mem_cache：Mamba state 保持在下一 turn 恢复点（配套 #56425 模板探测）（@QasimKhan5x）
- 🆕 session 稳定性系列（@hnyls2002）：[#56449](https://github.com/sgl-project/sglang/pull/56449) 空闲流式会话回收、[#56442](https://github.com/sgl-project/sglang/pull/56442) spec turn 未写 bonus-token KV 隔离、[#56427](https://github.com/sgl-project/sglang/pull/56427) 跨 LoRA/缓存盐读取防护、[#56353](https://github.com/sgl-project/sglang/pull/56353) retract 流式 turn 保活、[#56351](https://github.com/sgl-project/sglang/pull/56351) 缓存节点查询应答

#### CUDA graph / autotune / 量化 / 加载：

- 🆕 [#56316](https://github.com/sgl-project/sglang/pull/56316) cuda_graph：初始化时预捕获 MetadataGlueGraph 并预上传完整 CUDA graphs（@weireweire）
- 🆕 [#56309](https://github.com/sgl-project/sglang/pull/56309) cuda-graph：<20 GiB 显存 GPU 的 decode graph 上限默认提到 64（@Sal1y4）
- 🆕 [#56438](https://github.com/sgl-project/sglang/pull/56438) / [#56376](https://github.com/sgl-project/sglang/pull/56376) flashinfer-autotune：per-rank managed v2 stores（pipeline stages / 跨节点）（@leejnau）
- 🆕 [#56390](https://github.com/sgl-project/sglang/pull/56390) quantization：AutoRound GPTQ opt-in 在线 FP8（@Shadowell）
- 🆕 [#56359](https://github.com/sgl-project/sglang/pull/56359) quantization：ModelOpt FP8 MoE W13 调整为 [Up, Gate] 适配 FlashInfer CUTLASS（@xueminchi）
- 🆕 [#56282](https://github.com/sgl-project/sglang/pull/56282) model_loader：runai_streamer 权重单 rank 流式上 GPU（@viktorkou）
- 🆕 [#56256](https://github.com/sgl-project/sglang/pull/56256) model_loader：从对象存储路径读 Qwen3.5 checkpoint（@dean-akrivia）
- 🚧 [#56148](https://github.com/sgl-project/sglang/pull/56148) torch_symm_mem：all-reduce 大小上限 + two-shot 开关（@zijiexia）
- 🆕 [#56217](https://github.com/sgl-project/sglang/pull/56217) pp：EagleDraftInput 张量跨 pipeline stage 通用中继（@shangrilar）

#### 服务端 / 观测 / 重构：

- 🆕 [#56314](https://github.com/sgl-project/sglang/pull/56314) tokenizer_manager：logprob token id 无法反解码时不再崩溃 server（@renning22）
- 🆕 [#56318](https://github.com/sgl-project/sglang/pull/56318) observability：防并发 tokenizer worker 破坏 metrics JSONL（@the0cp）
- 🆕 [#56307](https://github.com/sgl-project/sglang/pull/56307) observability：/metrics 支持 name[] 过滤（多进程）（@junguanghe）
- 🆕 [#56308](https://github.com/sgl-project/sglang/pull/56308) openai：流在首 token 前 abort 时返回 HTTP 错误状态（@Hert4）
- 🆕 [#56281](https://github.com/sgl-project/sglang/pull/56281) platform：新增 SRTPlatform.validate_generate_request 钩子并迁移 MLX 检查（重构）（@pollow）
- 🆕 [#56194](https://github.com/sgl-project/sglang/pull/56194) mem_cache：移除 state-slot admission 防御性 getattr（重构）（@hzh0425）

### C. 其他重要 PR（简要）

- **minimax_m3 性能四连**（@zijiexia）：[#56454](https://github.com/sgl-project/sglang/pull/56454) CuTe DSL 低 batch 稀疏 decode attention、[#56453](https://github.com/sgl-project/sglang/pull/56453) TP4 融合 attention front、[#56452](https://github.com/sgl-project/sglang/pull/56452) one-shot Lamport all-reduce+norm、[#56451](https://github.com/sgl-project/sglang/pull/56451) 低 batch o_proj MXFP8 GEMM
- **muse-spark（AMD gfx950）提速系列**：[#56428](https://github.com/sgl-project/sglang/pull/56428) / [#56306](https://github.com/sgl-project/sglang/pull/56306) / [#56302](https://github.com/sgl-project/sglang/pull/56302) / [#56299](https://github.com/sgl-project/sglang/pull/56299) / [#56297](https://github.com/sgl-project/sglang/pull/56297)
- Kimi-K3.1：🆕 [#56444](https://github.com/sgl-project/sglang/pull/56444) AMD 预填充优化（row-sharded、chunked o_proj RS）；✅ [#55249](https://github.com/sgl-project/sglang/pull/55249) attention-TP shared-expert 集合通信侧流重叠
- qwen4：🆕 [#56383](https://github.com/sgl-project/sglang/pull/56383) 多模态 target batch 复用 breakable prefill CUDA graph、🚧 [#56235](https://github.com/sgl-project/sglang/pull/56235) SM120 超连接层边界融合、🆕 [#56233](https://github.com/sgl-project/sglang/pull/56233) SM120 gated HC mix
- 新模型/平台支持：✅ [#56379](https://github.com/sgl-project/sglang/pull/56379) Xeon 上 Step-3.5/3.7-Flash；🆕 [#56208](https://github.com/sgl-project/sglang/pull/56208) ernie55 NVIDIA megakernel 低延迟 decode binding；🆕 [#56369](https://github.com/sgl-project/sglang/pull/56369) LingBot-VLA-2.0 TP 支持；✅ [#55987](https://github.com/sgl-project/sglang/pull/55987) Vidu S3 Avatar/Editing；✅ [#53336](https://github.com/sgl-project/sglang/pull/53336) minimax_m3_vl `--language-model-only`；✅ [#56181](https://github.com/sgl-project/sglang/pull/56181) glm4v 接受预计算多模态 embeddings
- 扩散：🆕 [#56343](https://github.com/sgl-project/sglang/pull/56343) 全块 CAKE 稠密注意力、[#56415](https://github.com/sgl-project/sglang/pull/56415) Ulysses head group 两波 attention tiles；✅ [#55159](https://github.com/sgl-project/sglang/pull/55159) 视频任务 latent 预览流式输出；✅ [#44018](https://github.com/sgl-project/sglang/pull/44018) 每请求可选 TAESD/TAEHV 轻量解码器
- 修复：✅ [#55649](https://github.com/sgl-project/sglang/pull/55649) gpt-oss 流水线并行专家权重加载；✅ [#53219](https://github.com/sgl-project/sglang/pull/53219) minimax-m3 MSA-v1 页表 2-D gather；🆕 [#56410](https://github.com/sgl-project/sglang/pull/56410) qwen3_5 在线 MXFP4 GDN 只作用于量化 checkpoint；✅ [#54733](https://github.com/sgl-project/sglang/pull/54733) minimax-m3 decode radix top-k 提前释放

## vllm-project/vllm-ascend

### A. DeepSeek 相关

#### 已合入（9）

- ✅ [#25181](https://github.com/vllm-project/vllm-ascend/pull/25181) **恢复 A5 构建，MegaMHC 改为从外部 DeepGEMM 加载**——DeepSeek V4.1 合格层在 A5 上启用 MegaMHC；DeepGEMM-Ascend / DeepSelect / FlashMLA 将由共享构建仓库发每日 wheel 供消费（@linfeng-yuan）
- ✅ [#24437](https://github.com/vllm-project/vllm-ascend/pull/24437) **[A3] DeepSeek V4.1 PCP SWA KV AllGather 重叠**——辅助流上提前发起 AllGather，与主流 wq_b 投影重叠，再回填 SWA cache（@li1how）
- ✅ [#24129](https://github.com/vllm-project/vllm-ascend/pull/24129) DeepSeek V4.1：DP/PCP > 1 时拒绝私有 CPU Engram 表——此前 API 传 `dp_shared_memory=false` 会被 worker 静默共享，现 fail fast（@brandonRong）
- ✅ [#25083](https://github.com/vllm-project/vllm-ascend/pull/25083) / [#25084](https://github.com/vllm-project/vllm-ascend/pull/25084) 两轮 revert-of-revert：恢复 vLLM main 同步修复「Qwen/GLM/DeepSeek weight reload」与「DeepSeek-V4 KV cache admission 计入 MTP tuple slots」
- ✅ [#25082](https://github.com/vllm-project/vllm-ascend/pull/25082) `sparse_flash_mla` → `sparse_flash_mla_vllm` 重命名恢复（MLA 算子命名对齐上游）
- ✅ [#25033](https://github.com/vllm-project/vllm-ascend/pull/25033) 修复 vLLM main pin 下 hybrid MTP lookahead UT（pcp_world_size 构造参数变化）（@li1how）
- ✅ [#24733](https://github.com/vllm-project/vllm-ascend/pull/24733) / [#24734](https://github.com/vllm-project/vllm-ascend/pull/24734) 文档：950DT 上 DeepSeek V4.1 Flash + Mooncake KV pooling 部署指南（DP8 P/D + MooncakeConnectorV2 + AscendStoreConnector 前缀复用）

#### 新提出（12）

- 🚧 [#25191](https://github.com/vllm-project/vllm-ascend/pull/25191) **DeepSeek-V4.1-Flash prefill TP AllReduce 与 mHC 重叠**（@zzy-6666）
- 🚧 [#25096](https://github.com/vllm-project/vllm-ascend/pull/25096) [MoE] **DeepSeek-V4.1 与 GLM 常驻专家池化**（resident expert pooling）（@pb19834141522-a11y）
- 🚧 [#25087](https://github.com/vllm-project/vllm-ascend/pull/25087) [Attention] **A3 上 DeepSeek V4.1 INT8 MLA KV cache**（@elvisqy）
- 🆕 [#25089](https://github.com/vllm-project/vllm-ascend/pull/25089) [Backport v0.34.0] A2 上 DeepSeek V4.1 Flash prefill 优化（@QwertyJack）
- 🆕 [#25058](https://github.com/vllm-project/vllm-ascend/pull/25058) attention：Prolog V3 准备前解包 native MLA 权重（@MAyang38）
- 🆕 [#25052](https://github.com/vllm-project/vllm-ascend/pull/25052) 🚧 [KV Pool] GLM DSA prefill buffers 复用 Mooncake Store（@mazifan0120）
- 🆕 [#25116](https://github.com/vllm-project/vllm-ascend/pull/25116) [Recipe] ascend_910c W8A8 MTP overlay for DeepSeek-V3.2（@eeeeeio）
- 🆕 [#25040](https://github.com/vllm-project/vllm-ascend/pull/25040) / [#25133](https://github.com/vllm-project/vllm-ascend/pull/25133) CI：DeepSeek_V4_Flash K5 DSpark A5 nightly（新增与时序调整）
- 🚧 [#25122](https://github.com/vllm-project/vllm-ascend/pull/25122) [CI] A5 DeepSeek V4.1 PCP2/PP2 精度门禁（@xujiaz2000）
- 🆕 [#25203](https://github.com/vllm-project/vllm-ascend/pull/25203) / [#25197](https://github.com/vllm-project/vllm-ascend/pull/25197) [Recipe] 选择 910B 时落地 DeepSeek A2 default variants（两份重复 PR，注意收敛）

### B. 公共模块重构 / 特性

#### 已合入（精选）

#### 投机解码 / KV 传输 / 缓存：

- ✅ [#21738](https://github.com/vllm-project/vllm-ascend/pull/21738) **DSpine 投机解码支持 Ascend MRV2**（@dianWang325）
- ✅ [#24987](https://github.com/vllm-project/vllm-ascend/pull/24987) layerwise KV saves 重叠执行、buffer 复用时再等待（@cocobronie2333-dot）
- ✅ [#24984](https://github.com/vllm-project/vllm-ascend/pull/24984) 回收 KV blocks 的 C8 V-scale 向量化 refill（@luoxiaolin712）
- ✅ [#24963](https://github.com/vllm-project/vllm-ascend/pull/24963) / [#24624](https://github.com/vllm-project/vllm-ascend/pull/24624) QSFA：单调用内复用反量化 KV（@zhouyunfeier）
- ✅ [#24299](https://github.com/vllm-project/vllm-ascend/pull/24299) HiSparse：Host/Indexer buffer 直接注册 Mooncake MemFabric（@Eric-dot）
- ✅ [#24894](https://github.com/vllm-project/vllm-ascend/pull/24894) / [#25069](https://github.com/vllm-project/vllm-ascend/pull/25069) AscendStore lookup 禁用时允许 divergent Decode hits（@Yuli-yx）
- ✅ [#24578](https://github.com/vllm-project/vllm-ascend/pull/24578) Mooncake hybrid KV page mapping 修复（@MarinaMiao）

#### 平台 / 引擎：

- ✅ [#24642](https://github.com/vllm-project/vllm-ascend/pull/24642) 保留用户 `compilation_config.custom_ops`（@huapingzhang）
- ✅ [#23492](https://github.com/vllm-project/vllm-ascend/pull/23492) MRV2 prepare_inputs 的 seq-lens CPU mirror 向量化（@Gokouneko）
- ✅ [#21725](https://github.com/vllm-project/vllm-ascend/pull/21725) AscendStore metadata 解耦重构（@zss-hp）
- ✅ [#24868](https://github.com/vllm-project/vllm-ascend/pull/24868) 310P：移除 standalone bind_kv_cache patch helper（@Angazenn）
- ✅ [#24073](https://github.com/vllm-project/vllm-ascend/pull/24073) Sleep Mode：CaMem 精确尺寸 pinned CPU 备份（@floatlibai）
- ✅ [#24931](https://github.com/vllm-project/vllm-ascend/pull/24931) operator-counted MoE 路径保持 idle-DP dispatch 计数（@xiayingqing）
- ✅ [#24361](https://github.com/vllm-project/vllm-ascend/pull/24361) W8A8/W4A8 shared-expert SwiGLU 融合在非对齐 TP 宽度上加防护（@pcb1990）
- ✅ [#22900](https://github.com/vllm-project/vllm-ascend/pull/22900) + ✅ [#25167](https://github.com/vllm-project/vllm-ascend/pull/25167) FIA decode 冗余 attn mask 跳过的 backport 与回退（一进一出）

#### 新提出（精选）

#### KV Pool / MemCache / Mooncake（本期最密集方向）：

- 🆕 [#25043](https://github.com/vllm-project/vllm-ascend/pull/25043) **batch 内共享前缀 DRAM 读取用 NPU D2D 广播去重**（@Au21ke-1）
- 🆕 [#25037](https://github.com/vllm-project/vllm-ascend/pull/25037) 消除 block-key layerwise AscendStore 的重复 PUT 与冗余 per-layer load gates（@Au21ke-1）
- 🆕 [#25041](https://github.com/vllm-project/vllm-ascend/pull/25041) layerwise CPU 控制面开销削减 + worker GC heap 冻结（@Au21ke-1）
- 🚧 [#25094](https://github.com/vllm-project/vllm-ascend/pull/25094) Memcache/Mooncake layerwise 支持部分前缀命中（@iKeybot-code）
- 🆕 [#25035](https://github.com/vllm-project/vllm-ascend/pull/25035) layerwise Memcache loads 在 NPU 上等待（@weijinqian0）
- 🆕 [#25029](https://github.com/vllm-project/vllm-ascend/pull/25029) Mooncake layerwise block IDs 转换前先切片（@konfan12345678）
- 🆕 [#25212](https://github.com/vllm-project/vllm-ascend/pull/25212) KVPool：统一 layerwise 支持矩阵、严格 prefetch 解析、非 GVA prefetch 默认（@zhachuanchuan02-jpg）
- 🆕 [#25208](https://github.com/vllm-project/vllm-ascend/pull/25208) HBM 前缀 hash 从 ZMQ lookup payload 裁剪（@zhachuanchuan02-jpg）
- 🆕 [#25185](https://github.com/vllm-project/vllm-ascend/pull/25185) MooncakePullConnector 实现 has_pending_block_frees（@Carrilog）
- 🆕 [#25169](https://github.com/vllm-project/vllm-ascend/pull/25169) AscendStore async load 忽略未选中的 MultiConnector 请求（@Dwight2458）
- 🆕 [#25155](https://github.com/vllm-project/vllm-ascend/pull/25155) AscendStore metadata 拆分 + backend capabilities 定义（重构）（@wangyuqi0429）
- 🚧 [#25218](https://github.com/vllm-project/vllm-ascend/pull/25218) 确定性 compact MemCache keys（@sadlavaarsc）
- 🚧 [#25205](https://github.com/vllm-project/vllm-ascend/pull/25205) 非均匀 PP 分区的物理缓存 ownership（@Lethobenthos20）
- 🆕 [#25193](https://github.com/vllm-project/vllm-ascend/pull/25193) / [#25187](https://github.com/vllm-project/vllm-ascend/pull/25187) HiSparse：Decode 保留被动 MemCache 容量——两人分别提交同题 PR，注意收敛

#### PCP / DCP（上下文并行，值得重点关注）：

- 🆕 [#25127](https://github.com/vllm-project/vllm-ascend/pull/25127) / [#25128](https://github.com/vllm-project/vllm-ascend/pull/25128) / 🚧 [#25129](https://github.com/vllm-project/vllm-ascend/pull/25129) / 🚧 [#25130](https://github.com/vllm-project/vllm-ascend/pull/25130) **PCP device tiling 铺开四条注意力路径**：FA3 GQA / A5 CANN FlashAttn / A3 split-Q MLA / A5 FlashMLA（@drslark）
- 🆕 [#25125](https://github.com/vllm-project/vllm-ascend/pull/25125) PCP indexer gathers 与 query projection 重叠（@li1how）
- 🆕 [#25165](https://github.com/vllm-project/vllm-ascend/pull/25165) / [#25164](https://github.com/vllm-project/vllm-ascend/pull/25164) / [#25140](https://github.com/vllm-project/vllm-ascend/pull/25140) A2/A3 DCP decode LSE Combine / Pack / owner-prefix merge 提速（@mateng8364）
- 🆕 [#25104](https://github.com/vllm-project/vllm-ascend/pull/25104) DCP：单 token prefill 走 decode attention（@Sunny66888）
- 🆕 [#25024](https://github.com/vllm-project/vllm-ascend/pull/25024) KV connectors 使用原生 DCP group（重构）（@li1how）

#### MoE / 量化：

- 🆕 [#25114](https://github.com/vllm-project/vllm-ascend/pull/25114) EPLB：**LPLB——路由时对重复专家做负载均衡**（@aKiii017）
- 🚧 [#25093](https://github.com/vllm-project/vllm-ascend/pull/25093) 实验性 **W4A4 MegaMoE backend**（@danziheng1024）
- 🆕 [#25124](https://github.com/vllm-project/vllm-ascend/pull/25124) A5 FP8 MegaMoe 专家权重按 FRACTAL_NZ 加载（@U1stRsouland）
- 🆕 [#25090](https://github.com/vllm-project/vllm-ascend/pull/25090) A2 bounded eager-prefill MoE NPU graphs（@QwertyJack）
- 🚧 [#25219](https://github.com/vllm-project/vllm-ascend/pull/25219) W8A8 decode 激活+量化融合（@diaochengxi）
- 🚧 [#25217](https://github.com/vllm-project/vllm-ascend/pull/25217) packed compressed-tensors W8A16（@diaochengxi）
- 🆕 [#25171](https://github.com/vllm-project/vllm-ascend/pull/25171) PCP 下 MXFP8 O-projection 权重保持 ND 布局（@danziheng1024）

#### Attention / 平台 / 代理 / 发布工程：

- 🆕 [#25180](https://github.com/vllm-project/vllm-ascend/pull/25180) decode graphs 中滑窗层固定 KV 长度（@turkmenbeyza）
- 🆕 [#25174](https://github.com/vllm-project/vllm-ascend/pull/25174) PagedAttention 512 维层在 HND KV 布局下保持 token-major（@turkmenbeyza）
- 🆕 [#25162](https://github.com/vllm-project/vllm-ascend/pull/25162) V2 attn_utils 对齐上游 + 统一 KV cache 视图（重构）（@zhenwenqi2024）
- 🆕 [#25109](https://github.com/vllm-project/vllm-ascend/pull/25109) SFA 量化 cache packing 收敛到 AscendSFABackend.customize_spec（重构）（@recky-c）
- 🆕 [#25108](https://github.com/vllm-project/vllm-ascend/pull/25108) 观测框架上报 preemption 结果（@alex7092）
- 🆕 [#25100](https://github.com/vllm-project/vllm-ascend/pull/25100) Sleep Mode pool lifecycle 对齐 torch_npu 2.13（@floatlibai）
- 🆕 [#25039](https://github.com/vllm-project/vllm-ascend/pull/25039) **UCM 集成 vLLM Ascend 运行时镜像** + KV cache CI 覆盖（@UnifiedCacheManager）
- 🆕 [#25036](https://github.com/vllm-project/vllm-ascend/pull/25036) proxy：prefill 负载按真实 prompt tokens 评分（@xieyuantao7）
- 🆕 [#25034](https://github.com/vllm-project/vllm-ascend/pull/25034) proxy：空闲后端轮换而非固定首端点（@xieyuantao7）
- 🆕 [#25220](https://github.com/vllm-project/vllm-ascend/pull/25220) A5 预构建 deep-build wheels + JIT cache（@QwertyJack）
- 🆕 [#25216](https://github.com/vllm-project/vllm-ascend/pull/25216) / [#25072](https://github.com/vllm-project/vllm-ascend/pull/25072) Main2Main：适配 vLLM main（05574f85 / 025fef08）

### C. 其他重要 PR（简要）

- **Kimi**：🆕 [#25207](https://github.com/vllm-project/vllm-ascend/pull/25207) 融合 decode 算子合并；🚧 [#25204](https://github.com/vllm-project/vllm-ascend/pull/25204) A5 集成 FlashInfer Ascend 算子；✅ [#25064](https://github.com/vllm-project/vllm-ascend/pull/25064) KDA+shared-expert token padding 融合（A3 backport）；✅ [#24834](https://github.com/vllm-project/vllm-ascend/pull/24834) KDA 输出 pad_rows 后再 SP reduce-scatter；🆕 [#25077](https://github.com/vllm-project/vllm-ascend/pull/25077) latent MoE stages 重叠；🚧 [#25170](https://github.com/vllm-project/vllm-ascend/pull/25170) KDA Conv1d 融合移植 A3；✅ [#24916](https://github.com/vllm-project/vllm-ascend/pull/24916) Kimi-K3 reasoning 抽取 backport
- **Qwen4Exp / Qwen**：🆕 [#25183](https://github.com/vllm-project/vllm-ascend/pull/25183) GDN metadata reuse 恢复；🆕 [#25214](https://github.com/vllm-project/vllm-ascend/pull/25214) Qwen3.8-27B FIA+MTP E2E；🆕 [#25175](https://github.com/vllm-project/vllm-ascend/pull/25175) AscendC ChunkGDN prefill（A3）；🆕 [#25161](https://github.com/vllm-project/vllm-ascend/pull/25161) / [#25160](https://github.com/vllm-project/vllm-ascend/pull/25160) RecoverSSM 绑定与 TileLang 算子；🆕 [#25152](https://github.com/vllm-project/vllm-ascend/pull/25152) QSA cache/GBSA/rotary 优化；🆕 [#25046](https://github.com/vllm-project/vllm-ascend/pull/25046) QSA HND KV 布局端到端；🆕 [#25142](https://github.com/vllm-project/vllm-ascend/pull/25142) Qwen3 Q/K RMSNorm+RoPE 显式融合；✅ [#22567](https://github.com/vllm-project/vllm-ascend/pull/22567) norm+quant 编译融合显式化
- **算子防护修复系列**（@qhy991）：🆕 [#25119](https://github.com/vllm-project/vllm-ascend/pull/25119) / [#25118](https://github.com/vllm-project/vllm-ascend/pull/25118) / [#25113](https://github.com/vllm-project/vllm-ascend/pull/25113) / [#25112](https://github.com/vllm-project/vllm-ascend/pull/25112) / [#25111](https://github.com/vllm-project/vllm-ascend/pull/25111) rms_norm_dynamic_quant、add_rms_norm_bias、swiglu_quant、split_qkv_rmsnorm_rope 的零行/溢出/mask 防护
- **LoRA**：🆕 [#25166](https://github.com/vllm-project/vllm-ascend/pull/25166) 图捕获避免索引展开；🆕 [#25156](https://github.com/vllm-project/vllm-ascend/pull/25156) A5 用 PyTorch LoRA backend；🆕 [#25051](https://github.com/vllm-project/vllm-ascend/pull/25051) projection layouts 修复；✅ [#23331](https://github.com/vllm-project/vllm-ascend/pull/23331) LoRA/ops 循环导入；✅ [#23881](https://github.com/vllm-project/vllm-ascend/pull/23881) 310P 恢复 AscendC LoRA kernels
- **修复杂项**：🆕 [#25150](https://github.com/vllm-project/vllm-ascend/pull/25150) A3 跨机 MRV2 PP 采样广播走 AI CPU；✅ [#24914](https://github.com/vllm-project/vllm-ascend/pull/24914) Engram 辅助流 Breakable PIECEWISE 修复；🆕 [#25117](https://github.com/vllm-project/vllm-ascend/pull/25117) idle DP dummy batch 上限；🆕 [#25085](https://github.com/vllm-project/vllm-ascend/pull/25085) Mooncake hybrid KV receive 失败上报；✅ [#24402](https://github.com/vllm-project/vllm-ascend/pull/24402) watchdog dump_stack patch；🆕 [#25144](https://github.com/vllm-project/vllm-ascend/pull/25144) V2 warmup 后清理 masked draft SWA KV pages
- **发布 / 同步**：✅ [#24529](https://github.com/vllm-project/vllm-ascend/pull/24529) Main2Main 1204；✅ [#25019](https://github.com/vllm-project/vllm-ascend/pull/25019) / [#24998](https://github.com/vllm-project/vllm-ascend/pull/24998) MemFabric/MemCache/motor-coord bump；✅ [#25049](https://github.com/vllm-project/vllm-ascend/pull/25049) / [#25102](https://github.com/vllm-project/vllm-ascend/pull/25102) v0.30.0.post2 发布准备与 notes 同步

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。个别 draft PR 标注 🚧，合入状态以窗口截止时点为准。*
