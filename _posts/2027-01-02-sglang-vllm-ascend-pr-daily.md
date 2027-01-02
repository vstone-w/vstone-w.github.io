---
title: "sglang & vllm-ascend PR 日报 2027-01-02"
date: 2027-01-02 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2027-01-01 08:00 → 2027-01-02 08:00（UTC+8，周五，元旦假期）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 257 | 87 | 21 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 21 | 2 | 1 |

- **sgl-project/sglang**（元旦不休）：**DeepSeek-V4.1-Flash 登陆 gfx1250（MI455X）**、NPU 上 DSv4.1 prefill indexer 行跨 TP 分片合入；🚧 端：SM120 DSv4.1 三连（mHC Sinkhorn TMA 化、Direct FP4 稀疏 MQA 候选打分、verify indexer 自适应 TP 行分片）、DSA cache layer split 只广播批内实际读取的行；**@BBuf 跨年 diffusion 全模型快路径浪潮 15+ 连**（SM90/SM100/SM120）、@hachimitu-6221 Blackwell 256-bit 内核续 8 连、@Heisenberg-Yin EPLB 协方差初始化 5 连。
- **vllm-project/vllm-ascend**（假期低谷，全日仅 21 新提 / 2 合入，无 DeepSeek 相关合入）：GDN Ascend C **Fused Mode B ReplaySSM** 算子系列开更（1/3、2/3）；GLM flash_kda KDA prefill 合入；v0.36.0rc 进入 nightly 镜像分支选项。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（7）

**[#63442](https://github.com/sgl-project/sglang/pull/63442) [AMD] deepseek_v4：DeepSeek-V4.1-Flash 登陆 gfx1250（MI455X）**　`✅`　`@kkHuang-amd`（昨日 🚧 卡片，今日合入）

MI455X TP4 上 DSv4.1-Flash 启动即崩：block-FP8 路径要的 ue8m0 group-quant kernel gfx1250 没有、FP4 indexer 的 FlyDSL kernel 只有 gfx950/gfx942 版——补齐两者并新增 gfx1250 kernel 设置（#61200 拆分件）。

**[#58800](https://github.com/sgl-project/sglang/pull/58800) [NPU] deepseek-v4.1：prefill indexer 行跨 TP 分片（Ascend A2）**　`✅`　`@xiedeyantu`

低比率（C1/C2）indexer 在 attention TP rank 间完全复制——每个 rank 重复计算同一批 query 行的投影、打分与 TopK；TP4 下四分之三是冗余。按 #42968 方案把行分片扩展到 NPU。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62299](https://github.com/sgl-project/sglang/pull/62299) ✅ | @bingxche | [AMD] DSv4 在 gfx1250 上用 Triton kernel decode（TileLang 无 gfx12 描述符，`auto` 不再误选） |
| [#63218](https://github.com/sgl-project/sglang/pull/63218) ✅ | @yuychang | [AMD] MLA：monokernel 交接支持非 DSA 模型与 DCP 复制——修 Kimi-K3 Quark/ K2 MXFP4 启动崩溃 |
| [#59510](https://github.com/sgl-project/sglang/pull/59510) ✅ | @opherlieber | lora：`all-linear` 自动探测排除 DSA indexer 投影（离散 top-k indexer 不应被 LoRA 包装；12-29 🆕） |
| [#54695](https://github.com/sgl-project/sglang/pull/54695) | @dorado269 | cookbook：DSv4.1-Flash MI355X 发布镜像 PD（2×TP2 prefill + 1×TP4 decode + 网关）配方 |
| [#36236](https://github.com/sgl-project/sglang/pull/36236) | @Lzy17 | [AMD] DI：DeepSeek-R1-0528 FP8 HiCache 1P1D（L1+L2+L3）进 MI355X nightly——夜间首次覆盖层级 KV 缓存的 PD 拓扑 |

### A2 · DeepSeek 相关 · 新提出（14）

**🚧 [#63974](https://github.com/sgl-project/sglang/pull/63974) [SM120] dsv4：96 行分块 TMA mHC Sinkhorn + bf16x3 prefill**　`@lizhongliang1031`

**🚧 [#63969](https://github.com/sgl-project/sglang/pull/63969) [SM120] dsv4：DSv4.1 prefill 的 Direct FP4 稀疏 MQA 候选打分**　`@lizhongliang1031`

**🚧 [#63963](https://github.com/sgl-project/sglang/pull/63963) [SM120] dsv4：verify indexer 自适应 TP 行分片**　`@lizhongliang1031`

**🆕 [#63896](https://github.com/sgl-project/sglang/pull/63896) dsa：DSA cache layer split 下只广播批内实际读取的 KV 与 index-K 行**　`@anlion3`

**🆕 [#63894](https://github.com/sgl-project/sglang/pull/63894) / [#63892](https://github.com/sgl-project/sglang/pull/63892) [NVIDIA] dsa：flashmla_token_pack_prepare Blackwell 优化 / kpool_topk_transform 用集群共享内存并行**　`@hachimitu-6221`

#### 其他修复与平台

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63972](https://github.com/sgl-project/sglang/pull/63972) | @sam123456598 | dsa：trtllm 稀疏 MLA 调用超 65,535 行时拆分 |
| 🆕 [#63968](https://github.com/sgl-project/sglang/pull/63968) | @sam123456598 | dsa：k-pool prefill indexer logits 跳过 -inf 填充 |
| 🆕 [#63944](https://github.com/sgl-project/sglang/pull/63944) | @xiedeyantu | [NPU] DSv4.1：短上下文跳过低比率 indexer 打分 |
| 🆕 [#63816](https://github.com/sgl-project/sglang/pull/63816) | @jiaqiang-dot-liu | [AMD] DSv4.1：MoE correction bias 保持 fp32 |
| 🆕 [#63807](https://github.com/sgl-project/sglang/pull/63807) | @chenxb002 | [MLU] MLA 与 DSA 解码免冗余 index cast |
| 🚧 [#63905](https://github.com/sgl-project/sglang/pull/63905) / 🚧 [#63875](https://github.com/sgl-project/sglang/pull/63875) | @matthewygf | [AMD] gfx1250 raw-FP8 稀疏 MLA prefill 路由 AITER FlyDSL / 原生 1x32 MXFP8 dense GEMM |
| 🆕 [#63773](https://github.com/sgl-project/sglang/pull/63773) | @enternal111 | dsv41：candidate_row_lens kernel 服务前加载 + Triton kernel OOM 后重试 |

### B1 · 公共模块 · 已合入（精选）

**[#63682](https://github.com/sgl-project/sglang/pull/63682) diffusion：SenseNova-U1 融合 3D QK-Norm+RoPE CUDA kernel、BNSD GQA SDPA 与 add+RMSNorm**　`✅`　`@BBuf`（昨日被回退后当日重新落地）

**[#63622](https://github.com/sgl-project/sglang/pull/63622) diffusion/magi2：Direct NVLink EP2/4/8、MoE workspace 复用、非对称 Split-KV 与 Blackwell Refiner/VAE 快路径**　`✅`　`@BBuf`（昨日 🆕）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62000](https://github.com/sgl-project/sglang/pull/62000) / [#61999](https://github.com/sgl-project/sglang/pull/61999) / [#61998](https://github.com/sgl-project/sglang/pull/61998) / [#61997](https://github.com/sgl-project/sglang/pull/61997) / [#62060](https://github.com/sgl-project/sglang/pull/62060) / [#62061](https://github.com/sgl-project/sglang/pull/62061) ✅ | @Jiminator | Muse Glimmer SM120 六连合入：NVFP4 draft KV-only 投影 / 融合 QK-Norm/RoPE/KV-store / SM120 FA4 统一 verify 调度 / SM120 默认 FA4+CUTLASS FP4+Humming W4A16 / sandwich RMSNorm+NVFP4 / BF16 SwiGLU 直包 NVFP4（12-28 🆕） |
| [#63602](https://github.com/sgl-project/sglang/pull/63602) / [#63594](https://github.com/sgl-project/sglang/pull/63594) / [#63582](https://github.com/sgl-project/sglang/pull/63582) ✅ | @zcnrex | 宽 CUDA verify 行拆分+shard argmax 融合 / gguf FakeTensor 追踪 / 渐进分辨率半谱逆 FFT（12-31 🆕） |
| [#63681](https://github.com/sgl-project/sglang/pull/63681) / [#63677](https://github.com/sgl-project/sglang/pull/63677) / [#63680](https://github.com/sgl-project/sglang/pull/63680) | @BBuf | #63409/#63405/#58639/#63253 跟进修复 / blackwell_fp8_block_gemv 集群作用域 mbarrier / multimodal_gen 三处热路径修复 |
| [#63432](https://github.com/sgl-project/sglang/pull/63432) / [#63416](https://github.com/sgl-project/sglang/pull/63416) / [#63068](https://github.com/sgl-project/sglang/pull/63068) | 修复/性能 | 投机解码回收死 Triton 图缓冲并限默认 max_running_requests / launcher 等待期 scheduler 死亡即退出非零 / 后续捕获形状默认只跑一次 warmup |
| [#62891](https://github.com/sgl-project/sglang/pull/62891) / [#62387](https://github.com/sgl-project/sglang/pull/62387) / [#63533](https://github.com/sgl-project/sglang/pull/63533) / [#63559](https://github.com/sgl-project/sglang/pull/63559) | kernel/模型 | SM120 Qwen4 小批 kernel 扩到 16 行 / Helion KDA 陡峭无界门下对角块精确 / 标准分发器映射逐 rank 融合 shared 槽位 / Bailing V3 CSA 混合 FP8/MXFP4 |

### B2 · 公共模块 · 新提出（精选）

**🚧 @BBuf diffusion 全模型快路径浪潮（SM90/SM100/SM120，15+ 连）**：[#63877](https://github.com/sgl-project/sglang/pull/63877)–[#63891](https://github.com/sgl-project/sglang/pull/63891) 覆盖 cosmos3、glm-image、hunyuan3d、lingbot、wan-s2v、sd3.5、llada-image、flux、qwen-image、encoder、mlp、sana、attention、quant、SM120 共享 CuTe-DSL BF16 GEMM——单日把 Hopper/Blackwell 主力 DiT 全部接上 BCG/融合快路径

**🆕 @hachimitu-6221 Blackwell 256-bit 续 8 连**：[#63857](https://github.com/sgl-project/sglang/pull/63857) FP4-MX 块-16 KV 量化+cache 写融合 / [#63866](https://github.com/sgl-project/sglang/pull/63866) kda_packed_decode / [#63865](https://github.com/sgl-project/sglang/pull/63865) fused_qk_norm_rope / [#63864](https://github.com/sgl-project/sglang/pull/63864) cutlass_prepare_moe_input 单集群 DSMEM kernel / [#63862](https://github.com/sgl-project/sglang/pull/63862) minimax gemma_qknorm_rope / [#63861](https://github.com/sgl-project/sglang/pull/63861) shuffle_weighted_sum / [#63860](https://github.com/sgl-project/sglang/pull/63860) minimax store_kv_index / [#63868](https://github.com/sgl-project/sglang/pull/63868) modulate_scale_shift

**🆕 @Heisenberg-Yin EPLB 五连**：[#63782](https://github.com/sgl-project/sglang/pull/63782) 从 router 协方差初始化专家放置 / [#63781](https://github.com/sgl-project/sglang/pull/63781) Inkling 按 EPLB 放置加载分发专家 / [#63784](https://github.com/sgl-project/sglang/pull/63784) CuTe DSL 专家映射 / [#63785](https://github.com/sgl-project/sglang/pull/63785) MegaMoE resident placement + SM100 lag-0 路由 / [#63783](https://github.com/sgl-project/sglang/pull/63783)（12-31 期 #62543 协方差再平衡的延续）

**🆕 [#64000](https://github.com/sgl-project/sglang/pull/64000) / [#63996](https://github.com/sgl-project/sglang/pull/63996) mem_cache：Rust sglang-radix-tree 与 joint_lru 支持多 window 子池**　`@lucas63-l`

**🚧 [#63747](https://github.com/sgl-project/sglang/pull/63747) speculative：实验性 BiSpec 双保真度 MoE 解码**　`@dzcixy`

#### @zcnrex 续 / @fingermelody 性能潮 / SM120

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63754](https://github.com/sgl-project/sglang/pull/63754) – [#63762](https://github.com/sgl-project/sglang/pull/63762) | @fingermelody | 性能潮九连：大十进制整数免浮点舍入解析 / 流式工具调用公共前缀二分 / 每 result batch 一次 decoding id 集 / input logprob 免切片拷贝 / 逐位置批解码 top logprob / detokenizer list.count / scheduler 四次标志扫描合一 / reasoning parser 免逐 chunk 列表分配 / 停等标志单次读取 |
| 🆕 [#63899](https://github.com/sgl-project/sglang/pull/63899) – [#63902](https://github.com/sgl-project/sglang/pull/63902) | @zachma082 | SM120 三连：nvcc_host_opt_level 编译优化 / MoE router+shared expert gate_up 单遍双输出 BF16 GEMV / HyperConnection combine 与分组 Gemma RMSNorm 融合、QSA decode indexer 4 行分组 |
| 🆕 [#63790](https://github.com/sgl-project/sglang/pull/63790) – [#63789](https://github.com/sgl-project/sglang/pull/63789) | @mickqian | diffusion 自动驻留默认开启 / 快照 offload frontier 与重叠打分进驻留规划器 / 校准测量缓存 |
| 🆕 [#63867](https://github.com/sgl-project/sglang/pull/63867) / [#63797](https://github.com/sgl-project/sglang/pull/63797) / [#63795](https://github.com/sgl-project/sglang/pull/63795) | 其他 | 更短请求可越过被阻塞的 decode 预分配队头 / warmup 尊重每请求选项 / sgl-router TCP listen backlog 可配置 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#63918](https://github.com/sgl-project/sglang/pull/63918) – [#63946](https://github.com/sgl-project/sglang/pull/63946) 等 | @williamwangpeng64-tech 修复潮 | benchmark/CI/tracing 约 25 连：server_batch/HiCache/OCR/扩散基准校验、nsys 摘要重建、Lark 通知、Slurm 报告等 |
| （12-31 期 #63466–#63492 系列） | AMD gfx1250 🚧 | 昨日大潮的 25 连仍在审（QSA/GDN/Mamba/Quark/hicache） |
| [#63922](https://github.com/sgl-project/sglang/pull/63922) – [#63945](https://github.com/sgl-project/sglang/pull/63945) | @andyluo7 / @liangkw16 | AMD diffusion 单 launch QK-Norm+RoPE+SDMA、mha_v4 默认开、CDNA4 SDMA 双引擎配对 / Ascend NPU diffusion Triton 快路径续 10 连（Wan/FLUX.3/Hunyuan/ModalityRMSNorm 等） |
| [#63928](https://github.com/sgl-project/sglang/pull/63928) | AMD | Ling-3.3-flash：MI35X 上启用 ROCm CSA 注意力与 DSpark 投机解码 |
| [#63682](https://github.com/sgl-project/sglang/pull/63682) ✅ | 拉锯收敛 | SenseNova-U1 昨日回退后今日以修订版重新落地（见 B1）；cuBLASLt 路线仍保持回退 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（0）

元旦假期全日仅 2 条合入（CI 与 GLM flash_kda，见 B1），无 DeepSeek 相关合入。

### A2 · DeepSeek 相关 · 新提出（1）

**🚧 [#29710](https://github.com/vllm-project/vllm-ascend/pull/29710) checkpoint 加载时跳过非本地的 DeepSeek V4 视觉权重**　`@YZYY95K`（延续 #28967 的「只上报本地权重」修复思路）

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#29614](https://github.com/vllm-project/vllm-ascend/pull/29614) | @dogeByte | GLM：flash_kda 接入 KDA prefill（可选 checkpoint 导出）✅ |
| [#29689](https://github.com/vllm-project/vllm-ascend/pull/29689) | @LQDLove | v0.36.0rc 加入 nightly 镜像分支选项 ✅ |

### B2 · 公共模块 · 新提出（精选）

**🚧 [#29693](https://github.com/vllm-project/vllm-ascend/pull/29693) / [#29694](https://github.com/vllm-project/vllm-ascend/pull/29694) GDN：Ascend C Fused Mode B ReplaySSM 算子（1/3）与框架接线（2/3）**　`@yanghaocsg`（第 3 篇为配置文档）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29712](https://github.com/vllm-project/vllm-ascend/pull/29712) | @yaodong-shen | MRV2：尊重独立 draft TP=1 并校验不支持的 draft TP 失配 |
| 🆕 [#29711](https://github.com/vllm-project/vllm-ascend/pull/29711) | @YujianGuo | EPLB：反转前先切完整 source mask |
| 🆕 [#29703](https://github.com/vllm-project/vllm-ascend/pull/29703) | @YujianGuo | CPU 权重 offload 支持 GDN 与量化权重 |
| 🆕 [#29701](https://github.com/vllm-project/vllm-ascend/pull/29701) | @Dwight2458 | GLM-5.2 W4A8 在 950 上的启动与推理修复 |
| 🆕 [#29684](https://github.com/vllm-project/vllm-ascend/pull/29684) | @zabr1314 | AscendRoutedExperts 增加程序化 post-routing 低批 hook |
| 🆕 [#29706](https://github.com/vllm-project/vllm-ascend/pull/29706) / [#29709](https://github.com/vllm-project/vllm-ascend/pull/29709) | gather_ssm_states 自适应 BLOCK_SIZE / FULL_AND_PIECEWISE opt-in prefill 捕获尺寸 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#29689](https://github.com/vllm-project/vllm-ascend/pull/29689) / [#29688](https://github.com/vllm-project/vllm-ascend/pull/29688) | 发布工程 | v0.36.0rc 进入 nightly 镜像分支选项（main 与 v0.34 双轨） |
| [#29698](https://github.com/vllm-project/vllm-ascend/pull/29698) / [#29691](https://github.com/vllm-project/vllm-ascend/pull/29691) / [#29685](https://github.com/vllm-project/vllm-ascend/pull/29685) | DeepSeek 配置 🚧 | DSv4-Flash A3 PD 镜像升 v0.35.0rc1-a3 / 移除过时 libjemalloc LD_PRELOAD / 单机 A3 NIC 环境变量改为可选 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
