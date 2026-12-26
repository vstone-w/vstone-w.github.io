---
title: "sglang & vllm-ascend PR 日报 2026-12-26"
date: 2026-12-26 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-25 08:00 → 2026-12-26 08:00（UTC+8，周六）**  
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 299 | 93 | 94 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 154 | 63 | 46 |

- **sgl-project/sglang**：**Hy4.1-flash Day-0 系列第 3/4 部分合入**（按请求跟踪压缩后的 IndexPool 尾部并接入 DSA IndexPool）、**DSA IndexPool ring 抽取与 sparse FlashMLA 查询填充隔离**、**NPU 上 DeepSeek-V4 BF16 rollout 与 DeepSeek-V4.1 交错 prefill CP**、**AMD DSpark 分片 accept 直读目标 logits 分片**；公共侧 **Supernode/EGM 对等存储**、**NIXL 迁到 Transport 控制平面**、router 冷 prefill 条带化合入；🆕 端：**DeepSeek-V4 稀疏预填充两次请求输出不一致修复**、Ling-3.3-flash 新模型、DSA indexer 换 FlashInfer、DeepSeek-V4.1 编码器分离与昇腾 PP=2，以及 **SupernodeLinker 的 Mooncake GPUDirect RDMA 对等传输**、SWA 检查点裁剪 +17% 吞吐、nankingjing diffusion bit-exact 融合 14 连。
- **vllm-project/vllm-ascend**：**Breakable ACLGraph 降低 DeepSeek V4 峰值激活显存**、**AscendStore 批量保存导致长预填充反复丢进度修复**、SWA 草稿解码原地更新元数据（MTP/Eagle 走融合 ACL 图）合入；公共侧 **A5 纯 DP 解码的 HiSparse follower URMA 预取**、MemCache DCP 分片去 2 MiB 填充、两处量化权重加载正确性修复；🆕 端：**DeepSeek-V4.1 在 A5 上的 DSpark 树形投机解码**、950PR 28 核三算子快路径、**CANN 自带算子改 HardwareCapability 统一路由**、可扩展 KV cache 登陆 NPU、Model Runner V2 图缓存执行标识。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（31）

**[#61216](https://github.com/sgl-project/sglang/pull/61216) [Feat] model: Support Hy4.1-flash with IndexPool/Engram cache and fused MLA/iHC kernels**　`✅`　`@JustinTong0323`

从 Hy4.1-flash Day-0 系列总 PR 拆出的第 3/4 部分：扩展 Hy4.1-flash 模型与 checkpoint 加载，按请求跟踪压缩后的 IndexPool 尾部，并接入 DSA IndexPool/Engram 缓存与融合 MLA/iHC 内核；同系列另有量化、parser 两个兄弟 PR，DFly2.1 投机解码随后跟进。

**[#61433](https://github.com/sgl-project/sglang/pull/61433) / [#61432](https://github.com/sgl-project/sglang/pull/61432) DSA IndexPool ring 抽取与 sparse FlashMLA 查询填充隔离**　`✅`　`@JustinTong0323`

前者把每请求的原始 key、可选 mRoPE 位置及其 CPU 保存/恢复逻辑移入 IndexPoolRing，保留 DSA pool getter 与按全局 layer ID 升序再 XYZ 的传输顺序，并在分配与 KV 预算之间共享 ring 行数计算以按完整分配量记账；后者把稀疏查询准备、buffer 管理与 FlashMLA 消费端移入 DSA mixin，三个热路径方法不变，并把融合 MLA 模块推迟到首次符合条件的调用时加载，不使用它的后端不再加载。

**[#60692](https://github.com/sgl-project/sglang/pull/60692) / [#54400](https://github.com/sgl-project/sglang/pull/54400) NPU：DeepSeek-V4 BF16 rollout 与 DeepSeek-V4.1 交错 prefill CP**　`✅`　`@HEX1A0A / @BourneSun0527`

前者让 Ascend 950 上的训练后 rollout 能加载原生 DeepSeek-V4-Flash BF16 checkpoint，KV 条目与索引 key 保持 BF16（此前标准 NPU 路径可能报告 BF16 cache dtype 却存储打包行），改动限于 python/sglang/srt/hardware_backend/npu/；后者在 Ascend A3/A5 上为 DeepSeek V4.1 启用交错 prefill 上下文并行，开启 prefill CP 时需用 --attn-dp-size 1（TP8 对应 CP8、TP16 对应 CP16），并重建压缩与 KV 写入的 token 顺序。

**[#59340](https://github.com/sgl-project/sglang/pull/59340) / [#59342](https://github.com/sgl-project/sglang/pull/59342) AMD DSpark：分片 accept 内核直接读取目标 logits 的 vocab 分片**　`✅`　`@vorapolsiloai`

前者让 accept_sampling_sharded 接受 target_col_offset，按列偏移直接读取本 rank 的 vocab 分片，不再依赖 verify 前向全量 all-gather 的 fp32 logits；后者堆叠于其上，在按 vocab 分片采样的 verify 批次上跳过目标 logits 的 all-gather。

**[#59699](https://github.com/sgl-project/sglang/pull/59699) / [#52764](https://github.com/sgl-project/sglang/pull/52764) AMD：DSA indexer 按注意力 TP rank 拆分**　`✅`　`@amd-Wang-TianLe / @Jacob0226`

前者在 gfx942 上把 GLM prefill extend 的 indexer 行按 TP rank 拆分并 all-gather top-k（此前 TP8 下同一份 indexer logits 被计算八次，main 仅在 CUDA 与 gfx950 支持该拆分）；后者在 ROCm 上把 GLM-5.3-Flash decode 与 MTP verify 的 k-pool DSA indexer 按请求拆给各注意力 TP rank，每个 rank 处理 ceil(requests/TP) 个请求。

#### MLA / DSA 内核与缓存修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#61405](https://github.com/sgl-project/sglang/pull/61405) | @JustinTong0323 | 此前给 DeepseekSparseAttnBackend 的 _forward_flashmla_sparse 调用加入 layer_id 后，仓库中唯一的子类覆写 Ernie5_5MlaAttnBackend._forward_flashmla_sparse 因不接受该参数而出错，本 PR 补齐 layer_id 形参。 |
| [#60638](https://github.com/sgl-project/sglang/pull/60638) | @DarkSharpness | IndexerKPool._kpool_topk_by_row_chunks 在没有完整 pooled key（如 CP rank 或零 pooled key 的短 prefill）时分配 stride 为 (1, 1) 的 torch.empty((N, 0)) float32 张量，本 PR 对齐空 k-pool logits 的行 stride 以适配 top-k v2，是移除旧 CUDA k-pool 之后的后续修复。 |
| [#58288](https://github.com/sgl-project/sglang/pull/58288) | @vincentzed | LiteTopK prefill 在包含 rank k 的直方图 bin 中最多缓存 256 个候选，bin 溢出时 main 只对先到的 256 个排序，可能让选中前缀出现 -1 或丢弃后到的更高分；本 PR 使溢出时的 prefill top-k 精确。 |
| [#59306](https://github.com/sgl-project/sglang/pull/59306) | @Betelgeu | Decode Context Parallelism（dcp_world_size 大于 1）下，set_mla_kv_buffer_dcp_sharded_triton 把 DCP 加宽的虚拟 slot 索引传入 _set_mla_kv_buffer_impl，RoPE 内核与 PyTorch 回退会按 loc % dcp_world_size == dcp_rank 过滤行并映射到 rank 本地 slot，本 PR 为 set_mla_kv_buffer_kernel_norope 补上同样的 DCP 分片支持。 |
| [#61119](https://github.com/sgl-project/sglang/pull/61119) | @EricKing626 | ROCm gfx950 上使用 block-scale FP8 kv_b_proj 时，带缓存前缀的 dense MHA one-shot extend 会因张量 expanded size 不匹配（39 对 423）崩溃；本 PR 把重新取回的 latent KV 以未量化形式投影。 |
| [#57019](https://github.com/sgl-project/sglang/pull/57019) | @mqhc2020 | ROCm MLA decode 路径开启 --dcp-replicate-q-proj 后仍有两处开销：DCP 合并仍用多步 a2a reduce（pack + RCCL all-to-all + LSE combine），而 CUDA 已有单内核的 dcp_push_combine_reduce；本 PR 为 ROCm 加入 push-combine reduce 与 Gluon q-replicate GEMM。 |
| [#58459](https://github.com/sgl-project/sglang/pull/58459) | @mqhc2020 | gfx1250 上 Kimi-K2 在 DCP 下每层 decode 需分别启动 RoPE、torch.cat、两次 fp8 cast、seg-packed KV 写入与 Q quant + pad 等内核，本 PR 把它们合并为一个 AITER 内核，在 Kimi-K2-Thinking MXFP4 上 decode ITL 下降 7–10（正文在此截断，单位未验证）。 |

#### 投机解码：DSpark / MTP / NextN

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#48090](https://github.com/sgl-project/sglang/pull/48090) | @chuyeh | MI355X 上 Qwen3.8-Flash-Next 在并发 16 时每个 decode 步约 2.2 ms 用于构建 MTP verify 的目标概率：ROCm 的 EAGLE/NEXTN 以拒绝采样验证，对每个 bs × num_draft_tokens 行做 softmax、top_k_renorm_prob 与 top_p_renorm_prob，而 HIP 上两个 renorm 都要对整个词表排序；本 PR 跳过该全词表排序。 |
| [#52765](https://github.com/sgl-project/sglang/pull/52765) | @Jacob0226 | MTP5 下每个 verify 步要跑五次 NextN 前向，gfx950 上每次前向有三项目标模型或 CUDA 已避免的固定开销（enorm/hnorm/concat 三次启动、logits TP gather 的 movedim 拷贝与单独 bf16 到 fp32 转换等）；本 PR 为 GLM-5.3-Flash 精简 draft 步。 |
| [#58804](https://github.com/sgl-project/sglang/pull/58804) | @vorapolsiloai | DSpark 每步经 rel_verify_attention 与 attention_prologue 的 verify 分支验证每请求 8 个 draft token，在 MI355X（TP8/EP8，C64）上占 23.1 ms 步长中的 4.3 ms，且 window 层在 1024 个 key 上跑 32 个 split 导致一半为空；本 PR 调整 gfx950 上 target-verify attention 与 prologue 的启动配置。 |
| [#52503](https://github.com/sgl-project/sglang/pull/52503) | @yuychang | speculators 格式的 Kimi-K3 DSpark draft 需要 prefix hidden states，但现有代码喂入 attn_res 混合流，降低了平均接受长度；本 PR 在图捕获前改为选择 prefix 流。 |
| [#61349](https://github.com/sgl-project/sglang/pull/61349) | @hnyls2002 | 把 BaseSpecWorker._draft_model_runners() 提升为 draft_model_runners() 并更新 scheduler 与 post-capture 调用方，在 DMTPWorkerV2 中覆写以纳入 self._mtp.draft_runner；新增运行时可检查的 _CleanableGraphRunner 协议并实现 DFlashAuxGraphRunner.cleanup()，同时修复图与导出相关的 bug。 |
| [#58016](https://github.com/sgl-project/sglang/pull/58016) | @dlal-sgl | Neuron 用 CPU 张量做簿记，设备字符串导致 SGLang 在模型已有 Neuron worker 时仍拒绝 DSpark，Neuron 此前只能靠补丁绕过参数检查；本 PR 集中内置投机算法的平台检查。 |

#### FP8 / DeepGEMM 与注意力并行

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#54343](https://github.com/sgl-project/sglang/pull/54343) | @Rook1eHan | 把 CUDA block-FP8 模型从 DeepGEMM 切到 Triton 会改变 logits，因为 dense linear 分发器丢掉了 checkpoint 的 UE8M0 激活量化策略，影响显式 --fp8-gemm-backend triton 以及解析到 CUDA Triton 的 auto 选择（含 Hopper 上 SGLANG_ENABLE_JIT_DEEPGEMM=0 的情况）；本 PR 在 Triton block-FP8 分发中保留 UE8M0 激活 scale。 |
| [#59786](https://github.com/sgl-project/sglang/pull/59786) | @amd-Wang-TianLe | gfx942（MI300X/MI325X）上 GLM-5.3 TP8 一个 decode 步约 2900 次内核启动，多数只有几微秒，开销在于启动次数而非算力；注意力中每个 FP8 block-scale 投影需要两次启动（其一为 aiter 的 1x128 激活量化），本 PR 为 GLM-5.3 与 MiniMax-M3.1-Flash 的 decode 把 fp8 量化融合进 block-scale GEMM。 |
| [#48094](https://github.com/sgl-project/sglang/pull/48094) | @inkcherry | gfx1250 上把下一个 RMSNorm 融合进 Gluon 的 mhc_post_pre，去掉每个 hyper-connection 边界处单独的 rms_norm 启动；DeepSeek-V4-Pro TP4 的 GSM8K（1319 题，greedy）为 0.943，无本 PR 为 0.945。 |
| [#60015](https://github.com/sgl-project/sglang/pull/60015) | @yixiaodapeng | 新增可选的 DP lane 聚合，并保留每个 DP 槽位原有的 attention-TP rank 0 数据源：TP16 + attention DP4 时 rank 0/4/8/12 组成一条 lane，其余三个 attention-TP 偏移各成一条 lane，各 lane 按 DP 顺序聚合完整行，以替代原先 reduce-scatter 之后再做 16 路聚合的做法（正文在此截断）。 |

#### DeepSeek-OCR、模型加载与文档

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58844](https://github.com/sgl-project/sglang/pull/58844) | @mickqian | 在 DeepSeek-OCR 与 Unlimited-OCR 之间共享 SAM + CLIP 路径的切块、视觉 token 布局与权重加载代码，生产代码减少 393 行，并新增切块上限、阅读顺序、融合与分离 QKV 投影及权重缺失的回归测试。 |
| [#57273](https://github.com/sgl-project/sglang/pull/57273) | @Muqi1029 | 在 FUSE 或分布式缓存文件系统（如对象存储上的 Alluxio DORA）上，目录列表与单文件 stat 可能因元数据缓存不同步而不一致，带索引的 safetensors 分片若不在目录列表中会影响加载；本 PR 让 model-loader 在索引分片缺失于目录列表时快速失败（PR 带 deepseek 标签）。 |
| [#61557](https://github.com/sgl-project/sglang/pull/61557) / [#61528](https://github.com/sgl-project/sglang/pull/61528) | @JustinTong0323 | 后者新增 Ling-3.3-flash 的 cookbook 页面与 CLI 配方（镜像 docker.io/lmsysorg/sglang:ling-3.3-flash），并说明 DSpark 在 GB300 上何时能提升吞吐；前者作为后续把 cookbook 整理为模型介绍、配置技巧与进阶用法，补充基准数据、Playground 维度以及推理、工具调用、图像输入、HiCache 与分离式部署的可运行示例，便于对比标准解码与 DSpark。 |
| [#61350](https://github.com/sgl-project/sglang/pull/61350) | @rwang5203 | 统一 Mintlify aspen 文档中的 Cookbook 模型概览，并调整选择器、弹窗、托管 AI 助手外观、表格、滚动条、对齐、间距与多设备响应式布局，保留现有主题与强调色（PR 带 deepseek 标签）。 |

### A2 · DeepSeek 相关 · 新提出（63）

**[#61620](https://github.com/sgl-project/sglang/pull/61620) [Fix] [NVIDIA] dsv4: Zero padded query heads for reproducible sparse prefill**　`🆕`　`@Johnsonms`（标签 deepseek / run-ci）

NVIDIA 上 DeepSeek-V4 稀疏预填充对同一 prompt 两次请求输出不同，根因之一是 query 补齐到内核的 64 头时用 new_empty 留下残留值（最高约 1e38），使真实头的输出偏差最多 1 个 bf16 ulp；本 PR 把补齐的 query 头清零以保证可复现。

**[#61656](https://github.com/sgl-project/sglang/pull/61656) [Fix] dsa: Guard fused_q_indexer_rope_hadamard_quant against out-of-range positions**　`🆕`　`@greatwaves11`（修复 issue 61256，标签 quant / jit-kernel）

修复 DSA 的 fused_q_indexer_rope_first_quant 与 fused_q_indexer_rope_hadamard_quant（共用 deepseek_v4/main_norm_rope.cuh 中的 FusedQIndexerRopeHadamardQuantKernel）：原先未检查 0 <= position < rope_cache.size(0) 就索引 rope_cache，且 int64 位置先截断为 int32 再检查；本 PR 对越界位置加防护。

**[#61633](https://github.com/sgl-project/sglang/pull/61633) [Fix] disaggregation: Gate DSA cache-layer-split KV routing on CP-TP group sharing**　`🚧`　`@David-mXu`（草稿，标签 mooncake）

Mooncake PD 在 prefill 侧开启 --enable-dsa-cache-layer-split 时，DSA 缓存分层切分的 KV 路由缺少按 CP-TP group 共享情况的门控，nightly-test-8-gpu-b300 的 GSM8K 从 0.94 跌到 0.06（阈值 0.935）；本 PR 补上门控以修复该正确性回退。

**[#61594](https://github.com/sgl-project/sglang/pull/61594) [Fix] [NPU] memory-pool: Fix MLA/DSA move_kv_cache layout, FP8 indexing, and layer-split paging**　`🆕`　`@zabr1314`（NPU 后端，标签 npu）

修复 NPU 上 NPUMLATokenToKVPool.move_kv_cache 及其分层切分子类 LayerSplitNPUMLATokenToKVPool 在搬迁已接受 KV/indexer token（如 NGRAM 投机解码）时的四处正确性问题，涉及布局、FP8 索引与 layer-split 分页。

**[#61673](https://github.com/sgl-project/sglang/pull/61673) [Perf] [AMD] DSpark: Run the block-verification accept on the vocab shards**　`🚧`　`@vorapolsiloai`（草稿，AMD HIP，标签 jit-kernel）

AMD HIP 上 DSpark 的采样式 verify 已可在各 rank 的 vocab 分片上直接 accept 而无需聚合 logits，但开启 --speculative-use-block-verification 后仍需完整 vocab，导致 SGLANG_INKLING2_DSPARK_SHARDED_VERIFY 在启动时自动关闭且每个采样步都做全聚合；本 PR 让块验证的 accept 也在 vocab 分片上运行。

**[#61645](https://github.com/sgl-project/sglang/pull/61645) [Perf] speculative: Optimize verify planning and compact CUDA graph replay**　`🆕`　`@charliechenye`

优化 DSpark / FA3 目标验证路径：planner 在 SPS 表未初始化时仍做自适应预算准备等三处可避免的开销，本 PR 精简 verify 规划并压缩 CUDA graph 回放。

**[#61523](https://github.com/sgl-project/sglang/pull/61523) 新模型支持 Ling-3.3-flash（混合 KDA + CSA，含 VL、DSpark、HiCache 与 PD）**　`🆕`　`@JustinTong0323`（标题含 DSpark、正文含 indexer，按规则归入 A）

新增 inclusionAI/Ling-3.3-flash 的文本与视觉语言服务：63 层 Kimi Delta Attention（KDA）混合 9 层压缩稀疏注意力（CSA），原生上下文 1,048,576 token；稀疏部分由 indexer 对每 4 个 token 的块做池化并最多选取 512 个完整块，同时支持 DSpark、HiCache 与 PD 分离。

**[#61564](https://github.com/sgl-project/sglang/pull/61564) dsa：用 FlashInfer 替换 CuTe DSL 版 fp8_paged_mqa_logits**　`🆕`　`@b8zhong`

FlashInfer 已在 Blackwell 提供 fp8_paged_mqa_logits，仓库内 CuTe DSL 版 DSA indexer 内核不再必要；本 PR 删除该内核与 runner，改用 flashinfer.fp8_paged_mqa_logits，调度改用 flashinfer.compute_paged_mqa_logits_schedule。

**[#61510](https://github.com/sgl-project/sglang/pull/61510) / [#61509](https://github.com/sgl-project/sglang/pull/61509) NPU：DeepSeek-V4.1 在 Ascend 950 接入融合 FlashMLA 解码与稀疏预填充**　`🆕`　`@vstone-w`

61510 将 Q-norm、Q-RoPE、稀疏解码注意力、逆 O-RoPE 与 per-32 FP8 转换融合为一个解码内核，取代原先分离的 Q-norm、Q-RoPE、flash_mla_with_kvcache、inverse O-RoPE 与 dynamic_mx_quant；61509 在 Ascend 950 上接入 FlashMLA sparse 与融合 prefill，并附 A5 上的 GPQA 精度测试。

**[#61545](https://github.com/sgl-project/sglang/pull/61545) DeepSeek-V4.1：加载时预热融合 mHC post-combine-norm 内核**　`🆕`　`@Heisenberg-Yin`

DeepseekV4ForCausalLM._prewarm_mhc_kernels 此前只预热 TileLang 的 mhc_pre 与 mhc_post，CUDA JIT 融合边界内核（mhc_post_combine_norm_prefill、mhc_post_combine_norm_decode 以及 Early-PDL 的 sm103 版本）要到首次服务才编译；本 PR 在加载阶段一并预热，避免冷 JIT 缓存下的首请求卡顿。

**[#61550](https://github.com/sgl-project/sglang/pull/61550) AMD：在 ROCm 上加载并运行 per-channel FP8 的 DeepSeek-V4 检查点**　`🆕`　`@bobofang11235`

quant_method 为 w8a8_fp8 的 DeepSeek-V4 检查点在 ROCm 上无法加载：DeepseekV2MoE.__init__ 在 shared experts 上访问 quant_config.weight_block_size，而 W8A8Fp8LinearMethod 保存的是 quantization_config 且 per-channel 配置没有 weight_block_size；本 PR 修复其加载与运行。

**[#61529](https://github.com/sgl-project/sglang/pull/61529) / [#61483](https://github.com/sgl-project/sglang/pull/61483) NPU 内核：DeepSeek-V4 W8A8 MoE 的 40-AIV Triton SwiGLU 量化融合，以及 GLM DSA 层 W8A8 o_proj 与 AllReduce 融合**　`🆕`　`@zabr1314 / @enapal11334`

61529 把 DeepSeek-V4 W8A8 MoE 激活路径中 13+ 次 eager 启动的 _clipped_swiglu_quant 与 SwiGLUStep 融合为 40-AIV Triton 内核；61483 依赖 sgl-kernel-npu#1322，在 Ascend 910C 上把每个 GLM DSA 层的 W8A8 o_proj 与 TP AllReduce 融合为单个 AscendC 算子。

**[#61359](https://github.com/sgl-project/sglang/pull/61359) / [#61422](https://github.com/sgl-project/sglang/pull/61422) [Perf] DeepSeek-V4.1: Expand and pack image spans without token-type tensors**　`🆕`　`@AkiYangDev`（（61422 为同一方案的独立提案，已被 61359 取代））

处理器与模型共用同一图像 span 长度并直接写入图像嵌入，省去仅为计数位置而构建、传输到设备的 token-type 张量和四次掩码操作；61422 已标记为被 61359 取代并关闭以便集中评审。

**[#61439](https://github.com/sgl-project/sglang/pull/61439) [Feat] epd: Support DeepSeek-V4.1 encoder disaggregation**　`🆕`　`@Moersity`

DeepseekV4ForCausalLM 此前缺失于 encoder 分离相关条目，导致 DeepSeek-V4.1 无法以 --encoder-only 或 --language-only 运行；本 PR 补齐后可在 SGLang 原生 EPD 或外部 router 编排下进行编码器分离。

**[#61420](https://github.com/sgl-project/sglang/pull/61420) [NPU] Support DeepSeek-V4.1 pipeline parallelism and CPU PP communication**　`🆕`　`@AndyLi429`

移除 deepseek_v4_hook 中 pp_size 大于 1 的校验，让 DeepSeek-V4.1 在昇腾 NPU 上支持 PP=2，并可在 PP stage 间选用 CPU gloo P2P 通信，同时接通 mHC 的 hc_pre_from_prev_sublayer 跨 stage 传递。

**[#61457](https://github.com/sgl-project/sglang/pull/61457) / [#61451](https://github.com/sgl-project/sglang/pull/61451) / [#61449](https://github.com/sgl-project/sglang/pull/61449) [NPU] Support segmented Zigzag prefill CP for GLM DSA**　`🆕`　`@heziiop`（（昇腾 DSA prefill CP 系列三连））

GLM DSA 在昇腾上的分段 Zigzag prefill CP 改为按 early/late 顺序选取非空段，让 indexer 与 sparse attention 共享更小的 block table；DSA KV 在 CP all-gather 前用 C8 packer 打包为 INT8/FP8，每 token 负载从 1152 字节降到 656 字节；并在 PP stage 上提前准备 DSA prefill CP 元数据，避免首个本地 indexer 被跳过时丢失稀疏注意力元数据。

**[#61388](https://github.com/sgl-project/sglang/pull/61388) [Perf] [AMD] deepseek_v2: gfx942 DeepSeek-V3/R1 MoE layer at 1-16 and 28-63 tokens per GPU behind SGLANG_FMOE_DSR1_L64=1 (lower error vs FP64)**　`🆕`　`@kevinwang-gfx9`

在 gfx942 上把预编译的 DeepSeek-V3/R1 MoE 层内核从 64 tokens/GPU 扩展到 1-16 与 28-63 tokens/GPU，仍由 SGLANG_FMOE_DSR1_L64=1 控制；整个 MoE 层含 router 在 1 token 时快 1.89 倍、8 token 时 1.25 倍，且相对 FP64 的误差更低。

#### DeepSeek 相关内核在更多硬件上的适配

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61636](https://github.com/sgl-project/sglang/pull/61636) | @doge-rgb | NVIDIA SM120/SM121（RTX PRO 6000 Blackwell、GB10）上 flash_mla 扩展与 TllmGenFmhaRunner 都不可用；本 PR 让 flashinfer_sparse_mla（封装 FlashInfer 的 SM120 稀疏 MLA 内核）支持 656B 的 fp8_ds_mla 模型。 |
| 🆕 [#61634](https://github.com/sgl-project/sglang/pull/61634) | @doge-rgb | GB10、Jetson Thor 等统一内存 GPU 上，auto-KV 容量预估阶段 _dsa_indexer_logits_reserve_bytes() 调用 mqa_logits_static_budget_bytes() 申请的 MQA-logits 暂存区与系统内存共用同一 DRAM 池；本 PR 为该暂存预算设置上限。 |
| 🆕 [#61583](https://github.com/sgl-project/sglang/pull/61583) | @Sulfur6 | SM90 MegaMoE 后端新增可选的动态专家迁移：原先在 allocate_mega_moe_buffers() 中预分配对称缓冲并通过 DeepGEMM 运行每层 MoE；本 PR 依赖 DeepGEMM 的 sgl-project/DeepGEMM#217，关联 RFC issue 61582。 |

#### 投机解码草案与元数据（复用 DSpark 组件）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61650](https://github.com/sgl-project/sglang/pull/61650) | @dini-decagon | Qwen3.6-35B-A3B 在 NEXTN/EAGLE 投机解码 + DP attention（--attn-dp-size > 1）+ triton 后端且关闭 CUDA graph 时，首个 draft decode 步在 decode_attention_fwd 断言崩溃（issue 55531）；本 PR 基于 DP padding 后的形状规划 eager draft 与 target-verify 元数据。 |
| 🆕 [#61672](https://github.com/sgl-project/sglang/pull/61672) | @zangy17 | 为 DFlash 的 DFlashDraftModel 与 DFlashWorkerV2 增加最小化的 MRoPE 支持，使 Qwen3-VL / Qwen3.5 等多模态目标模型可用；复用 DSpark（#52593）已有的 ForwardBatch.extend_mrope_positions_cpu 与 compute_spec_mrope_positions 辅助函数，不新增环境变量或 server_args。 |

#### AMD/ROCm 与 GLM 上的 DeepSeek 组件修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61546](https://github.com/sgl-project/sglang/pull/61546) | XiaobingSuper | gfx942 上 DSA k-pool 的 index key 以 OCP E4M3 写入，但 AITER 的 paged scorer（decode 与 target verify）按 FNUZ 读取，OCP 的 -0 字节 0x80 在 FNUZ 中是 NaN，会使该 pool 的 logit 变为 0.0；本 PR 改为写入 +0 并同步修改 fused verify query，修复 #60130。 |
| 🆕 [#61561](https://github.com/sgl-project/sglang/pull/61561) | tanth47 | topk_method 为 noaux_tc 时，MoEGate 在开启 aiter 且量化为 fp8、compressed_tensors 或 quark 时以 bf16 创建 e_score_correction_bias，此前只有 GLM-5.2 与 GLM-5.3-Flash 被豁免；本 PR 让 GLM-5.4 也保持 fp32 修正偏置（该 MoE 门控路径与 DeepSeek 系共用，带 deepseek 标签）。 |
| 🚧 [#61536](https://github.com/sgl-project/sglang/pull/61536) | matthewygf | ROCm 性能草稿：GLM-5.4 的 fused_qk_rmsnorm 与 silu_and_mul 在解码与 M 不超过 1024 的 prefill 分块下改走 AITER 融合 MXFP8 内核，由 SGLANG_GLM54_FUSE_MXFP8=1 可选开启（默认关闭），每步解码减少 212 次 _mxfp8_quant_rows_kernel 启动（551 降至 339）。 |

#### DSA/MLA 内存池、PD 分离与流水并行修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61481](https://github.com/sgl-project/sglang/pull/61481) | yimingshi-cs | 带 DSA full 子池的静态滑窗池只登记窗口 KV，漏掉 full 子池持有的 index key 与 scale，PD 传输计划因此缺项（4 层 full DSA 加 6 层 window 即可复现 0 条 index 登记）；本 PR 在静态 SWA 池中登记嵌套的 DSA state 与 draft 窗口。 |
| 🆕 [#61480](https://github.com/sgl-project/sglang/pull/61480) | yimingshi-cs | 由 latent full-attention 与 window 子池组成的滑窗 MLA 池在 PD 分离中被判为 MHA，3 层 full 加 5 层 window 时 Mooncake 传输计划只配对 2 条 full 与 4 条 window 条目；本 PR 在传输计划中保留 latent KV 条目。 |
| 🆕 [#61492](https://github.com/sgl-project/sglang/pull/61492) | qhy991 | c2_decode_pool 内核在 ring_size 为 0 的分支没有像 RING_SIZE 大于 0 分支那样用 raw_loc != 0 屏蔽状态写入，违反文档中 pad_row 永不写入的约定；本 PR 补上保护。 |
| 🆕 [#61512](https://github.com/sgl-project/sglang/pull/61512) | under-stand | DSA K-cache 量化 Triton 内核 dsa_quant_k_cache 对全零 tile 得到 block scale 0，相除后输出 NaN 而非 0；本 PR 用 tl.where(y_s > 0.0, y / y_s, 0.0) 保护并补充回归测试，修复 #59621。 |
| 🆕 [#61469](https://github.com/sgl-project/sglang/pull/61469) | hello-peter-tang | async depth 为 0 时调度器先发起 forward 再交换另一 microbatch 的输出，FlashInfer MLA 路径下 NCCL P2P 与 attention-TP all-gather 的顺序导致 8 卡 H20 服务挂起（即便开启 SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD）；本 PR 改为每次本地 forward 之后再发起 MLA 输出接收，修复 #60406。 |
| 🆕 [#61472](https://github.com/sgl-project/sglang/pull/61472) | long10024070 | DeepSeek V4 与 V4.1 开启 HiCache 时传入 --hicache-size 会直接报错，只能用 --hicache-ratio 按 GPU KV 池倍数指定主机池；本 PR 让 DeepSeek V4 的 HiCache 支持按 --hicache-size 设定主机池大小。 |
| 🚧 [#61461](https://github.com/sgl-project/sglang/pull/61461) | AatroxZZ | 草稿：DeepSeek-V4 的 PD prefill worker 上 DSpark 只用目标 hidden states 填充 draft KV cache，但完整 draft 模型仍会分配并加载 draft MoE、query 与 output 投影、mHC 参数和采样头；本 PR 借助 #44702 的检查点选择钩子在 prefill 侧只加载 draft KV 权重。 |

#### 配置、工具调用解析与量化修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61470](https://github.com/sgl-project/sglang/pull/61470) | kikuchanjace | 非流式 DeepSeek V3 调用中，若工具参数里引用了带引号的工具调用结束标记，首个正则匹配会在 JSON 字符串内部提前结束，响应退化为纯文本并丢失全部调用；本 PR 在非流式解析中保留带引号的结束标记。 |
| 🆕 [#61549](https://github.com/sgl-project/sglang/pull/61549) | bobofang11235 | --decrypted-draft-config-file 对 _CONFIG_REGISTRY 中的模型类型（含 DeepSeek-V4）会在从检查点重新加载配置时被丢弃，导致量化配置与目标不同的 DSpark draft 无法按覆盖配置启动；本 PR 让该参数在注册表重载后仍然生效。 |
| 🆕 [#61499](https://github.com/sgl-project/sglang/pull/61499) | 38e9b0f8 | quark 量化对 CPU 上的 packed uint8 张量调用 mxfp4_to_f32 会尝试初始化 CUDA，在纯 CPU 构建上失败，已有的 MLA post-load 测试只能把解包函数替换成返回全零来绕过；本 PR 改为在 packed 张量所在设备上分配 FP32 查找表（正文含 MLA 关键词，按规则归入 A）。 |
| 🆕 [#61488](https://github.com/sgl-project/sglang/pull/61488) | zhouyiyang9508 | NVFP4_AWQ 的四条剩余路径要么忽略 per-input-channel 的 pre_quant_scale，要么在 MLA 权重融合时沿 dim 0 拼接，涉及 ModelOptNvFp4FusedMoEMethod 等；本 PR 显式拒绝 NVFP4_AWQ 用于 MoE/SwiGLU 并修正 MLA 的 pre_quant_scale 处理，是 #58563 的后续。 |

#### 其他硬件后端上的 MoE/MLA 支持

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61563](https://github.com/sgl-project/sglang/pull/61563) | b8zhong | 移除 SM100、SM103、SM107 上的原生 CUTLASS block-FP8 MoE runner（改用 --moe-runner-backend auto），删除已被 CUDA JIT、Triton、FlashInfer 路径取代的重复 NVIDIA AOT 内核，并清理残留的 CUDA 12.x 构建分支与 pre-pin FlashInfer 回退（带 deepseek 标签）。 |
| 🆕 [#61552](https://github.com/sgl-project/sglang/pull/61552) | chenxb002 | 为 MLU 增加 FusedMoE runner（--moe-runner-backend mlu）与 all-to-all 后端，支持未量化的 BF16 门控 SiLU 专家；对 DeepseekV2MoE 的修改同样作用于共享该模块的模型，包括 DeepSeek-V3.2 与 GLM-5.3。 |
| 🆕 [#61476](https://github.com/sgl-project/sglang/pull/61476) | blzheng | Intel CPU 后端新增 FP8 W8A8 MoE 支持（带 deepseek 与 sgl-kernel 标签；正文只有 PR 模板，实现细节未验证）。 |
| 🆕 [#61553](https://github.com/sgl-project/sglang/pull/61553) | WangX0111 | NPU 上支持 MiniMax-M3 混合 MXFP4/FP8 检查点（Ascend arch35 950DT）：路由专家为离线打包的 W4A4 MXFP4（uint8 权重加 group-32 UE8M0 scale），dense 与 indexer 线性投影保持 per-output-channel E4M3 FP8，并处理 FIA（ASCEND_USE_FIA=1）下的缓存视图（正文含 indexer 关键词，按规则归入 A）。 |
| 🆕 [#61494](https://github.com/sgl-project/sglang/pull/61494) | gluttony-10 | Hy4.1-flash 设置 learnable_sink 后，_learnable_sink_dsa_backends 只允许 flashmla_sparse 或 trtllm，二者都没有 SM120 内核；本 PR 让 SM120（RTX 6000D）可使用 FlashInfer 的 sparse-MLA 内核，补齐该模型在 SM120 上的支持。 |

#### 文档与测试

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61479](https://github.com/sgl-project/sglang/pull/61479) | McZyWu | A3 夜间两次运行分别在不同 NGRAM 选项上失败，均在第二条 MLA prompt 的第 13 个输出索引处首次发散；本 PR 稳定化 NPU 上 NGRAM 与 MLA 贪心对比测试。 |
| 🚧 [#61491](https://github.com/sgl-project/sglang/pull/61491) | AkiYangDev | 草稿，已被 #60711 取代：原计划让 DeepSeek-V4.1 预处理在输入已解码为 RGB 像素时不再依赖 PIL，并拆分 PIL 缩放逻辑；合并后的实现改用私有 PIL 缩放辅助函数与现有缩放计划。 |

#### DeepSeek-V4.1 工具调用修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61440](https://github.com/sgl-project/sglang/pull/61440) | @phphlio1 | DeepSeek-V4 与 V4.1 的 Chat Completions 请求同时带 strict tool 与 response_format 时不再返回 400，Messages 请求的 output_config.format 同理，检查位于渲染 prompt 的 deepseek-recipe。 |
| 🆕 [#61397](https://github.com/sgl-project/sglang/pull/61397) | @phphlio1 | XGrammar 按 schema 顺序处理属性，DSML 工具调用中一旦写出某个参数，之前声明的可选参数就被 grammar 屏蔽而静默丢失；本 PR 让可选参数可以以任意顺序写出。 |

#### DeepGEMM MegaMoE 修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61410](https://github.com/sgl-project/sglang/pull/61410) / 🆕 [#61409](https://github.com/sgl-project/sglang/pull/61409) / 🆕 [#61407](https://github.com/sgl-project/sglang/pull/61407) | @Learner-HuZh | 61410 在 mega_moe_hook 中识别 modelopt_mixed 的 NVFP4、FP8_PB_WO、FP8_BLOCK_SCALES、MXFP4 路由专家并对齐自动 max_running_requests / 61409 防止跨 rank token 上限溢出并保留按 phase 缩放的 dp_all_num_tokens / 61407 加固 modelopt_mixed NVFP4 路由专家检测并把 MegaMoE 标记为无回退路径。 |

#### NPU 上 DeepSeek-V4.1 的 DSpark、Engram 与 indexer 优化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61378](https://github.com/sgl-project/sglang/pull/61378) | @vstone-w | DeepSeek-V4.1 DSpark 会把同一 target activation 写入三个 draft stage，本 PR 通过既有 DeepSeek-V4 后端入口集成 sgl-kernel-npu 的融合 KV commit 内核。 |
| 🆕 [#61351](https://github.com/sgl-project/sglang/pull/61351) | @ShaqG | Ascend 950 上 DeepSeek-V4.1 的 Engram host offload 原先在主流上串行执行每层 host lookup 与 WKV 投影，现改为在共享 side stream 上运行并隐藏在前面的 dense layer 之后。 |
| 🆕 [#61356](https://github.com/sgl-project/sglang/pull/61356) | @liuyuhanalex | Ascend A2/A3 上 attn_tp_size 大于 1 时 DeepSeek-V4.1 的 LightningIndexerV2 与 SparseLightningIndexer 在各 rank 重复计算，本 PR 把 eager prefill indexer 按 attention TP 切分。 |
| 🚧 [#61393](https://github.com/sgl-project/sglang/pull/61393) | @AndyLi429 | Ascend NPU 上 DeepSeek-V4.1 的 decode 与 target-verify 把 SWA KV 归一化、RoPE 和 KV 写入与 wq_b 及 indexer.wq_b 串行执行，本 PR 改为在 side stream 上重叠并补传 index_q_b（draft，基于 61190 堆叠）。 |

#### Engram、MLA 后端与投机解码基础设施修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61368](https://github.com/sgl-project/sglang/pull/61368) | @AndyLi429 | DeepEP 加 DP LM head 下图捕获时 global_dp_buffer_len 为 None，EngramEmbedding 的 _dp_sizes 在 MAX_LEN DP padding 下未处理该情况，本 PR 修复该未设置状态。 |
| 🆕 [#61459](https://github.com/sgl-project/sglang/pull/61459) | @sukurajima-mai | 贪心启动请求会使首个带采样的 EAGLE/MTP 请求现场构建采样器与 draft verification 内核，A100 上首 token 曾耗时 17.689 秒；本 PR 新增可选的按 DP rank 预热采样 draft verification。 |
| 🆕 [#61447](https://github.com/sgl-project/sglang/pull/61447) | @waynehacking8 | 当 Triton 只是替代无法运行的 FlashInfer verify 内核时，bit-identical tuple replay 仍处于关闭状态，影响 cookbook 中 RTX PRO 6000 上 Qwen4 with MTP 的配方；本 PR 让这种情况也走无损 verify。 |

#### 其他与 DeepSeek 组件相关的优化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#61386](https://github.com/sgl-project/sglang/pull/61386) | @vincentzed | Mistral 5 Flash 422B 在 TP 大于 1 的长上下文 prefill 中 SparseMqaAttnBackend._topk_slots 对每个 query 行打分并做 top-k，本 PR 把 DSA indexer 打分按 attn-TP 切分（draft，待 GPU 复验）。 |
| 🆕 [#61366](https://github.com/sgl-project/sglang/pull/61366) | @mingfeima | 优化 Intel Xeon 上 AMX/AVX-512 的 flash_attn_varlen_func，15 个真实模型案例几何平均提速 3.30 倍，其中 mla-causal-d192-dv128 案例最高 5.27 倍，并对齐 FA2 与 FA3 的接口及 causal 语义。 |
| 🆕 [#61415](https://github.com/sgl-project/sglang/pull/61415) | @zhaoan12-prc | GLM-5.3-Flash FP8 在 MI355X 上 TP4/EP4 加 EAGLE 配方的 decode 步骤中，MoE front 的 7 次 launch 与独立的 shared-expert MLP 占比较大，本 PR 合并为单次 launch 的 MoE front 并在 EP 下融合条纹化 shared expert（带 deepseek 标签）。 |

### B1 · 公共模块 · 已合入（34）

**[#61538](https://github.com/sgl-project/sglang/pull/61538) / [#60127](https://github.com/sgl-project/sglang/pull/60127) Supernode/EGM KV 存储与对等读取**　`✅`　`@Shunkangz / @zhengd-nv`

前者是 Supernode 对等传输系列 3 个 PR 中的第 1 个，处理对等读取的 CUDA FABRIC import 与 peer lease 加 fence，后续两个 PR 分别处理 eviction 与 storage retry，另有 3 个 prefetch 准入 PR（容量、lookahead、准入重试）；后者新增独立的 EGM KV store 与 kv_peer_read 扩展，已适配 storage/supernode/kv_peer_read.py。

**[#61231](https://github.com/sgl-project/sglang/pull/61231) [Feat] router: stripe cold prefill dispatch deterministically across router replicas**　`✅`　`@ShangmingCai`

多个相同的 sgl-router 副本前置同一组 worker 时，冷 prefill 突发（无已准入前缀 owner 的请求）会集中到少数 worker：每个副本从相同的集群视图开始回退选择，且看不到其他副本刚派发的结果；本 PR 让冷 prefill 派发在 router 副本之间确定性地条带化分散。

**[#37806](https://github.com/sgl-project/sglang/pull/37806) [Feat] model_loader: Auto-enable checkpoint prefetch on network filesystems (NFS/Lustre)**　`✅`　`@chuan932`

默认加载器在网络文件系统上的访问模式不佳：8×H20（TP=8）从 Lustre 加载 GLM-5.2-FP8（141 个分片，704 GiB）时 20 分钟内未完成，且并非受 I/O 带宽限制；本 PR 在 NFS/Lustre 上自动启用 checkpoint 预取。

**[#54002](https://github.com/sgl-project/sglang/pull/54002) [Refactor] pd: Move NIXL onto the Transport control plane**　`✅`　`@jambow0320`

把 NIXL 迁移到 Transport 控制平面（继 Mooncake 与 Mori 之后的第三个后端）；此前 NIXL 在 KVArgsRegisterInfo 中直接交换远端 buffer 地址与 agent 元数据，并维护按 agent 键分开的 decode_kv_args_table、_peers、_slice_dst 与 _state_layout_rejections 映射。

**[#60764](https://github.com/sgl-project/sglang/pull/60764) [Perf] [AMD] moe: Gluon FP8 MoE kernel for gpt-oss on gfx1250**　`✅`　`@Emmanuel0612`

为 gfx1250 上的 gpt-oss 新增 Gluon FP8 MoE 内核（面向 gpt-oss-120b TP2/EP2 场景），堆叠于 TP2/EP2 FP8 loader 修复之上。

**[#61591](https://github.com/sgl-project/sglang/pull/61591) [Perf] [SM90] diffusion/vae: Enable Hopper SM90 KL-VAE vectorized conv-bias and wide-head attention fast paths**　`✅`　`@BBuf`

为 Hopper SM90 的 diffusion KL-VAE 解码器启用向量化 conv-bias 融合与 8192x8192 分块的 512 宽 attention 快速路径，纯 PyTorch/Triton 实现，无需自定义 CUDA 二进制。

#### 投机解码、调度器与进程间通信

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#61562](https://github.com/sgl-project/sglang/pull/61562) | @b8zhong | 此前集中内置投机算法平台检查时遗漏了 CLOVER：CudaSRTPlatform.capabilities.supported_speculative_algorithms 未包含 CLOVER，导致 Clover 在 CUDA 上也通不过 handle_speculative_decoding；本 PR 补上注册并修补 test_clover。 |
| [#61380](https://github.com/sgl-project/sglang/pull/61380) | @bingxche | 此前移除 grouped conv 开关后，使用分组卷积 DFLASH draft 的服务器（Muse Spark、Kimi-K3.1、GLM-5.3、LiLiCorr）启动即报 DFlashGroupedConv 没有 fused 属性的 AttributeError；本 PR 停止读取已被移除的标志。 |
| [#61369](https://github.com/sgl-project/sglang/pull/61369) | @metamergebot | SGLANG_ZMQ_ALLOWED_PEERS 与 SGLANG_ZMQ_SOURCE_IP 已让 TCP 绑定的 IPC socket 只接受白名单内的对端地址，但张量并行跨节点时 shm_broadcast.py 的 MessageQueue 绑定的 XPUB 遗漏在外；本 PR 把 ZMQ peer 白名单应用到该跨节点 XPUB。 |
| [#61324](https://github.com/sgl-project/sglang/pull/61324) | @metamergebot | --sleep-on-idle 下 scheduler 每次在 wait_request 中最多停一秒，请求环上的推送可提前结束等待，但模型包经自有 channel 排队的工作无法唤醒，空闲副本上的请求、abort 或控制调用可能被延迟；本 PR 为 rust-server 暴露 scheduler waker。 |

#### KV 缓存与 HiCache

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#61325](https://github.com/sgl-project/sglang/pull/61325) | @metamergebot | UnifiedTreeCore 为每个节点盖单调递增的访问 tick，并在降级或删除节点时释放 Full 设备 KV，但 sglang-radix-tree crate 之外无法感知这两个事件；本 PR 让嵌入该 core 的模块可观察访问 tick 与 Full 设备 KV 驱逐，例如统计被驱逐 token 的闲置时长。 |
| [#60820](https://github.com/sgl-project/sglang/pull/60820) | @siju-samuel | 统一 radix cache 默认使用 Rust TreeCore（SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=rust），但 _rust_fallback_reason 只放行 cpu 与 cuda，XPU 上服务器会静默回退到 Python TreeCore；该门控已是遗留（Rust binding 不再把设备字符串映射到 tch::Device），本 PR 在 XPU 上启用 Rust TreeCore。 |
| [#58280](https://github.com/sgl-project/sglang/pull/58280) | @alphabetc1 | 聊天模板渲染下一轮时可能省略部分已生成的回答，若 decode 跨过追踪边界，无分支路径上仅有的 level 2 状态可能已越过共享前缀，而混合模型恢复同时需要循环状态与 KV；本 PR 让 mamba 默认同时保留 prefill 与 decode 两类 level 2 checkpoint。 |
| [#57437](https://github.com/sgl-project/sglang/pull/57437) | @kevin-mii | write-back 下 HiCache load-back 后一个 Mamba 状态可能同时占用设备槽位与主机槽位，而主机 LRU 会跳过设备驻留的状态，主机压力下树可能驱逐祖先的唯一副本或在仍有冗余副本时返回空槽位；本 PR 在常规驱逐前回收重复的 Mamba 主机槽位。 |

#### 张量并行、通信与内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59324](https://github.com/sgl-project/sglang/pull/59324) | @htzo | CPU 后端为 TP3 与 TP6 的不均匀分片补 padding，使这些 TP 度可用；正文为 PR 模板，无更多细节。 |
| [#55911](https://github.com/sgl-project/sglang/pull/55911) | @sahirema | 序列并行 prefill 需要在 all-reduce 两半之间保留各 rank 的行块（只 reduce 自己的行、做逐 token 计算再 gather 回去），ROCm 上节点内快速 all-reduce 是 sgl-kernel 的 quick all-reduce；本 PR 为其新增行块 reduce-scatter 与 all-gather 的 JIT 内核。 |
| [#39140](https://github.com/sgl-project/sglang/pull/39140) | @rbrugaro-amd | 按评审把原 +1853/−16 的改动拆分后，本 PR 只保留 Gluon 内核及其测试：gfx950 上融合的 TP4 all-reduce + Gemma RMSNorm + 按组 FP8 量化，连同 HIP IPC peer-pointer 层与 rendezvous 状态（+2612/−0，5 个文件，运行时尚未引用）。 |
| [#55295](https://github.com/sgl-project/sglang/pull/55295) | @Olivert007 | decode_attention_fwd() 仅凭 _is_hip 就在所有 ROCm GPU 上启用 Work-Centric（Lean）Attention decode 内核，而该内核只针对 CDNA3/CDNA4（gfx94x/gfx95x）调优与验证；本 PR 在 RDNA GPU 上禁用 Lean decode 内核以避免 LDS 溢出。 |
| [#58674](https://github.com/sgl-project/sglang/pull/58674) | @Betelgeu | SmallFieldCopyPlan.__call__ 用 torch.tensor(desc, dtype=torch.int64) 分配主机描述符时未指定 device=cpu，在 CUDA 默认设备下描述符不在 CPU，而两个 C++ host launcher 都要求连续的 CPU int64 向量且下一行调用 .numpy()；本 PR 让描述符保持在 CPU。 |
| [#61179](https://github.com/sgl-project/sglang/pull/61179) | @metamergebot | get_rope() 在 with torch.device(...) 块内创建 cos_sin_cache，但 _ensure_cos_sin_cache_length、_extend_yarn_cache 与全量缓存重建等扩展路径在该上下文之外运行，使 _compute_inv_freq 落到加速器上；本 PR 在扩展 cos_sin_cache 时按缓存所在设备计算 inv_freq（带 npu 标签）。 |
| [#54728](https://github.com/sgl-project/sglang/pull/54728) | @tnguyeng | gfx942 上 Quark MXFP4 MoE 以 W4A16 走 triton_kernels.matmul，其 tile 选择沿用通用 AMD 规则（num_warps = 2 if m <= 16 else 8，block_k = 128），本 PR 为 MiniMax-M3.1-Flash 调优 gfx942 的 W4A16 MoE GEMM tile。 |

#### 多模态与 diffusion 管线

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#61137](https://github.com/sgl-project/sglang/pull/61137) | @mickqian | 开启 --mm-preprocess-cache-size-mb 时，QwenVLImageProcessor 存储并传输 temporal_patch_size=2 复制后的 BF16/FP32 patch 张量（Qwen3-VL/Qwen3.5/Qwen3.6 上每张 1080p 图像 23.91 MiB BF16 或 47.82 MiB FP32，Qwen2.5-VL 为 24.14/48.28 MiB）；本 PR 为单帧图像改为打包无损 uint8 patch。 |
| [#60351](https://github.com/sgl-project/sglang/pull/60351) | @JustinTong0323 | 同一截图可能出现在多轮或并发请求中，token 空间处理可在周围 prompt 变化时复用图像特征；本 PR 新增按图像的预处理缓存（带 single-flight），服务端把 --mm-preprocess-cache-size-mb 预算切分给各 tokenizer worker，设为 0 时禁用，视频与音频不缓存。 |
| [#58842](https://github.com/sgl-project/sglang/pull/58842) | @mickqian | 在 Qwen-VL、ERNIE 4.5 VL、MiMo V2 与 Cosmos3 Edge 四个处理器之间共享像素预算计算，并让 ERNIE 复用 Qwen 的帧采样（保留 ERNIE 的 16–180 帧默认值与显式覆盖）。 |
| [#58847](https://github.com/sgl-project/sglang/pull/58847) | @mickqian | Gemma 4 复制了 Gemma 3n 的本地音频注意力实现，本 PR 让二者共享 windowing、相对分数与掩码注意力代码，生产代码减少 368 行，并新增对比稠密参考实现的 CPU 回归测试。 |
| [#61027](https://github.com/sgl-project/sglang/pull/61027) | @mickqian | 把上传与远程图像输入助手从 runtime/entrypoints/openai/utils.py 拆到 media_input.py，把相机与网格助手从 runtime/utils/ 移入 runtime/geometry/，并把 Hunyuan3D 专用输入处理器与 checkpoint 别名移入独立的 pipelines 目录。 |
| [#58689](https://github.com/sgl-project/sglang/pull/58689) | @Napkin-AI | NPU 上移除 diffusion 的遗留 attention 实现并统一 MindIE-SD 集成；正文为 PR 模板，细节未验证。 |
| [#55084](https://github.com/sgl-project/sglang/pull/55084) | @Allor-maker | 通过共享的 light-decoder 接口支持来自 ModelTC/LightVAE 的轻量 MiniMax-H3 解码器，与完整 VAE 并存，每个请求可在原始与轻量解码器之间选择，同时保留原编码器与音频 VAE。 |
| [#31326](https://github.com/sgl-project/sglang/pull/31326) | @gjsheu | 仅限制图像数量或原始像素数无法准确反映 ViT 显存消耗，多张小图的请求可能安全而少量高分辨率图的请求可能超限（正文在此截断）；本 PR 新增按请求与 prefill batch 的 ViT patch 上限。 |

#### 量化与权重加载

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58563](https://github.com/sgl-project/sglang/pull/58563) | @zhouyiyang9508 | ModelOptFp4LinearMethod（modelopt_quant.py）在 NVFP4_AWQ checkpoint 上有两个 bug：create_weights() 把 1D 的逐输入通道 pre_quant_scale 注册为 ModelWeightParameter(..., input_dim=0, output_dim=0)，而 ModelWeightParameter 继承 _ColumnvLLMParameter 导致分片问题（细节在正文截断处）；另一个涉及 Marlin 缩放，本 PR 一并修复。 |
| [#52222](https://github.com/sgl-project/sglang/pull/52222) | @xuebwang | llm-compressor 量化的 Kimi-K3.1 VLM checkpoint 无法加载，原因有两处小缺口：其一是 KimiK3ForConditionalGeneration.__init__ 缺少 CompressedTensorsConfig.quant_description（VLM 前缀门控），其二与 FP8 shared experts 相关；已在 8×H20G TP8 上用真实 checkpoint 端到端验证。 |
| [#56043](https://github.com/sgl-project/sglang/pull/56043) | @hashd1ve | --load-format dummy 需要最大 FP8 权重 3 倍的空闲显存：uniform_ 不支持 FP8，initialize_dummy_weights 要先把整个权重拷成 float16（2 倍）再转成第二个 FP8 张量（1 倍）后拷回；本 PR 限制 dummy FP8 权重初始化的内存占用。 |
| [#50376](https://github.com/sgl-project/sglang/pull/50376) | @misha-chertushkin | RTX PRO 6000 Blackwell（SM120，96 GB）上 gpt-oss-120b 以默认选项无法启动：加载权重后 avail mem 仅 11.70 GB，报加载的权重未给 KV cache 留下 GPU 内存；本 PR 让每个 post-load hook 之后把被替换的权重归还设备。 |

### B2 · 公共模块 · 新提出（119）

**[#61577](https://github.com/sgl-project/sglang/pull/61577) [Perf] tokenizer_manager: Cut CPU time per streamed token in the HTTP process**　`🆕`　`@LDD19`

tokenizer_manager 降低 HTTP 进程处理每个流式 token 的 CPU 时间，把可按请求或按批次完成的工作外提；在单张 RTX 3080 上以 64 路并发运行 Qwen3-0.6B，/v1/chat/completions 吞吐提升 28%，另一接口提升 19%；main 上该场景 HTTP 进程忙碌率达 95%–99%。

**[#61605](https://github.com/sgl-project/sglang/pull/61605) [Perf] [NVIDIA] fp8_gemm: Use a 256x128x128 tile for M > 256 on SM100**　`🆕`　`@builtin-pb`（标签 sgl-kernel）

SM100 上 fp8_scaled_mm 对 M > 256 的形状把 CUTLASS tile 从 256x128x64 改为 256x128x128（与 vLLM 在 vllm-project/vllm#19566 的选择一致），B300 上最高提速 12% 且输出逐字节一致；改动只有一个常量。

**[#61630](https://github.com/sgl-project/sglang/pull/61630) [Fix] [NVIDIA] moe: Load all packed zero points per Marlin K tile**　`🆕`　`@LIUYellowBlack`（标签 jit-kernel）

修复非对称 Marlin MoE 在一个 K tile 跨多个量化组时静默返回错误结果的问题：例如 AWQ group size 32 下 64 宽的 K tile 需要两行打包 zero point，原实现只启用了一行线程；本 PR 按 K tile 加载全部打包 zero point。

**[#61610](https://github.com/sgl-project/sglang/pull/61610) [Fix] cuda-graph: Add opt-in isolated prefill capture pools**　`🆕`　`@ketor`

Breakable prefill 捕获在共享 CUDA graph mempool 中对断点张量只保留弱引用，后续捕获桶可能重新划分已被释放、但更早的桶回放时仍要读取的内存块，导致静默输出损坏（关联 issue 37606）；本 PR 新增可选的隔离 prefill 捕获内存池。

**[#61653](https://github.com/sgl-project/sglang/pull/61653) / [#61652](https://github.com/sgl-project/sglang/pull/61652) Blackwell（SM100/SM103）通信与 MXFP4 MoE 内核扩展**　`🚧`　`@lizhongliang1031`（均为草稿，标签 jit-kernel）

61653 在 Kimi-K3 / Kimi-K3.1 TP=8 服务中把 Attention 到 FFN 边界的 NVLS pull all-reduce 与 AttnRes 融合改为 SM 分区的宏波实现，并启用 SM100/SM103 分发，该边界是 MoE 之后第二大的非 GEMM 瓶颈，占 decode ActiveGPU 时间的 10.8%–13.0%、8K prefill 的 15.3%；61652 把原生 Blackwell 交错 MXFP4 MoE 内核推广到 TP/EP 形状，并把 decode MoE 扩展到 M=512。

**[#61547](https://github.com/sgl-project/sglang/pull/61547) mem_cache：为 SupernodeLinker 增加 Mooncake GPUDirect RDMA PeerTransport**　`🆕`　`@yz-wqf`

SupernodeLinker（#56963）此前只有节点内 CUDA IPC（nvlink_ipc）与多节点 NVLink FABRIC（nvlink_fabric）两种内置 PeerTransport；本 PR 新增基于 Mooncake 的 GPUDirect RDMA 传输，使标准 InfiniBand 或 RoCEv2 集群上的对等引擎也能跨节点共享 GPU 驻留的 L1 KV cache。

**[#61539](https://github.com/sgl-project/sglang/pull/61539) / [#61540](https://github.com/sgl-project/sglang/pull/61540) / [#61537](https://github.com/sgl-project/sglang/pull/61537) / [#61541](https://github.com/sgl-project/sglang/pull/61541) / [#61542](https://github.com/sgl-project/sglang/pull/61542) / [#61543](https://github.com/sgl-project/sglang/pull/61543) Supernode 对等传输与外部预取准入系列（Shunkangz，均属 #60124 系列）**　`🆕`　`@Shunkangz`

对等传输系列的后两个：61539 在部分驱逐时保护 pinned KV slot，61540 在 peer 读取失败时回退到 storage 重试（系列首个 61538 已合入，见 B1；61537 为被其取代的草稿）；预取准入三部曲均为草稿：61541 在预取驱逐前统一 KV 与 Mamba 容量口径，61542 用 rank 同步的 lookahead 窗口限制外部预取，61543 在准入后重试被拒绝或被驱逐的预取。

**[#61514](https://github.com/sgl-project/sglang/pull/61514) / [#61511](https://github.com/sgl-project/sglang/pull/61511) act-and-mul 在输入输出行不满足 16 字节对齐时回退原生实现（同一 issue #60570 的两个修复）**　`🆕`　`@under-stand / @greatwaves11`

SiluAndMul 与 GeluAndMul 把非连续、基址非 16 字节对齐或行字节数不能被 16 整除的张量送入 sgl_kernel，触发 pointers must be multiple of 16 bytes 或 CUDA misaligned address 错误；两个 PR 分别在调用前检查对齐条件并回退到原生 PyTorch 实现。

**[#61505](https://github.com/sgl-project/sglang/pull/61505) scheduler：流水线并行的 PD 分离 prefill worker 支持 prefill 合并**　`🆕`　`@jackychris`

分离式 prefill worker 可以短暂等待以合并一批突发请求，但在流水线中返回空 batch 会占用一个 microbatch 槽位，各阶段独立轮询还可能让下游空等；本 PR 让第一阶段决定何时放行合并后的批次，并同步下游阶段。基于 #61450。

**[#61353](https://github.com/sgl-project/sglang/pull/61353) [Perf] mem_cache: Trim the sliding window of requests that finish in their prefill**　`🆕`　`@bingxche`

请求在 prefill 阶段即完成时，写入 unified radix tree 的检查点会裁剪其滑动窗口；AgentX 并发 1024 整小时测试中总吞吐 +17%、p90 交互延迟 -4%，收益主要集中在前 40 分钟。

**[#61434](https://github.com/sgl-project/sglang/pull/61434) [Perf] DP: Add opt-in prefill-token-aware DP load balancing**　`🆕`　`@Heisenberg-Yin`

attention DP 下同步 prefill 以最忙 rank 为准，round_robin 等策略会让 64K-128K 的长 prompt 连续堆到同一 rank；本 PR 新增可选的按 prefill token 数感知的 DP 负载均衡。

**[#61442](https://github.com/sgl-project/sglang/pull/61442) [Fix] attention: Triton sliding-window decode attends one key fewer than prefill**　`🆕`　`@adubey-ai`

修复 --attention-backend triton 下滑动窗口层 decode 只关注 W-1 个 key 而 prefill 关注 W 个的静默错误，与 FlashInfer、torch_native 及 Hugging Face 对齐；此前每个 decode 步的 logits 都略有偏差。

**[#61363](https://github.com/sgl-project/sglang/pull/61363) [Fix] pd: Make NIXL transfers synchronous like Mooncake**　`🆕`　`@livingshade`

NIXL helper 返回句柄由 worker 收集轮询，helper 发出 DCP target 写入后若创建 draft transfer 失败会丢失 target 并错误确认；本 PR 让 NIXL 传输像 Mooncake 一样同步完成。

#### function_call 解析器：参数值内出现结束标签时被截断

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61677](https://github.com/sgl-project/sglang/pull/61677) / 🆕 [#61663](https://github.com/sgl-project/sglang/pull/61663) / 🆕 [#61662](https://github.com/sgl-project/sglang/pull/61662) | @greatwaves11 / @ceshihao | 61677 修复 ZyphraXmlDetector（--tool-call-parser zyphra_xml）在参数值内出现 function 或 zyphra_tool_call 结束标签时解析提前停止 / 61663 修复 K2V3Detector（k2_horizon）在参数值含有 ifm tool_call 结束标签字面量时被截断 / 61662 修复同一 K2V3Detector 在打开的 ifm arg_value 内出现结束标签时整个调用丢失、流式路径还会剥离后续 chunk 的空格 |
| 🆕 [#61654](https://github.com/sgl-project/sglang/pull/61654) / 🆕 [#61646](https://github.com/sgl-project/sglang/pull/61646) / 🆕 [#61641](https://github.com/sgl-project/sglang/pull/61641) | @greatwaves11 / @he-yufeng / @shwethabhandary | 61654 修复 MiMoDetector 在打开的 parameter 块内出现 function 或 tool_call 结束标签时函数体提前结束 / 61646 修复 MiniMax-M2 解析器把参数字符串中的 invoke 或 minimax tool_call 结束标签误判为调用结束 / 61641 修复 Lfm2Detector 在带引号字符串中出现 tool_call_end 特殊 token 时非流式与流式两条路径都提前截断 |
| 🆕 [#61627](https://github.com/sgl-project/sglang/pull/61627) / 🆕 [#61626](https://github.com/sgl-project/sglang/pull/61626) | @greatwaves11 / @v0ropaev | 两个 PR 修复同一问题（issue 61623）：GLM-4.5 / GLM-4.6 的 Glm4MoeDetector 与 Ling3Detector 在 arg_value 内出现字面 tool_call 结束标签时参数被丢弃、流式输出破损 JSON / 61627 调整非流式正则与流式截断逻辑 / 61626 让 GLM 与 Ling3 共享调用边界，并在流式路径暂存可能的结束标签直到取值结束 |
| 🆕 [#61584](https://github.com/sgl-project/sglang/pull/61584) / 🆕 [#61568](https://github.com/sgl-project/sglang/pull/61568) | @saitarrun / @Viror-Huang | 61584 修复 LFM2 解析器对带连字符的工具名（如 get-weather）被 Python 当作减法而丢失调用 / 61568 修复 PoolsideV1Detector 把参数值内首个 arg_value 结束标签当作参数边界并静默截断为看似合法的 JSON |

#### 量化：AWQ Marlin 加载修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61658](https://github.com/sgl-project/sglang/pull/61658) | @LIUYellowBlack | 显式 lm_head=true 的 AWQ 检查点在加载任何权重前就失败：AWQ Marlin 路径下 get_quant_method 在构造 ParallelLMHead 时 output_size 尚不存在；本 PR 修复形状检查，并处理补齐词表（如 K=512 对应 504 vocab）的第二处失败。 |
| 🆕 [#61625](https://github.com/sgl-project/sglang/pull/61625) | @LIUYellowBlack | AWQ Marlin MoE 在 group_size=-1（整个输入维度一组）时，AWQMoEScheme.create_weights 仍用 -1 去除两个输入宽度，导致 hidden size 256、本地中间维度 128 的两个专家在加载前报 RuntimeError；本 PR 正确加载逐通道的 scale 与 zero point。 |

#### 通信、分布式与 GEMM 重构

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61632](https://github.com/sgl-project/sglang/pull/61632) | @BBuf | CustomAllReduceV2 的零拷贝 CUDA graph pull 内核（1shot_pull / 2shot_pull）直接在调用方注册的对端指针上归约，却仍按 eager 工作区大小决定阈值；本 PR 把零拷贝 CUDA-graph pull 阈值与 eager 工作区大小解耦。 |
| 🚧 [#61570](https://github.com/sgl-project/sglang/pull/61570) | @b8zhong | Kimi-K3 的 FP32 输出 GEMM 改用 FlashInfer 的 warp split-K 内核，删除仓库内 855 行的 dense_bf16_gemm_warp_splitk.py 拷贝；依赖 flashinfer-ai/flashinfer#11301，正文标注暂勿合并。 |

#### attention 后端与多模态服务

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61639](https://github.com/sgl-project/sglang/pull/61639) | @doge-rgb | NVIDIA SM120/SM121（RTX PRO 6000 Blackwell、GB10）上 --linear-attn-prefill-backend flashinfer 原先因 flashinfer.kda.recurrent_kda 只面向 SM100/103/107 而抛出 ValueError；本 PR 基于 flashinfer-python 0.7.8 及以上版本补上 b12x KDA prefill 支持。 |
| 🆕 [#61597](https://github.com/sgl-project/sglang/pull/61597) | @ZZZHANGYishuo | Hopper 上视觉注意力的默认后端是 fa3，但 sgl-fa3 没有 aarch64 wheel（pyproject.toml 只在 x86_64 安装），GH200 上启动预热的首张图片就会让服务崩溃；本 PR 在没有 FA3 内核时不再默认使用 fa3。 |
| 🆕 [#61622](https://github.com/sgl-project/sglang/pull/61622) | @doge-rgb | --disable-multimodal 按文档应以纯文本方式服务多模态模型，但视觉塔与 VLM 缓存仍被创建并占用资源；本 PR 在该模式下跳过未使用的视觉塔与 VLM 缓存。 |

#### scheduler、内存缓存与 PD 分离

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#61661](https://github.com/sgl-project/sglang/pull/61661) | @westonz7042 | NGRAM 每个外部语料按 external_sam_budget 整除语料数分配草稿节点，语料数超过预算时份额为 0，所有外部语料都停止草稿而 POST /add_external_corpus 仍返回成功（默认预算为 0）；本 PR 拒绝会导致草稿预算为 0 的外部语料。 |
| 🆕 [#61607](https://github.com/sgl-project/sglang/pull/61607) | @Ronnie-Rui | 大多数 decode 步只接受 1 个 token，Req.update_finish_state 却每步都切片 token 列表并走多 token 检查；本 PR 在 tokenizer 与采样参数不变时直接检查最后一个 token 并复用 stop token 集合，保持词表、字符串、token 与长度检查的顺序。 |
| 🆕 [#61588](https://github.com/sgl-project/sglang/pull/61588) | @colman08 | 通过 KVReleaseGate 释放 KV 内存期间，新生成的请求被缓冲到恢复为止，而 AbortReq 只到达活动请求，缓冲中的请求尚未进入 running 或 waiting 队列，scheduler.abort_request 看不到它们导致无法中止；本 PR 在 KVReleaseGate 中处理这些缓冲的纯文本请求。 |
| 🆕 [#61608](https://github.com/sgl-project/sglang/pull/61608) | @sam0532 | PD 分离的 decode 预分配扫描（DecodePreallocQueue.move_preallocated）中，准入预算每次失效重算时 _ReceiveScan 都从头重建 DecodeLoad；本 PR 在同一次扫描内复用 DecodeLoad，避免大准入队列下反复遍历 running 与 transferring 请求。 |
| 🆕 [#61589](https://github.com/sgl-project/sglang/pull/61589) | @sam0532 | 开启 SGLANG_OPT_RELEASE_PREFILL_SWA 时，UnifiedRadixCache 的单窗口 SWA 提前解锁可能释放仍被滞后 checkpoint floor 需要的前缀块锁（如 last_track - W < protected），使淘汰压力下活动窗口覆盖被丢弃；本 PR 增加针对 checkpoint floor 的保护。 |
| 🆕 [#61579](https://github.com/sgl-project/sglang/pull/61579) | @paolagiagnorio576-dot | UnifiedRadixCache 的 release_host_resources() 与 _reset_full() 在销毁 host_pool_group 或重置 tree_core 前没有等待 _fenced_write_acks 中待确认的写回（issue 58450）；本 PR 在主机资源拆除与重置前等待 fenced 写回确认。 |

#### OpenAI 兼容接口与请求管理

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61596](https://github.com/sgl-project/sglang/pull/61596) | @GoldArowana | legacy completions 中，含 UTF-8 字节 C3 A9 的 token 与单字节片段 E9 都显示为 é，经过 #38604 的字节恢复后最高概率候选仍可能丢失分数；本 PR 对重复的 token 文本保留最高 logprob。 |
| 🆕 [#61581](https://github.com/sgl-project/sglang/pull/61581) | @Chosen-David | Completions API 在 echo=true 且 skip_special_tokens=false 时，对以 token ID 给出的 prompt 丢掉特殊 token（如文档边界 doc），JSON 响应与首个流式 chunk 都受影响；本 PR 按参数回显特殊 token。 |
| 🆕 [#61587](https://github.com/sgl-project/sglang/pull/61587) | @Viror-Huang | tokenize 后为空的 prompt 或显式传入的空 token ID 列表，原先在 EmbeddingReqInput 中因访问 input_ids[0] 抛出 IndexError 而非客户端错误（issue 61585）；本 PR 在准入前拒绝零 token 的请求。 |
| 🆕 [#61678](https://github.com/sgl-project/sglang/pull/61678) | @greatwaves11 | model_impl=transformers 后端在初始化时忽略两个配置字段：只读 text_config.logit_scale 而不看 config.logits_scaling（如 Granite 3.1 的 8.0），以及 pooling_type=MEAN；本 PR 让 Transformers 后端正确处理这两项（修复 issue 61666、61667）。 |

#### 投机解码与 PD 分离

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61551](https://github.com/sgl-project/sglang/pull/61551) | htzo | CPU 后端新增 UNO 投机解码支持（正文只有 PR 模板，实现细节未验证）。 |
| 🆕 [#61527](https://github.com/sgl-project/sglang/pull/61527) | nvsamlu | MiMo-V2.6-Pro 以压缩混合滑窗模型为目标、以全滑窗 DFLASH 为 draft，在 --enable-unified-memory 下 PD 分离存在三个问题，首先是无法启动：统一内存只在每个 draft 层都共享目标某一滑窗时才接纳 fused draft；本 PR 让 fused 与 ring 两种 DFLASH draft 都能在 PD 下服务。 |
| 🆕 [#61526](https://github.com/sgl-project/sglang/pull/61526) | nvsamlu | PD decode 在 --enable-unified-memory 下拒绝池容量足以容纳的长 prompt（报 Request prompt exceeds the KV memory budget）：init_req_max_new_tokens 用 prefill_retire_lag 为每个请求的窗口行计价，在 overlap 调度且无前缀等情况下估得过高；本 PR 修正后放行这类长 prompt。 |
| 🆕 [#61465](https://github.com/sgl-project/sglang/pull/61465) | hnyls2002 | 把 HiCacheDraftMode、HiCacheDraftPlan 与 build_hicache_draft_plan 从 speculative/base_spec_worker.py 迁到 mem_cache/hicache_draft_plan.py，消除 kv_cache_builder.py 与 hicache_auto_size.py 对 speculative 的反向依赖，并把 EagleDraftWorkerBase 移到 eagle_worker_common.py 以精简 BaseSpecWorker。 |

#### 统一缓存与 HiCache

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61489](https://github.com/sgl-project/sglang/pull/61489) | yueming-yuan | UnifiedRadixCache._checkpoint_into_tree 只对未完成请求执行窗口外滑窗 slot 的主动回收（comp.free_out_of_window_slots），请求在未 checkpoint 的区间入树之前就结束时这些 slot 会被泄漏；本 PR 对已完成请求同样释放窗口外的 SWA slot。 |

#### MoE 与 EPLB

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#61560](https://github.com/sgl-project/sglang/pull/61560) | Heisenberg-Yin | 草稿，Cov-EPLB 系列（#59330）的独立拆分 PR：周期性 EPLB 重平衡中许多层在一个周期内保持完全相同的物理到逻辑映射，本 PR 在权重与元数据更新时跳过这些未变化的层。 |
| 🆕 [#61559](https://github.com/sgl-project/sglang/pull/61559) | aSleepyTree | topk.py 中的 fused_topk 调用 moe_fused_gate 时丢失 fused shared expert 参数：CUDA 与 Triton 的 softmax 分支（含 packed_out）未传 num_fused_shared_experts、routed_scaling_factor 与 apply_routed_scaling_factor_on_output，CUDA 与 HIP 的 sigmoid 分支也有遗漏；本 PR 补齐转发。 |
| 🆕 [#61484](https://github.com/sgl-project/sglang/pull/61484) | yueming-yuan | 为 H200（SM90）加 Triton 3.8.0 补充 block-FP8 [32, 32] MoE 的调优配置，覆盖 E=48、N=2304（EP=8 下 384 个路由专家）与 E=16、N=2304（EP=8 下投机 draft 层的 128 个路由专家）两种形状，此前它们只能回退到 get_default_config。 |

#### 注意力后端与多模态

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61504](https://github.com/sgl-project/sglang/pull/61504) | jackychris | 多 token prefill 时，从打包的 [T, 3D] 卷积结果拆出的 Q/K/V 视图行距为 3D，上游 FlashKDAKernel 会对每个视图调用 .contiguous()，其 Triton 回退路径还要额外物化 Q 与 K；本 PR 直接写出连续的 Q/K/V 平面供 FlashKDA prefill 使用。 |
| 🆕 [#61482](https://github.com/sgl-project/sglang/pull/61482) | hachimitu-6221 | QSA 稀疏解码与验证在 SM90 上用 BF16 KV 池时走 FA3 paged attention；本 PR 针对未缩放 FP8（torch.float8_e4m3fn）存储的 KV 池新增 int16-pair FP8 split-K 解码内核，直接在 KV 池上读取被选中的 token。 |
| 🆕 [#61503](https://github.com/sgl-project/sglang/pull/61503) | dophuongbich921-design | Kimi 处理器输出的图像网格放在 grid_thws 下，开启任一 ViT patch 上限后 scheduler 会把这些图像当作缺少网格而拒绝；本 PR 让 patch 计数器接受 grid_thws，并在现有 Kimi 测试中检查两种图像计数。 |

#### AMD 与 NPU 后端修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61554](https://github.com/sgl-project/sglang/pull/61554) | WangX0111 | Ascend NPU 上 chunked prefill 与并发解码请求并存时，eager_runner 保留 ForwardMode.MIXED 并经 AttentionBackend.forward 进入 forward_mixed，MiniMax 稀疏注意力层传入的 idx_q、idx_k、idx_v、out_quant 参数在该路径触发问题；本 PR 让混合批改走 sparse extend。 |
| 🆕 [#61497](https://github.com/sgl-project/sglang/pull/61497) | Shan2L | ROCm 上 should_custom_ar 只在 GPU 全互联等条件下才选择 custom all-reduce，但此前仍会执行 IPC 设置；本 PR 在不可能被选中时跳过 IPC setup。该改动曾在 #59995 合入 amd_march，分支重建后不在新历史中，此为重新提交。 |

#### 激活与量化内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61513](https://github.com/sgl-project/sglang/pull/61513) | under-stand | swizzled MXFP8 量化 Triton 内核（mxfp8_swizzled_triton.py、swiglu_mxfp8_swizzled.py、indexed_scale_shift_mxfp8_triton.py）在 block amax 归约时把正负无穷与 NaN 截断或丢弃，得到 E8M0 scale 247 或有限 scale；本 PR 让非有限输入按 IEEE 与 OCP 规范传播为 scale 255，修复 #56469。 |

#### 服务 API、tokenizer 与路由

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61500](https://github.com/sgl-project/sglang/pull/61500) | 38tter | router 此前只在客户端断开时内部中止引擎请求，没有公开的中止路由；本 PR 按 /flush_cache 的模式新增 POST /abort_request（关闭 #6531），请求体与引擎的 AbortRequest 一致，包含 rid 与 abort_all，未知字段被拒绝。 |
| 🚧 [#61478](https://github.com/sgl-project/sglang/pull/61478) | CherryLemon | 草稿：多 tokenizer router 的转发循环在等待下一条消息时会一直持有最后一个成功转发的请求，开启 SHM waiter 跟踪时最后一个子请求也被保留，使 CPU 张量与共享内存句柄在空闲期间无法释放；本 PR 在 router 空闲时释放该请求。 |
| 🆕 [#61475](https://github.com/sgl-project/sglang/pull/61475) | PyExtreme | n 大于 1 时冷 prompt 返回的 cached_tokens 为 prompt_tokens 减 1：_handle_batch_request 先发送 max_new_tokens 为 0 的预热请求缓存前缀，随后各样本命中该前缀并被报告为缓存命中；本 PR 让报告反映 prompt 自身的缓存命中，修复 #61474。 |
| 🆕 [#61463](https://github.com/sgl-project/sglang/pull/61463) | PyExtreme | n 大于 1 且开启流式时，同一响应的 chat 与 completions 分块带有不同的 id，因为每个样本在 TokenizerManager._handle_batch_request 中各自 regenerate_rid，usage 分块则取最后结束样本的 id；本 PR 让整条流式响应保持同一个 response id，修复 #61462。 |
| 🆕 [#61468](https://github.com/sgl-project/sglang/pull/61468) | yuanpengzhang09 | 新版 Anthropic Python 与 TypeScript SDK（如 2.20 及以上）在 tool_runner 等辅助函数中默认使用 Message Threads beta API，首轮发送 thread 为 create，若成功后续会继续发送 continue；本 PR 对此类请求返回 thread_unsupported_request 错误。 |

#### RL 权重同步

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61515](https://github.com/sgl-project/sglang/pull/61515) | ysnlly | FlattenedTensorBucket 把 RL 权重更新张量打包成一段连续 uint8 缓冲并声明支持多 dtype，而接收端的 FlattenedTensorBucket.empty（#39264 引入）会校验 dtype 对齐；本 PR 修复 __init__ 在非连续视图与 dtype 对齐上的两处边界问题。 |
| 🆕 [#61466](https://github.com/sgl-project/sglang/pull/61466) | zy2yyh | WeightUpdater.init_weights_update_group 对已注册的 group_name 会新建进程组并静默覆盖原句柄，使旧通信器无法再被销毁；本 PR 拒绝重复的 group_name，修复 #61448。 |

#### 约束解码、指标与调试工具

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61508](https://github.com/sgl-project/sglang/pull/61508) | hnyls2002 | GrammarManager.get_ready_grammar_requests 在进入轮询循环前检查与 start_time 的间隔，若进程在这之间被抢占或被 GC 暂停超过 SGLANG_GRAMMAR_POLL_INTERVAL，循环一次都不会执行；本 PR 保证每个 tick 至少轮询一次 grammar 队列。 |
| 🆕 [#61558](https://github.com/sgl-project/sglang/pull/61558) | sukurajima-mai | 混合模型的前缀可能在设备或主机上已有完整 KV，却缺少在该深度继续所需的 state，这部分有效输入此前与冷 prefill 无法区分；本 PR 基于 #48248 新增按 admitted chunk 统计的 state-limited prefill token 计数器。 |
| 🆕 [#61485](https://github.com/sgl-project/sglang/pull/61485) | FailureJack | debug_utils.comparator 为 CP 张量的反分片与重排新增 interleave 顺序支持，并在 ParallelAxis 中加入 attn_cp，对应 dumper.py 已记录的 attn_cp_rank 与 attn_cp_size。 |
| 🆕 [#61477](https://github.com/sgl-project/sglang/pull/61477) | zhuzi-z | PD 分离部署中最后一次 Prefill forward 到首次 Decode forward 的长间隔可能来自调度、KV 传输或二者兼有，用单一修正拟合端到端延迟会归因错误；本 PR 为模拟器分别校准 PD 延迟并建模 KV 交接延迟。 |

#### forward_hot_reload 插件

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61496](https://github.com/sgl-project/sglang/pull/61496) | Betelgeu | forward_hot_reload（#53817、#56484）此前以只支持张量并行为由拒绝 num_dp_ranks 大于 1 的部署，而 --attn-dp-size 大于 1 就会抬高该值；本 PR 支持 Attention-DP 与 EP MoE（--attn-dp-size 加 --ep-size）组合下的前向热重载。 |
| 🆕 [#61495](https://github.com/sgl-project/sglang/pull/61495) | Betelgeu | forward_hot_reload 此前只接受进程内的 sgl.Engine，而多数内核评测与基准环境通过 HTTP 运行 python -m sglang.launch_server；本 PR 支持经 launch_server 的 socket 与 CLI，并处理 pause_generation(mode=retract) 后被回收请求留在 waiting_queue 导致 is_fully_idle 一直为假的问题。 |

#### 调度器

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61438](https://github.com/sgl-project/sglang/pull/61438) | @dw2761 | lpm 或 shortest-prefill-first 等 cache-aware 策略下，仅因前一个请求开头 32 个 token 相同就推迟几乎无缓存的请求，却未考虑 in-batch prefix caching 的上限；本 PR 不再误判这类无法复用共享前缀的请求。 |
| 🆕 [#61400](https://github.com/sgl-project/sglang/pull/61400) | @PyExtreme | retract 的请求重新 prefill 时，return_hidden_states 下会把整段重新 prefill 的块当作一个元素追加，导致逐 token 列表中出现矩阵并丢掉最后一个真实向量；本 PR 修复为每个 token 只保留一个 hidden state。 |
| 🆕 [#61367](https://github.com/sgl-project/sglang/pull/61367) | @dmytrodanilenkov | 一次 prefill 准入可能截断两个请求而调度器只记住一个 chunked 请求，另一个会被当作已完成 prefill；本 PR 让以部分 prefill 的 prompt 被接纳的请求直接失败。 |

#### 注意力后端

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61408](https://github.com/sgl-project/sglang/pull/61408) | @under-stand | FlashInfer 的 cascade MergeState 只实例化 head dim 64、128、256、512，_safe_merge_state 此前只检查 1024 线程上限；本 PR 对未实例化的 head dim 回退到 Triton merge_state 并转换 LSE base。 |
| 🚧 [#61385](https://github.com/sgl-project/sglang/pull/61385) | @vincentzed | Mistral Large 5 的 GDPAttnBackend 在 target-verify 模式下逐层重复规划 verify index，本 PR 把 per-batch verify index 规划提升到各 GDP 层之外（draft，待 GPU 复验）。 |
| 🆕 [#61391](https://github.com/sgl-project/sglang/pull/61391) | @liming-study | Intel XPU eager prefill 先构建 token 宽度的 req_to_token gather 再取每个 KV page 的首槽，长前缀命中时仍会生成覆盖全上下文的索引张量；本 PR 直接 gather page 起点。 |
| 🆕 [#61429](https://github.com/sgl-project/sglang/pull/61429) / 🆕 [#61428](https://github.com/sgl-project/sglang/pull/61428) | @sanqiannianyiqian | 61429 修复 AscendTorchNativeAttnBackend 中编码器-解码器自注意力在 varlen extend 批次里用 extend_seq_len_q 截断 KV 范围的问题，改为使用完整 decoder 历史长度 / 61428 修复 alloc_for_decode_default 的 paged 分支按 decoder 长度分配编码器与解码器共用同一行的 KV。 |
| 🆕 [#61377](https://github.com/sgl-project/sglang/pull/61377) | @xdtbynd | 为昇腾 NPU 注意力后端新增 Linear-ReplaySSM decode 支持（正文为模板，仅依据标题）。 |

#### KV 缓存与 HiCache

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61436](https://github.com/sgl-project/sglang/pull/61436) | @PyExtreme | FlexKV layerwise 模式下 _allocate_and_load 从 match_prefix 运行，此时没有请求持有匹配节点的锁，驱逐可能释放该节点而加载的 token 仍挂在其下；本 PR 在 layerwise 加载驱逐期间保持匹配前缀的锁。 |
| 🆕 [#61430](https://github.com/sgl-project/sglang/pull/61430) | @dini-decagon | 默认非确定性模式下 GDN radix-cache 检查点从 bf16 激活 tensor h 拷贝，导致 chunk 不对齐的 prefill 丢失精度；本 PR 把 FP32 前缀缓存检查点直接写入 state pool。 |
| 🆕 [#61374](https://github.com/sgl-project/sglang/pull/61374) | @wojiaobulu | SWAComponent.acquire_component_lock 在锁定前缀短于 sliding_window_size 时锁覆盖整条到 root 的路径并记录 None 哨兵，导致释放时漏掉；本 PR 修复单窗口 SWA 前缀锁的释放。 |

#### 投机解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61402](https://github.com/sgl-project/sglang/pull/61402) | @JustinTong0323 | 为 Hy4.1-flash 加载内置的 DFly2.1 draft 与 logit 校正层，校验 TP 布局并分别解析 draft 与 verification 宽度，这是 Hy4.1-flash Day-0 系列的第 4 个 PR。 |
| 🆕 [#61392](https://github.com/sgl-project/sglang/pull/61392) | @XiaoyuanWang111 | STANDALONE draft worker 沿用了 EAGLE 的左移一位 prefill，而 STANDALONE draft 是不带 hidden state 的普通语言模型；本 PR 让 draft KV cache 保留首个 prompt token。 |
| 🆕 [#61382](https://github.com/sgl-project/sglang/pull/61382) | @mark-zhu-opus | Qwen3-ASR 以 DFLASH 启动时因 Qwen3ASRForConditionalGeneration 缺少 lm_head 等属性报 AttributeError；本 PR 让 Qwen3-ASR 支持 DFlash 投机解码。 |
| 🆕 [#61413](https://github.com/sgl-project/sglang/pull/61413) / 🆕 [#61412](https://github.com/sgl-project/sglang/pull/61412) / 🆕 [#61375](https://github.com/sgl-project/sglang/pull/61375) | @xuhuan51 / @huapingzhang | 61413 为未旋转的 DFlash/DFlash2 draft 做 ModelSlim QuaRot 坐标适配 / 61412 为 Ascend 上的 DFlash 增加双向 SWA、3D RoPE 与融合 KV 及 Triton 路径 / 61375 放开 DFlashWorkerV2 三条 Triton 辅助路径的 is_cuda、is_hip、is_xpu 门控，让声明 supports_triton 的 Ascend NPU 不再回退到慢路径。 |

#### PD 分离、KV 传输与路由

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61460](https://github.com/sgl-project/sglang/pull/61460) | @iwang-1 | ZmqEventPublisher.offset_endpoint_port 会把 tcp://host:0 改成 host:1 并按子串选传输方式；本 PR 保留 port 0 并按 scheme 选择传输。 |
| 🆕 [#61450](https://github.com/sgl-project/sglang/pull/61450) | @jackychris | 让 PD 分离的 prefill worker 支持 prefill coalescing（正文为模板，仅依据标题）。 |
| 🆕 [#61390](https://github.com/sgl-project/sglang/pull/61390) | @ygr9237 | decode 准入拒绝 P/D 对时，load_based 策略会把请求记到并未收到它的 prefill 引擎上；本 PR 改为选中 P/D 对之后才记录 prefill 负载。 |
| 🚧 [#61401](https://github.com/sgl-project/sglang/pull/61401) | @PyExtreme | supervisor 把 Decode 引擎从 controller A 交给 B 后 A 仍能访问监听器，其延迟的 Generate 或 Abort 会被当作正常请求；本 PR 为原生 gRPC 监听器增加可选的 ownership fencing（draft，堆叠于 50785）。 |

#### 服务层：工具调用、采样与 Rust server

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61456](https://github.com/sgl-project/sglang/pull/61456) | @kikuchanjace | Kimi K2 流式输出中带引号的 tool_call_end 结束标记文本会被截断成工具参数，末尾七个字符泄漏到 assistant 内容；本 PR 在流式解析中检查 JSON 引号以保留引号内的结束标记。 |
| 🆕 [#61444](https://github.com/sgl-project/sglang/pull/61444) | @Chosen-David | Pydantic 把 list[Product] 的字段类型放在 $defs.Product 并通过 items.$ref 引用，minimax-m3 解析器此前按无类型处理，导致字符串 null 变成 JSON null；本 PR 保留本地 schema 引用的参数类型。 |
| 🆕 [#61437](https://github.com/sgl-project/sglang/pull/61437) | @AyushRajSinghParihar | MCP 服务器上只要有一个工具带可选嵌套模型参数，sglang serve 的 tool-server 就无法启动；本 PR 接受带 $ref union 与 boolean 属性的 MCP 工具 schema。 |
| 🆕 [#61373](https://github.com/sgl-project/sglang/pull/61373) | @wojiaobulu | Llama32Detector 流式解析对整个 buffer 做单引号到双引号的全局替换，会破坏 JSON 字符串和普通文本；本 PR 避免该损坏。 |
| 🆕 [#61406](https://github.com/sgl-project/sglang/pull/61406) | @AbhilashGade | Rust server 此前拒绝 /generate 的 n 大于 1，本 PR 原生实现并行采样扇出，对应 Rust server 迁移路线图第 15 项。 |
| 🆕 [#61381](https://github.com/sgl-project/sglang/pull/61381) | @ZhengXR-L | Ascend 的 CUDA 兼容层让平台判断不可靠，本 PR 放开 Ascend NPU 的水印参数校验并用现有 PyTorch 实现启用 Gumbel 与 SynthID 文本水印。 |

#### 多模态管线

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61396](https://github.com/sgl-project/sglang/pull/61396) | @phphlio1 | Pillow 解码器对超过 INT_MAX 位宽限制的行抛出空 MemoryError，小体积合法 PNG 会变成服务端错误；本 PR 对过宽图片返回 400。 |
| 🆕 [#61358](https://github.com/sgl-project/sglang/pull/61358) | @AkiYangDev | 32 个请求共享同一未缓存图片时编码只做一次，但 prefill 调度器仍对每次出现探测嵌入缓存；本 PR 记住 pending 的未命中并复用完整嵌入矩阵。 |
| 🆕 [#61383](https://github.com/sgl-project/sglang/pull/61383) | @mark-zhu-opus | MRotaryEmbedding.forward_cuda 此前只在 ROCm 上把 1-D 文本位置送入融合 Triton M-RoPE 内核，NVIDIA 回退到每层约十次小 kernel 启动的 forward_native；本 PR 在 NVIDIA 上也使用融合内核。 |

#### MoE、量化与通信

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61455](https://github.com/sgl-project/sglang/pull/61455) | @JunyuLiao | Hopper 上 Triton MoE runner 在 33 到 256 tokens 时用逐元素加载的 moe_sum_reduce，且只为 top-k 2、4、8、9 展开；本 PR 改用 JIT top-k sum。 |
| 🆕 [#61425](https://github.com/sgl-project/sglang/pull/61425) | @pengmaokun | 独立 up/down tuner 固定读取 100 个快照而 42 层路由层只有 84 个，且按 EP 大小整除全局 expert ID 使所有路由都保持活跃；本 PR 支持重放短 capture 与单个 EP rank。 |
| 🆕 [#61458](https://github.com/sgl-project/sglang/pull/61458) | @LIUYellowBlack | AWQ channelwise 检查点用 group_size=-1 表示整段输入维度为一组，K=128、N=32 时对齐检查放行后分配 packed zero points 报负维度 [-128, 4]；本 PR 在分配权重前解析 group size。 |
| 🆕 [#61357](https://github.com/sgl-project/sglang/pull/61357) | @Kylinny | 4 节点 H20 以 TP32/EP32 加 DeepEP 与 EAGLE 启动时报 NVSHMEM: No more teams available (max = 7)；本 PR 在创建 DeepEP buffer 前抬高 NVSHMEM_MAX_TEAMS 下限。 |

#### CPU 内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61443](https://github.com/sgl-project/sglang/pull/61443) | @AyushRajSinghParihar | shm_allgather_into_tensor 与 shm_alltoall 此前不检查调用方分配的输出张量是否装得下结果，空输出会 SIGSEGV、短输出会越界写；本 PR 补上校验。 |
| 🚧 [#61419](https://github.com/sgl-project/sglang/pull/61419) / 🚧 [#61418](https://github.com/sgl-project/sglang/pull/61418) / 🚧 [#61416](https://github.com/sgl-project/sglang/pull/61416) / 🚧 [#61414](https://github.com/sgl-project/sglang/pull/61414) / 🚧 [#61411](https://github.com/sgl-project/sglang/pull/61411) | @yanbing-j / @yuchengliu1 | Intel cpu-kernels 系列 draft PR：61419 按负载选择并行策略减少小 batch 下的 OpenMP fork/join / 61418 为小输出维度 BF16 linear 增加 AVX-512 内核 / 61416 优化小批量 FP8 GEMM 的字节级转换与权重加载复用 / 61414 按负载均衡 causal extend attention 的线程分配 / 61411 增加 tiled FP8 prefill GEMM。 |
| 🆕 [#61379](https://github.com/sgl-project/sglang/pull/61379) | @lurui1997 | silu_and_mul 等 CPU activation 内核在检查空输入前就做 numel() 除以 size(-1)，size(-1) 为 0 时得到 0 除以 0；本 PR 先做空输入守卫。 |
| 🆕 [#61371](https://github.com/sgl-project/sglang/pull/61371) | @Qi18 | fused_linear_sigmoid_mul 此前未校验 post_mul_mat 的 rank、最后一维连续性与行数，并把其步长传入 weight_packed_linear_kernel_impl；本 PR 支持带步长的 post_mul_mat。 |

#### 启动器、IPC 与工具

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61404](https://github.com/sgl-project/sglang/pull/61404) | @zwj110610 | world size 能被节点数整除仍可能得到错误的 rank 范围，TP=2、PP=3 两节点时会丢掉最后一个 stage；本 PR 让启动器拒绝跨节点不均匀的 pipeline stage 划分。 |
| 🆕 [#61441](https://github.com/sgl-project/sglang/pull/61441) | @littlefatfat | tools/sglang-simulator 补齐三处缺口：PP 大于 1 时 SGLANG_ENABLE_PP_PD_LOCAL_RESULT 的本地结果 PD 交接、CPU Mamba stub 与逐步 draft profile 拟合。 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| 🆕 [#61586](https://github.com/sgl-project/sglang/pull/61586) | NPU：Ascend 950 上 Qwen4-35B-A3B 的专家缓存 | 在单卡 Ascend 950PR（128 GB HBM）与 950DT（96 GB HBM）上运行 BF16 Qwen4-35B-A3B（约 106 GB）时，MoE 专家约 62 GB 与 PLE n-gram 表约 35 GB 挤压并发与 KV cache 容量；本 PR 加入 ACLGraph 友好的 DDR 到 HBM 专家缓存、2 跳预取、先验种子与 WAIT 准入。 |
| 🆕 [#61670](https://github.com/sgl-project/sglang/pull/61670) / 🆕 [#61651](https://github.com/sgl-project/sglang/pull/61651) / 🆕 [#61642](https://github.com/sgl-project/sglang/pull/61642) / 🆕 [#61659](https://github.com/sgl-project/sglang/pull/61659) | diffusion 管线融合内核批次 | ABot-World-Iris DiT+VAE 融合（B200 E2E −33.55%）、SANA-Video 线性注意力与 AdaLN 融合（−32.7%）、SANA-Video2 融合内核加 SM90 FA3（lossless −15.7%、high −46.3%）、Hopper SM90 按形状选择 FP8 GEMM 后端（2K −14.25%，逐字节一致） |
| 🆕 [#61675](https://github.com/sgl-project/sglang/pull/61675) / 🆕 [#61644](https://github.com/sgl-project/sglang/pull/61644) / 🆕 [#61615](https://github.com/sgl-project/sglang/pull/61615) / 🆕 [#61611](https://github.com/sgl-project/sglang/pull/61611) / 🆕 [#61616](https://github.com/sgl-project/sglang/pull/61616) / 🆕 [#61624](https://github.com/sgl-project/sglang/pull/61624) / 🆕 [#61637](https://github.com/sgl-project/sglang/pull/61637) / 🆕 [#61621](https://github.com/sgl-project/sglang/pull/61621) | diffusion：DiT 块融合 | LongLive-2.0、LingBot-World、HunyuanVideo、Helios、Kandinsky6、MOVA、Joy-Image、SenseNova-U1.5-8B-MoT 八个 DiT 的 QKV、QK-Norm+RoPE、GELU 与跨块残差归一化逐位一致融合（LongLive-2.0 B200 E2E −2.13%） |
| 🆕 [#61655](https://github.com/sgl-project/sglang/pull/61655) / 🆕 [#61638](https://github.com/sgl-project/sglang/pull/61638) / 🆕 [#61617](https://github.com/sgl-project/sglang/pull/61617) / 🆕 [#61618](https://github.com/sgl-project/sglang/pull/61618) / 🆕 [#61619](https://github.com/sgl-project/sglang/pull/61619) / 🆕 [#61628](https://github.com/sgl-project/sglang/pull/61628) / 🆕 [#61566](https://github.com/sgl-project/sglang/pull/61566) | diffusion：SM90 FA3 与 CUDA Graph | Qwen-Image-Layered、LongCat-Image、Qwen-Image、LTX-2、HiDream-O1、ERNIE-Image 提示编码器与 Anima（SM100+）启用 FA3、CUDA graph 与 BCG 捕获 |
| 🆕 [#61669](https://github.com/sgl-project/sglang/pull/61669) / 🆕 [#61660](https://github.com/sgl-project/sglang/pull/61660) / 🆕 [#61613](https://github.com/sgl-project/sglang/pull/61613) / 🆕 [#61612](https://github.com/sgl-project/sglang/pull/61612) / 🆕 [#61590](https://github.com/sgl-project/sglang/pull/61590) / 🆕 [#61576](https://github.com/sgl-project/sglang/pull/61576) / 🆕 [#61648](https://github.com/sgl-project/sglang/pull/61648) | diffusion：VAE 解码与视频编码 | AutoencoderDC、ParallelTiledVAE（解码提速 1.95 倍，逐字节一致）、QwenImage、Vidu-S3、HunyuanVideo 的解码快速路径，CudaVideoEncoder 新增 GPU YUV420p 转换与并行 GOP 流式编码 |
| 🆕 [#61565](https://github.com/sgl-project/sglang/pull/61565) / 🆕 [#61604](https://github.com/sgl-project/sglang/pull/61604) / 🆕 [#61578](https://github.com/sgl-project/sglang/pull/61578) / 🆕 [#61599](https://github.com/sgl-project/sglang/pull/61599) / 🆕 [#61609](https://github.com/sgl-project/sglang/pull/61609) | diffusion：FP8/NVFP4 GEMM 与容量估算 | B200 NVFP4 GEMM 默认后端改 cutlass 与 cuDNN、Z-Image 原生 norm 与 QK-RoPE 融合、Qwen-Image-2512 六个 QKV 投影合并为单 GEMM、block-FP8 激活量化内核放开到 SM90/100/120、驻留容量按 FP8 实际 dtype 估算 |
| 🆕 [#61647](https://github.com/sgl-project/sglang/pull/61647) / 🆕 [#61603](https://github.com/sgl-project/sglang/pull/61603) / 🆕 [#61580](https://github.com/sgl-project/sglang/pull/61580) / 🆕 [#61602](https://github.com/sgl-project/sglang/pull/61602) / 🆕 [#61601](https://github.com/sgl-project/sglang/pull/61601) / 🆕 [#61600](https://github.com/sgl-project/sglang/pull/61600) / 🆕 [#61598](https://github.com/sgl-project/sglang/pull/61598) / 🆕 [#61592](https://github.com/sgl-project/sglang/pull/61592) / 🆕 [#61575](https://github.com/sgl-project/sglang/pull/61575) / 🆕 [#61571](https://github.com/sgl-project/sglang/pull/61571) | diffusion：文本编码器、调度器与 CFG 小融合 | LTX-2、Gemma-4-Unified、LingBot-VLA 的文本编码 RoPE，CFG combine，FlowUniPC 多步调度（原每步约 107 次内核启动），VAE swish，pixel refiner，adaLN 与像素归一化等小算子链逐位一致融合 |
| 🆕 [#61640](https://github.com/sgl-project/sglang/pull/61640) / 🆕 [#61606](https://github.com/sgl-project/sglang/pull/61606) / 🚧 [#61635](https://github.com/sgl-project/sglang/pull/61635) / 🆕 [#61574](https://github.com/sgl-project/sglang/pull/61574) / 🆕 [#61593](https://github.com/sgl-project/sglang/pull/61593) / 🆕 [#61569](https://github.com/sgl-project/sglang/pull/61569) / 🚧 [#61664](https://github.com/sgl-project/sglang/pull/61664) | diffusion：多卡通信与驻留 | NVLink IPC 向量化拷贝与 BCG 捕获、Ulysses all-to-all 流水化（CUDA 拷贝引擎与 ROCm SDMA）、MiniMax-H3 TP2×Ulysses2 融合（E2E −1.38%）、Vidu-S3 文本编码器常驻、Intel XPU 逐层卸载按 pinned 内存计费 |
| 🆕 [#61502](https://github.com/sgl-project/sglang/pull/61502) | Kimi K3 MegaMoE 跳过填充掩码 | Kimi-K3 的 MegaMoE 路径传入 valid_token_count 时，mxf4xmxf4 会多出 4 次 masked_fill（routed_input、topk_ids_in、topk_weights_in 与 y），fp8xfp4 还会向 mega_moe_pre_dispatch 传入 num_token_non_padded；本 PR 在所有 CP rank 的行均为有效行的整块交错分片场景下跳过这些掩码操作。 |
| 🆕 [#61520](https://github.com/sgl-project/sglang/pull/61520) | Ascend 超连接小批量 Cube 投影 | Atlas A3 上注意力数据并行可能让 Qwen4 超连接混合在每个 rank 上只剩 8 或 16 行本地数据；本 PR 新增环境变量开关，让用户在输入受支持时选择启用 sgl-kernel-npu#1327 提供的专用投影实现。 |
| 🆕 [#61555](https://github.com/sgl-project/sglang/pull/61555) | Ascend HCCL 集合通信 dim-0 分片 | Ascend NPU 长上下文 prefill（如 TP8 下 64k token prompt）时，GroupCoordinator 中过大的连续 all_reduce 与 all_gather_into_tensor 载荷会引发 HCCL 延迟尖峰或停滞；本 PR 为 HCCL 集合通信增加可选的 dim-0 分片，把单个集合操作拆到设备友好的载荷大小。 |
| 🆕 [#61548](https://github.com/sgl-project/sglang/pull/61548) / 🆕 [#61535](https://github.com/sgl-project/sglang/pull/61535) / 🆕 [#61534](https://github.com/sgl-project/sglang/pull/61534) / 🆕 [#61533](https://github.com/sgl-project/sglang/pull/61533) / 🆕 [#61532](https://github.com/sgl-project/sglang/pull/61532) / 🆕 [#61531](https://github.com/sgl-project/sglang/pull/61531) / 🆕 [#61530](https://github.com/sgl-project/sglang/pull/61530) / 🆕 [#61525](https://github.com/sgl-project/sglang/pull/61525) / 🆕 [#61524](https://github.com/sgl-project/sglang/pull/61524) / 🆕 [#61522](https://github.com/sgl-project/sglang/pull/61522) / 🆕 [#61521](https://github.com/sgl-project/sglang/pull/61521) / 🆕 [#61519](https://github.com/sgl-project/sglang/pull/61519) / 🆕 [#61518](https://github.com/sgl-project/sglang/pull/61518) / 🆕 [#61516](https://github.com/sgl-project/sglang/pull/61516) | diffusion bit-exact 单内核融合 14 连 | nankingjing 把文本与视觉编码器的 RMSNorm 与 RoPE、LTX-2 音视频 VAE、FlowMatch Euler 调度步、GeluAndMul 等 eager 算子链融合为 bit-exact 单内核，减少每层小 kernel 启动与 HBM 往返 |
| 🆕 [#61490](https://github.com/sgl-project/sglang/pull/61490) / 🆕 [#61467](https://github.com/sgl-project/sglang/pull/61467) / 🚧 [#61464](https://github.com/sgl-project/sglang/pull/61464) | 扩散模型服务 | MiniMax-H3 lightvae 预览尺寸修复、会话像素改 uint8 保存（常驻内存约 −75%）、双 DiT 变体权重预取（草稿） |
| 🆕 [#61431](https://github.com/sgl-project/sglang/pull/61431) / 🆕 [#61370](https://github.com/sgl-project/sglang/pull/61370) | 新硬件支持 | 61431 在 T-HEAD SAIL PPU 上为 MiniMax-M3 与 MiniMax-M3.1-Flash 增加 MiniMax Sparse Attention (MSA) / 61370 为 AMD RDNA 4（gfx1200 与 gfx1201）新增融合的 MXFP4 W4A16 Triton MoE 内核，原生 OCP MXFP4 检查点不再报平台不支持。 |
| 🆕 [#61426](https://github.com/sgl-project/sglang/pull/61426) / 🆕 [#61435](https://github.com/sgl-project/sglang/pull/61435) / 🆕 [#61395](https://github.com/sgl-project/sglang/pull/61395) | GPU 调优配置 | 61426 为 L40S 补充 Qwen3 的 block-FP8 GEMM 调优配置，此前该平台没有任何配置 / 61435 为 RTX PRO 5000 72GB 增加 BF16 Triton MoE 调优表，Qwen3-30B-A3B 在 129 tokens 时 fused-expert 延迟从 888 µs 降到 657 µs / 61395 为 GH200 增加 Qwen3-30B-A3B 与 Qwen3.6-35B-A3B 的 FP8 decode 配置，decode 提速 5% 到 8%。 |
| 🆕 [#61352](https://github.com/sgl-project/sglang/pull/61352) / 🆕 [#61360](https://github.com/sgl-project/sglang/pull/61360) | 模型加载与内核正确性修复 | 61352 修复 qwen3.py、qwen3_embedding.py 与 qwen2_vl.py 中 stacked_params_mapping 循环原地覆盖 name，导致 up_proj 误匹配 gate_up_proj 的权重名损坏 / 61360 为 Inkling short-conv 的五个 CUDA JIT 内核补上 bf16x2 的 4 字节对齐检查，避免奇数偏移视图上的未对齐访问。 |
| [#60503](https://github.com/sgl-project/sglang/pull/60503) / [#60502](https://github.com/sgl-project/sglang/pull/60502) | Mistral Large 5：Sparse MQA 的 HiCache 与 CUDA graph | 前者为 Sparse MQA 启用 HiCache L2/L3、Direct Linker 与 PD 分离部署（独立 PR，7 个文件，前置的 Serving、Blackwell 内核与 Mistral 5 核心模型 PR 已合入 main）；后者为文本 prefill BCG 与 Sparse MQA 的 draft-extend 启用 CUDA graph（11 个文件，其中 2 个测试文件）。 |
| [#58854](https://github.com/sgl-project/sglang/pull/58854) | Qwen3-VL/Omni MoE 专家权重加载修复 | Qwen3-VL-MoE 与 Qwen3-Omni-MoE 的加载器在融合张量先于编号专家张量出现时会把整个迭代器切到融合模式，导致专家权重缺失；本 PR 修复该问题并让两个加载器共享代码（净减少 219 行），Omni 还可在没有顶层 num_experts 的情况下加载标准嵌套配置。 |
| [#58580](https://github.com/sgl-project/sglang/pull/58580) | 请求断连清理范围修复 | scheduler 用请求 ID 前缀做组取消，客户端断开 job 时会连带停止 job-1、job_0 等独立请求；本 PR 把断连清理限制到精确的请求 ID，仍允许客户端通过 /abort_request 主动取消整组。 |
| [#57192](https://github.com/sgl-project/sglang/pull/57192) | Blackwell CuTeDSL GDN 内核 NaN 修复 | B200 上以 --linear-attn-backend cutedsl 或 --linear-attn-prefill-backend cutedsl 运行 8k token 的 Qwen3.5 提示词时静默产生 NaN 输出（32/32 请求），而 Triton 的 chunk_gated_delta_rule 在相同输入上为 0 个 NaN；本 PR 在 Sm100 CuTeDSL GDN 内核中用 FP32 前代替换 BF16 Newton-Schulz。 |
| [#55900](https://github.com/sgl-project/sglang/pull/55900) / [#55905](https://github.com/sgl-project/sglang/pull/55905) / [#55907](https://github.com/sgl-project/sglang/pull/55907) | Inkling-2 在 gfx950 上的 AMD 内核修复与调优 | 第一个 PR 修复 router 在非有限值行上返回越界专家 id（负 NaN 排在 -inf 的 padding 之下，选出 N..N+7 即 384..391）导致融合 renorm 越界读取的问题；第二个 PR 让 inkling2_norm_hip.attn_res 的残差读取从每行两次降为一次，并把三次查询的 norm 权重改为视图读取而非每次 torch.stack；第三个 PR 通过 utils/aiter_tuned_tables.py 为 Inkling-2-Small 在 gfx950 TP8 的两个稠密 GEMM 加入树内调优行。 |
| [#47075](https://github.com/sgl-project/sglang/pull/47075) | Kimi-K3 latent MoE up_proj 按 TP8 行切分 | 融合前端的单集合通信路径下，KimiK3MoE 对 latent 与 shared 拼接的扁平 buffer 做一次 all-reduce 后，每个 rank 都跑完整的 latent up_proj（[7168, 3584] bf16）；TP8 下同一 GEMM 在所有 rank 冗余执行，14336 token 时在 MI350X 上每层约 1.1 ms、共 92 个 MoE 层，本 PR 把 up_proj 按 TP8 行切分。 |
| [#35304](https://github.com/sgl-project/sglang/pull/35304) | XPU 新增 NomicBERT 与 InternVL3_5 支持 | Intel XPU 上启用 NomicBERT 嵌入与 InternVL3_5 的 XPU 专用改动；后端无关的修复（保留 SEP 的截断与 fp32 MEAN 池化、Hunyuan qk_norm reshape）另行评审，ModernBERT 已不在本 PR 范围内（main 已自带支持，正文在此截断）。 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（18）

**[#27646](https://github.com/vllm-project/vllm-ascend/pull/27646) [Performance] Reduce DeepSeek V4 peak activation memory with Breakable ACLGraph**　`✅`　`@faceItCalmly`

针对 #27638 报告的 DeepSeek V4 激活显存问题（同时验证 #25751）：vLLM Ascend 已弃用并计划移除 torch.compile 模型路径（RFC #21081），编译图能在中间张量最后使用后将其释放；该 PR 让开启 Breakable ACLGraph 的 DeepSeek V4 降低峰值激活显存（正文在此截断，具体机制与收益数字未验证）。

**[#27605](https://github.com/vllm-project/vllm-ascend/pull/27605) [BugFix][KV Pool] Defer preemption only when AscendStore saves can free blocks**　`✅`　`@shuomaster`

长预填充会在 AscendStore 批量保存仍持有 KV 块最后引用时反复丢失进度，而对每次保存都等待又会在请求自身仍持有已保存块时拖住请求；修复后仅当 AscendStore 保存能释放块时才推迟抢占。在四卡 DeepSeek-V4 DSpark 复现中，开启 Breakable ACLGraph 会使可用量减少（原文在此截断，具体数字未验证）。

**[#22909](https://github.com/vllm-project/vllm-ascend/pull/22909) [Performance][SpecDecode] Support in-place SWA draft decode metadata updates**　`✅`　`@dianWang325`

为原生非压缩 SWA（dsa_v1）草稿解码支持原地更新元数据，从而在 DCP=1 且关闭稀疏 KV offload 时，让 MTP、Eagle、Eagle3 投机解码走融合 ACL 图执行（沿用现有图配置）；每个捕获的草稿子步从当前设备输入刷新 RoPE、KV slot mapping 与 SAS tiling，依赖 #26358（正文截断）。

**[#28013](https://github.com/vllm-project/vllm-ascend/pull/28013) [BugFix][v0.34.0] Rename sparse_flash_mla_metadata to sparse_flash_mla_metadata_vllm (from #25050)**　`✅`　`@JustQJ`（v0.34.0 回移）

将 #25050 回移到 releases/v0.34.0：内置的 Sparse Flash MLA Metadata 算子与 CANN 自带实现存在符号冲突，现把该算子重命名为 sparse_flash_mla_metadata_vllm / SparseFlashMlaMetadataVllm，覆盖 AICPU 注册、ACLNN 入口与构建选择（正文截断）。

#### DeepSeek V4 测试与 nightly 覆盖

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#23650](https://github.com/vllm-project/vllm-ascend/pull/23650) | @Davida1999 | 为 DeepSeek-V4-Flash BF16 direct reload 在 Ascend 950（A5）上新增一条未打包 NPU IPC 回归测试：移除共享模型夹具中过期的 skip 原因，复用现有 TP2 IPC 辅助函数并设置 reload_mode=direct 与 distinct_updates=True，从 dummy 权重启动（正文截断）。 |
| [#23624](https://github.com/vllm-project/vllm-ascend/pull/23624) | @LongbeeRan | 在 DeepSeek_V4_Flash_A5.yaml 的 GPQA 精度用例中加入 spec_decode_acceptance，以 acceptance_rate.benchmark: acc 只在 GPQA 期间统计投机接受率，基线 0.7212、相对容差 0.05；按基准范围采样依赖 main 上已有的支持（正文截断）。 |
| [#27726](https://github.com/vllm-project/vllm-ascend/pull/27726) | @brandonRong | DeepSeek V4 的 KV cache 分组单测在新 pytest worker 中会失败：它向进程级 KVCacheSpecRegistry 查询 MLA spec 对应的 manager，而注册表在此前测试填充前为空，v0.35.0 CI job 已受影响；该 PR 改为在计划内的 cache group 上检查 manager（正文截断）。 |

#### DeepSeek 教程与文档

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28199](https://github.com/vllm-project/vllm-ascend/pull/28199) / [#28200](https://github.com/vllm-project/vllm-ascend/pull/28200) | @zouyida2052 | DeepSeek V4 Flash、V4 Pro 与 V4.1 Flash 教程建议所有 UBoE 部署都切换到 device_uboe，但 MemFabric A5 硬件支持表按服务器型号等作了区分（原文截断），两 PR 据此澄清 MemCache pooling 的 UBoE 设置；28199 为主分支，28200 为 v0.34.0 版本。 |
| [#28149](https://github.com/vllm-project/vllm-ascend/pull/28149) / [#28297](https://github.com/vllm-project/vllm-ascend/pull/28297) | @herizhen | 对五篇模型教程（DeepSeek-V4-Flash、DeepSeek-V4.1-Flash、HY4-Flash、Qwen3.5-27B-Qwen3.6-27B、Qwen3.8-Flash-Next）做纯文档清理，统一术语与产品名并修复失效的锚点链接；28297 是其到 releases/v0.34.0 的手工回移，自动 cherry-pick 因文档分叉而冲突。 |
| [#28384](https://github.com/vllm-project/vllm-ascend/pull/28384) / [#28378](https://github.com/vllm-project/vllm-ascend/pull/28378) | @vllm-ascend-ci | CI 自动翻译（模型 deepseek-v4.1-flash）：28384 为 v0.34.0 分支翻译 16 个文件（含 DeepSeek-V4.1-Flash、GLM5.2 教程 po），28378 为 v0.35.0rc 翻译 4 个文件（含 contribution/ci.po 与 DeepSeek-V4.1-Flash 教程 po）。 |
| [#27604](https://github.com/vllm-project/vllm-ascend/pull/27604) | @luo544852009-max | shared_engram.md（Shared host-backed Engram）与 shared_engram_rdma.md（Shared host Engram over HIXL）两篇指南已发布但未列入 mkdocs.yml 的 nav，读者无法从导航菜单进入；该 PR 将共享 Engram 指南加入站点导航，修复 #27601。 |

#### MLA、MTP、DSpark 相关修复与基线

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#24520](https://github.com/vllm-project/vllm-ascend/pull/24520) | @wang2001-hust | vLLM 用 LoRA 包装投影层后，Ascend MLA/SFA 后端仍可能调用原始层并静默跳过 adapter；修复后在启用 LoRA 时把现有投影注册到 Module 中，使后端绑定到当前投影，并保护混合批次与 absorbed KV-B 更新（正文截断）。 |
| [#23618](https://github.com/vllm-project/vllm-ascend/pull/23618) | @hechengkai | 让 Kimi K3（kimi_linear）的 prefill worker 在 Memcache 后端下复用 MLA 与 KDA 的设备缓冲：默认第 0 层常驻，草稿层不参与轮换；带有用户可见变更的 release note（正文截断）。 |
| [#24980](https://github.com/vllm-project/vllm-ascend/pull/24980) | @LongbeeRan | 为 A2 单机 nightly 用例 Qwen3.5-397B-A17B-w4a8-mtp 启用 spec_decode_acceptance，把 acceptance_rate.benchmark 设为 acc_GPQA，使接受率检查只覆盖 GPQA（复用 #21998 合入的支持）；该用例同时跑 GPQA 精度与独立的性能基准（正文截断）。 |
| [#23853](https://github.com/vllm-project/vllm-ascend/pull/23853) | @LongbeeRan | 更新 GLM-5.2-W4A4C8-DSpark-GQA-A5-V2 单机 A5 nightly 配置的五位置投机接受率基线；模型仍为 ModelScope 仓库 Eco-Tech/GLM-5.2-w4a4c8-mxfp4 并设置 VLLM_USE_MODELSCOPE 为 true（正文截断）。 |

### A2 · DeepSeek 相关 · 新提出（28）

**[#28551](https://github.com/vllm-project/vllm-ascend/pull/28551) [Feature][A5] Support 28-core DeepSeek V4.1 FlashInfer 3-op MLA, MegaMHC, and MegaMoE**　`🚧`　`@zyz111222`（(draft)）

DeepSeek V4.1 快路径（FLASHMLA_MEGA_ATTN_DSV41 三算子 MLA、MegaMHC、MegaMoE）在 28 核 Ascend 950PR（cube_core_num == 28）上此前会阻塞或失败；本 PR 调整 vllm_ascend/third_party/deepgemm.py 的 supports_deepgemm_mega_mhc 与 ops/fused_moe/deepgemm_mega_moe.py 的核数支持判定，使三类 fast path 覆盖该配置。

**[#28505](https://github.com/vllm-project/vllm-ascend/pull/28505) [Performance][Engram] Add an adaptive HBM cache for CPU-offloaded MXFP8 rows on A5**　`🆕`　`@ADaBenxiong`

DeepSeek V4.1 请求即使前缀不同也可能复用 n-gram，CPU 卸载时会反复从主机内存读取同一批 embedding 行；本 PR 为 A5 上的 MXFP8 Engram 表新增可选、有界的 HBM 缓存，缓存从空开始并按在线访问学习。

**[#28518](https://github.com/vllm-project/vllm-ascend/pull/28518) [BugFix][PCP][DSA] Keep short prefills out of decode split under PCP**　`🆕`　`@yangsiqt`

把上游 vLLM 修复（vllm-project/vllm#77145）移植到 vllm_ascend/attention/dsa_v1.py 的 AscendDSAMetadataBuilder：build 与 build_for_drafting 此前都按 decode_threshold 调用 split_decodes_and_prefills，PCP 下短 prefill 会被误分进 decode split，本 PR 予以纠正。

**[#28463](https://github.com/vllm-project/vllm-ascend/pull/28463) / [#28462](https://github.com/vllm-project/vllm-ascend/pull/28462) CANN 自带算子经 HardwareCapability 统一路由（Dsv4 flash 与 glm5.3）**　`🆕`　`@wangyao-i`（(分别替代 #27926 与 #27924)）

引入语义化 HardwareCapability 门控并集中 CANN 自带算子的路由：28463 覆盖 DSA、mHC 与部分 RoPE 算子（Dsv4 flash），28462 覆盖 SwiGLU、SFA/QSFA 与 BF16 Lightning Indexer 算子（glm5.3）。

**[#28524](https://github.com/vllm-project/vllm-ascend/pull/28524) [Feature][Model] Ling 3.3 Flash support on Ascend**　`🆕`　`@sustech-lz`（(新模型支持，含 DSpark 执行)）

在 Ascend 上支持 Ling 3.3 Flash W4A8 在单个 vLLM 实例内完成 prefill 与 decode：适配 Ling 3.3 模型与 checkpoint 加载（YaRN M-RoPE、DSpark、ling3 parser），并新增 CSA、KDA 状态更新与 DSpark 执行的 Ascend 支持（含 A3 CSA 自定义算子）。

**[#28454](https://github.com/vllm-project/vllm-ascend/pull/28454) [Feature][SpecDecode] Support DeepSeek-V4.1 tree speculative decoding**　`🆕`　`@YzTongNiar`

为 DeepSeek-V4.1 在 Ascend A5（Ascend950PR_958d，Model Runner V2）加入零拷贝的 DSpark 树形投机解码，并配套 A5 的 CANNBot-DSL 与 Triton 融合内核；作者称保持与上游 attention 100% 对齐且不改动 vllm 核心。

**[#28430](https://github.com/vllm-project/vllm-ascend/pull/28430) [Feature][A5][MoE] Add MoonEP support for DeepGEMM MegaMoE**　`🚧`　`@hqf08`

为 A5 上的 deep_gemm_mega_moe 后端加入可选的 MoonEP 动态负载均衡（enable_moonep，默认关闭），用于缓解 MoE 路由倾斜时热点专家所在 rank 处理过多、其余 rank 在同步屏障等待的问题；当前为草稿。

**[#28432](https://github.com/vllm-project/vllm-ascend/pull/28432) [BugFix][Engram] Fix same-pod HIXL connections on A2 and clean up failed readers**　`🆕`　`@brandonRong`

修复 A2（910B）上 Engram 的 HIXL 在同一 pod 内两块 NPU 之间误选 HCCS 的问题（即使指定 --fabric roce），此前打开 owner 的 pinned host buffer 会报 HIXL Connect rc=503900，半初始化的 reader 退出时可能 abort；同时清理失败的 reader。

**[#28392](https://github.com/vllm-project/vllm-ascend/pull/28392) / [#28400](https://github.com/vllm-project/vllm-ascend/pull/28400) [Refactor][KV Cache] Use page-interleaved non-contiguous SFA Indexer cache views**　`🆕`　`@recky-c / @Angazenn`

28392 把 SFA Indexer 的 KV cache 运行时视图从分量连续平面 [K0 K1][S0 S1] 改为页交错的非连续分量视图 [K0 S0][K1 S1]，与 DeepSeek DSA 和 Kimi K3/K3.1 的布局一致 / 28400 消除全仓 layer_stride == 0 的 KV cache 描述符，改为用正 layer_stride 表达真实物理布局以匹配上游 vLLM Core 契约；其正文首个条目以 DeepS 开头（数据在此截断，按关键词规则归入 A）。

**[#28360](https://github.com/vllm-project/vllm-ascend/pull/28360) [Performance][DCP] Skip redundant MLA chunked prefill metadata uploads**　`🆕`　`@delabench`

MLA chunked prefill 每次构建元数据都会上传只在 CPU 使用的累计 offsets，DCP 还会重复上传填充后的 rank 本地 KV starts/lengths；改为两个 builder 共享基于 plan_mla_context_chunks 的 CPU 计划，跳过冗余上传。

#### KV pool 布局摘要纳入 indexer 缓存 dtype

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28531](https://github.com/vllm-project/vllm-ascend/pull/28531) / 🆕 [#28486](https://github.com/vllm-project/vllm-ascend/pull/28486) | @jiangyinzuo / @fgyeu | 两 PR 均修复 #28455：layerwise KV pool 布局摘要此前忽略 attention_config 与解析后的 KVCacheSpec dtype，28531 把解析后的 KV cache spec 格式纳入三个带摘要的布局辅助函数，28486 把 KV cache dtype 与量化 scale 布局（如 indexer_kv_dtype 落到 DeepSeek V4、GLM5-Next、SFA indexer 模型的 indexer cache spec）纳入 key 布局摘要，避免共享 KV pool 的部署使用错误布局。 |

#### Qwen4Exp QSA indexer 分页

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28545](https://github.com/vllm-project/vllm-ascend/pull/28545) | @dlsccc | Qwen4 INT8 QSA 在开启 KV transfer 且用户未指定 --block-size 时，LightningIndexerV2 每页只选 32 个压缩 key；本 PR 改为 prefill 与 decode 均默认每页 128 个 key（4 倍压缩下每页覆盖 512 个逻辑 token），复用现有算子二进制（draft）。 |

#### DeepSeek 相关文档、配方与测试

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28544](https://github.com/vllm-project/vllm-ascend/pull/28544) / 🆕 [#28543](https://github.com/vllm-project/vllm-ascend/pull/28543) | @mamashengde | 28544 通过共享 remove_env 列表让 ascend_910b、ascend_910c、ascend_950dt 预设生成的启动脚本省略 Qwen3.5-397B-A17B 基础配方全局设置的两个 DeepGEMM 变量与 SSM 卷积状态布局变量 / 28543 从 v0.34.0 文档的 A3 W4A8C8 Prefill 与 Decode 脚本中删除 export VLLM_SSM_CONV_STATE_LAYOUT=DS，两个 PD 角色改用运行时默认布局。 |
| 🆕 [#28467](https://github.com/vllm-project/vllm-ascend/pull/28467) | @Shelleyaaa | 在 nightly_config.yaml 的 a3.double_node（size 2）下新增 DeepSeek-V4.1-Flash-w4a8 的 A3 双节点 PD KV pool 用例，后端为 memcache。 |

#### DeepSeek-V4.1-Flash 文档

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28420](https://github.com/vllm-project/vllm-ascend/pull/28420) / 🆕 [#28366](https://github.com/vllm-project/vllm-ascend/pull/28366) / 🆕 [#28367](https://github.com/vllm-project/vllm-ascend/pull/28367) | @Zhaocen / @hansonchenmin | 28420 说明 DeepSeek-V4.1-Flash 指南中 SWA replay 参数在不同版本镜像下的兼容性，旧镜像照抄 main 分支命令会遇到 unrecognized arguments / 28366 从 A2 DSpark 示例的 --speculative-config 中去掉草稿模型的 enforce_eager，因为 init_cudagraph_manager 会把 truthy 的 enforce_eager 变成 CUDAGraphMode.NONE，使草稿模型只能 eager 运行 / 28367 为同一改动向 releases/v0.34.0 的回移。 |

#### CI 自动翻译（正文提及 deepseek-v4.1-flash）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28434](https://github.com/vllm-project/vllm-ascend/pull/28434) / 🆕 [#28435](https://github.com/vllm-project/vllm-ascend/pull/28435) | @vllm-ascend-ci / @wjunLu | 两者均为 2026-12-25 的文档自动翻译 PR，正文注明使用 deepseek-v4.1-flash 翻译，按关键词规则归入 A：28434 翻译 20 个文件（dependency_version_management、contribution 等）/ 28435 翻译 32 个 vllm-benchmarks 文档文件。 |

#### 关键词命中但并非 DeepSeek 模型（MTP / DSpark）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28443](https://github.com/vllm-project/vllm-ascend/pull/28443) / 🆕 [#28388](https://github.com/vllm-project/vllm-ascend/pull/28388) / 🚧 [#28371](https://github.com/vllm-project/vllm-ascend/pull/28371) / 🆕 [#28431](https://github.com/vllm-project/vllm-ascend/pull/28431) / 🆕 [#28383](https://github.com/vllm-project/vllm-ascend/pull/28383) | @lijiahang226 / @vogtsw / @zhangjinchi0013 / @LongbeeRan / @hjh288 | 28443 为 GLM-5.4 在 Ascend 上支持 multi-token prediction（正文提及其 MTP 改动，依赖 #28115）/ 28388 针对 A2 BF16 TP2 的 Qwen4 场景，把 QSA LoRA 与 MTP 默认改为仅 decode 图，以规避混合图模式下的 LoRA 非有限输出和 QSA 失败 / 28371 让 Qwen3.5 MoE 的 DFlash 草稿模型在 A3 上可选 FA3，要求 head size 128、无 PCP、PP=1、DCP=1（正文提及 DSpark 保持原状，草稿）/ 28431 为 Step3_7_Flash_W8A8_A5 夜间用例绑定基于 AIME 2026 的 MTP 验收 / 28383 修复 910C PD 分离下 Qwen3.8-Flash-Next decode worker 在关闭前缀缓存时因过期的 mamba_block_size 派生值而在 VllmConfig 构造阶段崩溃的问题（仅架构名 Qwen4ExpMTP 含 MTP 字样）。 |

### B1 · 公共模块 · 已合入（13）

**[#26131](https://github.com/vllm-project/vllm-ascend/pull/26131) [Feature][HiSparse][A5] Support pure-DP PD disaggregation follower URMA prefetch via SHARED+AICPU**　`✅`　`@LinQinLiang`（A5）

基于 #25560，在 Ascend 950（A5）上为纯 DP Decode 启用 HiSparse follower 的 URMA 自动预取：leader 保留上游 C8 融合注意力，follower 在前面各层运行时通过 URMA 回填 KV 行，走 SHARED+AICPU 路径；正文给出 8 × Ascend 950DT（TP1/DP8/EP8）的最新结果（截断，具体数字未验证）。

**[#27686](https://github.com/vllm-project/vllm-ascend/pull/27686) [Performance][KV Pool] Pack shared MemCache DCP shards without 2 MiB padding**　`✅`　`@hechengkai`

去掉共享 layerwise MemCache 对象中 DCP 分片之间的 2 MiB 填充，使分片紧凑排布以节省显存：该填充是 #16498 在 SDMA 写入报 -3102 后加入的，当时分配器按每层平均值整数除法估算分片大小，正文以 78 层 GLM-5.2 分组为例说明（截断，具体机制未验证）。

**[#26535](https://github.com/vllm-project/vllm-ascend/pull/26535) / [#28016](https://github.com/vllm-project/vllm-ascend/pull/28016) 量化权重加载的两处正确性修复**　`✅`　`@Hartwell666 / @spoon1116`

26535：Ascend MX 的 E8M0 scale 字节 128 表示 2.0，按数值拷贝进 uint8 参数会存成字节 2 导致 scale 读错，设备间拷贝还可能报 aclnnInplaceCopy 错误 561103，改走 vLLM 保留字节的 copy_weight_；28016：Ascend 310P 的 deq_scale 以 INT64 存放 FP32 原始位，按数值转换会把小于 1 的 scale 截断为 0，新增 310P 专用 wrap_deq_scale_loader 钩子并挂到 AscendLinearMethod 中的 deq_scale weight_loader。

**[#27054](https://github.com/vllm-project/vllm-ascend/pull/27054) [Performance][KV Cache] Optimize MemCache asynchronous SSD prefetch scheduling**　`✅`　`@Q1uqh`

MemCache 在前缀查找期间发起的 SSD 到 DRAM 异步回填，可能出现 DRAM 地址先于块可读的情况，此时派发请求会卡住 worker 而其他请求已就绪；该 PR 把 #26761 移植到 main，优化异步 SSD 预取的调度，并保留现有 store_tp_size 路由优先级（正文截断）。

#### KV 缓存分配与模型运行器重构

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27942](https://github.com/vllm-project/vllm-ascend/pull/27942) | @recky-c | KVPP 的缓存放置及其单测夹具从旧的 kv_cache_compat 类型迁移到原生 KVCacheLayerConfig / KVCacheGroup（跟随 vLLM PR #61452），属于 #26398 Stage B 的第 4 个 PR；#24213 已删除 vllm_ascend/worker/kvpp_cache.py 并让 worker/v2/kvpp.py 改读附加的配置（正文截断）。 |
| [#23115](https://github.com/vllm-project/vllm-ascend/pull/23115) | @lilillian | 把 Qwen4 / Qwen3.8-Flash-Next（qwen4_exp）迁移到 MRV2 统一描述符 KV cache 分配器（unified_allocate_kv_cache 与 create_kv_cache_runtime_views）及后端运行时视图钩子（get_runtime_shapes_and_dtypes 与 create_cache_component_views），移除旧的 Qwen4KVCacheLayout slab 布局（正文截断）。 |

#### PD 分离与 HiSparse 传输

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27481](https://github.com/vllm-project/vllm-ascend/pull/27481) | @Lethobenthos20 | 当 prefill 与 decode 两端拓扑均为 TP1 时，HiSparse 允许多头 NHD 页，Mooncake 保持其物理页几何并复用通用的整页 Pull/Push 路径；TP 不对等时仍保留 HND 与现有的按 head 分片路径。 |

#### 投机解码与注意力后端

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25807](https://github.com/vllm-project/vllm-ascend/pull/25807) | @shenyunyang | 复用 #26358 合入的 Model Runner V2 草稿图派发逻辑，只改 FA3 元数据构建器及其单测：FA3 需要与各草稿步 KV 长度匹配的调度元数据（tiling），以三个投机 token 的 EAGLE3 为例，草稿 prefill 产出第一个 token（后文截断），该 PR 在融合草稿解码图内刷新 tiling。 |
| [#25324](https://github.com/vllm-project/vllm-ascend/pull/25324) | @Memory-cq-arch | 重新合入 #22900（此前因 CI 未执行而被 #25167 回退，并非代码缺陷），并叠加评审要求的测试夹具、release note 与 builder decode 测试；将上游 #17682 回移到 v0.30.0，仅在 decode 路径跳过多余的 attn mask（正文截断）。 |

#### Batch Invariance 与上游适配

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28129](https://github.com/vllm-project/vllm-ascend/pull/28129) / [#28225](https://github.com/vllm-project/vllm-ascend/pull/28225) | @EliasKaslan | 修复 PyTorch 2.13 下 batch_invariant_ops 的安装，改用 PyTorch 2.13 的 OBS 归档，并在 Ascend A3（TP4）与 A5（TP1）上以全量 BF16 权重通过 batch-invariance 端到端验证；28129 为主分支修复，28225 为其到 releases/v0.34.0 的回移。 |
| [#28354](https://github.com/vllm-project/vllm-ascend/pull/28354) | @submitter-dev | 适配 vLLM main 截至 12 月 24 日的提交（cd32c411），正文表格列出 vllm_ascend/models/mistral5/model.py 等文件对应的上游改动与适配方式（正文截断，其余改动未验证）。 |

### B2 · 公共模块 · 新提出（71）

**[#28535](https://github.com/vllm-project/vllm-ascend/pull/28535) [Bugfix][Compilation] npugraph_ex cache: atomic write to stop `too many values to unpack` after an interrupted compile**　`🆕`　`@RonnieWang0223`

修复 npugraph_ex 编译缓存的启动砖死问题：worker 在写入缓存的 py_code 时被杀会留下截断产物，下次启动在 warmup 阶段报 ValueError: too many values to unpack (expected N)，此前只能手动清 ~/.cache/vllm；改为原子写入。

**[#28521](https://github.com/vllm-project/vllm-ascend/pull/28521) [BugFix][Compilation] Exclude draft-only sizes from the target static kernel range**　`🆕`　`@faceItCalmly`

修复 #28401 的 draft-only 形状触发：FULL_DECODE_ONLY、MTP3 与静态核同时开启时，共享的尺寸列表包含 draft-only 形状，接近 max_model_len 的请求会在所有 worker 上卡住约 180 秒；本 PR 把 draft-only 尺寸排除出 target 静态核范围。

**[#28539](https://github.com/vllm-project/vllm-ascend/pull/28539) / [#28511](https://github.com/vllm-project/vllm-ascend/pull/28511) 集合通信：BF16 TP 的 FP32 gather-reduce 与 PP HCCL 批量传输**　`🆕`　`@yaya159456 / @lijiahang226`（(28511 为 draft)）

28539 修复 #22525：Kimi-K2.6 W4A8 下五个请求各 TP rank 送入首个 attention 输出 reduction 的输入完全一致，但 BF16 AllReduce 输出每次成对不同，现新增可选的 FP32 gather-reduce / 28511 在 Ascend 950 上用线程本地 TorchFunctionMode 收集 PP 的 device send 与 recv，两个及以上操作用 batch_isend_irecv 提交。

**[#28488](https://github.com/vllm-project/vllm-ascend/pull/28488) [Feature][Quantization] Support online W8A16-NZ linear quantization on Ascend NPU**　`🆕`　`@xuanwang0`

基于上游原生 OnlineQuantizationConfig 新增零校准的在线 W8A16-NZ linear 量化，注册 AscendOnlineQuantizationConfig，通过 --quantization-config 指定 linear.weight 为 int8_per_channel_static 且 activation 为 null 来启用。

**[#28457](https://github.com/vllm-project/vllm-ascend/pull/28457) / [#28466](https://github.com/vllm-project/vllm-ascend/pull/28466) 卸载：单卡 A2 的 BF16 专家卸载与 Ascend 950 的 HiSparse FP8 预取**　`🆕`　`@DiWeQi / @liuchengyin777`

28457 面向 64 GiB 的 910B2：Qwen3.6-35B-A3B 的路由专家 BF16 权重占 60 GiB，扩展 ModelRunner 支持 BF16 专家卸载（关联 #27275）/ 28466 为 Ascend 950 新增可选的 FP8 HiSparse refill 路径，索引组的三个 follower 复用 leader 的紧凑 Host 与 Hot 行索引，由 AICPU URMA 发布行对与代数标记，rank 本地轮询器优先提交最近的 follower 并经双端口 CCU 读取分散的 Host 行。

**[#28465](https://github.com/vllm-project/vllm-ascend/pull/28465) / [#28490](https://github.com/vllm-project/vllm-ascend/pull/28490) / [#28554](https://github.com/vllm-project/vllm-ascend/pull/28554) / [#28498](https://github.com/vllm-project/vllm-ascend/pull/28498) EPLB 系列：复用上游状态、迁移围栏与关闭清理**　`🆕`　`@Arno-Barry / @Rockyeast / @RonnieWang0223`

28465 重构 Ascend EPLB 集成以复用上游 EPLB 状态与异步 worker 钩子，叠加在 #28433 之上并保留 HIXL event 围栏 / 28490 把 #28433 cherry-pick 到 releases/v0.35.0rc，用 stream event 围栏专家迁移，修复 TorchNPU 共享任务队列下 stream.synchronize() 等待整个主机队列导致的 EPLB 阻塞 / 28554 在 worker 关闭 EPLB 时回收 STAIR policy 持有的常驻 CPU planner，避免控制 socket 未关闭使子进程存活 / 28498 在 HIXL 初始化回滚也失败时保留并记录原始异常，而不是只抛出 SystemExit。

**[#28361](https://github.com/vllm-project/vllm-ascend/pull/28361) [Feature][Core] Support extensible KV cache on Ascend NPU**　`🚧`　`@floatlibai`

在 Ascend NPU 上支持 --enable-extensible-kv-cache：worker 在 ACLGraph 捕获前预留虚拟地址，按需提交物理 HBM，实现按实测大小分配 KV cache；依赖 vllm-project/vllm#77690 的 Platform.get_vmm_driver_cls 钩子，当前为草稿。

**[#28427](https://github.com/vllm-project/vllm-ascend/pull/28427) / [#28428](https://github.com/vllm-project/vllm-ascend/pull/28428) / [#28429](https://github.com/vllm-project/vllm-ascend/pull/28429) [Feature][ACLGraph] Add execution identity key to ACLGraphWrapper**　`🆕`　`@lhq200`

同一作者提交的 Model Runner V2 基础构件：28427 为 ACLGraphWrapper 增加可选的 execution_identity_fn，使 token 几何相同但固定地址 bank 不同的执行拥有独立的图缓存键 / 28428 新增 BoundedCompletionPool、CompletionLease 和 CompletionPoolExhausted，作为有界异步输出完成的可选构件 / 28429 为混合 attention batch 引入显式、带类型的 cache-writer 归属划分（CacheWriterOwnership）。

**[#28419](https://github.com/vllm-project/vllm-ascend/pull/28419) / [#28370](https://github.com/vllm-project/vllm-ascend/pull/28370) [Performance][Attention] Fuse INT8 QFA quantization and paged KV writes with Triton on A3**　`🆕`　`@qijiajin / @zhangjinchi0013`

两项 A3 上的 Triton 融合：28419 把 INT8 QFA 的三次量化、三次 cache scatter 和 Q descale 转置合并为 AscendQFA3Int8Impl 中的一次 Triton 启动，不再物化中间量化 K/V / 28370 面向 Qwen3.6-35B 的 16 查询头、2 KV 头场景，融合 Q/K 动态量化、校准 V 量化与分页 cache 写入，覆盖 BF16 decode 和投机验证。

**[#28426](https://github.com/vllm-project/vllm-ascend/pull/28426) / [#28404](https://github.com/vllm-project/vllm-ascend/pull/28404) [Feature][Quantization] Support layerwise and direct BF16-to-MXFP8 online weight update on Ascend 950**　`🆕`　`@wang2001-hust`

Ascend 950 的权重更新与预取：28426 支持逐层和直接的 BF16 转 MXFP8 在线权重更新，训练端可经 HCCL 发送完整 BF16 checkpoint，依赖 vLLM #77732 / 28404 修复开启 CPU 预取时的两处失败，分别是 W4A8 MXFP4 的转置 NZ 视图还原到 CPU 时报 ERR01007，以及 W8A8 MXFP8 在 weight_nz_mode=1 下预取初始化失败。

**[#28358](https://github.com/vllm-project/vllm-ascend/pull/28358) [Feature][Attention] Support local HiSparse for GLM-5.4 on Ascend (R05)**　`🆕`　`@LifeOfCoffee`

为 GLM-5.4 在 Ascend 上支持本地 HiSparse（R05），基于 #28115 构建；作者要求仅对照固定的 R01/R02 基线评审 R05 的 HiSparse 改动。

#### KV cache 重构与统一分配

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28529](https://github.com/vllm-project/vllm-ascend/pull/28529) | @zhenwenqi2024 | 把 KV cache 相关模块移出 vllm_ascend/core 目录（重构，正文未补充说明）。 |
| 🆕 [#28528](https://github.com/vllm-project/vllm-ascend/pull/28528) | @zhenwenqi2024 | 重构 Model Runner v2 以复用 core 的 cache pages 并做清理（正文未补充说明）。 |
| 🆕 [#28509](https://github.com/vllm-project/vllm-ascend/pull/28509) | @yzeyu71 | 采用上游 vLLM PR 77794 新增的 Platform.bind_kv_cache_to_layers(kv_caches, forward_context) 钩子，Ascend 侧不再 monkeypatch 内部辅助函数，由硬件插件自行绑定每层 KV cache 视图。 |
| 🆕 [#28470](https://github.com/vllm-project/vllm-ascend/pull/28470) | @Angazenn | 把 Mistral 5（Nano 与 Flash，含文本、多模态与 MTP 变体）迁移到 unified_allocate_kv_cache，并将 mistral5 与 mistral5_mtp 加入 _UNIFIED_KV_CACHE_MODEL_TYPES，同时删除无用的 legacy allocator shim。 |
| 🆕 [#28519](https://github.com/vllm-project/vllm-ascend/pull/28519) | @lilillian | Gemma 4 使用 512 维 full attention 与 256 维滑窗 attention，A2/A3 上 ATB paged-attention 路径要求连续 K/V，block-strided 视图会触发整个 KV pool 拷贝；改为把符合条件的 512 维层路由到 FA3 并启用统一 KV cache。 |

#### KV pool、CoW 与 KV 传输

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28522](https://github.com/vllm-project/vllm-ascend/pull/28522) | @jiangyinzuo | 适配 MemCache 1.5 的配置解析（文档见 #28526）：MemcacheBackend 检查 device_sdma 时支持冒号分隔的分层协议（如 device_sdma:device_rdma），并支持统一的 mmc.conf 配置。 |
| 🆕 [#28501](https://github.com/vllm-project/vllm-ascend/pull/28501) | @Gwatermelon | 部分前缀命中触发的 CoW 块拷贝此前在 Python 中逐 cache group、逐 page view、逐 (src_block_id, dst_block_id) 调用 copy_；改为复用块拷贝计划并批量传输。 |
| 🚧 [#28489](https://github.com/vllm-project/vllm-ascend/pull/28489) | @wangxiaoteng888 | 共享池 PD（#21000）下即使 HBM 前缀命中，producer 仍有新 KV 对象要发布，排空整个发送队列会推迟下一次 tail；本 draft 将 layer save 分组，并让前缀发布与 PD tail 执行重叠（draft）。 |
| 🆕 [#28516](https://github.com/vllm-project/vllm-ascend/pull/28516) | @yangsiqt | 移植上游 vLLM 修复 77129 到 MooncakeLayerwiseConnector：prefill 端此前用 P 自身的 num_speculative_tokens 去扣减 D 的 remote block 数，导致 Mamba speculative scratch 数量不一致。 |

#### MoE 共享专家

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28542](https://github.com/vllm-project/vllm-ascend/pull/28542) | @kitaikuyo421esfj-hub | 针对大型复制式序列并行共享专家，把 Gate-Up 放到现有 side stream 并延后到 routed GEMM 之后执行，复用本地 combine event 重叠 unpermutation 与输出 ReduceScatter，不记录新 event，保留原有 join 与融合 gate/add（draft）。 |

#### Attention 后端与元数据

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28536](https://github.com/vllm-project/vllm-ascend/pull/28536) | @YZYY95K | 修复 #26364：310P 上 model runner v2 对同时含无 KV cache 双向层的 Mamba 混合模型选中 Mamba hybrid state，d3-flash 首个请求查找 language_model.model.layers.3.self_attn.attn 时抛 KeyError；改为为这些层构建 encoder attention metadata。 |
| 🆕 [#28513](https://github.com/vllm-project/vllm-ascend/pull/28513) | @zhangjinchi0013 | 接手 #28419 的评审后续（保留原提交至 b40e267f，二者只合并其一）：在 A3 上用 Triton 融合 INT8 QFA 的量化与 paged KV 写入，并补充 0c8d2e46 的模型级结果。 |
| 🆕 [#28504](https://github.com/vllm-project/vllm-ascend/pull/28504) | @kitaikuyo421esfj-hub | Qwen3.5 MXFP8 prefill 在 QKV split、归一化、旋转位置编码、量化与 cache 写入之间物化多份中间 Q/K/V 张量；本 PR 提供两个 Triton wrapper 把 prefill 准备与 QFA 之后的输出门控分别融合（Ascend 950）。 |
| 🆕 [#28461](https://github.com/vllm-project/vllm-ascend/pull/28461) | @Karryking3 | Qwen4Exp 专用 KV producer 在符合条件的路径上直接读取量化后的历史行与当前行，避免临时 BF16 page；整合来自 #26626 的 C8 提交 eed9e4b2f，并与 MXFP4 共享 query 准备、scale 处理、精确 mask 与混合 batch 分发。 |
| 🆕 [#28506](https://github.com/vllm-project/vllm-ascend/pull/28506) | @do420 | 对共享相同 forward metadata 与 cache block size 的层复用 Nano 的 sparse page 映射；映射仍由 forward context 内的当前 metadata 张量创建，图捕获可记录映射操作，replay 可消费更新后的 block-table 与 slot 输入。 |
| 🆕 [#28464](https://github.com/vllm-project/vllm-ascend/pull/28464) | @renjianfei810 | 为 FlashComm SP（additional_config.enable_flashcomm1 为 true）下 attention wo_b 投影的序列并行 GEMM+ReduceScatter 融合算子新增 enable_mmrs_fusion 退出开关，作为 #28231 确定性问题的逃生口，根因仍在该 issue 排查。 |

#### 推测解码（DFlash）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28540](https://github.com/vllm-project/vllm-ascend/pull/28540) | @kitaikuyo421esfj-hub | 替代 #28386：在最后一个请求的 tap 处投影本地辅助特征，由 target 原有的序列并行 gather 携带最终 hidden state 与一个投影特征，消除 DFlash prefill 的重复工作，并支持混合 target/draft KV 布局（含 MXFP8 KV cache）。 |
| 🆕 [#28469](https://github.com/vllm-project/vllm-ascend/pull/28469) | @MaybeChz | DFlash attention 组各自从设备读回相同的序列长度；V2 worker 在拒绝采样已刷新全部调度请求且满足 full-graph 条件时把 host 长度标记为精确，各 metadata builder 仅对首个符合条件的快照做一次设备校验。 |

#### Model Runner v2 采样

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28541](https://github.com/vllm-project/vllm-ascend/pull/28541) | @butahlecoq | 作为 #28280 的后续并与 #25367 互补，新增 A2/A3 的内部 Ascend C 采样 mask producer 算子及测试（每个 request slot 一个 vector block）；本 PR 不在 sampler 中选用该算子，是否接入 compact producer 待维护者决定（draft）。 |
| 🆕 [#28484](https://github.com/vllm-project/vllm-ascend/pull/28484) | @Wisnflo | 优化 MRV2 的 apply_penalties Triton kernel（vllm_ascend/worker/v2/sample/penalties.py），在 Atlas A3 上逼近 VectorCore 硬件 Pareto 前沿，同时保持与 vllm-core GPU 采样语义完全一致、零 D2H 同步且 ACLGraph 安全。 |

#### GDN / SSM 算子与算子回退

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28548](https://github.com/vllm-project/vllm-ascend/pull/28548) | @yanghaocsg | Qwen3.5 / Qwen3.6 / Qwen4 GDN 周期检查点 ReplaySSM 系列的第 1/4 部分（RFC #28547）：在 Ascend A3 上加入标准 decode 算子，含四轮 A3 硬件引导优化（RSI v3）（draft）。 |
| 🆕 [#28499](https://github.com/vllm-project/vllm-ascend/pull/28499) | @DongShuang-view | 在 Ascend A3 上为 Qwen3.6-35B TP1 的纯推测 decode 启用 FlashInfer MegaGDN，融合 kernel 覆盖两次投影与递归更新；在 Qwen 层初始化器中一次性选择 flat QKVZ 布局，并共享 RecoverSSM 缓冲。 |
| 🚧 [#28534](https://github.com/vllm-project/vllm-ascend/pull/28534) | @Probiotics5333 | AscendC 扩展无法加载时，GDN prefill 会因 torch.ops._C_ascend.chunk_gated_delta_rule_fwd_h_vllm 报 AttributeError；PCP=1 下任一自定义算子缺失即改用现有 Triton 递归与输出 kernel（draft）。 |
| 🚧 [#28533](https://github.com/vllm-project/vllm-ascend/pull/28533) | @Probiotics5333 | BaseDeviceAdaptor.npu_gemma_rms_norm 无条件调用自定义 Gemma kernel，910B4 上因缺少 MsprofUnRegisterCallback 符号导致扩展加载失败后前向抛 AttributeError；改为自定义算子不可用时回退原生 Gemma RMSNorm（draft）。 |

#### KV Pool 与 AscendStore

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28452](https://github.com/vllm-project/vllm-ascend/pull/28452) / 🆕 [#28422](https://github.com/vllm-project/vllm-ascend/pull/28422) / 🆕 [#28393](https://github.com/vllm-project/vllm-ascend/pull/28393) | @zsponly / @jackgogo360 / @doubinfx | 28452 在 MultiConnector 下 Mooncake 正在异步传输前缀时，跳过 layerwise AscendStore 的过期命中，避免共享 scheduler 在该步骤误用 / 28422 修复纯 embedding 请求（prompt_token_ids=None）下 AscendStore 直接对 prompt_token_ids 调用 len() 抛出 TypeError，改用 Core 提供的 prompt 长度元数据 / 28393 修复批量 AscendStore 查询在本地 KV 块被淘汰后因缺失分片提前停止、导致本可复用的完整前缀被整体重算的问题。 |
| 🆕 [#28425](https://github.com/vllm-project/vllm-ascend/pull/28425) / 🆕 [#28359](https://github.com/vllm-project/vllm-ascend/pull/28359) | @MingjieXu2026 / @calyoung80 | 28425 在仅作 Decode 的 capacity 节点上跳过 AscendStore 的请求跟踪（不再保留 block ID、构建 tracker 和扫描未完成请求），减少 CPU 开销和驻留状态 / 28359 修复投机解码部分接受后 KV 事件丢失已接受 token id 的问题，此前从 num_computed_tokens 开始切片会跳过已接受的 token。 |

#### KV cache 布局与描述符

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28423](https://github.com/vllm-project/vllm-ascend/pull/28423) / 🚧 [#28421](https://github.com/vllm-project/vllm-ascend/pull/28421) / 🚧 [#28407](https://github.com/vllm-project/vllm-ascend/pull/28407) | @q664171689 / @qijiajin / @u626cyale | 28423 减少 Qwen3.5 DFlash 在 LBHNC 块中的页填充，Qwen3.5-397B TP2 下 16 槽块原本占用 144 MiB，而没有任何组的草稿层超过五个（草稿）/ 28421 为 INT8 GQA 开启 TP1 下的 PCP4 KV cache 写入，限定 32 查询头、2 KV 头、head size 256，其他 PCP 配置仍保持保护（草稿）/ 28407 在 V2 runner 中复用按层解析的 KV cache spec，并在 KV cache 池之间共享分配查找（草稿）。 |

#### 注意力内核与稀疏注意力

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28408](https://github.com/vllm-project/vllm-ascend/pull/28408) / 🆕 [#28380](https://github.com/vllm-project/vllm-ascend/pull/28380) / 🆕 [#28395](https://github.com/vllm-project/vllm-ascend/pull/28395) | @Missyinlll / @getupandwashits / @wslong36 | 28408 在 A5 分页 FP8 NoPE QSFA 内核中把每对 KV 行的两次单行 DataCopyPad 合并为一次 / 28380 在 NoPE SFA 中跳过空的 q_pe 拼接和未使用的位置类型转换 / 28395 修复 arch32 SCFA 两块 DMA 因压缩 KV 页物理地址顺序翻转而导致归约舍入不一致的问题，在确定性 level 3 下保持稀疏 Top-K 顺序。 |
| 🚧 [#28411](https://github.com/vllm-project/vllm-ascend/pull/28411) / 🚧 [#28405](https://github.com/vllm-project/vllm-ascend/pull/28405) | @qijiajin / @kitaikuyo421esfj-hub | 28411 在 head 分片 GDN prefill 走 BF16 融合路径时跳过六个设备描述符的分配与传输，改为按完整 CPU 请求边界缓存一份主机描述符模板（草稿）/ 28405 为 Qwen3.5/3.6 MoE 在 Ascend 950 上探索 PD 分离的 MXFP4 GQA，使用 FlashInfer Ascend QFA，V 可选校准的 per-channel 或 32 token 组的动态量化，标题另提及 QK Hadamard 与 BF16 窗口（草稿）。 |

#### 投机解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28386](https://github.com/vllm-project/vllm-ascend/pull/28386) / 🚧 [#28363](https://github.com/vllm-project/vllm-ascend/pull/28363) | @kitaikuyo421esfj-hub / @zhangjinchi0013 | 28386 让 Qwen3.5 的 DFlash 在序列并行 gather 之前于各 TP rank 本地投影辅助特征，草稿模型只需 gather 更窄的投影上下文（草稿）/ 28363 为 Qwen3.6-35B TP1 在 A3 上启用 FlashInfer Mega GDN 纯投机解码，需安装提供 flashinfer.qwen.mega_gdn_decode 的 A3 FlashInfer wheel，选项默认关闭（草稿）。 |

#### MoE 内核与集合通信

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28424](https://github.com/vllm-project/vllm-ascend/pull/28424) / 🆕 [#28387](https://github.com/vllm-project/vllm-ascend/pull/28387) / 🆕 [#28357](https://github.com/vllm-project/vllm-ascend/pull/28357) / 🆕 [#28385](https://github.com/vllm-project/vllm-ascend/pull/28385) | @ShySummer / @Jingluo-nan / @nicokickcpython / @Tzuhao-Chang | 28424 在 A5 上把 MXFP4 的 TopK 路由与动态 MX 量化提前到 AllGather 之前本地完成，只发送 FP4 激活而非 BF16 激活和完整 FP32 路由 logits（草稿）/ 28387 为 A3 专用 prefill worker 上符合条件的 Qwen3.5/3.6 W4A8 层自动选用 FlashInfer-Ascend 的 AddRmsNormMoe / 28357 修复开启 MC2 时首个触发静态内核形状编译的请求输出损坏，在算子采集期间隔离 padding mask 缓存 / 28385 修复 310P 上 FusedMoEFactory 补丁未解析已注册的 OOT RoutedExperts、导致 MoE 运行时被静默绕过的问题。 |

#### 量化与权重更新

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28372](https://github.com/vllm-project/vllm-ascend/pull/28372) / 🆕 [#28362](https://github.com/vllm-project/vllm-ascend/pull/28362) | @muma378 / @wang2001-hust | 28372 通过共享的 Ascend MXFP4 配置支持 GLM-5.4 的 MXFP4 + FP8，扩展 #22779 并依赖 #28115 的 GLM Loop 支持 / 28362 修复 MiniMax M3 的 MXFP8 权重更新：AGMM V3 读 ND 视图而 QMM 读重排缓冲，更新后 AGMM V3 可能读到过期或被覆盖的数据，直接重载时需先刷新 AGMM V3 视图。 |

#### EPLB 专家负载均衡

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28440](https://github.com/vllm-project/vllm-ascend/pull/28440) / 🆕 [#28433](https://github.com/vllm-project/vllm-ascend/pull/28433) | @Andy-swag / @Arno-Barry | 28440 把 stair 策略注册进上游 EPLB_POLICIES 并为 NPU 设置 dist_backend，修复单卡 Ascend CI 上 test_eplb_utils 的 KeyError / 28433 用 stream event 为 EPLB 专家迁移加栅栏，替代 stream.synchronize()，避免 TorchNPU 共享任务队列下被前台推理持续提交的工作阻塞。 |

#### 编译、图捕获与 Model Runner V2

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28402](https://github.com/vllm-project/vllm-ascend/pull/28402) / 🚧 [#28365](https://github.com/vllm-project/vllm-ascend/pull/28365) | @Sfeching / @MingjieXu2026 | 28402 在 enable_static_kernel 开启时于服务前预热分布式 npugraph_ex 静态内核，避免仅部分 DP/TP 组遇到新形状时进入 default-world 的 Gloo new_group 等待 / 28365 让模型自行选择是否使用 device metadata workspace，并按任务选择图与流策略（草稿）。 |

#### EC Transfer 图像相似度缓存

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28442](https://github.com/vllm-project/vllm-ascend/pull/28442) / 🆕 [#28394](https://github.com/vllm-project/vllm-ascend/pull/28394) | @run1999 | 28442 在排序相似度匹配前先按 Hamming 距离过滤图像哈希，截图回放中平均 373 个候选哈希只有 6.6 个通过过滤，从而减少索引锁内的排序开销 / 28394 按排名顺序插入反向相似度分数，避免仅一个分数变化时在索引锁内复制并排序整个反向排名。 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| 🆕 [#28537](https://github.com/vllm-project/vllm-ascend/pull/28537) / 🆕 [#28527](https://github.com/vllm-project/vllm-ascend/pull/28527) / 🚧 [#28520](https://github.com/vllm-project/vllm-ascend/pull/28520) | Mistral 5 在 Ascend 950 的性能优化 | 28537 用 npu_moe_init_routing_v2 分组 Mistral 5 专家输入并生成 grouped-matmul 累计偏移，gather 索引恢复原 token/expert 对，padding 仍映射到权重为零的 expert 0，保持 sigmoid、bias 位置、top-k 与 FP3 路径不变 / 28527 用 Triton 融合 Mistral 5 Nano 与 Flash 宽残差写入中的 retention 乘法与 shared 更新，保留 BF16 舍入且不物化完整 retained 张量 / 28520 GDP prefill 仅在 chunk 输出 kernel 处把 64 个 value 通道补到 128，value 与递归状态保持 64 宽（draft）。 |
| 🆕 [#28487](https://github.com/vllm-project/vllm-ascend/pull/28487) / 🆕 [#28460](https://github.com/vllm-project/vllm-ascend/pull/28460) | 新模型支持：Muse Glimmer 1.5 30B 与 Ling-3.x-flash | 28487 为 Muse Glimmer 1.5 30B 增加 A3（910C，TP2）验证、AscendC 原生模型优化、E2E 测试与文档，子类化上游 MuseGlimmerForCausalLM / 28460 在 A2 与 A3 上支持 Ling-3.0-flash BF16、Ling-3.1-flash W4A8 与 Ling-3.2-flash W4A8。 |
| 🆕 [#28476](https://github.com/vllm-project/vllm-ascend/pull/28476) / 🆕 [#28477](https://github.com/vllm-project/vllm-ascend/pull/28477) | 多模态 TP 启动失败修复 | 修复 #28479：多模态模型（image+video 或 audio+image+video）在 TP 大于 1 且默认 mm_encoder_tp_mode 为 weights 时，各 worker 的 MultiModalBudget 模态映射顺序不一致导致跨 TP rank 张量尺寸不匹配，启动时间歇性报 HcclAllreduce Invalid_Argument(EI0005)；28476 为主干修复，28477 为 releases/v0.34.0 补丁。 |
| 🆕 [#28451](https://github.com/vllm-project/vllm-ascend/pull/28451) / 🆕 [#28441](https://github.com/vllm-project/vllm-ascend/pull/28441) | Ascend 950 模型级性能优化 | 28451 把 Flash 宽残差读取中三条 BF16 残差流的收缩改写为批量矩阵-向量乘，降低 5,632 宽 prefill 分块上广播形式的开销 / 28441 让 Mistral 5 的 FP32 词表头对符合条件的未量化头改用 BF16 输入、FP32 输出的 NPU matmul，避免每次投影都把 BF16 权重分片转成 FP32。 |
| 🆕 [#28445](https://github.com/vllm-project/vllm-ascend/pull/28445) | 静态内核编译正确性修复 | Muse Glimmer 1.5 30B 开启静态内核编译后出现重复 token、不输出 EOS，且三次相同的 greedy 请求产生三个不同序列；该修复让 KV cache 写入在静态内核下回到常规路径。 |
| 🚧 [#28375](https://github.com/vllm-project/vllm-ascend/pull/28375) | 新模型支持 | 在 Atlas A3 上启用 Hy4.1-Flash 的 block-FP8 checkpoint 单机 eager serving：通过可选的 fp8_mode=w8a8 在加载时解码 E4M3 权重块并重量化为 per-channel INT8，推理走现有的动态 W8A8 Linear 与 MoE 路径（草稿）。 |
| [#28356](https://github.com/vllm-project/vllm-ascend/pull/28356) | 回退 | 回退 #28288（把 Dockerfiles 的 CANN 基础镜像时间戳升级到 9.3.0_20261224174000），正文只附有一条 CI 运行链接，未说明回退原因。 |
| [#27563](https://github.com/vllm-project/vllm-ascend/pull/27563) | Kimi K3 与 K3.1 原生 MXFP4 权重支持 | 原生 Kimi K3.1 checkpoint 在创建 ModelConfig 时即报 mxfp4 quantization is currently not supported in npu，失败发生在加载权重之前；该 PR 依据 checkpoint 中 quant_method = compressed-tensors 与 format = mxfp4-pack-q（原文截断）两个字段，让 Kimi K3 与 K3.1 的原生 MXFP4 权重可在 NPU 上使用。 |
| [#28269](https://github.com/vllm-project/vllm-ascend/pull/28269) | Qwen4Exp 预填充 MRoPE 显存滞留修复（v0.35.0rc 回移） | Qwen4Exp prefill 过去为每种不同的 scheduler step 长度各保留一份收集到的 RoPE 行副本，处理变长请求的 worker 在请求结束后仍可能滞留数 GiB，导致后续 GDN forward 无法分配临时工作区；该 PR 回移 #27801，让连续的 MRoPE 存储在不同 step 长度间复用，修复 #27464。 |
| [#26204](https://github.com/vllm-project/vllm-ascend/pull/26204) | Qwen4Exp Union Prefill 复用 GBSA 调度元数据 | Qwen4Exp Union Prefill 过去在每个 QSA 层都生成 GBSA 调度元数据；该 PR 把这项工作移到 Prepare 阶段，每个参与的 rank 为每个 Union batch 生成一份调度，并在 head 配置与 KV cache 布局兼容的 QSA 层间复用，Prepare 阶段按上界计算（正文截断）。 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
