---
title: "sglang & vllm-ascend PR 日报 2026-12-29"
date: 2026-12-29 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-28 08:00 → 2026-12-29 08:00（UTC+8，周二）**  
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 336 | 118 | 132 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 223 | 77 | 106 |

- **sgl-project/sglang**：已合入：AMD DSv4.1 Engram 改为只 all-gather 本卡拥有的行（16k token 分块、4 卡下每层通信 201 MB→26 MB）、Intel XPU 放开 dense MLA 与 sparse DSA 的 decode context parallelism、DSA 分层 KV 路由改为按 CP-TP 组共享门控（修复 nightly GSM8K 从 0.94 掉到 0.06）、GLM MoE DSA 的 prefill indexer 按 CUDA TP rank 切分；@hnyls2002 的 spec worker / KV 启动 / 显存池重构潮与 PP 传输默认改回 NCCL 同步落地。🆕 端：EPLB 记录期间恢复 DSv4.1 decoder 尾部 CUDA graph replay（8×B200 池化 prefill 吞吐 +12.51%）、DSA / NextN 投机步的内核与元数据融合三连（草稿）、Intel Xeon 新增 CPU 稀疏 MLA 前向内核与分页 FP8 DSA KV 反量化、AMD gfx1250 上 DeepSeek-V4 的 attention 回退与 FP8 转换修正。
- **vllm-project/vllm-ascend**：已合入：DSv4.1 在 A2/A3 的旋转 Engram 融合 gate 统一、W4A8 owner-routing 扩展到 DP=EP 的 AllGather MoE、稀疏 indexer 大 batch 排序加速，以及 mHC 与 RMSNorm 跨 decoder 边界融合；稀疏 MLA 输出未写行清零（修 NaN 残留）、GLM-5.2 / Kimi-K3.1-Pro 的 MLA DSpark 在 DCP 下改用 device lengths。🆕 端：DSv4.1 Engram 的 PCP>1 切分崩溃修复与 PIECEWISE ACLGraph 下多流重叠、Engram 表改 memfd THP 分配加速冷启动、Ascend 950 上可选的 FlashInfer 稀疏 MLA 与 HiFloat4 indexer K 缓存、EPLB HIXL 权重迁移零拷贝与带宽限流（草稿）。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（46）

**[#61633](https://github.com/sgl-project/sglang/pull/61633) / [#62104](https://github.com/sgl-project/sglang/pull/62104) DSA：PD 分层 KV 路由门控与 prefill indexer 按 rank 切分**　`✅`　`@David-mXu / @zcnrex`

Mooncake PD 在 prefill 侧开 --enable-dsa-cache-layer-split 后，nightly-test-8-gpu-b300 的 GSM8K 从 0.94 掉到 0.06，本 PR 把分层 KV 路由限定在 CP-TP 组共享时才启用；另一条让 GLM MoE DSA 的 prefill indexer logits 与 top-k 不再在每个 attention-TP rank 上重复计算，改为各 rank 只给一段连续 query 行打分，再经 NVLink gather 选中的索引。

**[#61875](https://github.com/sgl-project/sglang/pull/61875) / [#61874](https://github.com/sgl-project/sglang/pull/61874) / [#61873](https://github.com/sgl-project/sglang/pull/61873) Ling-3.3-flash 拆分栈：CSA 内核、DSpark MLA 与 DSA index 页复用**　`✅`　`@JustinTong0323`（同一父 PR 拆出的三部分，互不依赖）

CSA 把 4 个 token 池化成 1 个 index key，64-token KV 页对应 16 个 index key，保持页一一对应以便 radix cache 与 HiCache 复用页 ID，新增 TileLang FP8 paged MQA scorer；HiCache 侧暴露混合 Mooncake TP 布局并复用 DSA index 页；投机侧为 MLA draft 加滑窗注意力与 KDA verify 裁剪。

**[#62448](https://github.com/sgl-project/sglang/pull/62448) / [#62376](https://github.com/sgl-project/sglang/pull/62376) 投机 draft 侧扁平化与 draft 模型配置查表化**　`✅`　`@hnyls2002`

删除 EagleDraftWorker、StandaloneDraftWorker、FrozenKVMTPDraftWorker、MultiLayerEagleDraftWorker，让 EAGLEWorkerV2、StandaloneWorkerV2、FrozenKVMTPWorkerV2、MultiLayerEagleWorkerV2 直接持有各自的 draft ModelRunner，与 DFlashWorkerV2、DSparkWorkerV2、HY4DFlyWorkerV2 对齐；ModelConfig._config_draft_model() 里 25 个重复的 is_draft_model 分支改为 _DRAFT_ARCH_MAP 与 _DRAFT_ARCH_SINGLE_NEXTN_MAP 两张类级查表，并抽出 _config_namespaced_dspark_draft()。

**[#58721](https://github.com/sgl-project/sglang/pull/58721) / [#60069](https://github.com/sgl-project/sglang/pull/60069) / [#42502](https://github.com/sgl-project/sglang/pull/42502) DeepSeek-V4/V4.1 专属内核与通信优化**　`✅`　`@weireweire / @zhaoan12-prc / @amd-pedghazi`

NVIDIA GB300（SM103a）新增可选的 Split-K=2 2-CTA DSMEM MXFP8 wo_a_einsum 内核并带权重预取 PDL，补上 deep_gemm.fp8_einsum 在 M<=128 小 token 数下 SM 利用不足、且要等前序 attention 输出才能加载静态权重的问题；AMD MI355X 为 DeepSeek-V4-Pro dep8（DP-attention + EP8）的注意力块（wqkv_a 投影、q_norm + fp8 group quant、compressor 输入、wo_a / wo_b 输出投影）加 gfx950 快速路径与调优 GEMM；Engram 层改为只 all-gather 本卡拥有的行，16k token 分块、4 卡下每层通信量从 201 MB 降到 26 MB。

**[#55187](https://github.com/sgl-project/sglang/pull/55187) / [#60763](https://github.com/sgl-project/sglang/pull/60763) / [#59147](https://github.com/sgl-project/sglang/pull/59147) DSpark 推测解码优化**　`✅`　`@weireweire / @lihaoming45 / @xiedeyantu`

把 LM head 词表并行（ParallelLMHead 按 NVLink 子组 SGLANG_LM_HEAD_VP_SIZE 分片、all_to_all 汇总全词表 logits）扩展到 DeepSeek-V4 DSpark 的 draft 与 verify 采样，5 步 Markov 与 verify accept 直接在词表分片上做；Ascend 上把 static verify 的图内贪心接受与 gated KV commit 折叠放开到 attention DP 场景，并让 target 与 draft 共用 decode graph 内存池，8 卡 A2 上降低增量内存占用。

**[#61019](https://github.com/sgl-project/sglang/pull/61019) [Perf] deepseek_ocr: Replay the OCR-2 vision encoder from CUDA graphs and ship pixels as uint8**　`✅`　`@yihao-liang`

DeepSeek-OCR-2 的两项独立改动：每页图像经 SAM ViT-B 与 Qwen2 编码器的一长串小内核现整体捕获为 CUDA graph，不再在每个带新页的 prefill 里逐个启动；像素改为以 uint8 传入。改动为两个提交，并已包含另一个相关 PR。

#### DeepSeek 模型修复与路由支持

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62437](https://github.com/sgl-project/sglang/pull/62437) | arathi-hlab | Intel XPU 上 DeepSeek-V4-Flash 启动即崩：SGLANG_OPT_FP8_WO_A_GEMM 默认开启，FP8 wo_a 路径最终走 deep_gemm.fp8_einsum，而 DeepGEMM 没有 XPU 构建，CUDA、ROCm、NPU 都已在不支持时关掉该开关，XPU 没有；本 PR 在 XPU 上同样关闭，8x Arc Pro B70 (TP8) 上所有 rank 的 decode graph capture 失败即此原因（正文在此截断）。 |
| [#62342](https://github.com/sgl-project/sglang/pull/62342) | ShangmingCai | 承接 dsv4/dsv41 grammar gate 跟随 recipe thinking 默认值的修复，补上三处缺口：thinking 为 null 时 _thinking_requested 直接返回原始 kwarg，把 None 漏进 gate；另外两处正文在此截断，净 diff 为 +81/−2。 |
| [#61202](https://github.com/sgl-project/sglang/pull/61202) | JustinTong0323 | sgl-router 新增 GLM-5.4 路由、VLM 渲染与多节点 KV-event 支持（highest-priority）；正文说明这是替代原始单体 Day-0 PR 的精简增量栈，并列出上游 DeepGEMM 的 MegaMoE scheduler locality 与 ring-wrap 死锁修复、FP8 TRT-LLM 相关配套改动（正文在此截断）。 |

#### 测试夹具与文档

按关键词或 deepseek 标签归入 A 的夹具与文档改动。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62119](https://github.com/sgl-project/sglang/pull/62119) | zx3xyy | MI35x CI 在 main 上跑 test_ring_window_rails_is_none_without_a_ring 时在断言前失败：HIP attention 初始化器新增读取 model_config.context_len 后，DSpark 夹具把 context_len 设成 128，与既有请求池行宽不符（正文在此截断）。 |
| [#62116](https://github.com/sgl-project/sglang/pull/62116) | zx3xyy | ROCm 7.2.0 的 KV checksums、DSA、HIP VMM 等 job 在断言前 setup 就失败，原因是 Python 3.10 没有 unittest.TestCase.enterContext；本 PR 让这些夹具的 setup 兼容 Python 3.10（正文在此截断）。 |
| [#62515](https://github.com/sgl-project/sglang/pull/62515) | nvpohanh | cookbook 刷新 SemiAnalysis AgentX 发布记录（InferenceX main 3aaeaa10、8 个 overlay、GLM-5.4），涉及 Agentic Long-Context Deployment 章节的多个 overlay，正文在此截断；PR 带 deepseek 标签。 |
| [#62268](https://github.com/sgl-project/sglang/pull/62268) | amote-i | 标题为 NPU 最佳实践等文档刷新，正文为 PR 模板，细节未验证；PR 带 deepseek 标签。 |
| [#62280](https://github.com/sgl-project/sglang/pull/62280) | wanerlee | 给 GLM-5.4 Ascend 部署教程加 tag: NEW，让它在侧边栏带 NEW 徽标，参照 DeepSeek-V4.1-Flash 教程的做法。 |

#### 其他 DeepSeek 相关条目

标题或正文提到 DeepSeek 模型族或其专属组件（MLA、DSA、MTP、DSpark、DeepGEMM、indexer 等），按关键词规则归入 A；其中部分 PR 的主体是通用基础设施。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62147](https://github.com/sgl-project/sglang/pull/62147) | @hnyls2002 | 把 kv_cache_configurator.py 与 pool_configurator.py 合并成 mem_cache/kv_cache_configurator/ 包，内部导入严格单向（pool_config.py、sizing_helpers.py、pool_sizing.py、configurator.py、__init__.py），正文在此截断。 |
| [#62326](https://github.com/sgl-project/sglang/pull/62326) | @hnyls2002 | draft_worker_common.py 里的 build_draft_tp_worker 与 DraftWorkerBundle 换成直接的 ModelRunner 辅助函数（build_draft_model_runner、build_draft_model_runners、alloc_draft_runner_memory_pool、collect_cuda_graph_runners），保留 draft_model_scope()、context_len 与 vocab_size 转发、显存池共享和容量设置（正文在此截断）。 |
| [#62359](https://github.com/sgl-project/sglang/pull/62359) | @whybeyoung | 声明了客户端 tool search（type 为 tool_search、execution 为 client）的 /v1/responses 请求会被 router 以 tool type tool_search is not supported 拒绝，search-then-call 循环在第一次请求就失败；本 PR 由 router 直接提供该能力（正文在此截断）。 |
| [#60468](https://github.com/sgl-project/sglang/pull/60468) | @McZyWu | Ascend 上 MiniMax 稀疏 prefill 改掉每层为 FIA 准备 per-query block table 与有效 KV 长度的步骤（M3 上每次 prefill 每 rank 要跑 57 次），并融合 draft KV 前缀写入；正文提到 target verification 之后 DSpark 与 DFlash 会提交每个 draft 窗口已接受的前缀。 |

#### DeepSeek 相关的文档、配方与 CI

与 DeepSeek 相关的文档、配方、CI 与测试，按同一规则收录。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#61816](https://github.com/sgl-project/sglang/pull/61816) | @sglang-bot | 把 sgl-amd-mono（monokernels_hip extra）从 454c36b3 钉到 43151273，更新内容包含 MI355X 上 deepseek_v4 的 DSpark verify 步改为 span-launch monokernel（正文在此截断）。 |
| [#62375](https://github.com/sgl-project/sglang/pull/62375) | @huangxiaojun15 | NPU Docker 镜像与 CI 依赖安装器此前提供的 DeepInfer 依赖不一致：本 PR 对齐两者，cannbot-dsl 0.8.0→0.8.5，新增 apache-tvm-ffi 0.1.12 与 tilelang 0.1.15，并安装 ARM64 专用的 deep_select 1.1.0、flash_mla 1.0.0、sgl_deepgemm_ascend 0.1.6、tile_kernels 2.2.0（正文在此截断）。 |

#### sglang-processor 协议栈（Rust）

同一 tracking issue 下的连续合入，覆盖 chat 模板渲染、工具协议校验与推理内容解析；各 PR 正文都在摘要处截断。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59028](https://github.com/sgl-project/sglang/pull/59028) | dengyx21 | 新增严格 JinjaTemplate 渲染器、ModelReasoningHooks 与端到端的 assistant thinking parts，并吸收了另一个 PR，让三者一次落地、不留过渡态。正文在此截断，细节未验证。 |
| [#59026](https://github.com/sgl-project/sglang/pull/59026) | dengyx21 | 增加 Draft 2020-12 工具 JSON Schema 与共享的 tool_choice 校验，改动落在 rust/sglang-processor/src/render/ 下的 media.rs 与 mod.rs。正文在此截断，细节未验证。 |
| [#59025](https://github.com/sgl-project/sglang/pull/59025) | dengyx21 | 整合 chat 协议校验与 reasoning effort 归一化；assistant thinking parts 推迟到严格 Jinja 渲染的 PR 里端到端落地。正文在此截断，细节未验证。 |
| [#59022](https://github.com/sgl-project/sglang/pull/59022) | dengyx21 | 对齐推理起始状态检测与流式 think 检测器：openai/chat.rs 增加 prompt_starts_in_reasoning 与 is_gemma4_reasoning_parser。正文在此截断，细节未验证。 |
| [#59020](https://github.com/sgl-project/sglang/pull/59020) | dengyx21 | 对齐 legacy 模板、BOS 处理、命名 chat 模板与选择一致性，并吸收了另一个 PR 让这几项一起落地。正文在此截断，细节未验证。 |

#### DSpark 与 MTP 推测解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59599](https://github.com/sgl-project/sglang/pull/59599) | AkiYangDev | DSpark decode 批次随请求完成从 8 行缩到 7 行时，paged draft 滑动窗口注意力（SWA）的编译期 slot 数在 verify width 6 下从 48 变为 42，Triton 会因重新编译 lookup 内核而卡住 decode；本 PR 跨 batch size 复用 SWA commit 内核，ring 路径不再走这个 lookup。测试为 8× H20 带采样，结果数字在正文截断处之后。 |
| [#55497](https://github.com/sgl-project/sglang/pull/55497) | wutaosang | Ascend 上降低 Qwen3.8-27B 长上下文 prefill 延迟：增加可选的 CANN FlashAttention prefill 路径，去掉多余的 page-table 与长度同步，保留现有 GDN prefill 内核，并减少 NEXTN draft prefill 中不必要的 host 同步与冗余计算。 |
| [#60032](https://github.com/sgl-project/sglang/pull/60032) | wjinxu | 前一个 PR 只在 pp_size > 1 的 output-ring 路径上接了 EAGLE/MTP draft 元数据的异步 D2H 拷贝，本 PR 把它扩展到 PP local-result prefill 路径，消除 PD prefill 服务器上的阻塞拷贝。正文在此截断。 |

#### 量化与 KV 缓存

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56763](https://github.com/sgl-project/sglang/pull/56763) | Ronnie-Rui | Blackwell DeepGEMM UE8M0 路径的 _requant_weight_ue8m0_grouped 逐专家循环并额外分配一份完整的 out_w 副本，模型加载与 RL 权重重载时每卡 HBM 峰值多出 1.5-7.0 GiB 并拉出一长串小内核；改为原地、分批重新量化。正文在此截断。 |
| [#57055](https://github.com/sgl-project/sglang/pull/57055) | Ronnie-Rui | Fp8Config 继承了默认的 can_fuse_shared_expert() -> True，当 ignored_layers 或 SGLANG_FP8_IGNORED_LAYERS 让共享专家保持未量化而 routed 专家仍是 block-FP8 时，DeepSeek-V2/V3/V4、GLM-4 MoE Lite、Qwen3Next、MiniMax 等模型会错误融合；本 PR 在精度不一致时关闭 FP8 共享专家融合。 |
| [#52538](https://github.com/sgl-project/sglang/pull/52538) | shiyuan680 | DSATokenToKVPool 的 kpool-compress tail buffer 跟随 index-cache 生命周期，但 _init_kpool_compress_tail_buffers() 在 memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE) 之外分配，release_memory_occupation() 可能留下这些 buffer 的映射；本 PR 把它们挪进该 region。正文在此截断。 |
| [#59473](https://github.com/sgl-project/sglang/pull/59473) | ekrim | 外部预取可能恢复超过准入可用前缀的整页；DeepSeek-V4.1-Flash 会为重算保留最后一个滑动窗口，原先预取按标准请求上限截断并把恢复的窗口放在更长区间的末尾，准入会匹配到更早的位置。本 PR 让预取遵守窗口重放边界。正文在此截断。 |
| [#56712](https://github.com/sgl-project/sglang/pull/56712) | huangtingwei9988 | 推测式 HiSparse swap-in 不再由 gather 内核逐个拷贝 miss：唯一 miss 按主机地址计数排序后用 6 个 CTA 拷贝，commit 仍把它们装进 ring hot buffer；load_cache_to_device_buffer_spec_mla 的参数不变。 |

#### 平台适配与模型侧修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#54971](https://github.com/sgl-project/sglang/pull/54971) | AnuSajikumar6264 | Intel XPU 上 --dcp-size > 1 此前只对 MHA/GQA 模型开放，而 MLA 的单个 latent KV head 在每个 TP rank 上都复制，TP 不带来 KV 容量；本 PR 在 intel_xpu 上准入 dense MLA 与 sparse DSA 的 DCP，并启用 PD pack gather。正文在此截断。 |
| [#60285](https://github.com/sgl-project/sglang/pull/60285) | airMeng | Intel XPU 周度小改动合并包（2026-12-21 周），把若干直接的 XPU enablement 与 parity 小 PR 合到 origin/main，以减少评审与 CI 开销；正文在此截断，具体子项未验证。 |
| [#57622](https://github.com/sgl-project/sglang/pull/57622) | dini-decagon | Blackwell（B200:4，TP4/EP4，FA4，MegaMoE，DSPARK）上服务 Inkling-2-Small 时，FlashAttention4 已能命中持久 CuTe AOT 缓存（编译 0.00 s），但 5 个 Inkling2 CuTeDSL 内核模块仍用进程内缓存；本 PR 让它们也持久化到 SGLANG_CUTE_AOT_CACHE_DIR。正文在此截断。 |
| [#49522](https://github.com/sgl-project/sglang/pull/49522) | chaijiacheng888 | Unlimited-OCR 对整个 prompt（含图像 token）保持可见，只对生成 token 施加 128 token 窗口；Ascend 上该模型是全 SWA，混合分配器的 full pool 为零，本 PR 在 Ascend 上支持其参考滑动窗口。正文在此截断。 |
| [#58819](https://github.com/sgl-project/sglang/pull/58819) | phphlio1 | DeepSeek V4.1 请求未带 thinking 开关且服务端设 SGLANG_DEFAULT_THINKING=1 时，Chat Completions recipe 会渲染 <think> 头，但解析器回退配置下 scheduler 仍可能收到 require_reasoning=False，并在首个推理 token 上启动受限答案语法；本 PR 让 grammar gate 与 recipe 的 thinking 默认值一致。正文在此截断。 |

### A2 · DeepSeek 相关 · 新提出（86）

**[#62540](https://github.com/sgl-project/sglang/pull/62540) [Perf] EPLB: Preserve DeepSeek-V4.1 decoder tail CUDA graph replay during recording**　`🆕`　`@Heisenberg-Yin`

开启 EPLB 记录后 DecoderReplayTail.plan() 会让 DeepSeek-V4.1 的最后几层 decoder 在 prefill 期间走 eager 执行，原生 deepseek 策略也受影响：8×B200 上池化 prefill 吞吐比 main 的 Static EP 低 10.77%；本 PR 在录制期间恢复 CUDA graph replay，吞吐比未修复的 main 高 12.51%。

**[#62549](https://github.com/sgl-project/sglang/pull/62549) / [#62548](https://github.com/sgl-project/sglang/pull/62548) / [#62546](https://github.com/sgl-project/sglang/pull/62546) DSA / NextN 投机步的内核与元数据融合**　`🚧`　`@nvpohanh`（三篇均为草稿，正文标注为 stacked / companion PR）

#62549 为 NextN draft decode 提供可选的双内核 MLA attention 前端；#62548 融合 DSA draft 步的元数据刷新并把 prelude 的 host ints 改为内核参数（EAGLE topk-1 在并发 1 时每轮因小 kernel 启动与 copy-engine 传输耗时数十微秒）；#62546 用一个内核写出每个投机阶段的 DSA replay 元数据（原先 draft decode、target verify、draft extend 三个阶段每阶段约 12-25 个 graph 节点）。

**[#62494](https://github.com/sgl-project/sglang/pull/62494) / [#62501](https://github.com/sgl-project/sglang/pull/62501) / [#62503](https://github.com/sgl-project/sglang/pull/62503) GLM-5 DSA indexer 融合与调度（草稿堆叠）**　`🚧`　`@nvpohanh`（均为草稿，三者依次堆叠）

并发 1 + MTP 下 GLM-5 DSA 层的 verify / draft 图被一条链上的小 launch 拖住（indexer q 路径 Hadamard、act_quant、gate 乘积 3 次 launch，torch.compile 下的 head-gate 投影 4 次 launch 约 14 us）：第一项把 indexer q 路径融合，并把 absorb 放到 indexer 之下运行；第二项按数据依赖调度 k-pool verify indexer；第三项把 decode / verify 行的 indexer q 路径合成一次 launch。

**[#62514](https://github.com/sgl-project/sglang/pull/62514) / [#62440](https://github.com/sgl-project/sglang/pull/62440) DeepSeek-V4 / V4.1 在 ROCm 与 Ascend 上的两处修复**　`🆕`　`@zhaoan12-prc / @lilDss`

第一项修 ROCm attention DP（--attn-dp-size > 1）下各 rank 按本地 seq_lens_cpu 各自选 Dsv41CandidateGraphVariants 变体导致不一致，改为跨 rank 统一选择；第二项修 Ascend A3 上 DeepSeek V4 Pro W4A8 nightly 精度归零：prefill server 能起来但 KV pool 撑不下评测 125,000 token 的完成预算（失败任务报 10,112 token 上限），去掉权重 repacking 时的逐模块缓存 flush。

**[#62400](https://github.com/sgl-project/sglang/pull/62400) / [#62362](https://github.com/sgl-project/sglang/pull/62362) / [#62348](https://github.com/sgl-project/sglang/pull/62348) 稀疏 MLA / DSA 的硬件适配：Xeon CPU、Ascend 950、AMD gfx942**　`🆕`　`@mingfeima / @lilDss / @tnguyeng`（其中 62348 为草稿）

#62400 为 Intel Xeon 补上原生稀疏 MLA 前向内核与分页 FP8 DSA KV 反量化内核，面向 GLM-5-Next（GLM-5.3-Flash）与 DeepSeek-V3.2/V4.1 的 DSA Absorbed MLA 形状（qk_rope_head_dim=0、d_v=256；512+64；512+0 带 attn_sink 与 topk_length）与打包 FP8 DSA KV cache；#62362 解决 Ascend 950 上 DeepSeek-V4.1 prefill 在短扩展只选中少量行时仍会读很长压缩 KV 前缀的问题，把物理槽位 gather 移植进 sparse 与 fused prefill 集成；#62348 去掉 gfx942 上 bf16 Triton 稀疏 MLA decode 的 LDS staging（标题所述，修改细节在正文截断处之后，未验证）。

**[#62363](https://github.com/sgl-project/sglang/pull/62363) [Feat] attention: add Ling compressed sparse attention and DSpark verification**　`🆕`　`@JustinTong0323`

新增 Ling 压缩稀疏注意力后端与 DSpark 校验：Ling 对压缩后的 key 打分，MLA 读原始 BF16 token cache，本 PR 加入 attention 后端、indexer、rotary 处理与打分 workspace planner，并通过现有 DSA index buffer 读写 FP8 key 与 FP32 scale（64-token page，正文在此截断）；模型注册与运行时 pool 设置留在单独 PR。

#### DeepSeek-V4.1 修复与 MTP 部署文档

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62551](https://github.com/sgl-project/sglang/pull/62551) | @b8zhong | B300 上 DeepSeek-V4.1-Flash 聚合运行中遇到的三处修复：DeepSeek-V4 attention 在多个可中断 prefill graph shape 之间池化复用 padded query buffer，不再每个 shape 新建零张量（meta.q_pad_pool 缺失时回退为直接分配）；LPM 在等待请求超过 128 个时继续保留；规避 JIT loader 的 GC 崩溃。正文在此截断。 |
| 🆕 [#62553](https://github.com/sgl-project/sglang/pull/62553) | @b8zhong | 为 DeepSeek-V4.1 cookbook 增加 B300（SM103）聚合调优小节：SGLANG_USE_CUDA_MXFP4_DECODE_MOE、TP4 相关参数、DEP4 的 sgl-router 启动命令（含 --model-id 与 14400s 超时），并补一条指向 --speculative-use-block-verification 的 DSpark block verification 说明；文中称这些参数与环境变量在 origin/main 上均已存在。 |
| 🆕 [#62571](https://github.com/sgl-project/sglang/pull/62571) | @EricKing626 | GLM-5.3 cookbook 的 MI355X MXFP4 小节补充 TP4 HiCache + monokernel 的一档配置，对应 AgentX 配置 glm5.3-fp4-mi355x-sglang-agentic-mtp（SemiAnalysis InferenceX 在单台 8×MI355X 上运行）；正文称此前各 TP4 点都是 dense TP4·EP4 配五步 EAGLE，正文在此截断。 |

#### DSA 与 DSpark 投机组件

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62621](https://github.com/sgl-project/sglang/pull/62621) | @ShangmingCai | 为 DSA 的 request-tail provider（以 _indexpool_ring 安装）补上类型并收紧 index page guard：此前 host offload（cpu_copy、load_cpu_copy）、pool 容量计算（nbytes）、PD 注册（qsa_pending_state_entries）与 decode-commit 钩子都会无保护地调用它；本 PR 跟进前一个 PR 评审中遗留的两项。正文在此截断。 |
| 🆕 [#62607](https://github.com/sgl-project/sglang/pull/62607) | @jybsuper | 解析 PEFT target_modules=all-linear 或 CLI --lora-target-modules all 时，auto_detect_lora_target_modules() 会把 DSA 稀疏注意力的 indexer 投影（indexer.wq_b、indexer.wk、indexer.weights_proj）也算作 LoRA 目标，而标准 LoRA 训练并不训练这些模块；本 PR 将其排除。 |
| 🆕 [#62581](https://github.com/sgl-project/sglang/pull/62581) | @JackZeng0208 | 为 DSpark 投机解码加入 FP8 Markov walk、CUDA 上的 FP8 draft lm_head 与选择性 FP8 draft；正文为 PR 模板，细节未验证。 |
| 🚧 [#62605](https://github.com/sgl-project/sglang/pull/62605) | @tnguyeng | gfx942 上 MiniMax-M3.1-Flash 的 DSpark draft 滑动窗口注意力走通用 extend 内核，每个 query head 都重读一次窗口（16 个 query head 共享 1 个 KV head）；本 PR 让它改用按 head 组只读一次的 split-KV 内核 WindowedVerifyMLA，该内核此前只在 gfx950 启用。正文在此截断。 |
| 🆕 [#62557](https://github.com/sgl-project/sglang/pull/62557) | @alexsun07 | MI355X（gfx950）上带 DSpark 的 MiniMax-M3.1 服务在 main 上起不来：捕获 draft verify graph 时 LLVM 编译 draft 的 verify 内核触发断言中止；本 PR 修复该编译中止。正文在此截断。 |

#### 权重加载与前向插件

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62556](https://github.com/sgl-project/sglang/pull/62556) | @e260174ntu | Qwen3.5、Qwen4-Exp、Qwen3-Next、Qwen3-MoE 启用 MTP 投机解码时会额外加载独立的 MTP draft 模型，而 checkpoint 缺少 draft 的 mtp.* 权重（例如量化 checkpoint）时完整加载仍静默成功；本 PR 在完整加载 Qwen draft 时校验必需的 MTP 权重。 |
| 🚧 [#62558](https://github.com/sgl-project/sglang/pull/62558) | @b8zhong | 从 model loader 中移除遗留的离线量化与自定义加载路径（ModelOptModelLoader、IncModelLoader、LayeredModelLoader、ExpertPackModelLoader、np_cache_weights_iterator，以及相关 expert_pack、GGUF、AutoRound 辅助与测试），跨 39 个文件删掉 8,674 行。 |
| 🚧 [#62625](https://github.com/sgl-project/sglang/pull/62625) | @dlal-sgl | 让模型与硬件插件可以按架构和设备目标接管已加载模型的 forward，同时保留 SRT 的权重加载、worker 协调、请求调度与 graph capture；动机是插件可能需要用多个内核或编译产物跑完整 forward。正文在此截断。 |

#### 其他 DeepSeek 相关条目

标题或正文提到 DeepSeek 模型族或其专属组件（MLA、DSA、MTP、DSpark、DeepGEMM、indexer 等），按关键词规则归入 A；其中部分 PR 的主体是通用基础设施。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62543](https://github.com/sgl-project/sglang/pull/62543) / 🆕 [#62542](https://github.com/sgl-project/sglang/pull/62542) | @Heisenberg-Yin | #62543 新增 --eplb-algorithm covariance，用每步的专家共激活把平均负载不高但同一步同时繁忙的专家分散到不同 rank，同时每个专家只保留一份物理副本；#62542 把重平衡的规划与打包的 SymmMem copy-engine 传输和 forward 重叠，替代 main 上同步的设备同步、CPU 拷贝以及同步的 FlashRebalance / P2P 权重迁移。 |
| 🆕 [#62552](https://github.com/sgl-project/sglang/pull/62552) | @b8zhong | 把 reserve_trtllm_mxfp4_moe_workspace 泛化为共享的 trtllm_gen_moe_workspace，并向所有非延迟的 FlashInfer trtllm-gen MoE 调用（MXFP4、NVFP4、FP8 block-scale / MXFP8 / per-tensor、BF16）传入 workspace_buffer，保留 do_finalize=False、decode disagg 模式与 no_combine 层的跳过条件。 |
| 🆕 [#62567](https://github.com/sgl-project/sglang/pull/62567) | @paddor | engine 或 Mooncake Store 重启时有两个问题：zeromq 0.6 把重连延迟翻倍到最多 30 s，停机 20 s 后首个事件要晚 2-20 s 才到，期间 cache-aware 路由看不到 engine 恢复的缓存；本 PR 让 router 跟随重启后的 KV 事件发布者，并改用 omq-tokio。正文在此截断。 |
| 🆕 [#62455](https://github.com/sgl-project/sglang/pull/62455) | @WangX0111 | 在 8 张 Ascend A5（950DT）上用 TP8 与 FIA 跑通 MiniMaxAI/MiniMax-M3-MXFP8 的纯文本推理（A3 配方用 ModelSlim W8A8 权重，无法直接加载官方 MXFP8 checkpoint），A5 上 GSM8K 得 95.91%（1,265/1,319），14 个基准里 220 个计时请求全部成功；正文还把 FIA slot 视为主 KV cache 与稀疏 indexer（含 K-only cache）的页。 |
| 🆕 [#62369](https://github.com/sgl-project/sglang/pull/62369) | @mingfeima | 在 Intel Xeon（AMX-INT8 / AMX-BF16 BRGEMM 加 AVX-512）上优化 fused_experts_cpu 的量化 MoE prefill 调度、Stage 2 预解包与 epilogue，覆盖运行时解包的 INT4_W4A8、MXFP4_W4A8_INT8、FP8_W8A16；验证形状包含 DeepSeek-V3 TP=8（E=256、topk=8、N=384、K=7168）（正文在此截断）。 |
| 🆕 [#62412](https://github.com/sgl-project/sglang/pull/62412) | @under-stand | 用 prefetch offloader 启动 Qwen2 时模型构建中途停止：--offload-group-size 8 --offload-num-in-group 5 --offload-prefetch-step 1 --offload-mode cpu 在 offloader.py 的 wrap_modules 处报错；本 PR 在没有 offload hook 的模型上拒绝 --offload-group-size（正文在此截断）。 |

#### DeepSeek 相关的文档、配方与 CI

与 DeepSeek 相关的文档、配方、CI 与测试，按同一规则收录。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62300](https://github.com/sgl-project/sglang/pull/62300) | @bingxche | AMD 测试套件有 22 个文件在 gfx1250 上失败，但被测代码本身没问题（它们检查 gfx1250 没有的内核，或假设了另一款 GPU 的默认值）；本 PR 逐个跳过不适用于 gfx1250 的用例，涉及 test_dsa_indexer_hip.py、test_triton_sparse_mla_hip.py 等（正文在此截断）。 |
| 🆕 [#62322](https://github.com/sgl-project/sglang/pull/62322) | @EdwardXuy | NPU nightly 里两个 Kimi-K3 W4A8 32P 多节点性能套件自 2026-12-27 起持续失败，DSpark 投机接受长度从约 3-6 掉到约 1.0-1.2；本 PR 在 nightly 中停用这两个套件（正文在此截断）。 |
| 🚧 [#62408](https://github.com/sgl-project/sglang/pull/62408) | @xwzheng1020 | Qwen4-35B-A3B 页面称 SGLang 会为 SM12x 上的 ModelOpt NVFP4 专家自动选 Marlin，但 main 上 auto 实际解析为 flashinfer_cutlass，RTX PRO 6000 配方并没有跑 Marlin；本 PR 在 RTX PRO 6000 的 NVFP4 配方（含 MTP 配方）里显式传 --moe-runner-backend marlin（正文在此截断）。 |
| 🆕 [#62416](https://github.com/sgl-project/sglang/pull/62416) | @bingxche | gfx1250 的 AITER 钉版（e279372e3）早于 unified_attention 的两个修复（ROCm/aiter#10169 decode、#10198 prefill），没有它们，query head 数或每 KV head 的 query head 数不是 2 的幂的模型在 gfx1250 上会崩；本 PR cherry-pick 这两个修复（正文在此截断）。 |
| 🆕 [#62418](https://github.com/sgl-project/sglang/pull/62418) | @sglang-bot | 把 sgl-amd-mono（monokernels_hip extra）从 43151273 钉到 47e3d4d7，更新内容包含 deepseek_v4 在 SGLang #48094 之后重新钉 fused mHC 边界的测试提交（正文在此截断）。 |

#### DSA / MLA 融合内核

NVIDIA、AMD、Ascend 三条线上的 DSA / MLA 内核改动，多数为草稿。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#62502](https://github.com/sgl-project/sglang/pull/62502) | @nvpohanh | DSA 的 target verify / draft extend 中每个请求有 n = speculative_num_draft_tokens 行 verify 行，本 PR 改为一遍算出 FP8 paged MQA logits；草稿，堆叠在同系列前两项之上，正文在此截断。 |
| 🚧 [#62497](https://github.com/sgl-project/sglang/pull/62497) | @nvpohanh | 小 batch（decode、1-32 行 MTP verify）下 DSA trtllm 路径先跑 FlashInfer trtllm-gen sparse MLA decode 写 bf16 latent，再单独做一次 bf16 bmm 乘 W_UV，两步在每 query 行 2048 个 top-k FP8 行的形状上都受延迟限制；本 PR 引入 nope-only FP8 稀疏 MLA decode 的 JIT 内核族，把 merge 与 W_UV 融合进去；草稿，正文在此截断。 |
| 🚧 [#62496](https://github.com/sgl-project/sglang/pull/62496) | @nvpohanh | 并发 1 + MTP 时 MLA 的 fused q_a/kv_a linear 只有 M ≤ 16 行，dsv3 fused_a JIT 内核比常规 BF16 分发（FlashInfer cute-dsl mm_bf16）慢约 2 倍，且每个投机周期的 target 层与 draft 层都要跑；本 PR 提供 opt-in 开关改走 FlashInfer mm_bf16；草稿，正文在此截断。 |
| 🚧 [#62495](https://github.com/sgl-project/sglang/pull/62495) | @nvpohanh | MTP（EAGLE，4-5 个 draft 步）下 TP4 的 GLM-5.3-Flash decode 每步要 verify 10-30 行（B=2..5）；M>16 时 BF16 linear 落到 FlashInfer 低 M autotune 之外走 cuBLAS 或 TGV，每次调用比调好的 FlashInfer warp split-K tactic 慢 0.7-1.1 us；本 PR 为 SM103 补 TP4 BF16 warp split-K tactics；草稿，正文在此截断。 |
| 🆕 [#62449](https://github.com/sgl-project/sglang/pull/62449) | @JunyuLiao | mla_fused_prep.cuh 把 DeepSeek MLA 模型每层都要跑的两段预处理各合成 1 次 launch：fused_mla_qka_rmsnorm（q_a_layernorm + kv_a_layernorm）与 fused_mla_rope64_kv512_qpad（非 NeoX RoPE(64) + set_mla_kv_buffer(512, 64) + concat_mla_absorb_q(512, 64)）；本 PR 在 SM90 上启用这套融合，并支持 q_lora_rank=1536；正文在此截断。 |
| 🆕 [#62450](https://github.com/sgl-project/sglang/pull/62450) | @yuychang | gfx950 上 FP8 DSA prefill 用 AITER FlyDSL 的 fp8_mqa_logits 按 4 行一块算分，行数不是 4 的倍数时最后一块的缺失行拿到空 key 窗口 [0, 0)，却会去扫该块真实行窗口之后的全部 key，波及多请求 batch 中靠后的请求；本 PR 对不满的 row block 做 padding；正文在此截断。 |
| 🆕 [#62481](https://github.com/sgl-project/sglang/pull/62481) | @Sptbr | NPU 上 DSA prefill 的 indexer 先跨 CP rank 收集 index key、恢复序列顺序，再把每行 scatter 到 paged cache 槽位；等分 interleave 时 (rank, i) 行的目标已知就是 out_cache_loc[i * cp_size + rank]，本 PR 直接按该映射 scatter，省去再物化一份完整张量；正文在此截断。 |
| 🆕 [#62480](https://github.com/sgl-project/sglang/pull/62480) | @Sptbr | 长上下文 DSA prefill 会把单个请求拆到多个 CP rank：Ascend 先构造一整条内容相同的 request ID 全局向量，各 rank 只读其中一小段；common interleave 路径还对已在界内的 arange 再做一次布尔 mask 过滤，产生输出尺寸依赖数据的算子；本 PR 去掉这两处冗余。 |

#### NextN 草稿与启动预热

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#62505](https://github.com/sgl-project/sglang/pull/62505) | @nvpohanh | 为 EAGLE topk=1 提供 opt-in 的单内核 NextN draft step boundary；草稿，堆叠在另一草稿之上，正文只有堆叠说明，细节未验证。 |
| 🚧 [#62504](https://github.com/sgl-project/sglang/pull/62504) | @nvpohanh | 为 NextN draft 提供 opt-in 的 fused embed + eh_norm 与 push-plane AR 融合；草稿，堆叠在另一草稿之上，正文只有堆叠说明，细节未验证。 |
| 🚧 [#62498](https://github.com/sgl-project/sglang/pull/62498) | @nvpohanh | GLM-5 NextN draft 在 TP8 分片上单 token 的 BF16 routed MoE 走 trtllm_bf16_moe，routing 加两次 GEMM 被拆成多次 launch（8 组 512 x 4096 + 4096 x 256 权重）；SGLANG_OPT_NEXTN_DRAFT_MOE_ONE_LAUNCH=1 把 routing（用原生 fp32 logits）、gate_up、clamped SwiGLU 与 down 合成一次 launch；草稿，正文在此截断。 |
| 🚧 [#62493](https://github.com/sgl-project/sglang/pull/62493) | @nvpohanh | 多个 prefill / decode 内核在首次到达新 shape bucket 时才懒编译：GLM-5 Next 的 mhc_pre 要按 split-K 数特化 DeepGEMM pre-norm GEMM（约 10 s nvcc）与 TileLang big-fuse 内核，16k chunk 以内约有 22 个 bucket，每个 bucket 的首次 prefill 都被阻塞；本 PR 增加 opt-in 的服务形状启动预热与 GLM-5 Next mHC prefill 预热；草稿，正文在此截断。 |

#### DeepSeek-V4 / V4.1 平台适配与文档

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#62510](https://github.com/sgl-project/sglang/pull/62510) | @BourneSun0527 | Ascend 950 上 DeepSeek V4.1 prefill 目前用 QLI 与 QSLI；本草稿评估 token-major 的 DeepGEMM 与 DeepSelect 路径，覆盖 eager prefill 与混合 batch（含 prefix 命中与 context-parallel 查询）；堆叠在另一 PR 之上，依赖 sgl-kernel-npu 的配套改动；正文在此截断。 |
| 🆕 [#62487](https://github.com/sgl-project/sglang/pull/62487) | @McZyWu | Ascend 上静态 DSpark verify 会覆盖图内 accept 用的 prefix 长度：attention metadata 复用了图的 seq_lens 输入，replay 准备 KV 长度时把 verify 宽度加进去并写回该输入，accept 步推进 prefix 时又把 verify 窗口算了一遍；本 PR 在图 replay 中保留 DSpark 的 prefix 长度；正文在此截断。 |
| 🆕 [#62461](https://github.com/sgl-project/sglang/pull/62461) | @NebulaMao | Ascend NPU 上 supports_npu_qsa_block_path() 只检查 QSAProfile 几何（head_dim、n_heads、compress_ratio、block_topk），不看当前 CANN SDK 版本，而该路径依赖 sgl-kernel-npu 的 generic_block_sparse_attention 与 lightning_indexer_v2，两者都要求特定 CANN 版本；本 PR 把该路径限定在 CANN 9.2/9.3；正文在此截断。 |
| 🆕 [#62439](https://github.com/sgl-project/sglang/pull/62439) | @phphlio1 | DeepSeek-V4.1 cookbook 文档补充说明：SGLANG_DEFAULT_THINKING=true 不只对 Chat Completions 生效，自此前一次改动起，未显式设置 thinking 的原生 Messages 与 Responses 请求也会跟随该默认值。 |

#### 投机解码 Worker 重构与 MLA 测试 / CI

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62477](https://github.com/sgl-project/sglang/pull/62477) | @zhaoan12-prc | 为 aiter MLA 非持久 decode + fp8 KV 补回归测试（SGLANG_AITER_MLA_PERSIST=0），填上此前缺失的测试覆盖；main 的 aiter pin 已包含所需的 ROCm/aiter 修复；正文在此截断。 |
| 🚧 [#62458](https://github.com/sgl-project/sglang/pull/62458) | @zx3xyy | MI300 JIT 套件给 test_triton_sparse_mla_hip.py 只分配 35 秒，而它在连续两次 ROCm 10 main 运行中分别耗时 678 秒与 631 秒，同一分片因此超时；本 PR 按实测 sparse MLA 运行时长重新均衡 JIT 测试分片；草稿，正文在此截断。 |

#### DSv4 图捕获、DP 与运行时修正

DSv4/DSv4.1 在 DP attention、breakable CUDA graph 与 draft runner 上的正确性修正与去重。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62419](https://github.com/sgl-project/sglang/pull/62419) | under-stand | attention DP 下各 rank 锁步重放 CUDA/HIP 图，图内捕获的集合通信会跨 rank 配对，而 Dsv41CandidateGraphVariants.select() 按各 rank 自己的 seq_lens_cpu 选变体，持有不同请求的 rank 可能在同一步选到不同变体；本 PR 跨 attention-DP rank 同步 max seq len（正文在此截断）。 |
| 🆕 [#62410](https://github.com/sgl-project/sglang/pull/62410) | under-stand | MegaMoE + attention DP + DP LM head 且 moe_dense_tp_size=1 时，breakable prefill 捕获批次不需要 token gather，global_num_tokens_gpu 与 CPU 侧 DP 计数列表（global_num_tokens_cpu、global_num_tokens_padded_cpu）为 None，而 decoder SWA tail 仍把 per-rank tail 计数传给 enter_late_l…（正文在此截断）；本 PR 保留缺失的 DP gather 元数据。 |
| 🆕 [#62381](https://github.com/sgl-project/sglang/pull/62381) | hnyls2002 | ModelRunner 新增 attn_dcp_size 与 attn_dcp_rank（保留 ROCm DSA draft 分片例外），替换 trtllm_mha_backend、ascend_backend、xpu_backend、dsa_backend、forward_batch_info、model_runner 中重复的 draft-DCP 绕过；per-role load_format 解析移入 ModelExecutionConfig（正文在此截断）。 |
| 🆕 [#62413](https://github.com/sgl-project/sglang/pull/62413) | AkiYangDev | DeepseekV2MoE.forward_deepep 中共享专家在 side stream 上与 routed 专家并行，主流在使用共享输出前必须等待；breakable CUDA graph 捕获时该等待要更早发生，使 event record 与 wait 落在同一捕获段，本 PR 改为只等待仍未完成的共享专家事件。 |
| 🆕 [#62360](https://github.com/sgl-project/sglang/pull/62360) | LIUYellowBlack | 576 宽的 FP4 MLA 行含 288 字节打包值与 36 字节 scale，内存池沿用普通 MLA 的字节数只统计打包张量，导致分配日志、memory_usage.kvcache 与 sglang:kv_cache_memory_usage_gb 少算九分之一的 KV 存储；本 PR 把 FP4 block scale 计入 KV 内存统计（正文在此截断）。 |

#### 低精度内核与硬件适配

Blackwell MXFP8 与 SAIL ZW-M890P FP8 的量化内核，以及 SM120 FP4 KV 原地读取与 gfx1250 非 MLA 两条路径；后两条并非 DeepSeek 专属，按关键词规则归入 A。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62396](https://github.com/sgl-project/sglang/pull/62396) | zhouyiyang9508 | DenseSiluAndMulQuant 目前只对 [128, 128] block-FP8 DeepGEMM 层融合 SwiGLU 与 FP8 量化，use_mxfp8 或 block_fp8_as_mxfp8 开启时关闭融合；Blackwell 上 dense MLP 与 DeepseekV2MLP（含 DeepseekV2MoE.shared_experts）要跑 silu_and_mul 再量化两个内核，本 PR 补上 dense SwiGLU 与 MXFP8 量化的融合（正文在此截断）。 |
| 🆕 [#62395](https://github.com/sgl-project/sglang/pull/62395) | zhouyiyang9508 | DeepGemmRunnerCore._run_contiguous_gemm 的非 swizzled 激活路径只在 swiglu_limit is None 且 scale_block_size == 128 时融合 SwiGLU 与 FP8 量化；Blackwell 上 DEEPGEMM_SCALE_UE8M0=True 时仍有两条 contiguous MoE 生产路径退回 silu_and_mul 加量化两个内核，本 PR 融合 UE8M0 量化与 clamped 激活（正文在此截断）。 |
| 🆕 [#62353](https://github.com/sgl-project/sglang/pull/62353) | AlanJager | 官方 DeepSeek-V4.1-Flash-1214 用 [32, 32] block-FP8（ue8m0 scale）量化 355 个非专家 dense 线性层，384 个 routed MoE 专家保持打包 MXFP4；T-Head SAIL ZW-M890P（sm_89）上 Triton [32, 32] block-FP8 内核被严格限制在 BLOCK_SIZE_K=32，需要多 4 倍的…（正文在此截断），本 PR 增加可选的加载期 [32, 32] FP8 channelwise/bf16 重排与 DSpark 保护。 |
| 🆕 [#62352](https://github.com/sgl-project/sglang/pull/62352) | AlanJager | fp8_kernel.py 的 get_w8a8_block_fp8_configs() 与 get_w8a8_channelwise_fp8_configs() 按 device_name 查调优表，仓库里没有 T-Head SAIL ZW-M890P（sm_89）的表，服务 DeepSeek-V4.1-Flash（1017 个 channelwise FP8 dense 投影…正文在此截断）时无配置可用；本 PR 新增 28 个按设备键的 FP8 GEMM 配置（block32 加 channelwise）。 |
| 🚧 [#62407](https://github.com/sgl-project/sglang/pull/62407) | xwzheng1020 | SM120 上 qsa_fp4_sparse_decode 直接从 FP4 KV pool 读取，但 dispatch 只接受单个请求的行（1 个 decode token 或 4 个 NEXTN verify token），更大的 batch 先把选中的 FP4 K/V 行解包到 BF16 scratch（_compact_kv）再跑 trtllm-gen paged decode；本 PR 改为原地读 FP4 KV pool（Qwen4-35B-A3B NEXTN 场景，正文在此截断）。草稿。 |
| 🆕 [#62422](https://github.com/sgl-project/sglang/pull/62422) | bingxche | 依赖同批的 AITER 修复（作者要求先合入）；gfx1250 上多数非 MLA 模型默认启动即崩溃，aiter 是 ROCm 的默认 attention 后端，decode 走 paged_attention_ragged、prefill 走 CK mha_batch_prefill；本 PR 让非 MLA 模型在 gfx1250 上运行 AITER unified attention（正文在此截断）。 |

#### Engram 与 MTP/DSpark 加载

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#62361](https://github.com/sgl-project/sglang/pull/62361) | zooeyQAQ | CP prefill 下 Engram 跨 CP 组收集 hash ID，各 rank 为所有 hash 列物化 BF16 查找结果（其他 rank 拥有的列填零），再用 AllReduce 汇总后各 rank 取本地 token 切片；已有的 DP All-to-All 查找已能…（正文在此截断），本 PR 把 All-to-All 查找扩展到 prefill CP。草稿。 |
| 🆕 [#62402](https://github.com/sgl-project/sglang/pull/62402) | Muqi1029 | RunaiModelStreamerLoader 过去总是流式读取 hf_weights_files 中的每个分片，改为按缓存的 index.json（0 次远程读）或远程 header 探测（read_safetensors_header）跳过未用分片；打包的 DeepSeek-V3/V4 NextN 与 V4 DSpark draft 加载不再读取全部张量（正文在此截断）。 |
| 🚧 [#62351](https://github.com/sgl-project/sglang/pull/62351) | AlanJager | 以 --engram-config 中 placement 为 cpu、replication 为 per_node 的配置部署 DeepSeek-V4.1-Flash 时（正文在此截断），为 per_node memfd OOM 加保护、在大内存主机上跳过多余的 fadvise，并自动选择 host register 并发；草稿，作者说明已有多个 Engram host-table PR 并行，愿意 rebase、拆分或对齐方向。 |

#### AMD gfx1250 上的 DeepSeek-V4 适配

gfx1250 是 32-lane wave，TileLang 与 AITER 的多数内核无法编译或数值不一致，DeepSeek-V4 相关路径逐个回退到 Triton 并修正数值。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62299](https://github.com/sgl-project/sglang/pull/62299) | bingxche | SGLANG_HACK_FLASHMLA_BACKEND=auto 在 gfx950 以外的 AMD GPU 上都选 TileLang，而 TileLang 头文件没有 gfx1250 的 buffer descriptor，其 GEMM 还会生成 gfx1250 不支持的 gfx12 WMMA builtin，DeepSeek-V4 的第一次 attention 调用就编译失败；本 PR 改为在 gfx1250 上用 Triton 内核做 decode。 |
| 🆕 [#62284](https://github.com/sgl-project/sglang/pull/62284) | bingxche | 两处 float 转 FP8 E4M3 在 gfx1250 上给出错误值：JIT 辅助函数 pack_fp8 回退到软件 cast，把 [256, 448) 全部变成 448 并把 ties 向上进位，影响所有打包 FP8 的 JIT 内核，例如 DeepSeek-V4 的 KV compress 与 store；Triton 的 FP8 MLA KV 写入会把 inf 变成 NaN；本 PR 修正这两处转换。 |
| 🆕 [#62302](https://github.com/sgl-project/sglang/pull/62302) | bingxche | gfx1250 上多数非 MLA 模型起不来或首个请求即失败：ROCm 的默认 attention 后端 aiter 对这些模型 decode 用 paged_attention_ragged、prefill 用 CK 的 mha_batch_prefill，而 AITER 的前者只有 GFX9 版本（正文在此截断）；本 PR（依赖 #62283）在 gfx1250 上把非 MLA 模型默认改为 Triton 后端。 |
| 🆕 [#62304](https://github.com/sgl-project/sglang/pull/62304) | bingxche | test_dsa_triton_topk_transform.py（#47872）的内核在 gfx1250 上编译失败，collector 写死 64-lane wave 而 gfx1250 是 32-lane；由于 _use_triton_topk 只在 gfx942 与 gfx950 上走这个选择器，服务不会走到该内核，本 PR 让该测试只在 gfx942 和 gfx950 上运行，仅测试改动。 |
| 🆕 [#62303](https://github.com/sgl-project/sglang/pull/62303) | bingxche | 自 #48093 起 test_cp_prefill_attaches_before_reindex 在 gfx1250 上报 parallel name 'attn_cp_rank' has not been written in this process：开启 context parallel 后后端还会重建统一 KV 元数据，这一步只在 gfx1250 上运行并读取 CP rank 与 size，而测试没有提供；本 PR 在 prefill 顺序测试里发布 CP rank，仅测试改动。 |

#### DSA / MLA 内核与显存池

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62262](https://github.com/sgl-project/sglang/pull/62262) | JustinTong0323 | 修 #61988：decode CUDA graph 捕获期间 Indexer 以 enable_dual_stream=True 运行，在 current_stream 与 alt_stream 之间传张量却没有 record_stream 固定生命周期，_get_q_k_bf16（双流与 CP all-gather）等处都涉及（正文在此截断）；本 PR 在捕获时固定这些跨流 indexer 张量的生命周期。 |
| 🆕 [#62278](https://github.com/sgl-project/sglang/pull/62278) | LIUYellowBlack | MLATokenToKVPoolFP4.set_mla_kv_buffer 写打包的 NoPE/RoPE 数据和单独一行 block scale：开 decode context parallelism（DCP）时数据 scatter 已为每个加宽 slot 选出 owner 并除以 DCP size，而 scale 写入只跳过 padding、仍把原始 slot 当作每个 rank 的本地行；本 PR 让 FP4 MLA scale 跟随所属 DCP 分片。 |
| 🆕 [#62254](https://github.com/sgl-project/sglang/pull/62254) | LIUYellowBlack | 带 cpu_tensor 的 decode 请求被 retract 时，allocator 可能把它的 KV 恢复到不同的 slot；MLATokenToKVPoolFP4 在 kv_buffer 里每字节存两个 FP4 值、在单独的 kv_scale_buffer 里每 16 个值存一个 scale，而继承来的 MLA CPU 拷贝方法只保存和恢复打包行，下一次读取 combine 就会出错（正文在此截断）；本 PR 在 CPU retraction 中保留 FP4 MLA block scale。 |
| 🆕 [#62337](https://github.com/sgl-project/sglang/pull/62337) | under-stand | 修 #60466：unpad_draft_extend_output 无条件切片 unpad_output_buffer[:total_tokens, :, :]，不检查容量与连续性；TRTLLMMLABackend 会传入容量不足的常驻 CUDA graph buffer（例如 FP4 下 max_num_tokens // 2 的分配，正文在此截断）；本 PR 为 draft-extend 的 pad/unpad 加上容量与连续性保护。 |

#### Ascend DeepSeek-V4、Engram 与 NPU 文档

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62270](https://github.com/sgl-project/sglang/pull/62270) | HEX1A0A | 把 Ascend 950 上已有的 DeepSeek-V4 BF16 路径改为走 sgl-kernel-npu 的公开融合算子：每种 attention 模式只启动一次 sparse_flash_mla，替换原来的 Python BF16 SWA/CSA/HCA attention fallback，并为 eager 执行与 graph replay 构建和刷新 sparse_flash_mla_metadata。 |
| 🆕 [#62265](https://github.com/sgl-project/sglang/pull/62265) | AkiYangDev | Ascend 950 上 CPU 放置会把 FP8 Engram code 移到共享 MemFabric 池，但每个 NPU 仍持有全部 E8M0 scale；四卡 DeepSeek-V4.1-Flash-1214 部署下这些副本每 NPU 占 5.73 GiB，decode graph 与 KV cache 所剩无几；本 PR 提供可选的 node-local MTE 行方案，把 FP8 scale 卸载出去（正文在此截断）。 |

#### DeepSeek-V4.1 模拟器、相关 CI 与权重加载

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62312](https://github.com/sgl-project/sglang/pull/62312) | littlefatfat | 高并发 PD 分离与 DeepSeek-V4.1 CPU 模拟（tools/sglang-simulator/）暴露四个准确性与运行时缺口，涉及 compat.py、engine.py、launch_server.py、parallel.py、model_runner.py、mem_pool_host.py 等文件（正文在此截断）；本 PR 支持 DeepSeek-V4.1 CPU 模拟、BLOCKING PD 重新 bootstrap 与高并发 Decode 校准。 |
| 🆕 [#62310](https://github.com/sgl-project/sglang/pull/62310) | zx3xyy | 失败的 MI300 nightly 在 rank 0 上加载 DeepSeek-V3 花了 2788.66 秒，日志显示检测到共享文件系统（NFS）后启用了预取（正文在此截断）；本 PR 只改 MoRI server 启动参数，恢复不带 NFS 预取的多线程权重加载，叠在 #62269 之上。 |
| 🆕 [#62269](https://github.com/sgl-project/sglang/pull/62269) | zx3xyy | main 上 699b344 的 MI300 nightly 在第四个 MoRI 配置处中断：第一次从共享 NFS 加载 641 GiB 的 DeepSeek-V3 用了 2788.66 秒；本 PR 按每个测试文件的预估耗时推导 nightly 超时。 |
| 🆕 [#62324](https://github.com/sgl-project/sglang/pull/62324) | Muqi1029 | runai-model-streamer 升到 0.18.1 并移除已过时的所有权 workaround：0.17.0 之前 SafetensorsStreamer.get_tensors() 产出的是指向可复用 staging buffer 的零拷贝视图（owned=False 语义），loader 或模型跨迭代保留张量、或把 CPU 张量交给异步线程池时，streamer 复用 buffer 后可能静默损坏数据（正文在此截断）；PR 带 deepseek 标签。 |

#### 其余重点 PR

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62332](https://github.com/sgl-project/sglang/pull/62332) | @whybeyoung | 修 #62325：SGLANG_DEFAULT_THINKING=1 时，不带 chat_template_kwargs.thinking 的 response_format（json_object 或 json_schema）请求返回 200 但 content 为空，JSON 生成在 think 块内被推理解析器剥掉；改为与 prompt 用同一思考判定。 |
| 🚧 [#62334](https://github.com/sgl-project/sglang/pull/62334) / 🚧 [#62307](https://github.com/sgl-project/sglang/pull/62307) | @Martins3 | 打包 7 项独立的 Qwen4 推理优化，覆盖 QSA、HC、GDN、MoE、draft lm_head 与 scheduler；单张 B300（SM103）服务 Qwen4-35B NVFP4、MTP 3 步 draft、并发 144、256k 长上下文负载，输出吞吐合计提升 21.7%。 |

### B1 · 公共模块 · 已合入（33）

**[#62281](https://github.com/sgl-project/sglang/pull/62281) / [#62565](https://github.com/sgl-project/sglang/pull/62565) PP 传输：默认改回 NCCL，copy engine 写标志补 fence**　`✅`　`@YAMY1234`

--pp-transport-backend auto 在 PD prefill 服务器上选 copy engine 传 pipeline stage 间的 hidden states，实测有代价：Qwen4-35B-A3B 在 H200 与 H100 上 4K prompt 的 prefill 慢约 1%，KV cache 少存 0.6% 到 2.5% 的 token，因此把默认改回 NCCL；copy engine 仍作为可选后端保留，并修掉它用 cuMemsetD32Async 写跨 GPU 标志时缺 fence、下一 stage 可能先看到标志的问题。

**[#62471](https://github.com/sgl-project/sglang/pull/62471) / [#62476](https://github.com/sgl-project/sglang/pull/62476) EAGLE 系列边界修复与纯函数抽取**　`✅`　`@hnyls2002`

修 MUSA draft-extend graph runner 映射、非末位 PP rank 上 EAGLEWorkerV2 的 draft_runner 为 None、MultiLayerEagleWorkerV2 等待融合 HiCache 加载、STANDALONE DP 宽度与 CaptureHiddenMode.NULL 隐藏态处理；并把 build_trivial_verify_input、build_verify_draft_probs、compute_draft_window_reaches 等无状态纯函数抽出来直接测试，8 个投机与 KV 测试改为调用它们，同时删掉弱用例。

**[#42739](https://github.com/sgl-project/sglang/pull/42739) / [#51057](https://github.com/sgl-project/sglang/pull/51057) / [#44719](https://github.com/sgl-project/sglang/pull/44719) 推测解码路径优化**　`✅`　`@YAMY1234 / @Estrella-xx`

纯 attention DP（attn_dp_size == tp_size）下，draft head 不再聚齐所有 DP rank 的 hidden 行并投影到本卡词表分片、再把全词表 logits 发回去，只交换贪心 top-1；EAGLE post-verify CUDA graph 的 key 上限在高水位池预留之上提高，避免第 64 个之后的新 key 静默退回 eager；Ascend NPU 启用 --speculative-use-block-verification（该 PR 正文为 PR 模板，细节未验证）。

**[#54634](https://github.com/sgl-project/sglang/pull/54634) PD decode 准入限流**　`✅`　`@nvpohanh`

PD decode 服务器上 KV 已到达的请求只要未超过上限就会在下一个 scheduler step 加入 running batch；本 PR 把准入限制在 k 个 running 请求以内并加最大等待保护。从 k31pro-agentx/consolidated 移植，移植后未在 GPU 上重跑，CPU 单测与 pre-commit 通过。

**[#60235](https://github.com/sgl-project/sglang/pull/60235) / [#45484](https://github.com/sgl-project/sglang/pull/45484) / [#55454](https://github.com/sgl-project/sglang/pull/55454) 权重加载与量化修复**　`✅`　`@JustinTong0323 / @dorado269 / @avifenesh`

RemoteInstanceModelLoader 经 NCCL 按位置传输 named_parameters() 而不带参数名，本 PR 用 /weights_checker 的 per-TP 参数摘要做校验；AMD OffloaderV2 的 Tensor.to("cuda") 副本丢了 is_shuffled 属性，Aiter MoE 会选错预洗牌布局；FlashInfer CUTLASS mm_mxfp8 拒绝 n 或 k 小于 128 的权重，Qwen4-35B-A3B 的 Gated DeltaNet in_proj_ba 只有 64 输出，MXFP8 序列化权重首轮前向即失败。

#### 投机解码 worker 与调度器命名

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62378](https://github.com/sgl-project/sglang/pull/62378) | hnyls2002 | 删掉 Scheduler.model_worker 别名字段，改用 active_worker 属性取执行 worker（有 spec_worker 用 spec_worker，否则 tp_worker），并向 SchedulerBatchResultProcessor 显式传 tp_worker 与 spec_worker；Scheduler.draft_worker 更名为 spec_worker，maybe_init_draft_worker 同步改名（正文在此截断）。 |
| [#61903](https://github.com/sgl-project/sglang/pull/61903) | YAMY1234 | test_eagle_post_verify_graphs.py 在 main 上间歇性以退出码 -6 中止且没有 Python traceback，最近三次定时运行里出现两次；本 PR 让 Python GC 不进入 EAGLE post-verify 的 graph capture（正文在此截断）。 |

#### 调度器、显存池与运行时钩子清理

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62264](https://github.com/sgl-project/sglang/pull/62264) | hnyls2002 | allocate_target_memory_pool 改为返回 None 并去掉跨阶段的 post_capture_configurator 返回值，统一从 ChainAllocator.storage 构造 (plan, sized)，post-capture resize 生效时在 finalize_post_capture_kv 里重建 configurator，并恢复严格的 ast.Expr 检查（正文在此截断）。 |
| [#62301](https://github.com/sgl-project/sglang/pull/62301) | hnyls2002 | 删除 UocrGreedyGraph 与 UOCRDecodeGraphIO，以及 ModelRunner、cuda_graph_setup、DecodeCudaGraphRunner、ForwardBatch 等处的 input_ids_from_graph 与 graph_token_ids 钩子，去掉 UOCR 的 decode graph 旁路与 overlap release（正文在此截断）。 |
| [#62261](https://github.com/sgl-project/sglang/pull/62261) | hnyls2002 | 删除 UocrRequestReceiver，把可选的 async_shm_materializer 直接并入 SchedulerRequestReceiver（接好 has_pending、wait_for_progress、close 与 max_recv_per_poll 上限），并改为在 Scheduler.ingest_requests 里调用 uocr_runtime.prefetch_requests（正文在此截断）。 |

#### 多模态 processor 与前端渲染

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62234](https://github.com/sgl-project/sglang/pull/62234) | dryu-nv | Step 图像 prompt 会被加两次 BOS：chat template 已以 BOS 开头而 tokenizer 又自动补一个时，共享多模态 processor 会给内层 processor 传 add_special_tokens=False，但 Step3VLProcessor 接受该关键字却仍直接调 self.tokenizer(text)（正文在此截断）；本 PR 让该参数真正生效。 |
| [#62021](https://github.com/sgl-project/sglang/pull/62021) | dryu-nv | 只支持图像的 Step processor 会接受视频请求并只返回 prompt token：video_data 有值而无视频占位符时，token 数不匹配会选中 legacy loader，processor 只声明了图像 token，loader 建不出视频迭代器，combine 步骤于是走纯文本分支（正文在此截断）；本 PR 让 Step3VLImageProcessor 拒绝不支持的视频。 |
| [#62161](https://github.com/sgl-project/sglang/pull/62161) | dengyx21 | 把 glm53、minimax_m3、qwen38、step3p5 四个模型渲染器统一到归一化之后只做一次 decline_unrepresentable_numbers 检查，替换原先在原始消息上判断的 has_unrepresentable_raw_numbers，避免被剥离字段上误拒以及漏掉超过 64 位精度的数字（正文在此截断）。 |

#### 内核、量化与硬件适配

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62249](https://github.com/sgl-project/sglang/pull/62249) | michaelzhang-ai | MI300X 上 test_gdn_prefill_graph.py 的 test_replays_match_eager 自一次合入后失败，重放的 prefill graph 与 eager 输出不再逐位一致（ssm_dtype 为 torch.float32、case=0）；原因是 ROCm 的 eager GDN prefill 改为对 Q 做归一化，本 PR 让捕获的 prefill 也用融合的 Q/K/V prepare（正文在此截断）。 |
| [#62120](https://github.com/sgl-project/sglang/pull/62120) | zx3xyy | MI35x GDN prefill job 在第一个 prepare 内核启动前就在 Triton 参数打包阶段失败，ROCm 7.2 编译器拒绝 llvm_fn_attrs；本 PR 只检查一次 HIP backend option 字段，支持的构建保留 max-ilp，否则用默认调度（正文在此截断）。 |
| [#61435](https://github.com/sgl-project/sglang/pull/61435) | Lei9Yang | RTX PRO 5000 72GB Blackwell 在 E=128、N=768 时退回通用 Triton tile，Qwen3-30B-A3B 单卡 TP=1 在 129 token 处切换；按真实路由的验证层上，新表把融合专家延迟从 888 µs 降到 657 µs（129 token）、从 989 µs 降到 742 µs（512 token）。 |
| [#62327](https://github.com/sgl-project/sglang/pull/62327) | QiQiGitH | 为 VocabParallelEmbedding 补上 W4A16_NVFP4 的量化分发支持；正文只有 Fixes 引用与 CI 状态，细节未验证。 |
| [#62131](https://github.com/sgl-project/sglang/pull/62131) | akhilg-nv | VerifySplitKV._run_combine_kernel 的第二阶段 Triton combine 内核 _verify_combine_stage2 负责合并 split-KV 前缀累加与 draft token 上的因果 extend attention，本 PR 把它的 num_warps 从 1 提到 8（正文在此截断，性能数字未在截断前出现）。 |

#### 注意力后端、MoE 与并行

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#60389](https://github.com/sgl-project/sglang/pull/60389) | ch-wan | 统一 GDN decode 每次 graph replay 前都要启动一次 state gather、换算 checkpoint 目标地址并拷贝 query 偏移，给 decode 路径增加主机侧 dispatch；本 PR 捕获一个 Triton 内核，直接读活跃请求表与虚拟到物理表并填入现有后端缓冲。正文在此截断。 |
| [#60386](https://github.com/sgl-project/sglang/pull/60386) | ch-wan | 多数统一 decode step 并不跨越 recurrent-state checkpoint，但每步都准备目标地址并登记为写入，即使 CPU mask 全为 false 也白做 scheduler 工作；本 PR 在非活跃 step 复用零填充的设备输入并精简状态写入跟踪。正文在此截断。 |
| [#58018](https://github.com/sgl-project/sglang/pull/58018) | dlal-sgl | decode context parallelism 的通信组在公共代码里构建，但平台门控只点名内置加速器，外部 provider 想用就得改初始化；本 PR 让 DCP 准入读取 PlatformCapabilities.supports_decode_context_parallel，CUDA、ROCm、NPU、XPU 声明支持。正文在此截断。 |
| [#53283](https://github.com/sgl-project/sglang/pull/53283) | AnuSajikumar6264 | get_default_attn_backend 只有 is_hip（aiter）与 is_mps（torch_native）分支，没有 XPU 分支，未指定后端的 XPU 服务会落到 triton，而 fa3 与 flashinfer 都没有 XPU 内核；本 PR 把 XPU 的 MHA 默认后端设为 intel_xpu。 |
| [#58336](https://github.com/sgl-project/sglang/pull/58336) | JIANGBOFENG | 为 H200 调优小 M 的 Triton MoE up-projection 配置：Qwen4-35B-A3B top-8 形状在 M=8 时 BF16 融合 MoE 中位延迟下降 16.66-18.16%，M=9 时下降 14.00-14.42%（两台 SM90 GPU、8 个种子全部改善），端到端服务结果有涨有跌；E=256、每 rank N=512 时原先会回退到 Triton 3.7.1 的 H200 配置表，正文在此截断。 |

#### 服务、前端与可观测性

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59570](https://github.com/sgl-project/sglang/pull/59570) | amd-Wang-TianLe | agent 类客户端每轮都重发整段对话，/v1/chat/completions 每次都要在 tokenizer 进程里重新渲染并分词整个 prompt；对 Muse Spark Open，这占了低并发下首 token 延迟的大部分（AgentX 355K token 历史会话）。本 PR 改用 Python chat 模板逐段渲染并编码 Muse Spark Open 与 MiniMax-M3.1 的 prompt。正文在此截断。 |
| [#45249](https://github.com/sgl-project/sglang/pull/45249) | jain-ria | Rust sglang.api.v1 服务在 DP 下每个 rank 各起一个监听（--grpc-port + offset），kubelet 的 gRPC 探针只打一个端口，其他 rank 卡死不会被发现，attention DP 下一个 rank 卡住会拖住整组；本 PR 增加覆盖节点上每个 DP rank 的 grpc.health.v1 推理与存活服务。正文在此截断。 |
| [#58512](https://github.com/sgl-project/sglang/pull/58512) | WyattJia | 重开此前被 stale-PR bot 关闭的 PR：让 trace level 1（全局或按请求）下被过滤的线程 span 在显式完成点关闭；按评审意见调整了 TraceReqContextAsync，并把单测适配到新的 check-test-constructor-bypass lint hook。动机部分正文在此截断。 |
| [#54810](https://github.com/sgl-project/sglang/pull/54810) | xuzijian629 | 从混合 batch 里挑行的后端可能给 build_grammar_mask() 传入 [None, None]，查找第一个 grammar 会抛 StopIteration；本 PR 在查不到 grammar 时返回 None，与 grammar 列表缺失或为空的行为一致，并补充全 None 列表的用例。 |

### B2 · 公共模块 · 新提出（148）

**[#62586](https://github.com/sgl-project/sglang/pull/62586) / [#62588](https://github.com/sgl-project/sglang/pull/62588) PD prefill 引擎耗时拆分指标**　`🆕`　`@metamergebot`

#62586 把分离式 prefill 引擎的 wall time 拆成 forward、idle、resume_from_idle、wrapup_before_idle 与 other，补上此前没有计数器的主机侧工作（bootstrap 等待、batch 构建、KV 发送与 cache 回写）；#62588 叠在其上，让流水线并行的各 stage 也能上报该拆分。

**[#62512](https://github.com/sgl-project/sglang/pull/62512) / [#62513](https://github.com/sgl-project/sglang/pull/62513) ROCm 突发负载下的显存分配与调度修复**　`🆕`　`@zhaoan12-prc`

第一项修 ROCm 突发负载下 PyTorch 缓存分配器在普通 segment 上滞留 6–13 GB 超出实际峰值的空闲块（直到设备空闲显存接近 0 GB、ROCr 无法继续扩展），改为把服务期 torch 分配放到 expandable segments 上；第二项修 ROCm 空闲服务器遇到突发请求时，首个准入请求的 prefill 走 eager、结果要等下一个 prefill batch 启动后才处理，改为在下一次 launch 之前先处理该空闲 prefill 的结果；两处正文均在此截断。

**[#62535](https://github.com/sgl-project/sglang/pull/62535) / [#62506](https://github.com/sgl-project/sglang/pull/62506) PD 分离：decode L2 HiCache 放开与握手 dtype 校验**　`🆕`　`@EricKing626 / @under-stand`

第一项：延迟 decode 分配策略（prefill_complete、prefill_start）此前直接拒绝 decode HiCache，而 L1 与 L2 持有的 KV 本就属于 decode、不会跑在分配之前，因此在该策略下是安全的，本 PR 放开 decode L2 HiCache（storage backend 的 prefetch 早于分配，仍不在此列）；第二项：PD 握手只比较 kv_cache_dtype 的原始 CLI 标签，双方都用默认 --kv-cache-dtype auto 但模型 compute dtype 不同时（如 FP16 prefill server）只比标签发现不了差异，改为比较解析后的实际 KV cache dtype。

**[#62392](https://github.com/sgl-project/sglang/pull/62392) [Perf] custom_all_reduce: Batch the loads of the multicast two-shot pull**　`🆕`　`@builtin-pb`

两阶段 multicast all-reduce 中每个线程只发一个跨所有 GPU 的 16 字节 load、存回所有 GPU 后才发下一个 load，NVLink 上同时只有一个 load 在途；改为先发四个 load 再存储，在两块 B300 上同一 all-reduce 耗时减少 16 到 31%（正文在此截断）。

**[#62358](https://github.com/sgl-project/sglang/pull/62358) SM89 以下 A 系列 GPU 的 BF16 上采回退**　`🆕`　`@harrychk`

为 SM89 以下的 NVIDIA A 系列（如 Ampere SM86 的 RTX A6000）加 BF16 上采回退：这些设备没有原生 FP8 tensor-core MMA，Triton 也无法 lower fp8e4nv，block-FP8 模型的 block-FP8 GEMM、FP8 MoE 与 FP8 PLE 路径此前都用不了（正文在此截断）。

**[#62295](https://github.com/sgl-project/sglang/pull/62295) / [#62294](https://github.com/sgl-project/sglang/pull/62294) 投机解码：DFlash-2 Tree-16 与 SM120 GDN 树回放**　`🆕`　`@stuchapin909 / @SivanWho`

#62295 为 DFlash-2 增加严格可选的校准 Tree-16 投机解码：现有 --speculative-dflash-selector greedy 只从候选选择器 lattice 提交单条贪心链，双线性选择器略过度自信时早期分叉错误会浪费 verify token；#62294 让 SM120 上的 GDN verifier 回放投机树时不再为每个 draft 节点写整份状态再为子节点读回，Qwen3.8-27B、8 个 draft 节点、8 个活跃请求时这些快照就占 10.125 GiB。

#### 注意力后端与 CUDA 图

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62619](https://github.com/sgl-project/sglang/pull/62619) | @zcnrex | FlashInfer FA2 在每个请求只有一个 KV chunk 时仍会把 split-KV merge 留在 decode CUDA graph 里；SGLang 传给 decode planner 的是单 token 页，而 FlashInfer 0.7.8 的最小 chunk 为 128 token，本 PR 对单 chunk 的 decode graph 跳过该 merge。正文在此截断。 |
| 🆕 [#62606](https://github.com/sgl-project/sglang/pull/62606) | @samplecatalina | fa3 后端预计算的 decode scheduler metadata 可能与 FA3 内核实际规划的长度不一致，在 SM86、SM89 上内核报 scheduler_metadata must have shape (metadata_size)，启动时捕获 decode CUDA graph 就会让服务起不来；本 PR 改为按内核的 page table 规划 metadata。 |
| 🆕 [#62596](https://github.com/sgl-project/sglang/pull/62596) | @archit15singh | Qwen3-0.6B 选 qsa 作 prefill 后端时，要到 scheduler 才因缺少 KV pool 属性而失败；本 PR 在解析服务参数时按模型的 QSA profile 检查 prefill 与 decode 后端，提前拒绝不兼容的组合。 |
| 🆕 [#62568](https://github.com/sgl-project/sglang/pull/62568) | @rdeban | WindowRead.tree_mask 中 req 被钳到 bs - 1、tree_col 被钳到 [0, width - 1]，但 row = local // read_row[req] 没有钳到 width - 1，在默认的 overlap 调度下做 FlashInfer 滑动窗口 TARGET_VERIFY 时行下标可能越界（正文在此截断）；本 PR 为 read_lens_sum 的上界把行下标钳住。 |
| 🆕 [#62560](https://github.com/sgl-project/sglang/pull/62560) | @rithvik-708 | GDN 与 KDA 模型在未指定投机算法时使用 --enable-linear-replayssm-spec 会以 NoneType // int 的 TypeError 崩溃，而 Mamba2 已有明确报错；该检查原本只在 Mamba2 专用的 _validate_mamba2_replayssm_spec 里，本 PR 让 GDN 与 KDA 模型也在启动时拒绝该组合。 |
| 🚧 [#62547](https://github.com/sgl-project/sglang/pull/62547) | @nvpohanh | FlashInfer autotuner 在调用方 stream 上捕获并重置临时 CUDA graph 来给 tactic 计时，重置会释放被捕获的 cuBLAS workspace；本 PR 提供可选的 side stream 做 tactic profiling，让 graph 重置不破坏已捕获的 workspace。正文在此截断。 |

#### 投机解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62622](https://github.com/sgl-project/sglang/pull/62622) | @zcnrex | 此前为修复 Muse Spark DFlash2 的启动失败而跳过带滑动窗口 KV 层的 draft 的辅助 graph 捕获；窗口层在捕获与 replay 时需要自己的物理写 ID，而 runner 只保存全量 cache 的 ID，这类 draft 仍会在每个 decode 步走 eager 追加。本 PR 为它们捕获辅助 CUDA graph。正文在此截断。 |
| 🚧 [#62608](https://github.com/sgl-project/sglang/pull/62608) | @tnguyeng | gfx942（MI300X / MI325X）上 DFlash2 的 draft 模型走通用路径：候选用 torch.topk、分组卷积拆成多个算子、小 dense GEMM 走 hipBLASLt；gfx950 与 gfx1250 已有融合内核，但 dflash.py 把它们和这些芯片的 attention 一起启用，本 PR 为 gfx942 接上融合内核。正文在此截断。 |
| 🆕 [#62590](https://github.com/sgl-project/sglang/pull/62590) | @Ronnie-Rui | EagleDraftWorker.draft 与 MultiLayerEagleDraftWorker.draft 在有 iteration_ids 计划时会立即用 iteration_ids.write_virtual 覆盖 prepared_out_cache_loc，而 build_chain_tree 仍会为这些 cache-loc 发起 gather；本 PR 跳过这些随后被覆盖的 gather。正文在此截断。 |

#### MoE 内核、量化与权重加载

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62624](https://github.com/sgl-project/sglang/pull/62624) | @yueming-yuan | H200（SM90）配 Triton 3.8.0 时，blockwise [32, 32] fp8_w8a8 MoE 的 E=48, N=2304（EP=8 下 384 个路由专家）与 E=16, N=2304（EP=8 下投机 draft 层的 128 个路由专家）没有调优配置，只能回退到 get_default_config（BLOCK_SIZE_M=64、BLOCK_SIZE_N=32…）；本 PR 补上这两组配置。正文在此截断。 |
| 🆕 [#62544](https://github.com/sgl-project/sglang/pull/62544) | @LinQi0777 | Llama 4 设置 apply_router_weight_on_input=True 时，带专家 adapter 的 hook 式 Triton runner 在默认与 virtual-expert 两条路径上都会算出错误的 hidden states（正文在此截断）；本 PR 在该开关为 True 时把 MoE LoRA 的 router 权重作用到 gate_up。 |
| 🆕 [#62539](https://github.com/sgl-project/sglang/pull/62539) | @Shunkangz | WeightCache 只做一次在线存储校验并精简模型遍历；正文为 PR 模板，细节未验证。 |

#### 调度器、采样与约束解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62616](https://github.com/sgl-project/sglang/pull/62616) | @hnyls2002 | 把每请求的未来 decode token 估计（clipped_remaining_decode 与冻结的 DecodeTokenEstimator）抽到 scheduler_components/decode_token_estimator.py，统一 PrefillAdder、DllmAdmission 与 DocReuse 中重复的估计；并把定长 beam slot 预算并入 running budget。正文在此截断。 |
| 🆕 [#62623](https://github.com/sgl-project/sglang/pull/62623) | @zhengshuomm | Sampler._sync_token_ids_across_tp 在约束解码（sampling_info.grammars）或 SGLANG_SYNC_TOKEN_IDS_ACROSS_TP=1 时用 all_reduce(MIN) 同步 token ID；temperature > 0 的非贪心采样下各 TP rank 可能抽到不同 token，取 MIN 会得到错误结果，本 PR 改为广播 TP leader 的 token ID。 |
| 🆕 [#62602](https://github.com/sgl-project/sglang/pull/62602) | @fromthelogo | SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS=-1 时调度器的 new-token ratio 在第一个 decode 步从 0.7 升到 1.302 而不是衰减，设为 0 则在构造 tracker 时抛 ZeroDivisionError；本 PR 在计算衰减前对非正步数抛 ValueError 并指明该设置。 |
| 🆕 [#62563](https://github.com/sgl-project/sglang/pull/62563) | @RayanChen128 | _should_defer_prefill 只看本 rank 的 running batch；DP attention 下所有 rank 同步推进，低于 min_bs 的 rank 会一轮轮继续接纳 prefill chunk，拖住所有 rank 的 decode，本 PR 改为跨 DP rank 检查 prefill-decode-interval-min-bs。 |
| 🆕 [#62555](https://github.com/sgl-project/sglang/pull/62555) | @LinQi0777 | 在用户自定义 regex 与 EBNF 约束的字面匹配中屏蔽 special token；正文为 PR 模板，细节未验证。 |

#### KV 缓存、内存池与会话状态

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62595](https://github.com/sgl-project/sglang/pull/62595) | @Jad-yehya | --enable-streaming-session 与 --disable-radix-cache 同用于混合 Attention/Mamba 模型时，mamba_extra_buffer_of 为 False、_mamba_radix_cache_resolution 提前返回，没有对齐的 Mamba checkpoint 写入 mamba_ping_pong_track_buffer，paged 或对齐的流式会话因此失效；本 PR 允许在关闭 radix cache 时保留 Mamba checkpoint。正文在此截断。 |
| 🚧 [#62537](https://github.com/sgl-project/sglang/pull/62537) | @IceShip423 | 去掉 NPUPagedTokenToKVPoolAllocator.alloc_extend 中一次不必要的 device-to-host 同步，在没有新分配页时跳过多余的 tensor 操作，并移除 alloc_extend_indices 的旧 wheel 兼容 shim。 |
| 🆕 [#62570](https://github.com/sgl-project/sglang/pull/62570) | @sweetcoolhl-maker | CheckpointReqOutput 声明被拒绝的请求不改变状态，但两个 DP rank 中 A 已释放 KV cache、B 仍在 draining 时，过早的 POST /checkpoint/restore 会返回 HTTP 400（正文在此截断）；本 PR 在拒绝恢复时保留已准备好的 DP rank。 |

#### PD 分离与流水线并行

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#62599](https://github.com/sgl-project/sglang/pull/62599) | @YAMY1234 | PD 分离 + 流水线并行的 prefill server 上，末段保留自己请求的结果而不经输出环传递，对保留结果只提前把首批 token 拷到 host；带 EAGLE 系 draft 模型时 draft 行没有被提前拷贝，本 PR 提前拷贝保留结果中的 draft 行。正文在此截断。 |
| 🚧 [#62585](https://github.com/sgl-project/sglang/pull/62585) | @YAMY1234 | PD 分离 + 流水线并行下 prefill scheduler 在处理前一个 micro-batch 之前就启动下一个 micro-batch，属于前一个 micro-batch 的工作被排到较新的 forward 之后等待；本 PR 让已完成的 micro-batch 不再等待后续 forward。正文在此截断。 |
| 🚧 [#62582](https://github.com/sgl-project/sglang/pull/62582) | @YAMY1234 | 草稿，等待 GB300、B300、H200、H100 的实测数据；此前因 copy engine 在 H100、H200 上比 NCCL 慢约 1%（各 stage 耗时相等时）而把 NCCL 重新设为默认 PP 传输，本 PR 在 PD prefill server 上默认改用 copy engine。正文在此截断。 |
| 🚧 [#62579](https://github.com/sgl-project/sglang/pull/62579) | @YAMY1234 | --pp-transport-backend copy_engine 下 Qwen4-35B-A3B prefill（4K prompt、4 个 stage、64 并发）在 H200 上比 NCCL 慢约 1.2%、H100 慢 1.0%，B300 上不慢；耗时不在拷贝本身，而在必须等待当前 forward 的计算工作，本 PR 让其他 stream 不再承担这类等待 forward 的计算。正文在此截断。 |
| 🆕 [#62566](https://github.com/sgl-project/sglang/pull/62566) | @Ronnie-Rui | DecodePreallocQueue.process_decode_queue 在被阻塞的 tick（回撤 decode batch 或非轮询间隔）跳过准入时也跳过了 move_preallocated 内的失败清理，已绑定未发布的预分配条目失败或超时后一直卡在队列里；本 PR 在阻塞 tick 上也清理，并让 PP1 的 abort 共识对齐。正文在此截断。 |

#### sgl-router 路由与 KV 感知

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62541](https://github.com/sgl-project/sglang/pull/62541) | @YLlllllllllll | PD 分离下启用 --decode-dispatch-limit 时，DecodeGate 按（prefill worker ID + DP rank）在 DashMap 里惰性分配 Arc<Semaphore>，但 worker 下线或从 Prefill 角色切换时没有淘汰路径；长期运行的 PD 部署会持续累积，本 PR 在 worker 移除与角色切换时淘汰条目。正文在此截断。 |
| 🚧 [#62538](https://github.com/sgl-project/sglang/pull/62538) | @mileschintw | router 在 engine 运行期间启动或重启时树是空的，只能学到此后才写入的 block，已缓存前缀的请求可能被路由到没有该前缀的 engine；本 PR 让 router 在晚启动时加载 engine 快照端点提供的 KV 快照。正文在此截断。 |

#### 流式解析与工具调用

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62615](https://github.com/sgl-project/sglang/pull/62615) | @hansontang | GptOssDetector.parse_streaming_increment 自己维护 self._buffer，与 harmony_parser._buffer 并存导致三类流式 bug（跨 chunk 边界静默丢工具调用等）；本 PR 修复丢工具调用与纯文本重复的问题。正文在此截断。 |
| 🆕 [#62614](https://github.com/sgl-project/sglang/pull/62614) | @clchen-dev | MiniMax M3 在检查多余空格时缓存前导空白，只含空白的回复在一次性解析下能完整返回，但流式会丢失，因为继承的 finish 方法只清空基础 buffer；本 PR 在流结束时释放待定的前导空白。 |
| 🆕 [#62612](https://github.com/sgl-project/sglang/pull/62612) | @clchen-dev | Xing 4.0 会跨 chunk 缓存可能的工具调用起始前缀，以 x < 结尾的回复在流结束时丢掉最后一个字符，完整工具调用之后也会丢；本 PR 通过 detector 的 finish 钩子释放部分起始符，并把不完整的工具体挡在普通文本之外。 |
| 🆕 [#62611](https://github.com/sgl-project/sglang/pull/62611) | @clchen-dev | Dots 在 chunk 末尾保留可能的 <dots_function_call> 前缀，流在 x < 之后结束时客户端只收到 x 加空格，因为 detector 的 finish 钩子从未调用已有的 flush；本 PR 在 finish 中使用已有的 pending-text 逻辑。 |
| 🆕 [#62604](https://github.com/sgl-project/sglang/pull/62604) | @clchen-dev | GPT-OSS 流式输出被拆成两块的 analysis 终止符时，SGLang 会把 thought 加上半个终止符当作 reasoning 发出，因为第二个 chunk 到达时 parser 已丢掉标记前缀；本 PR 跨 chunk 保留被拆分的 analysis 终止符。 |
| 🆕 [#62564](https://github.com/sgl-project/sglang/pull/62564) | @saitarrun | BaseFormatDetector.parse_streaming_increment 把工具完成的清理（切分 self._buffer、重置 current_tool_name_sent、推进 current_tool_id）都放在 if cur_arguments is not None 里，省略 arguments 键的零参数工具调用因此永远无法完成；本 PR 修复。 |

#### 服务接口、流式输出与多模态

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62613](https://github.com/sgl-project/sglang/pull/62613) | @hansontang | /v1/responses 在 Harmony 模型（use_harmony=True）下，流式路径会用 _make_reasoning_item 归一化每个 ResponseReasoningItem，在请求 reasoning.summary 时填 summary、在 reasoning.encrypted_content 时附 encrypted_content；本 PR 让非流式响应也填充这两项。 |
| 🆕 [#62601](https://github.com/sgl-project/sglang/pull/62601) | @colman08 | OpenAI 流式消费方只需要下一个文本增量，而默认实现每次唤醒都重建整个前缀，长生成下反复拷贝已输出内容；本 PR 用每请求游标读取新增 chunk，同时保留完整文本供日志、导出与 crash dump 使用。 |
| 🆕 [#62583](https://github.com/sgl-project/sglang/pull/62583) | @AEGO-WRJ | 用 --served-model-name public-bge 服务本地 BAAI/bge-small-en-v1.5 时，GET /v1/models 公布的是 public-bge，但 POST /v1/embeddings 的 model 字段返回本地 checkpoint 目录；本 PR 让 embedding 响应返回实际服务的模型名。 |
| 🆕 [#62584](https://github.com/sgl-project/sglang/pull/62584) | @AEGO-WRJ | embedding benchmark 在请求成功后丢弃 JSON body，实测 BGE 服务下六个 random-ids 文本输入被报成 132 token 而服务端实际处理 146，影响输入吞吐与每请求长度的计算；本 PR 改用服务端上报的 prompt 长度。 |
| 🆕 [#62610](https://github.com/sgl-project/sglang/pull/62610) | @ykakade | Qwen-VL 请求同时带图片、文本里又写出 vision_start、image_pad、vision_end 这类媒体 token 时会返回 400（Prompt has 2 image placeholders but 1 image inputs were provided），且该文本进入历史后后续每轮带图的请求都会失败；本 PR 让被引用的媒体 token 不占用图片槽位。 |

#### AMD / ROCm 硬件适配

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62593](https://github.com/sgl-project/sglang/pull/62593) | @e260174ntu | PyTorch ROCm 下 torch.cuda.get_device_capability() 返回的是 AMD GFX 架构的主次版本号，RDNA2（gfx1030）报 (10, 3)、RDNA3（gfx1100、gfx1151）报 (11, 0)、RDNA4（gfx1200、gfx1201）同样被误报，会被当成 Blackwell；本 PR 为 Blackwell 能力检查加上对 RDNA GPU 的防护。正文在此截断。 |
| 🆕 [#62573](https://github.com/sgl-project/sglang/pull/62573) | @eppaneamd | ROCm 7.2 镜像上可选启用的 gfx950 Gluon GDN prefill（SGLANG_ROCM_GFX950_GDN_PREFILL=1）可能写入错误的 recurrent state 或返回 NaN；本 PR 修正该内核，并保持 ROCm 10 镜像上的结果逐位不变。正文在此截断。 |
| 🚧 [#62620](https://github.com/sgl-project/sglang/pull/62620) | @tnguyeng | gfx942（MI300X / MI325X）上 amd/MiniMax-M3.1-Flash-Quark-MXFP4 的 MoE 以 W4A16 运行（BF16 激活乘 MXFP4 权重，每层两个 triton_kernels grouped GEMM），此前只在 TP2（intermediate 1536）与 TP4（768）有 tile，TP8（384）没有条目而落到默认配置；本 PR 补上 TP8 的 W4A16 tile。正文在此截断。 |

#### PD 分离、HiCache 与 KV 事件

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62464](https://github.com/sgl-project/sglang/pull/62464) | @WEIXILIN0307 | 加固 HiCacheController / HybridCacheController 的模拟钩子与折叠并行存储布局生成：为 HiCacheStorageConfig 枚举折叠的 TP/CP/DCP 部署 lane，统一停放两个控制器下的全部四个存储 worker 线程，并对齐 UnifiedRadixCache 的 sidecar 与 chunked 行为；正文在此截断。 |
| 🆕 [#62457](https://github.com/sgl-project/sglang/pull/62457) | @WEIXILIN0307 | 补发最后一批与空闲跳变前的 HiCache D2H -> L3 事件，让 REQ_DISPATCHER.profile_active 在成对 START_PROFILE 调用之间能自愈，并在 SGLangBenchmarkRunner 结束 profiling 时过滤掉未派发的 RequestStats 占位项。 |
| 🆕 [#62492](https://github.com/sgl-project/sglang/pull/62492) | @thulxl | KV 事件发布器在发送实时 batch 的同一线程上准备 replay：追赶最后几个 batch 的读者要扫完整个保留历史（默认 10,000 步）才发出第一帧 replay，而发送预算管不到这段准备工作；本 PR 改为从 deque 最新端只扫请求的 replay 后缀；正文在此截断。 |

#### 注意力后端与内核修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62534](https://github.com/sgl-project/sglang/pull/62534) | @erickmsoftware | Triton sparse GQA 内核（qsa/sparse_attn.py 的 _sparse_gqa_prefill 与 _sparse_gqa_chunk_prefill）此前已加 safe_next_max 与 normalizer > 0.0 保护，但后加的 SM120 CUDA JIT 内核 sparse_gqa_prefill_sm120.cuh 没有；本 PR 为空块与全被 mask 的块补上 NaN 保护；正文在此截断。 |
| 🆕 [#62508](https://github.com/sgl-project/sglang/pull/62508) | @LightRadiance | Ascend TP + Qwen QSA block attention 部署下，若 GBSA metadata 在首次 TP all-reduce 之前构建，CANN 9.3 会在 HCCL 初始化后拒绝第一次 GenericBlockSparseAttentionMetadata 调用，导致相关 Qwen4 配置的 decode 图捕获中止；本 PR 在构建 GBSA metadata 前先预热 HCCL；正文在此截断。 |
| 🆕 [#62507](https://github.com/sgl-project/sglang/pull/62507) | @yaya159456 | Ascend 原生 extend fallback 与通用 TorchNative 后端是两条独立路径：只按第一个 query 裁一次 KV 前缀，非因果 query 仍会注意到窗口外的 key（例如 514 token、窗口半径 512、Q/K 全零）；本 PR 让 Ascend 原生后端正确处理非因果滑动窗口；正文在此截断。 |
| 🆕 [#62479](https://github.com/sgl-project/sglang/pull/62479) | @adenzhou1350 | Xeon 上 EmbeddingGemma 2 局部层的 token 0 能注意到 token 513（模型用 512 的双向半径）：AMX extend 内核只 mask 旧 key，却放行所有未来 key；本 PR 让 AMX 路径正确处理双向 prefill 与滑动窗口；正文在此截断。 |
| 🆕 [#62478](https://github.com/sgl-project/sglang/pull/62478) | @under-stand | prefill_attention.py 的 _fwd_kernel 用 int32 读每个 batch 的起始下标（tl.load(B_Start_Loc + cur_batch)），而所有 Q/K/V/O 指针偏移都由它算出，大偏移会溢出；本 PR 改用 int64 token offset。 |
| 🆕 [#62443](https://github.com/sgl-project/sglang/pull/62443) | @adenzhou1350 | CPU grouped decode 把 attention logit cap 施加到整块 scratch tile，包括当前 QK 乘积没写入的分数：Gemma 2 布局（batch 4、8 query heads、4 KV heads、长度 128、8 splits）下每个 KV head 与 split 只有 2 × 16 个有效分数，原循环却对 16 × 256 个位置算 tanh；本 PR 跳过无效位置的 padding；正文在此截断。 |

#### 量化与 GEMM / MoE 内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62511](https://github.com/sgl-project/sglang/pull/62511) | @ZailiWang | 优化 Xeon AMX 上 FP8 per-tensor 量化权重的 CPU prefill：针对 down_proj（N=4096, K=14336）这类大 K 的 BF16 FP8 prefill GEMM，改 fp8_scaled_mm_kernel_impl 的实现；正文在此截断。 |
| 🚧 [#62499](https://github.com/sgl-project/sglang/pull/62499) | @nvpohanh | decode / verify 小 batch（M ≤ 8 行）下 dense NVFP4 W4A4 GEMM 受 launch 与延迟限制；FlashInfer 的 cutedsl_low_latency mm_fp4 后端在 GLM-5.3-Flash dense MLP 形状上每次调用比 cute-dsl 快约 0.7-0.8 us 且输出逐位一致；本 PR 在 fp4_gemm 中把小 M 路由到该内核；草稿，正文在此截断。 |
| 🆕 [#62453](https://github.com/sgl-project/sglang/pull/62453) | @Religious-J | 小 decode batch（T=1..16）下标准 block-FP8 Triton MoE runner 要为激活量化和对齐一小段 routed token 列表付出固定开销：最小 batch 几乎没有跨 token 的专家复用，稍大一些则受益于把命中同一专家的 slot 分组；本 PR 为 SM90 增加 opt-in 的 block-FP8 routed decode 路径；正文在此截断。 |
| 🆕 [#62468](https://github.com/sgl-project/sglang/pull/62468) | @Oscilloscope98 | 配合另一 PR 的模型支持，让 MiniCPM-o 5.5 能在 Intel XPU 上以 TP=2 跑在线 FP8：XPU 的 torch._scaled_mm 要求两个 GEMM 维度都能被 16 整除，而 MiniCPM-o 5.5 vision tower 的 MLP 宽 4304，TP=2 时每 rank 为 2152；本 PR 把这类维度改路由到 Triton；正文在此截断。 |
| 🆕 [#62442](https://github.com/sgl-project/sglang/pull/62442) | @bupt-lxc | AMD RDNA 3（gfx1100，如 Radeon PRO W7900、RX 7900 XTX）上未量化的 bf16 / fp16 linear 与 LM head 走 rocBLAS / hipBLASLt 的 F.linear，当 2D 权重矩阵的行字节宽度是 2 KiB 的倍数（常见稠密模型维度都满足）时会有问题；本 PR 在 gfx110x 上启用 128 字节的权重行步长 padding；正文在此截断。 |
| 🆕 [#62446](https://github.com/sgl-project/sglang/pull/62446) | @pengyanai | fp8_kernel.py 的 get_w8a8_block_fp8_configs() 按精确设备名查调优配置，而 configs/ 目录下 NVIDIA RTX 6000D（SM120, 156 SMs）的配置数为 0，所有 block_shape=[32, 32] 的调用都受影响；本 PR 补上该卡的调优配置；正文在此截断。 |
| 🚧 [#62489](https://github.com/sgl-project/sglang/pull/62489) | @tnguyeng | fit_num_stages 会把 Triton 内核的 num_stages 逐级调低直到流水线操作数 tile 装进设备 LDS，但它住在 inkling2_linear.py 里，别的内核（如 Muse Spark prefill router）要用就得连带导入 Inkling-2 内核模块及其 import 期初始化；本 PR 改为按编译器的 async-copy 设置把 pipeline stage 拟合到 LDS；草稿，正文在此截断。 |

#### 工具调用与流式解析

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62491](https://github.com/sgl-project/sglang/pull/62491) | @reynold-hu | PythonicDetector._get_parameter_value 只接受 ast.Constant、ast.Dict、ast.List：带符号的数字会解析成常量上的 ast.UnaryOp，于是 get_weather(location='Reykjavik', temp=-5) 这类调用在参数转换时抛错、整个工具调用被静默跳过，tuple 与 set 字面量也会被丢弃；本 PR 补上这些字面量的解析；正文在此截断。 |
| 🆕 [#62490](https://github.com/sgl-project/sglang/pull/62490) | @thulxl | GLM-5.3 对话在大的延迟工具目录场景下会跨多轮累积大量工具搜索结果，Python renderer 对每个引用都展开并比较整个目录：512 个延迟定义、64 个引用就是 32,768 次比较，而每个名字其实只匹配一个定义；本 PR 对 prompt 内重复的工具引用建索引；正文在此截断。 |
| 🆕 [#62472](https://github.com/sgl-project/sglang/pull/62472) | @adenzhou1350 | 同时开 --reasoning-parser mimo 与 --tool-call-parser mimo 时，流式搜索 where is <think> used 会丢掉整个调用：reasoning parser 把参数剩余部分（含收尾的工具标签）都当成 reasoning，而同样的调用在非流式回复里是成功的；本 PR 保留 MiMo 工具参数里的字面 think 标签。 |
| 🆕 [#62467](https://github.com/sgl-project/sglang/pull/62467) | @under-stand | muse_glimmer_format.py 的 could_start_header() 只要文本里任意位置出现消息起始标记就返回 True，既不检查标记之前的 recipient 是否含空白，也不检查标记是否紧跟 recipient，导致以 to= 开头或引用该标记的普通正文被误判；本 PR 保留这类前导正文；正文在此截断。 |
| 🆕 [#62465](https://github.com/sgl-project/sglang/pull/62465) | @under-stand | ResponseParser._can_grow 决定是否要保留一个完整的分隔符匹配：匹配在缓冲区末尾之前结束时它无条件返回 False，假设该匹配已见到终止字节、结果已定，但这个假设在较短的重叠分隔符上不成立；本 PR 在流式分块之间保留较短的重叠分隔符；正文在此截断。 |
| 🆕 [#62456](https://github.com/sgl-project/sglang/pull/62456) | @dryu-nv | 模板开启 reasoning 时生成文本可能以工具调用开头，例如 write 调用的字符串参数是 x<think>yz：GLM reasoning splitter 在判断调用起点之前就把第一个字面 <think> 当成开标签吃掉，随分块不同会改掉 JSON 参数或串流切分；本 PR 在 sglang-processor 的流式 GLM 工具参数中保留字面 think 标签；正文在此截断。 |

#### 服务前端、基准工具与输入处理

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62488](https://github.com/sgl-project/sglang/pull/62488) | @enternal111 | sglang:prompt_tokens_total 只在请求完成时累加，负载下 rate() 反映的是完成而非到达时刻：排队、长耗时与被中止请求的 prompt token 会被记晚（中止的干脆不记），服务端缺少输入 token 到达的指标；本 PR 新增在请求接收时计数的 received_prompt_tokens_total；正文在此截断。 |
| 🆕 [#62485](https://github.com/sgl-project/sglang/pull/62485) | @Standing-Man | rust-server 在 OpenAI chat completions 路径上去掉内部 /generate 响应的 JSON 往返；正文为 PR 模板，细节未验证。 |
| 🆕 [#62474](https://github.com/sgl-project/sglang/pull/62474) | @under-stand | 流式响应不带 usage（如 stream_options.include_usage: false）时 output_len_reported 为 False、output_len 仍是请求的 max_tokens 上限，calculate_goodput 用 (latency - ttft) 除以它，导致提前停止的响应算出错误的 goodput TPOT；本 PR 在 usage 未上报时不再用 max_tokens；正文在此截断。 |
| 🆕 [#62473](https://github.com/sgl-project/sglang/pull/62473) | @under-stand | server_batch.py 的 should_skip_due_to_token_capacity 只在 input_len_list 非空时才计算最重 DP rank 的上界；用统一 --input-len 且 num_dp_ranks > 1 时，它只比较聚合的 batch_size * (input_len + output_len)，忽略单 rank 的 KV 容量；本 PR 改为按每 rank KV 容量判断；正文在此截断。 |
| 🆕 [#62484](https://github.com/sgl-project/sglang/pull/62484) | @dryu-nv | Step processor 收到的同一张 JPEG 可能是 PIL 图像或已解码的 CHW 张量：1008 × 336 的图 patcher 要两个 504 × 504 窗口，PIL 路径给每个窗口补 168 行黑边，而张量切片只得到 336 × 504 再被拉伸到 504 × 504；patch 数与 token ID 不变，形状检查发现不了；本 PR 为张量裁剪保留短边 padding；正文在此截断。 |
| 🆕 [#62444](https://github.com/sgl-project/sglang/pull/62444) | @RAMZI0TO99 | io_struct.py 的 GenerateReqInput._normalize_image_data() 只看 image_data 首项是否为 list 就在两条不兼容的代码路径间二选一：首项是 None 或单个非 list 图像、后面才是列表时会走错；本 PR 按每个请求归一化 batched image_data 与 mm_hashes；正文在此截断。 |
| 🆕 [#62466](https://github.com/sgl-project/sglang/pull/62466) | @under-stand | gpu_p2p_access_check 用子进程跑探测来生成 GPU P2P 访问缓存，subprocess.run 没有传 timeout，而探测里的 can_actually_p2p 要等它派生的两个 worker，一旦卡住启动就会挂死；本 PR 给该检查加超时。 |

#### 图捕获、beam search 与投机解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62509](https://github.com/sgl-project/sglang/pull/62509) | @zhuyijie88 | 开 --enable-memory-saver 与 SGLANG_MEMORY_SAVER_CUDA_GRAPH=1 时，NPU full-graph 后端把 graph 以位置参数传给只接受关键字参数的适配器，捕获时报 TypeError（_TorchMemorySaverAdapterReal.cuda_graph() takes 1 positional argument but 2 were given），replay 还可能读到未初始化的状态；本 PR 在 memory saver 暂停与恢复之间保留 decode 图状态；正文在此截断。 |
| 🆕 [#62463](https://github.com/sgl-project/sglang/pull/62463) | @lauthu | compact trie worker 除 beam 图外还会捕获普通 decode 图，每个普通 bucket 都保留一份全词表 FP32 logits，即使负载只用 compact trie 解码：词表 151,936、1,800 到 14,400 行的 8 个 bucket 下仅这些输出就占 36.7 GiB；本 PR 降低 compact trie worker 的 CUDA graph 显存占用；正文在此截断。 |
| 🆕 [#62532](https://github.com/sgl-project/sglang/pull/62532) | @Clebrate | 大 beam 的生成式推荐（GR）请求共享同一个 prompt，而每个 beam 各自只有很短的历史；SGLang 标准 beam 路径要求 KV page size 为 1；本 PR 在此前的概念验证基础上，为定长 GR 请求支持更大的 page，并在 Hopper 上加入 paged attention；正文在此截断。 |

#### 调度器

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62389](https://github.com/sgl-project/sglang/pull/62389) | under-stand | 默认 --schedule-policy fcfs 下 retract_decode 通过 _add_request_to_queue(is_retracted=True) 重新入队时无条件 move 到 waiting_queue 尾部，排到更晚到达的请求之后；本 PR 在重入队时恢复 FCFS 到达顺序（正文在此截断）。 |
| 🆕 [#62382](https://github.com/sgl-project/sglang/pull/62382) | colman08 | scheduler 在没有非流式请求需要 flush 的 decode step 上也会构建输出列表；本 PR 在没有符合条件的请求流、结束或到达强制输出间隔时提前返回，保留 idle batch 与定制输出的既有路径（正文在此截断）。 |
| 🆕 [#62384](https://github.com/sgl-project/sglang/pull/62384) | QiQiGitH | waiting-prefix 刷新中避免不必要的列表拷贝与空 action 分发；正文只有关联引用与 CI 状态，细节未验证。 |
| 🆕 [#62383](https://github.com/sgl-project/sglang/pull/62383) | QiQiGitH | merge、abort 与 retract 路径改为遍历 chunked_reqs 而不是单个 chunked_req；正文只有关联引用与 CI 状态，细节未验证。 |

#### 投机解码与 draft runner

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62370](https://github.com/sgl-project/sglang/pull/62370) | MichoChan | 线性 DFlash2 每个请求只校验一条续写，top 候选未命中时排名更低的兄弟分支可能仍与目标一致；MegaTree 用固定数量的校验行覆盖多条路径并沿目标模型的采样在树中前进，在被测混合模型上低并发时收益最大（正文在此截断）。Ascend 上作为可选开关加入。 |
| 🆕 [#62379](https://github.com/sgl-project/sglang/pull/62379) | hnyls2002 | 把 ModelRunner 中仅目标模型生效的初始化钩子收拢到显式的 target-only 阶段辅助函数（_init_target_pre_load、_init_target_post_pool，以及按 target 门控的 __init__ / _prepare_loaded_model / forward 块），保持初始化顺序与 draft runner 默认值不变；并移除一处未用的 is_draft_worker 参数（模块名在正文截断处）。 |
| 🆕 [#62390](https://github.com/sgl-project/sglang/pull/62390) | hnyls2002 | KVCacheConfigurator 过去先给目标 KV 池定尺寸、再读活的 draft runner，还得从 SpecAuxHiddenStateConfig 与原始 ModelConfig 重新推导 draft 属性（KV cache dtype 在 draft_kv_budget.py、configurator.py、pool_sizing.py 中重复 4 次），以及 attention backend、sliding-window 大小、runner 配置等；本 PR 改为直接用活的 draft ModelRunner 给 draft KV 定尺寸（正文在此截断）。 |

#### PD 分离与分布式通信

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62377](https://github.com/sgl-project/sglang/pull/62377) | QiQiGitH | 在准入、需求与上限三处统一限制每请求 decode 预留；正文只有关联引用与 CI 状态，细节未验证。 |
| 🆕 [#62373](https://github.com/sgl-project/sglang/pull/62373) | ayonel | PD 分离中 CommonKVManager 把出站 ZMQ PUSH socket、断开监控与每端点发送锁缓存在无上界的字典（_socket_cache、_monitor_cache、_socket_send_locks），CommonKVReceiver 的出站 PUSH socket 缓存同样无上界，_connect 中失效的监控…（正文在此截断）；本 PR 回收已断开与已绑定的缓存 socket。 |
| 🆕 [#62393](https://github.com/sgl-project/sglang/pull/62393) | under-stand | GroupCoordinator.send_recv_tensor_dict() 把 CPU 张量分给 metadata_group、设备张量分给 device_group，却把全部 P2POp 放进同一个 tensor_ops 列表交给一次 batch_isend_irecv；本 PR 把 CPU 与设备张量分开成批（正文在此截断）。 |
| 🚧 [#62356](https://github.com/sgl-project/sglang/pull/62356) | randomizedcoder | CPU 集合通信在创建与映射后不关闭描述符，缺失对端会让启动无限阻塞；本 PR 改为经创建描述符映射、用 posix_fallocate 分配，并在成功、重试与出错时关闭描述符，同时让 context 持有自己的映射与指针数组以便部分初始化时清理（正文在此截断）。草稿。 |

#### 注意力后端与位置编码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62397](https://github.com/sgl-project/sglang/pull/62397) | under-stand | FA3 decode CUDA graph 捕获时 _init_full_cg_decode_metadata 用 max(metadata.max_seq_len_k, 1) 调用 _compute_scheduler_metadata()，捕获时该值为 1；FA3 上 _decode_uses_static_max_seqlen_k 为 False，flash_attn_with_kvcache 拿不到 max_seqlen_k 而改由…（正文在此截断）；本 PR 改用静态 page-table 宽度给 scheduler_metadata 定尺寸。 |
| 🆕 [#62380](https://github.com/sgl-project/sglang/pull/62380) | mani1106 | breakable prefill CUDA graph（RadixAttention._eager_attention）与 padded extend（_attention_on_real_rows）下 attention_input_scope 已通过 forward_batch._attn_output = output[:query_tokens] 暴露调用方持有的输出切片，FlashAttention、Triton、TRTLLM-MHA、AITER、XPU 后端都已直接写入；本 PR 让 FlashInfer 的 paged prefill 也原地写入（正文在此截断）。 |
| 🆕 [#62387](https://github.com/sgl-project/sglang/pull/62387) | amazingljd | Helion KDA prefill 把每个对角 16x16 块按 exp2(g_i - g_a) 乘 exp2(g_a - g_j) 计算（以块中点为锚），两个指数都截断到 ±126；没有 gate_lower_bound 时某通道在块内衰减可超出该范围，两个被截断的因子不再相消，本应被遗忘的 key…（正文在此截断）；本 PR 在陡峭无界门控下保持对角块精确。 |
| 🆕 [#62386](https://github.com/sgl-project/sglang/pull/62386) | amazingljd | Triton Mamba-2 chunk scan 对 dt * A 在一个 chunk 内做 FP32 cumsum 并用前缀差构造各步衰减因子，dt * A 没有下界而真实 checkpoint 的 A 绝对值很大（Nemotron-Nano-9B-v2 中达 2.7e5），几个强衰减 token 后前缀过大导致后续较小的步…（正文在此截断）；本 PR 给每步 log 衰减加上界。 |
| 🆕 [#62429](https://github.com/sgl-project/sglang/pull/62429) | Thysrael | LinearScalingRotaryEmbedding 为多个 scaling factor 拼接 cos/sin cache，forward_native 会先加 per-token offsets 再查行，而 RotaryEmbedding.forward_cuda 接受同样的参数却把未平移的 positions 传给两个内核；本 PR 让 CUDA RoPE 尊重 per-token cache offsets（正文在此截断）。 |
| 🆕 [#62417](https://github.com/sgl-project/sglang/pull/62417) | xavier030108 | FourierRotaryEmbedding 缓存由 cos_coef 与 sin_coef 派生的 cos/sin 值，首次前向后 update_buffer 置为 True，之后 load_state_dict() 载入不同系数不会重置该标志，后续前向继续复用过期缓存；本 PR 在 load_state_dict 后使 FoPE 缓存失效（正文在此截断）。 |

#### KV 缓存、HiCache 与内存池

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62365](https://github.com/sgl-project/sglang/pull/62365) | sam0532 | HiCacheController.append_host_mem_release() 与 HybridCacheController.append_host_mem_release() 每次提交都按 page_size 做一次 host_indices.split(page_size) 并把每页一个张量视图放进 queue.Queue，scheduler 的排空循环每页做一次阻塞 Queue.get()；大批量备份释放或小页时开销明显，本 PR 改为批量释放 host index（正文在此截断）。 |
| 🆕 [#62346](https://github.com/sgl-project/sglang/pull/62346) | under-stand | UnifiedRadixCache._execute_and_commit_kv_backup() 中，待写回的叶子可能已有 Full KV 常驻主机（device_value.numel() == 0），而剩余的 window/component 拷贝（comp_xfers）仍需分配主机槽位，锚点节点…（正文在此截断）；本 PR 在增量写回期间固定 Full 主机副本。 |
| 🆕 [#62345](https://github.com/sgl-project/sglang/pull/62345) | ygr9237 | 设置 --hicache-size 时，若混合模型某个 PP stage 有 Mamba 层而另一个没有，主机池初始化会卡住：有 Mamba 层的 stage 在容量缩减处等待，空 stage 已按比例返回容量；本 PR 在空 PP stage 上同步固定的 Mamba 容量（正文在此截断）。 |
| 🆕 [#62354](https://github.com/sgl-project/sglang/pull/62354) | Viror-Huang | 混合线性注意力模型在每次前向开头重置或拷贝小的 per-slot 状态表，PyTorch 用 Python 标量做高级索引赋值（tensor[:, indices] = 0）会在主机上物化标量并阻塞主机线程直到前面的 GPU 工作排空，index_fill_ 则把标量直接传给内核；本 PR 改用不阻塞主机的方式重置标量状态（正文在此截断）。 |

#### 服务与前端 API

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62423](https://github.com/sgl-project/sglang/pull/62423) | shang988 | 用 SGLang 服务 Kimi K3.1 Pro 时发现视频输入在各 API 协议间不一致：Chat Completions 能处理内联 MP4 视频并正确识别画面内容，而 Messages 与 Responses 拒绝同类请求；本 PR 为 Messages 与 Responses 支持内联 MP4 视频输入（正文在此截断）。 |
| 🆕 [#62401](https://github.com/sgl-project/sglang/pull/62401) | adenzhou1350 | OpenGVLab/InternVL3-1B 上纯文本请求 /v1/messages/count_tokens 返回 0，而生成路径拿到的是非空 prompt；本 PR 对多模态模型修正 _apply_co…（正文在此截断），使内置 VLM 模板下的纯文本 prompt 计数正确。 |
| 🆕 [#62394](https://github.com/sgl-project/sglang/pull/62394) | starfallhour | 原生 /v1/responses 中 _is_thinking_enabled_for_request 在没有 reasoning 配置与按请求开关时，对 explicit_thinking 与 explicit_enable_thinking 硬编码返回 False，忽略 envs.SGLANG_DEFAULT_THINKING；本 PR 改为读取 effort 不为 none 且 SGLANG_DEFAULT_THINKING 为真。 |
| 🆕 [#62374](https://github.com/sgl-project/sglang/pull/62374) | team-ai-agent | embedding-only 模型被标注为 autoregressive 时，不支持的生成请求会触发崩溃（正文在此截断）；本 PR 在 tokenizer_manager 侧拒绝发往 pooling 模型的生成请求。 |
| 🆕 [#62371](https://github.com/sgl-project/sglang/pull/62371) | dryu-nv | GLM 工具参数可能是生成文本中第一次出现字面 think 标签的位置（arg_value 的值里 x 后接 think 标签包住的 y 再接 z），视响应模式不同会改变工具调用或之前的回答文本；本 PR 在 GLM、Qwen3 与 Nemotron3 的工具调用解析中保留回答文本与字面 think 标签（正文在此截断）。 |
| 🆕 [#62428](https://github.com/sgl-project/sglang/pull/62428) | jessiewei7 | /abort_request 是 admin_optional 端点：引擎带 --admin-api-key 启动时该端点要求 admin key，普通推理用的 --api-key bearer token 会被 401 拒绝；本 PR 为 sgl-router 增加 --worker-admin-api-key 用于 HTTP /abort_request 鉴权（正文在此截断）。 |
| 🆕 [#62388](https://github.com/sgl-project/sglang/pull/62388) | ceshihao | Matryoshka embedding 模型的 head 投影宽度窄于 hidden_size 时（如 EmbeddingGemma2TextModel.embedding_projection 把 hidden_size 映射到 config.embedding_dim），actual_embedding_size 小于 dimensions 且不超过 hidden_size 的请求能通过校验，随后被 pooled_data 切片静默截断；本 PR 按实际 embedding 输出宽度校验 matryoshka 维度（正文在此截断）。 |
| 🆕 [#62403](https://github.com/sgl-project/sglang/pull/62403) | latrawy | gRPC padding 替换 image token ID 后，scheduler 可能给 image token 分配文本位置；本 PR 在 scheduler fallback 中复用 image 模板基于偏移的 M-RoPE 计算，CPU 上八种模型类型校验通过，padding 后的图像与未 padding 参考一致（13 × 20 grid delta 从 0 修正为…正文在此截断）。 |

#### 采样与 LoRA

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62421](https://github.com/sgl-project/sglang/pull/62421) | adenzhou1350 | max_new_tokens=0 的请求在邻居开始生成时可能得到不同的 next-token 分数：相同两个 prompt、相同首行 logits，只把第二个请求的预算从 0 改成 1，temperature 0.5 下 token 107 的 logprob 从 −2.119067 变成 −1.166376；全 scoring 批次走 compu…（正文在此截断），本 PR 让 prefill-only 与混合批次的候选 logprob 一致。 |
| 🆕 [#62391](https://github.com/sgl-project/sglang/pull/62391) | under-stand | lora/utils.py 的 get_default_hidden_dim() 在 qkv_proj 分支无条件读 config.num_key_value_heads，而 OPTConfig 这类普通多头注意力配置没有该字段（或为 None），初始化时抛 AttributeError / TypeError；本 PR 在配置缺失时回退到 num_attention_heads（正文在此截断）。 |
| 🆕 [#62366](https://github.com/sgl-project/sglang/pull/62366) | Ronnie-Rui | _fused_moe_lora 中 a_intermediate_cache1 总是用 torch.zeros 分配；当 shrink_split_k == 1 且 not shared_outer（在 lora_moe_runners.py 的 64 对齐 M 块下）时 shrink 内核会覆写 expand 读取的每条 route…（正文在此截断），本 PR 此时跳过零填充。 |

#### AMD gfx1250 内核、后端与量化适配

gfx1250 跑 32-lane wave，MI300 与 MI355 的 64-lane 假设、gfx950 专用内核与布局都会造成编译失败或数值偏差。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62298](https://github.com/sgl-project/sglang/pull/62298) | bingxche | 多条量化路径选了 gfx1250 没有的内核或权重布局：per-channel FP8 linear 用 hipBLASLt 的 rowwise-scaled GEMM，它没有 gfx1250 solution；Mxfp4MoEMethod 按 gfx950 布局准备专家，而 AITER 在 gfx1250 上期望 gate 与 up 行交错，输出错误或第一次 forward 就失败；本 PR 让 FP8、MXFP4 与 INT4-FP8 MoE 模型能在 gfx1250 上服务。 |
| 🆕 [#62297](https://github.com/sgl-project/sglang/pull/62297) | bingxche | gfx1250 跑 32-lane wave，三处按 MI300 与 MI355 的 64 lane 写死：sgl-kernel 的 utils.h 给 host 代码 WARP_SIZE 64、gfx1250 device 代码 32，moe_topk launcher 与实际构建的内核不匹配导致进程 abort；HiSparse JIT 内核把 WARP_SIZE 写死为 64；本 PR 让 sgl-kernel 与 JIT 内核按 wave32 构建。 |
| 🆕 [#62290](https://github.com/sgl-project/sglang/pull/62290) | bingxche | --linear-attn-verify-backend aiter 背后的内核只面向 gfx942 与 gfx950 构建，gfx1250 上服务能启动但第一次 verify forward 抛 NotImplementedError；本 PR 在 gfx1250 上把该选择解析为 Triton 并打印日志，与解析器对其他设备跑不了的内核的做法一致。 |
| 🆕 [#62289](https://github.com/sgl-project/sglang/pull/62289) | bingxche | torch 2.13 之前 flex_attention 对少于 128 个 query 使用 flex_decode 模板，该模板调用 tl.make_block_ptr，而 Triton 3.9 已把它移除；gfx1250 镜像里是 torch 2.12 与 Triton 3.9，短 prefill 和每个 decode step 都编译失败；本 PR 在 gfx1250 且 torch < 2.13 时改传 kernel_options（正文在此截断）。 |
| 🆕 [#62288](https://github.com/sgl-project/sglang/pull/62288) | bingxche | 两个必须与参考逐位一致的内核被编译器把乘加收缩成 FMA：mhc_combine 要与不带收缩构建的 hc_boundary 内核一致，LTX-2.5 decoder RoPE 用的 __fmul_rn 与 __fadd_rn 在 HIP 里只是普通运算符；本 PR 在 gfx1250 上以不做 FMA 收缩的方式构建这两个内核。 |
| 🆕 [#62287](https://github.com/sgl-project/sglang/pull/62287) | bingxche | set_kv_buffer_prefix_valid_tiled_fp8 必须存下与 eager div_ 加 FP8 cast 相同的字节，gfx1250 上有两处差异：FP8 转换把每个 NaN 都写成 0xFF，而 eager torch 保留符号（+NaN 为 0x7F）；LLVM 把 scale 乘与 BF16/FP16 舍入折成一个 v_fma_mixlo，只舍入一次而 eager 舍入两次；本 PR 修正 prefix-valid KV 写入使其与 eager 的 FP8 字节一致。 |
| 🆕 [#62286](https://github.com/sgl-project/sglang/pull/62286) | bingxche | top_p_renorm_probs_triton 寻找累积质量达到 1 - top_p 的最小概率，top_p 很小时整行的 fp32 求和可能舍入到目标以下，没有 token 达标、整行返回全零；求和顺序取决于 wave size，gfx1250 会命中这一情况；本 PR 在 gfx1250 上保留 top token。 |
| 🆕 [#62283](https://github.com/sgl-project/sglang/pull/62283) | bingxche | gfx1250 上服务中加载新编译的 Triton 内核可能永久挂起：ROCm runtime 在每次加载结束时刷新 GPU 的代码缓存，有其他工作在飞时这次刷新有时不完成，线程卡在 InvalidateCodeCaches、它的 GPU 空闲，其他 rank 一直等它；本 PR 在服务期加载内核前先等待 GPU。 |

#### 调度器与显存池

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62333](https://github.com/sgl-project/sglang/pull/62333) | Viror-Huang | 内存紧张时 PrefillAdder 先试 at-once decode bound，失败后按最短优先预测运行中与候选 decode 的完成顺序；一个共享 prompt 可能占几百上千个 radix-tree 节点，而当前预测要遍历每个请求完整的 root-to-leaf 路径（正文在此截断）；本 PR 把共享前缀的 decode 预测线性化。 |
| 🆕 [#62292](https://github.com/sgl-project/sglang/pull/62292) | 113xiaoji | waiting 队列刷新时 SchedulePlanner 按准入顺序的逆序触碰前缀，每次触碰都同时构造 PyO3 match 结果和 Python MatchResult，而调用方只读 cache_actions；128 个各带 128 token 前缀的缓存请求下，去掉这次转换在一次刷新上省了约 192 µs。 |

#### PD 分离、PP 与 HiCache

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#62318](https://github.com/sgl-project/sglang/pull/62318) | dlal-sgl | 一个 NIXL decode listener 要接收所有 room 的传输状态、staging 消息与 abort 确认，某个状态处理函数抛异常就会结束线程，后面的 room 收不到状态与 abort 确认，KV page 的释放会被拖延；本 PR 让 listener 在消息处理失败后继续存活（草稿，正文在此截断）。 |
| 🆕 [#62272](https://github.com/sgl-project/sglang/pull/62272) | zhuima | PD decode server 上 DecodePreallocator._admission_tokens() 对每个请求都在 prompt 分配之外再扣完整的 --num-reserved-decode-tokens 预留；intake 会裁剪 max_new_tokens 让 prompt 加输出预算装进 KV pool，但 prompt 加 reserve 仍可能超出 pool，move_preallocated() 之后的处理正文在此截断；本 PR 把 decode 准入预留限制在剩余输出之内。 |
| 🆕 [#62277](https://github.com/sgl-project/sglang/pull/62277) | GitGPT-jpg | MooncakeStore._batch_exist 直接返回 self.store.batch_is_exist(key_strs)，不校验返回列表长度是否等于 len(key_strs)；底层 store binding 返回短列表或空列表时，两条 batch_exists_v2 路径会 fail open 而不是拒绝畸形应答；本 PR 加上长度校验。 |
| 🆕 [#62341](https://github.com/sgl-project/sglang/pull/62341) | littlefatfat | CPU 模拟在 parallel folding 之后会继承不兼容的执行设置，并把可变的 ReplaySSM 状态放到 meta device；HiCache load-back 在每一层都重复同一次索引扫描；BLOCKING PD 模拟里 room 可能在所有 Prefill 阶段到达之前就被确认，配置的 bootstrap 延迟也被忽略；本 PR 修正 CPU worker 设置、HiCache 加载与 PP bootstrap 时序。 |

#### 量化与权重加载

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62344](https://github.com/sgl-project/sglang/pull/62344) | under-stand | 修 #58451：quantization/utils.py 的 replace_parameter() 把原地更新路径限定在 type(old) is type(new)、dtype 相同且 untyped_storage().nbytes() 相同，而权重重载与 process_weights_after_loading() 经常传入普通 torch.Tensor（正文在此截断）；本 PR 在 replace_parameter 重载时保留参数存储。 |
| 🆕 [#62293](https://github.com/sgl-project/sglang/pull/62293) | dlal-sgl | GPT-OSS checkpoint 声明 quant_method 为 mxfp4，Neuron 平台自带该 method 的 config 类，但 SGLang 会两次拒绝这个名字：ModelConfig._verify_quantization() 在模型构造时检查内置注册表，loader 在调用平台 hook 之前又检查同一注册表；本 PR 接受由树外平台提供的 checkpoint method。 |

#### 注意力后端与通用内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62340](https://github.com/sgl-project/sglang/pull/62340) | under-stand | 修 #59545：arg_groups/model_overrides 下的 olmo2.py 与 exaone.py 对 80 <= device_sm < 100 一律把 attention_backend 默认设为 fa3，不管 kv_cache_dtype；FA3 的 FP8 KV cache 只支持 Hopper（SM90+），Ampere 与 Ada（SM80/SM89）上服务 Olmo2 或 Exaone 时生成即崩溃；本 PR 在 SM90 以下不再默认 fa3。 |
| 🆕 [#62339](https://github.com/sgl-project/sglang/pull/62339) / 🆕 [#62267](https://github.com/sgl-project/sglang/pull/62267) | lnkerr、zx3xyy | #62339：自 #38806 起符合条件的 eager batch 在融合准备内核里做 Q/K 归一化，capture 仍用分离的 split 与 gate 内核并把归一化留给后续（正文在此截断），ROCm 上 FP32 SSM state 的 GDN prefill replay 过不了精确输出校验，本 PR 让 prefill graph 的 Q/K 归一化与 eager 一致且不改 verify 路由；#62267：MI300 上 TestGDNPrefillGraph.test_replays_match_eager 在 ssm_dtype=torch.float32、case=0 处同样失败（#38806 之前通过），本 PR 让 prefill graph replay 的 Q/K 归一化匹配 eager。 |
| 🆕 [#62306](https://github.com/sgl-project/sglang/pull/62306) | nuki019 | SM120 上固定 tile 的 triton_scaled_mm 会先走完所有 N tile 再进入下一个 M tile；96 行投影、K=5120、N=16384、BM=32 时，80 MiB 的权重矩阵夹在同一个 tile 的两次使用之间，而该 GPU 的 L2 只有 36 MiB；本 PR 在短 prefill 上复用 FP8 权重 tile（形状来自 #52384，与该 PR 独立）。 |
| 🆕 [#62263](https://github.com/sgl-project/sglang/pull/62263) | xiedeyantu | Ascend arch22（A2/A3）上用 BF16 专家权重开 MegaMoE 会让 graph capture 失败，报 Invalid_Argument_Tensor_Format(EZ0017)：MegaMoe 的 weight1 格式是 FRACTAL_NZ，而 BF16 应为 FORMAT_ND（INT8/INT4 才是 FRACTAL_NZ）；本 PR 修正 BF16 MegaMoE 权重与 draft 分发。 |

#### 执行路径与运行时重构

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62338](https://github.com/sgl-project/sglang/pull/62338) | under-stand | 修 #60159：Pooler.forward 在模型 dtype（bfloat16 或 float16）下直接对 tensor 路径和 ragged list-of-tensors 路径调用 nn.functional.normalize(..., p=2, dim=-1)，半精度累加 L2 归约会丢掉单位长度（高维 embedding 尤其明显，正文在此截断）；本 PR 改为在 float32 中归一化半精度 embedding。 |
| 🆕 [#62319](https://github.com/sgl-project/sglang/pull/62319) | mani1106 | Multi-Item Scoring（--enable-mis）与 setwise scoring（token_indices_to_pool）这类 prefill-only 打分在 Qwen3-0.6B、Qwen3.5 等小模型上受 host 开销与 launch 限制，每个 prefill step 的热路径上有三次不必要的 GPU 分配与 H2D/D2H 传输；本 PR 改用 CPU dummy zeros 并跳过未使用的 input logprob token ID。 |

#### 服务前端、协议与工具调用解析

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62331](https://github.com/sgl-project/sglang/pull/62331) | potato9898 | scheduler 用 FINISH_ABORT(..., status_code=HTTPStatus.BAD_REQUEST)（或 500、503）中止请求时，BatchStrOutput 经 msgpack IPC（msgpack_encode 与 msgpack_decode）穿过 scheduler 到 tokenizer 的 ZMQ 通道；HTTPStatus 是 IntEnum，msgpack 解码后 finish_reason 里的状态不再是枚举（正文在此截断）；本 PR 恢复流式 abort 的 HTTPStatus 枚举。 |
| 🆕 [#62330](https://github.com/sgl-project/sglang/pull/62330) | ceshihao | /v1/messages/count_tokens 漏算图像 token：Qwen3.5-0.8B 带一张 1024x768 图片的请求被计为 19 token，而 /v1/messages 对同样的 messages 报 786 个输入 token，纯文本请求计数正确；用 count_tokens 判断何时裁剪上下文的客户端会误以为离上限还很远；本 PR 计入展开后的多模态 token。 |
| 🆕 [#62305](https://github.com/sgl-project/sglang/pull/62305) / 🆕 [#62329](https://github.com/sgl-project/sglang/pull/62329) | under-stand、dryu-nv | #62305 修 #57608：ResponsesRequest.chat_response_format() 返回已校验的 ResponseFormat 实例并被 serving_responses.py 传入 ChatCompletionRequest，而 protocol.py 的 before-validator set_json_schema 假定 response_format 总是 dict（正文在此截断），本 PR 让 ChatCompletionRequest 接受 ResponseFormat 实例；#62329：msgspec 0.20.0 下 loads_json 传入 { 时抛 msgspec.DecodeError 而不是调用方期望的 json.JSONDecodeError，且该版本的 DecodeError 不继承 ValueError，Responses API 对畸形函数参数会跳过 fallback，本 PR 归一化 JSON 解码错误。 |
| 🆕 [#62308](https://github.com/sgl-project/sglang/pull/62308) / 🆕 [#62260](https://github.com/sgl-project/sglang/pull/62260) | under-stand、LightRadiance | #62308 修 #57360：infer_type_from_json_schema 不解析本地 $ref，工具参数 schema 用 $ref 指向 #/$defs/Point 时返回 None，Qwen3CoderDetector._get_param_type 与 GraniteToolCallDetector._declared_type 都退回 string，本 PR 先解析本地 $ref 再推断参数类型；#62260 修 #62256：Pythonic 工具调用解析器在解析前就删掉匹配到的调用块，字符串含裸换行或未转义引号时 Python 解析失败，回复同时丢掉工具调用和文本、可能产生空的 assistant 消息，本 PR 保留无效的 Pythonic 调用。 |
| 🆕 [#62274](https://github.com/sgl-project/sglang/pull/62274) | rickymao-apple | xml-inline 模式下同时开 JSON 值解析与 merge_duplicates=True 时，两个 points 参数分别是 [1,2] 和 [3,4] 会得到 [1, 2, [3, 4]]：第一个数组被误当成已收集值的列表，one-shot 与流式解析传给工具的参数形状都被改变；本 PR 修正重复 XML 工具参数中的数组保留。 |
| 🆕 [#62275](https://github.com/sgl-project/sglang/pull/62275) | rickymao-apple | wrapper 追加 model 或 pipeline 覆盖参数时，backend detection 读第一个值而下游参数解析器用最后一个：sglang serve --model-path ./llm --model-path=./image 即使 ./image 带 Diffusers model index 也会起 LLM 后端；本 PR 让 backend detection 采用最后一个 model 与 pipeline 标志。 |
| 🆕 [#62313](https://github.com/sgl-project/sglang/pull/62313) | 113xiaoji | RustServer.push_generation 每个 decode step 都在 scheduler 线程上运行，而 scheduler 已有扁平的 token 数组与行偏移，把这些偏移转成 BatchHeader.tok_lens 目前要对偏移列表切片两次并逐行调用一次 operator.sub；本 PR 在 Rust 中直接由 scheduler 偏移推导 decode 行长度（#62282 的 decode 输出项，与之独立）。 |

#### 其余重点 PR

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62323](https://github.com/sgl-project/sglang/pull/62323) | @byshiue | 改一个内核或局部算子不该要求重新捕获整个模型：作为 #57046 的第一片加入可选的 graph 复用与回滚，捕获前设置 SGLANG_LIVE_UPDATE_CUDA_GRAPH=1 即可保留可编辑的 graph 模板（正文在此截断）。 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| 🆕 [#62561](https://github.com/sgl-project/sglang/pull/62561) / 🆕 [#62592](https://github.com/sgl-project/sglang/pull/62592) / 🆕 [#62576](https://github.com/sgl-project/sglang/pull/62576) / 🆕 [#62572](https://github.com/sgl-project/sglang/pull/62572) | MAGI-2 视频生成模型接入与优化 | #62561 为 SGLang Diffusion 增加 MAGI-2（480B）的 day-0 支持：由文本、单图或多图/视频/音频参考生成带同步音频的视频，接入模型加载器、Qwen encoder、DiT 与音视频 codec，并支持多 GPU 推理与分层 offload / #62592 把 MAGI-2 Base 的 Qwen3.5-27B 张量并行接到 --encoder-parallel，替代此前绕过 parallel_folding_mode 的 SGLANG_MAGI2_QWEN_TP 专用环境变量 / #62576 在 Ascend 950 上用 W4A4 路由专家降低权重内存与通信开销，以支持更长片段 / #62572 在 sglang-miles 上同步 diffusion 与 main 并接入 MAGI-2 Base、其 rollout 与 448x256 以支持 RL 训练；后三条正文在此截断 |
| 🆕 [#62589](https://github.com/sgl-project/sglang/pull/62589) / 🆕 [#62597](https://github.com/sgl-project/sglang/pull/62597) / 🆕 [#62578](https://github.com/sgl-project/sglang/pull/62578) | 多模态与 diffusion 的正确性及显存修复 | #62589 扩散模型堆叠 QKV adapter 的第二个 einsum 给出 groups 在最外层的 [tokens, groups, width] 逻辑张量，展平后两维会在与基础投影相加前拷贝整个 delta，38,592 token、3 × 7,168 BF16 通道时每层拷贝 1.55 GiB，本 PR 避免该拷贝 / #62597 glm4v_vision_reduces_over_attn_tp() 只把 attention DP 算作收窄 attention-TP 组，而 prefill CP（--enable-prefill-cp、--attn-cp-size > 1）同样会收窄（attn_tp_size = tp_size // attn_dp_size // attn_cp_size），本 PR 让 GLM 视觉塔在 prefill CP 下也做 all-reduce / #62578 Whisper 的时间戳可能落在 30 s 解码窗口内但超出实际提交的音频，31 s 的 WAV 在 29 s 处切分时第一段会与第二段重叠 1 s，本 PR 把 verbose JSON 的段时间限制在各自音频 chunk 内 |
| 🆕 [#62459](https://github.com/sgl-project/sglang/pull/62459) / 🆕 [#62445](https://github.com/sgl-project/sglang/pull/62445) | diffusion 权重加载与 RL rollout | 训练侧 diffusion RL rollout（MiniMax-H3 的 ref2va / i2v / i2i）只需 VAE encoder 把条件与参考输入编码成 latent，VAE decoder 从不被调用（rollout_return_generated_output=False），第一项因此支持 encoder_only VAE 加载模式与部分 H3 VAE 加载 / 第二项面向 Flow-GRPO、DMD2 这类只需零步 prompt 与条件编码和初始噪声与 schedule 生成（rollout_stop_step_index=-1）的 rollout，用零字节 loader stub 跳过 DiT 与 VAE 权重加载；正文在此截断。 |
| 🆕 [#62516](https://github.com/sgl-project/sglang/pull/62516) / 🆕 [#62475](https://github.com/sgl-project/sglang/pull/62475) | diffusion 编码与分词修复 | 第一项修 Vidu-S3 视频编码：_encode_tile 把多帧 CUDA tile（quality=exact）交给 _graphed_encode_tile，后者的 _encode_graphs 只按 (shape, dtype, device) 缓存 CUDA graph，缺少单帧 TileEncodeGraphs.usable 与 fast path 那样的权重迁移保护 / 第二项把 Pi0.5 的 tokenizer 改为懒加载，默认的 google/paligemma-3b-pt-224 是 gated 仓库，之前即使每个请求都自带 tokens 与 token_masks 也会启动失败。 |
| 🆕 [#62483](https://github.com/sgl-project/sglang/pull/62483) / 🆕 [#62434](https://github.com/sgl-project/sglang/pull/62434) | diffusion 性能与基准 | 第一项为 LingBot-VLA 2.0 Base BF16 在 Hopper 上优化 attention 与 MoE routing，opt-in 的 lossless 路径在两轮 H20 replay 中、batch size 1 与 4 下全部 48 个解码 action chunk 与 eager exact 输出逐位一致，依赖另一 PR / 第二项修 diffusion 离线基准的汇总：带 --request-manifest 的运行会打印 Dataset: random 而保存的配置是 request_manifest，控制台还把 CLI 的 resolution 与 step 当作对所有请求生效，部分请求失败时总耗时除以成功数与成功请求均值含义不同；正文在此截断。 |
| 🆕 [#62482](https://github.com/sgl-project/sglang/pull/62482) | 新模型与新量化权重支持 | 为 kimi-k3 启用 Humming 的 MXFP4 MoE 推理，正文为 PR 模板，细节未验证。 |
| 🆕 [#62454](https://github.com/sgl-project/sglang/pull/62454) / 🆕 [#62447](https://github.com/sgl-project/sglang/pull/62447) / 🚧 [#62500](https://github.com/sgl-project/sglang/pull/62500) | 模型特定路径的优化与修复 | 第一项 ERNIE-4.5-VL 的模态专属 MoE 层把文本 token 与视觉 token（图像 patch、视频 patch、视觉分隔 token）分到不同专家池，现在每个 MoE 层都在 CPU 上各自检查逐 token 的视觉 mask，改为每次 forward 只算一次视觉 token 路由 / 第二项修 Intel AMX 路径上 Gemma3 的 Q/K 归一化与全局 RoPE：forward_cpu 拆开融合 QKV 后传入 [tokens, heads, head_dim]，末维步长为 1 的切片进 gemma3_rmsnorm_cpu，而其 CHECK_INPUT_ND<2, 4> 只接受 2 维与 4 维，第一次 Q 归一化就在 attention 之前失败 / 第三项并发 1 时 GLM-5 的末端 mHC 层把 mhc_post、hc_contract 与最终 RMSNorm 分三次 launch，少量 id 的复制未量化 embedding 查表也走通用路径，本 PR 提供 opt-in 的融合末端 norm 与小规模 embedding gather；草稿，正文在此截断。 |
| 🆕 [#62433](https://github.com/sgl-project/sglang/pull/62433) / 🆕 [#62425](https://github.com/sgl-project/sglang/pull/62425) / 🆕 [#62427](https://github.com/sgl-project/sglang/pull/62427) / 🆕 [#62368](https://github.com/sgl-project/sglang/pull/62368) | benchmark 输入校验 | #62433 拒绝非有限的 profile 权重（random.choices 在总和为正时会接受负权重，静默改变负载配比）与只含空白的 VBench 提示文件（重复行时除零）；#62425 让 bench_offline_throughput 在起引擎前校验离线负载尺寸与每请求输出数（batch 为 0 会除零、负 stride 会跳工作，manifest 或 random profile 可在 CLI 校验后覆盖 num_outputs_per_prompt）；#62427 在申请 endpoint 前校验 server_batch 输入（非法 --cache-hit-rate 会静默跳过前缀预热或预热更长的前缀）；#62368 让 benchmark 在探测 /v1/models 收到 401 时不再当作未就绪而另起一个服务进程。 |
| 🆕 [#62432](https://github.com/sgl-project/sglang/pull/62432) / 🆕 [#62424](https://github.com/sgl-project/sglang/pull/62424) / 🆕 [#62431](https://github.com/sgl-project/sglang/pull/62431) | benchmark profiling 与 simulator 修正 | #62432 修 --output-len 2 --profile --profile-stage decode 下 decode 只在 index 0 运行、默认起点为 1 导致 profiling 静默没有 decode trace 的问题，把默认中点截到最后一个 decode step，显式起点不变；#62424 修 --correctness-test --cut-len 0 时输入准备仍取 input_ids[:0]、唯一一次 prefill 收到空 prompt 的问题，零截断时改用完整 token 序列；#62431 让 simulator 的 get_stage_metrics 与 predict_stage_time 一样拒绝非法 pipeline rank，避免调用方把整体 fallback 率当成某个 stage 的指标。 |
| 🆕 [#62415](https://github.com/sgl-project/sglang/pull/62415) / 🆕 [#62414](https://github.com/sgl-project/sglang/pull/62414) | diffusion 权重更新与显存释放 | #62415 给 /release_memory_occupation 增加可选的 drop_weights 模块列表，释放时直接释放这些参数而不是拷到主机内存（同机 RL 引擎 sleep 期间这份主机内存只是开销）；#62414 让从张量与磁盘的权重更新、释放与恢复 handler 汇总所有 rank 的结果，任一 rank 失败即上报，避免该 rank 保留旧权重或在其他 rank 等待时抛错。 |
| 🆕 [#62430](https://github.com/sgl-project/sglang/pull/62430) / 🆕 [#62357](https://github.com/sgl-project/sglang/pull/62357) / 🆕 [#62372](https://github.com/sgl-project/sglang/pull/62372) | diffusion 服务与分布式修正 | #62430 把 openai/utils.py 中写死的四个模型专属结构化媒体字段（reference_timeline、conditions、multiview、lidar）改为声明式 HTTP 媒体准入，并补上本地化与严格的请求字段校验（正文在此截断）；#62357 修 separate_tensors=True 且 gather 维不在首位时 coordinator 先移 rank 轴再切扁平数据、导致返回张量混入多个 rank 的行的问题（影响 Gloo 与 NCCL 的 device_group 回退）；#62372 让 MiniMax-H3 流式解码器的 eager 写入只传重叠部分，不再拼接混合前缀与未变尾部，704 × 1280 的 17 帧 RGB 窗口每次写入省掉 175.31 MiB 的 FP32 临时张量。 |
| 🆕 [#62405](https://github.com/sgl-project/sglang/pull/62405) / 🆕 [#62411](https://github.com/sgl-project/sglang/pull/62411) / 🆕 [#62364](https://github.com/sgl-project/sglang/pull/62364) | 新模型支持与模型特定修正 | #62405 为 MiniCPM-o 4.5 与 5.5 加视觉语言支持：4.5 起改用 Qwen3ForCausalLM，5.5 走 flat checkpoint 配置（text_model_type=qwen3_5_moe_text）并加 MiniCPMOConfig shim（正文在此截断）；#62411 修 LayerNorm 序列并行下 Qwen3 embedding 前向跳过 LogitsProcessor 的 gather、直接把每个 TP rank 的序列分片交给 pooling 的问题；#62364 让 NPU prefill 时 Qwen 的 PLE 短卷积不再把每个请求 pad 到批内最长（16 个请求共 8192 新 token、最长请求新增 6592 token 时临时张量可致 OOM，正文在此截断）。 |
| 🆕 [#62409](https://github.com/sgl-project/sglang/pull/62409) | 跨仓清理与 ROCm 架构门 | 自上一轮跨仓清理以来多个模型集成与重构遗留的未用模块与 helper、重复的工具副本、漏掉 HIP 排除的 NVIDIA-only 架构门、每次调用重复执行两次的 can_use_* 热路径判断、multimodal_gen 中未注册的 SGLANG_* 读取以及重复测试一并处理；正文在此截断。 |
| 🆕 [#62335](https://github.com/sgl-project/sglang/pull/62335) / 🆕 [#62258](https://github.com/sgl-project/sglang/pull/62258) | Mamba SSD 内核 | #62335：Mamba-2 SSD prefill 的四个分块 Triton 内核（chunked BMM、chunk state、变长 chunk state、chunk scan）共享内存占用随软件流水级数与操作数字节宽度增长，在只有 64 KiB 共享内存的 GPU 上会超限，本 PR 加入共享内存感知的 autotune 剪枝与低 stage 配置；#62258：test_mamba_ssm_kernels.py（#48308）纳入 extra-test-cpu-arm64 后 26 个用例中有 12 个失败，全部调用 mamba_chunk_scan_combined_cpu，报 BFloat16 Brgemm VNNI format is only supported on X64…，ssd.cpp 以 VNNI 布局传 bf16/fp16 输入，本 PR 修复 Arm64 上的该 CPU 内核。 |
| 🚧 [#62321](https://github.com/sgl-project/sglang/pull/62321) / 🚧 [#62271](https://github.com/sgl-project/sglang/pull/62271) / 🚧 [#62259](https://github.com/sgl-project/sglang/pull/62259) | AMD gfx942 模型专用调优 | #62321（草稿）：TP8 的 gfx942 上 GLM-5.4-FP8 的 FP8 block-scale linear 大多落到 aiter 默认 CK 内核，服务日志报 not found tuned config in a8w8_blockscale_bpreshuffle（128x6144、512x6144、2048x2048、2624x6144、3072x6144、6144x256、6144x1536、6144x2048），aiter 也没有该专家形状的 gfx942 MoE 行，本 PR 补上调优的 GEMM 与 MoE 行；#62271（草稿）：ROCm 上 Muse Spark 第一次遇到新的 prompt 长度类会卡数秒（_align_scatter_kernel 在服务启动后编译 9.41 s），本 PR 改为在 engine init 阶段预编译 prefill MoE slot alignment，不再为每个 prompt 长度类单独编译；#62259（草稿）：gfx942（MI300X 与 MI325X）低并发下 Muse Spark decode step 的 BF16 dense GEMM（QKV 投影、attention O 投影、joint router 加 pooler，1 到 32 行）没有调优的 row-major 小批量启动，本 PR 为其补上 gfx942 的 row-major 启动。 |
| 🆕 [#62320](https://github.com/sgl-project/sglang/pull/62320) / 🆕 [#62317](https://github.com/sgl-project/sglang/pull/62317) | Qwen3 与 Qwen3.5 内核融合 | #62320：单卡非量化 dense Qwen3.5（如 Qwen3.5-0.8B）在 eager EXTEND 负载（Multi-Item Scoring 即 --enable-mis 且关闭 prefill CUDA graph）下，24 层 decoder 的 host Python 分发开销占 step 延迟很大比例，本 PR 缓存 GemmaRMSNorm 的 CuTe-DSL 分发并增加 plain-eager EXTEND 路径；#62317：--enable-fused-qk-norm-rope 在 CUDA 上仍是可选开启，其 dense-Qwen3 Hopper prefill 快路径 Qwen3Attention.use_prefill_qk_norm_rope 目前只允许 head_dim == 128、attn_tp_size == 1 且 quant_config is None，而 qk_norm_rope.cuh 已实例化并验证了更多形状，本 PR 放宽这些门控并钳制负位置（正文在此截断）。 |
| 🆕 [#62291](https://github.com/sgl-project/sglang/pull/62291) / 🆕 [#62285](https://github.com/sgl-project/sglang/pull/62285) / [#61711](https://github.com/sgl-project/sglang/pull/61711) / [#61599](https://github.com/sgl-project/sglang/pull/61599) / [#59205](https://github.com/sgl-project/sglang/pull/59205) / [#55937](https://github.com/sgl-project/sglang/pull/55937) / [#55840](https://github.com/sgl-project/sglang/pull/55840) | Diffusion 管线 | #62291：Wan2.2 TI2V-5B 接受 --enable-teacache 但 main 上没有内置校准，本 PR 在 Ascend 上为一条文生视频 schedule 启用可选的残差复用，复用现有 Wan TeaCache 逻辑，与 #36767 的校准工具和双专家工作独立；#62285：fuse_scale_shift_kernel 返回 x 的 dtype，gfx1250 上 bf16 的 x 配 fp32 的 scale 在专用内核不接该形状时（例如 [1, 1, C] 的 scale 配 batch 2）会走 torch fallback，而 fallback 返回 fp32，后续 block 都以 fp32 运行，本 PR 让该 fallback 保持输入 dtype。 / 训练侧 diffusion RL rollout（Flow-GRPO、DMD2 反向模拟）只需 sglang-diffusion 做 prompt 与条件编码、初始噪声生成和 schedule 构建，本 PR 支持零步 rollout 并导出未裁剪的 schedule / _quantize_block_fp8_activation 把融合 Triton 内核的门槛写成 capability 精确等于 (10, 3)，SM90、SM100、SM120 都退回 pad、fp32、abs 的 eager 链，本 PR 在 SM90+ 放开融合量化器（正文在此截断）。 / 59205：补上 GPUWorker 侧的自动驻留报告构建与候选收集（_build_auto_residency_report、_collect_auto_residency_targets、_auto_residency_budget_bytes 等），正文在此截断 / 55937：Praxis-1 用融合 Triton 内核替换 attention q/k 准备的 eager RoPE + RMSNorm 链，torch 2.14.1 下快 6.3-27.9 倍，torch 2.15 下在 H100 与 B200 上快 10.5-23.6 倍，并修复 B200 上的 FA4 attention / 55840：Wan2.2 在 TP + SP + CFG 混合并行（如 --tp-size 2 --sp-degree 4 --enable-cfg-parallel --num-gpus 16）下开启 Cache-DiT 会在双 transformer 初始化时崩溃，本 PR 修复。 |
| 🆕 [#62315](https://github.com/sgl-project/sglang/pull/62315) / 🆕 [#62296](https://github.com/sgl-project/sglang/pull/62296) | Qwen4-Exp 与 MiniMax-M2 修复 | #62315 修 #57838：_load_qwen4_exp_ple_buffer 无条件拷贝 ngram_embedding.weight_scale，不检查 PLE embedding 表的最终存储 dtype；FP8 PLE 表被换成 BF16/FP16 权重而 FP8 weight_scale（如约 0.005127）残留的 checkpoint 上运行时查表会出错，本 PR 对 BF16/FP16 表忽略陈旧的 weight_scale；#62296 修 #58163：minimax_m2.py 的 rmsnorm_sumsq_kernel_serial 与 rmsnorm_apply_kernel_serial 用有符号 int32 计算 row_id = tl.program_id(0)，(B - 1) * stride 大于等于 2^31 时 row_id * stride_x1 与 row_id * stride_x2 溢出成负偏移并触发 CUDA illegal memory access，本 PR 改用 int64 行偏移与连续的输出 stride。 |
| 🆕 [#62309](https://github.com/sgl-project/sglang/pull/62309) / 🆕 [#62276](https://github.com/sgl-project/sglang/pull/62276) | MiMo-V2、Nemotron-Decision 与 Unlimited-OCR | #62309：MI355X 上 MiMo-V2.6-Pro-MOPD 依赖两个当前 ROCm 路径没有保持的约定：vision tower 提供 local windows 与 per-head sinks，checkpoint 的图像统计量与写死的 CLIP 值不同，文本主干 Q/K 宽 192、V 宽 128，开 SHUFFLE 5D KV 后缓存命中会丢非对称 KV，本 PR 让 ROCm 路径遵循 vision 设置并在缓存命中时保留非对称 KV；#62276：为 Unlimited-OCR v1 增加 --uocr-ring-swa 选项，从 Ascend ring-SWA 特性 PR #49522 中拆出，避免每个新增内置 ServerArgs 字段都要改共享的 arg_groups/field_order.py 而反复冲突。 |
| [#62255](https://github.com/sgl-project/sglang/pull/62255) | Nemotron-3.5-Decision 候选预算 | state_sees_no_questions 下 51 个各 20 选项的字段加 1 个 5 选项字段能放进 prompt token 上限，却给单次读取贡献 1,025 个候选，超出 checkpoint 的预算；本 PR 让打包读取遵守候选预算（正文在此截断）。 |
| [#61823](https://github.com/sgl-project/sglang/pull/61823) | WeightDaemon 终态校验 | 快照可以与导出时完全一致地重放却仍然得到错误模型，例如导出方漏掉 scale 从 1 改为 2 的更新时，读取方会保留构造默认值，而 load_diff._verify_install() 没有可核对的记录更新；本 PR 给读取方一个独立的参考终态来校验（正文在此截断）。 |
| [#61097](https://github.com/sgl-project/sglang/pull/61097) | Unlimited-OCR-2 性能优化 | 三处独立改动：每层原本对同一 hidden states 跑 q、k、v 与 DASH router 的 q、k 五个 GEMM，加载后把权重合并成一个矩阵，每层只跑一次 GEMM；裁剪 DASH decode 元数据；把视觉编码器改为 graph 捕获（正文在此截断）。 |
| [#60623](https://github.com/sgl-project/sglang/pull/60623) / [#57362](https://github.com/sgl-project/sglang/pull/57362) / [#57844](https://github.com/sgl-project/sglang/pull/57844) | 特定模型内核与推理优化 | 60623：LFM3 的 CuTe DSL gated_causal_conv1d_prefill 按 GPU 容量调整 token chunk、整向量加载 gate 并批量加载 token、去掉单独的初始状态快照，decode 与 prefill 按 layout key 各编译一次并走 TVM-FFI host 路径 / 57362：Muse Spark 与 DFlash 的若干 decode 内核在 griddepcontrol.wait 处空等与前序内核无关的全局加载（静态权重、routing bias、residual stream、gate 张量、RoPE/KV 索引），本 PR 上提这些独立加载并调优 PDL 触发 / 57844：在 Hopper SM90（1×8 H200）上用 --moe-runner-backend marlin --moe-a2a-backend none（EP8）跑通并优化 Amazon Ergo 1.1T MXFP4（hidden_size=8192，moe_intermediate_size=4096，256 routed experts / top-8），含 Humming W4A16 MoE 与 SM90 融合 norm。 |
| [#55105](https://github.com/sgl-project/sglang/pull/55105) / [#53507](https://github.com/sgl-project/sglang/pull/53507) / [#50282](https://github.com/sgl-project/sglang/pull/50282) / [#25171](https://github.com/sgl-project/sglang/pull/25171) | 模型侧解析与加载修复 | 55105：kimi_k25.py 的 Learnable2DInterpPosEmbDivided_fixed 用 torch.from_numpy 注册 time_weight，忽略模型加载器的 device 上下文，buffer 留在 CPU 而其余参数在加速器上；本 PR 在模型设备上创建该 buffer / 53507：GLM-5.3 的 eos_token_id 含 observation 特殊 token（154829），--enable-strict-thinking 下 Glm45Detector.think_excluded_tokens 在 think 块内只屏蔽了 endoftext 等 token（正文在此截断），本 PR 把 observation 也屏蔽 / 50282：Kimi-K3 的工具调用解析器此前已支持流式输出参数，但遇到畸形 XTML 就中断，本 PR 让流式工具调用在畸形 XTML 之后继续 / 25171：修复 Mistral Medium 3.5 加载时内存占用过高导致的 OOM，降低 ministral3 的内存消耗；正文在此截断。 |
| [#58611](https://github.com/sgl-project/sglang/pull/58611) / [#51706](https://github.com/sgl-project/sglang/pull/51706) | 其他算子与框架优化 | 58611：pack_prefix_current 用 cdiv(max_length * h * d, 1024) 的 tile 数作为 CUDA grid 的 Y 轴，超过硬件上限 65535，max_length=65536、h=8、d=128 等长上下文形状下启动即报 Triton Error [CUDA]: invalid argument；本 PR 避免 gridY 溢出 / 51706：在框架与算子层优化 Phi-4-multimodal-instruct 的 CPU 推理：rope_variant.py 开头增加调用 rotary_embedding_cpu 的 CPU 分支，lm_head 使用 packed 权重；正文在此截断。 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（27）

**[#25738](https://github.com/vllm-project/vllm-ascend/pull/25738) / [#25737](https://github.com/vllm-project/vllm-ascend/pull/25737) / [#25708](https://github.com/vllm-project/vllm-ascend/pull/25708) DeepSeek-V4.1 在 A2/A3 的三项性能优化**　`✅`　`@QwertyJack`

旋转 Engram 融合门此前只在 A3 开启（HardwareCapability.ENGRAM_ROTATED_GATE），A2 回落到未融合的 PyTorch engram_gate 与 FP32 逆旋转 MatMul，现统一到 A2/A3（全局旋转是共享的 2D [32, 32] 块）/ owner 侧 W4A8 路由与 INT8 预量化（prepare_owner_routes）此前受 can_use_flat_ep() 限制而要求 pcp_size > 1，现覆盖 dp_size == ep_size（pcp_size == 1、tp_size == 1，如 dp8ep8）的 AllGather MoE / 另加速 A2/A3 非 packed-cache 路径上 DeepseekV41Indexer.select_projected 的稀疏索引排序后处理（prepare_indexer_indices），正文在此截断

**[#23403](https://github.com/vllm-project/vllm-ascend/pull/23403) [Performance][DSV4.1] Fuse mHC and RMSNorm across decoder boundaries on A2/A3**　`✅`　`@jwkkkkkkdada`

DeepSeek V4.1 Flash 在 Attention 与 FFN 边界把 mHC Post、mHC Pre、RMSNorm 分成三个算子执行；新增单个 AscendC 算子 HcPostPreNorm，在 A2/A3 上合并这三个阶段以减少算子启动次数，正文在此截断

**[#29117](https://github.com/vllm-project/vllm-ascend/pull/29117) / [#27832](https://github.com/vllm-project/vllm-ascend/pull/27832) DSpark 投机验证的容量与长度同步修复**　`✅`　`@zzzzwwjj / @wzx0726`

v0.34.0 上 graph-only 细粒度 TP 的 PD 解码失败（接近 max_model_len 时调度器缩短投机验证步长，正文在此截断）：为内部验证预留容量，CPU 单测与两机 DP16 / 1M / DSpark 验证通过 / DCP 下目标模型与 DSpark draft 都能读 device lengths 时，去掉每步 corrected token counts 的 CPU 快照，改动覆盖 draft 加载、backend 选择与 runner 的拷贝判断，并加载 GLM-5.2 MLA DSpark，正文在此截断

**[#28234](https://github.com/vllm-project/vllm-ascend/pull/28234) / [#28695](https://github.com/vllm-project/vllm-ascend/pull/28695) 稀疏 MLA 输出清零与分片 indexer 加速**　`✅`　`@yancqiang / @ShyRa1n`

sfa_v1.py 的 sparse_mla 未屏蔽 padding 的 query 尾部：缓冲区有 query.shape[0] 行（FULL-graph padding / 空分片），内核只写 query_start_loc[-1] 行，尾部残留可能为 NaN 的分配器旧数据，现把未写入行清零，正文在此截断 / DCP 选全局 Top-K 前先交换已排序的本地候选，原 pack 为可编码进 FP32 排序键的 bit 多做一次基数排序，merge 反复访问对端候选定位 owner 截断点，本 PR 加速这两步，正文在此截断

#### DeepSeek 配方、KV 布局与文档修正

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28567](https://github.com/vllm-project/vllm-ascend/pull/28567) / [#27995](https://github.com/vllm-project/vllm-ascend/pull/27995) | @fangfeng-2006 / @tcure1111 | DeepSeek-V4-Flash 的 Ascend overlay 渲染 vllm serve 命令时缺 --served-model-name，服务模型 id 回落到 checkpoint 字符串，离线集群从 NFS 读本地路径权重时会把完整文件系统路径暴露成 model id、每个请求都要重复该路径，本 PR 给每条渲染命令补上该参数 / 把 A3 W8A8 1P1D（ascend_a3_w8a8_pd）设为 Ascend 910C 默认 PD 预设，并把 Qwen3.5-397B-A17B 的 ascend_w4a8c8 标签改名为 W4A8C8 (A2 AND A3 PD)、停用 single_node_tep 等策略，正文在此截断 |
| [#28580](https://github.com/vllm-project/vllm-ascend/pull/28580) | @Angazenn | 移除全部内部 MLA KV-cache NZ 布局执行路径（已无受支持模型使用 KV-cache NZ），additional_config.enable_kv_nz 暂时保留为带启动告警的 no-op，公告 27Q1（2027 Q1）移除；同时删除无人维护的 Qwen3-Next / MLA E2E、Nightly、SIT 测试套件，正文在此截断 |
| [#28544](https://github.com/vllm-project/vllm-ascend/pull/28544) | @mamashengde | Qwen3.5-397B-A17B 基础配方全局设置了两个 DeepGEMM 变量和两个 PD 角色的卷积状态布局，部分 Ascend 变体与预设此前只去掉其中一部分；本 PR 给 ascend_910b、ascend_910c、ascend_950dt 统一加 remove_env 列表，让生成的启动脚本去掉全部三个设置，正文在此截断 |
| [#28999](https://github.com/vllm-project/vllm-ascend/pull/28999) | @xiaobang2019 | docs/source/tutorials/models/Qwen3.8-27B.md 的 A2 示例仍把 qwen3_5_mtp 作为 --speculative-config 的 method（num_speculative_tokens 为 3），该拼写早于方法改名；本 PR 与同文档的 950DT、950PR、A3、300I Duo 示例对齐，正文在此截断 |

#### MLA / MTP 的测试与验收

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27613](https://github.com/vllm-project/vllm-ascend/pull/27613) | @wzx0726 | 按 CP 测试 RFC（按 attention backend 分组、跨兼容检查复用同一 engine），把现有 MLA PCP 与 DCP 用例迁入 test_mla_cp.py，并新增 PCP+DCP 组合、KV 池与 PD 分离传输用例，正文在此截断 |
| [#28187](https://github.com/vllm-project/vllm-ascend/pull/28187) | @chen-commits | A3 Weekly 注册两节点 DeepSeek V4.1 Flash W4A8 预填充/解码任务，并扩展外部 DP runner 覆盖 Responses 与 Messages API（含流式、工具调用、非法请求与恢复） |
| [#28431](https://github.com/vllm-project/vllm-ascend/pull/28431) | @LongbeeRan | Step3_7_Flash_W8A8_A5.yaml 增加三位置 MTP 接受率检查；该单机用例在同一服务上跑 AIME 2026 精度与 GSM8K 性能，把 acceptance_rate.benchmark 显式绑定到 acc_aime2026 可排除后续 GSM8K 请求的采样窗口 |

#### GLM 模型侧改动与 PCP+DCP 短预填充

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28991](https://github.com/vllm-project/vllm-ascend/pull/28991) | @weiguihua2 | 为 GLM-5.3-Flash HiSparse 模型支持 PD 分离（Mooncake MemFabric Pull 与逐层 Push），配合 KPool 压缩 Indexer（AscendIndexerKPoolSpec）、KPool 尾部环形缓存（AscendIndexerKPoolTailSpec）与 KDA 循环状态（MambaSpec），正文在此截断 |
| [#28115](https://github.com/vllm-project/vllm-ascend/pull/28115) | @bnbryan | 实现 GLM-5.4 在 Ascend 上的同机文本生成（R01）：注册 GlmLoopForCausalLM 与 GlmLoopForConditionalGeneration 包装器以加载条件生成 checkpoint；多模态验证与 MTP 由 R02 覆盖，正文在此截断 |
| [#23803](https://github.com/vllm-project/vllm-ascend/pull/23803) | @qqq1357962 | GLM-5.3-Flash 短解码此前用 CANN KeyPool 并为投机回滚重新投影保留的 hidden states；Glm5NextKPoolIndexerBackend 在加载时打包 key 与 gate 权重，一次 matmul 产出 [T, 2D] 投影，并融合 KeyPool 与缓存回写，正文在此截断 |
| [#25104](https://github.com/vllm-project/vllm-ascend/pull/25104) | @Sunny66888 | Model Runner V2 在 PCP 与 DCP 同时开启时支持短预填充走 decode attention：一步只向已计算前缀追加一个 prompt token（不含 MTP draft 槽位）即满足条件，正文在此截断 |

#### 其他 DeepSeek 相关条目

标题或正文提到 DeepSeek 模型族或其专属组件（MLA、DSA、MTP、DSpark、DeepGEMM、indexer 等），按关键词规则归入 A；其中部分 PR 的主体是通用基础设施。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28874](https://github.com/vllm-project/vllm-ascend/pull/28874) | @chujiangang2006 | BF16 Qwen4Exp QSA 热路径下 AscendQwen4ExpQSAAttention.forward 调用不透明的自定义算子 ascend_qsa_shared_dynamic_quant（包装融合投影、LightningIndexerV2 选择、cache 更新与 GBSA attention 事务），无法分段回放；本 PR 把它注册进 Ascend piecewise splitting_ops 并加回归断言（正文在此截断）。 |
| [#28358](https://github.com/vllm-project/vllm-ascend/pull/28358) | @LifeOfCoffee | 为 GLM-5.4 在 Ascend 上支持本地 HiSparse（R05），基于已含 R01 的 main 构建，不依赖 R02（#28443），MTP 不在本 PR 范围内；正文在此截断。 |

#### DeepSeek 相关的文档、配方与 CI

与 DeepSeek 相关的文档、配方、CI 与测试，按同一规则收录。

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27629](https://github.com/vllm-project/vllm-ascend/pull/27629) | @SOMEONEUNSEEN | 对齐模型专属 Docker 选项与 Ascend 部署教程并去掉过时说明，使容器不再需要 --privileged；例如 A3 上 DeepSeek-V4.1-Flash 的 /dev/loop0 与 Qwen3.5-397B-A17B 的 unlimited memlock（正文在此截断）。 |
| [#28325](https://github.com/vllm-project/vllm-ascend/pull/28325) | @JosephYouNew | 只刷新 zai-org/GLM-5.2 Ascend overlay 的人类可读字段（labels、descriptions、runbooks），不改机器可读字段；ascend_w8a8c8 变体的描述写明 ModelSlim W8A8C8 checkpoint 带 INT8 attention 与 indexer 缓存（正文在此截断）。 |
| [#28543](https://github.com/vllm-project/vllm-ascend/pull/28543) | @mamashengde | 从 A3 W4A8C8 的 Prefill 与 Decode 脚本（5.4.4、5.4.5 节）里去掉 export VLLM_SSM_CONV_STATE_LAYOUT=DS，两个角色改用干净环境下的运行时默认值；已确认 Markdown 与 PO 中不再出现 VLLM_SSM_CONV_STATE_LAYOUT、VLLM_DEEP_GEMM_WARMUP、VLLM_USE_DEEP_GEMM。 |
| [#28769](https://github.com/vllm-project/vllm-ascend/pull/28769) | @JosephYouNew | 按 Ascend overlay 通用的命名与 runbook 规范重写 zai-org/GLM-4.7.yaml 的文本字段，其余字段保持逐字节不变；ascend_w8a8_floatmtp 变体的 label 改为 W8A8 (Ascend)（正文在此截断）。 |
| [#29102](https://github.com/vllm-project/vllm-ascend/pull/29102) | @underfituu | 因新版构建出问题，把 releases/v0.35.0rc 上的 ops-transformer 包钉回 2026-12-17 构建，同步更新 Ubuntu 与 openEuler Dockerfile 里 A2/A3/A5 的 aarch64 与 x86_64 版本；正文说明这次回退并不能证明 ops-transformer 就是缓存的 MTP 图失败的原因。 |

### A2 · DeepSeek 相关 · 新提出（79）

**[#29130](https://github.com/vllm-project/vllm-ascend/pull/29130) / [#29129](https://github.com/vllm-project/vllm-ascend/pull/29129) / [#29108](https://github.com/vllm-project/vllm-ascend/pull/29108) DeepSeek-V4.1 Engram：PCP>1 切分崩溃修复与 PIECEWISE 图下多流重叠**　`🆕`　`@LXX1122 / @YLlllllllllll`（29130 与 29129 标题、正文一致，疑为同一修复的重复提交）

#29130/#29129 修复 DeepSeek-V4.1 在 DP>1、PCP>1 且 Engram HBM 按 head 分片（--engram-config '{cpu_offload:false,dp_shared_memory:false}'）时，并发多 DP 负载下抛 ValueError: Engram token count exceeds the DP token slot 的崩溃；#29108 通过拆分 wait op 让 multistream_engram_overlap 在 cudagraph_mode=PIECEWISE 下重新可用，此前 PIECEWISE 模式被强制关闭，因为编译后的 FX 区域不能 trace torch.n…，正文在此截断。

**[#29093](https://github.com/vllm-project/vllm-ascend/pull/29093) / [#29091](https://github.com/vllm-project/vllm-ascend/pull/29091) DeepSeek-V4.1 启动加速：Engram 表 memfd THP 加载与跳过无用 MTP 分片**　`🆕`　`@YLlllllllllll`

#29093 把 host-offload 的 DeepSeek-V4.1 Engram 表共享内存从 multiprocessing.shared_memory.SharedMemory（/dev/shm）改为 memfd THP 分配，并用并行 pread 加载 MXFP8，加速 Ascend NPU 上的冷启动并去掉 /dev/shm tmpfs 配额要求；#29091 在目标模型与 DSpark draft 共用 checkpoint 时用 is_unused_checkpoint_weight 跳过未使用的 MTP 与非 draft 权重分片，减少启动时的 safetensors 分片读取；正文在此截断。

**[#29039](https://github.com/vllm-project/vllm-ascend/pull/29039) GLM-5.4 接入 CATLASS QLI 与 MLA Prolog**　`🆕`　`@TaoChen-M`（含 MXFP8 indexer 加载修复）

在 #28115 的 GLM-5.4 文本模型上补齐 CATLASS QLI 与 MLA Prolog 支持，并修复 indexer 权重加载：GLM-5.4 的 indexer.wk 以 E4M3 存储、每 32 个输入列配一个 UE8M0 scale，Core 把这 128 行与 32 行 BF16 weights_proj 合并，NPU 上直接做 E8M0 到 FP32 转换可能失败，模型适配层改为先解码 scale；正文在此截断。

**[#29044](https://github.com/vllm-project/vllm-ascend/pull/29044) / [#29037](https://github.com/vllm-project/vllm-ascend/pull/29037) / [#28973](https://github.com/vllm-project/vllm-ascend/pull/28973) DSpark 草稿路径三处修复：图回放容量、KV 页隔离与填充越界**　`🆕`　`@drslark / @Wangbei25`

#29044 为 Kimi K3.1 DSpark 解码节点在 recompute 调度与图相关细粒度 TP 下预留内部 DSpark 容量，V2 runner 与注意力布局不变（草稿，正文在此截断）；#29037 把 Qwen3.6-35B-A3B 的 INT8 QFA 目标与 BF16 DSpark 草稿的 KV 块隔离并压缩混合 KV 页；#28973 修细粒度 TP 下短投机验证的填充问题，作者标注 P1：右填充可能覆盖历史 DSpark 草稿 KV，建议暂缓合入。

**[#28955](https://github.com/vllm-project/vllm-ascend/pull/28955) / [#28914](https://github.com/vllm-project/vllm-ascend/pull/28914) DeepSeek-V4.1 稀疏 MLA 与 HiF4 indexer 缓存**　`🆕`　`@rikakuhi / @ksiyuan`（其中 #28955 为草稿）

#28955 让 Ascend 950 上的 DeepSeek V4.1 可选用 FlashInfer 实现滑动窗口与压缩稀疏注意力（opt-in，保留默认路径与 FlashMLA 路径，是稀疏 MLA 工作流 WS-1 的第一部分）；#28914 在 attention_config.indexer_kv_dtype=hif4 时支持 HiFloat4 indexer K 缓存，每行 72 字节（MX-FP4 为 68 字节）。

**[#28920](https://github.com/vllm-project/vllm-ascend/pull/28920) / [#28940](https://github.com/vllm-project/vllm-ascend/pull/28940) / [#28941](https://github.com/vllm-project/vllm-ascend/pull/28941) DeepSeek V4.1 Engram 缓存、通信与加载**　`🆕`　`@ADaBenxiong / @Eurasia32 / @yzchang-plus`

#28920 为 DeepSeek V4.1 Prefill 的 Engram 增加自适应、DP 分片的 HBM 缓存，按 hash head 分配到单个 rank 以免重复行占用 HBM；#28940 在 dp=1、tp>1 的 Host-UVA Engram（cpu_offload）下把多层 TP all_gather 合并成一次，减少 DeepseekV41Model.prepare_engram 的集合通信次数；#28941 让 _validate_engram_config 接受 --load-format bigtensorloader，使 Engram 部署可选 BigTensorLoader 快照加载。

#### MTP 验证与 310P 采样优化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29136](https://github.com/vllm-project/vllm-ascend/pull/29136) / 🆕 [#29134](https://github.com/vllm-project/vllm-ascend/pull/29134) | @LfWhat | #29136：310P 概率式 MTP 验证器在所有请求都用采样时仍计算完整 target argmax 并拷回 CPU，本 PR 把 target argmax 推迟到首个非空 greedy 请求，并去掉每个有效 draft 的 target 概率与均匀抽样回读；#29134：310P MTP 验证中温度缩放会同时产生缩放后的 FP32 张量与第二个全词表 where 结果，本 PR 复用已有 FP32 logits，并跳过 temperature 与 min-p 的 .item() 设备标量读取。两处正文均在此截断。 |
| 🆕 [#29137](https://github.com/vllm-project/vllm-ascend/pull/29137) | @pbhfcycssjlmm | 混合投机与非投机批次（Qwen4-35B-A3B W4A8、MTP=1、TP=1、12P+4D 跨 16 die、Atlas A3 / Ascend 910C 64 GiB、vllm-ascend@5275f4bf7 + vLLM 0.36.0）下，AscendGDNAttentionMetadata 中 spec token 的 argsort 被替换为无排序划分，MTP=1 只是环境参数；正文在此截断。 |
| 🚧 [#29094](https://github.com/vllm-project/vllm-ascend/pull/29094) | @do420 | 为 Mistral 5 Flash（NemoChonk Flash）开启可选的原生顺序 MTP，支持 1–3 个 draft token，基于 #27913 的 Nano 实现；Flash 的 draft 是带 Megatron norms、无 shortcut 分支的单层 MoE，用 draft config 来 c…；正文在此截断。草稿。 |

#### DSpark 与 MLA 推测解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29090](https://github.com/vllm-project/vllm-ascend/pull/29090) | @congcongwu | GLM MLA DSpark 在拒绝采样后需要有效 KV 长度，阻塞式 D2H 拷贝会卡住 CPU 构造 draft attention metadata，而 MLA decode 路径只在 FIA 参数准备时才用到这些值；本 PR 只把活跃行拷进每步的 pin 内存。 |
| 🆕 [#29085](https://github.com/vllm-project/vllm-ascend/pull/29085) | @congcongwu | GLM MLA DSpark 目前对每个 draft 层都请求双向注意力，含因果滑窗层的 checkpoint 会越出训练窗口并看到同块的后续位置；本 PR 按 draft 本地顺序读取 layer_types 并校验 sliding_windo…；正文在此截断。 |
| 🆕 [#29077](https://github.com/vllm-project/vllm-ascend/pull/29077) | @tanjiangshan | DSpark draft（DSparkDeepseekV41ForCausalLM）从未设置 num_moe_layers，vLLM 的 is_mixture_of_experts() 返回 False，EPLB 在 maybe_register_speculator() 中跳过 draft，而 draft 的 MoE 层仍以空 EplbLayerState 构建；本 PR 补上该字段让 EPLB 注册 draft（Fixes #29076）。 |
| 🆕 [#29075](https://github.com/vllm-project/vllm-ascend/pull/29075) | @qianlingfeng1 | HY4 Flash 的 DFly 在拒绝结果已知前就排定 draft token，CPU 侧长度会高估有效 KV；本 PR 去掉 disaggregated eager decode 中准备 FlashMLA slots 时对 input_batch.seq_lens 的回读，并批量化 IndexPool 与 SWA 读取；正文在此截断。 |
| 🆕 [#29107](https://github.com/vllm-project/vllm-ascend/pull/29107) | @YLlllllllllll | DeepSeek-V4.1 非因果 DSpark draft decode 每步都由 AscendDSAV41MetadataBuilder._prepare_query_inputs 调用 build_dspark_swa_indices(use_logical_indices=True) 再到 build_dspark_swa_indices_triton，每次新分配两个临时 NPU 张量（indices 形状为 (n…）；本 PR 复用预分配输出缓冲；正文在此截断。 |

#### MLA、QSMLA 与稀疏 Indexer

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29122](https://github.com/vllm-project/vllm-ascend/pull/29122) | @bnbryan | GLM-5.4 在 A2 与 A3 上目前对保留历史和滑窗分别做稀疏注意力再合并 softmax 统计；本 PR 把 packed INT8 KV 接到 FlashInfer Ascend C，用一次 QSMLA 调用完成，基于 #28358 的本地 HiSparse 支持（Refs #28085）；正文在此截断。 |
| 🆕 [#29095](https://github.com/vllm-project/vllm-ascend/pull/29095) | @ZhouTangjun | enable_sparse_li_c8=true 与 c8_enable_reshape_optim=true 同时开启会得到错误的稀疏注意力输出：v0.27.1rc1、Ascend 910C 上 NIAH 4×32K 得分 0/4（R60 SFA+LI、R62 LI-only、R67 SFA+LI+MLAPO 均开启 reshape optim）；本 PR 在启用 LI C8 时拒绝 c8_enable_reshape_optim；正文在此截断。 |
| 🆕 [#29103](https://github.com/vllm-project/vllm-ascend/pull/29103) | @ZhouTangjun | 文档：Sparse Decode Offload 的 Lightning Indexer C8（enable_sparse_li_c8=true）必须在 Prefill 与 Decode 两侧同时开启，只在 Decode 开启会报 MembPull indexer layout mismatch（P external block bytes=32768, D=16384）；并说明 c8…；正文在此截断。 |
| 🆕 [#29082](https://github.com/vllm-project/vllm-ascend/pull/29082) | @yaya159456 | 同方向的两个未完成通知可能共用一个 event ID（FetchEventID 找到空位但不预留，FIFO 顺序等待会掩盖别名），本 PR 为 AddRmsNormBias 与 Lightning Indexer 预留不同 event ID；设备上观察到的是别名，不是错误数值或挂起（Related to #28861）；正文在此截断。 |
| 🆕 [#29078](https://github.com/vllm-project/vllm-ascend/pull/29078) | @dypforever | Atlas A2/A3/A5 上 Qwen4Exp（Qwen4-35B-A3B）与 Qwen3.8-Flash-Next 的 QSA 层，把 Indexer QLIv2 的 query 准备（triton_qsa_rmsnorm_mrope + prepare_qli_query）与 4:1 raw-key 组压缩及 ring-buffer 状态更新（qsa_compress_groups_with_ratio + store_qsa_c8_rows + qs…）做 INT8/FP8 融合；正文在此截断。 |
| 🚧 [#29060](https://github.com/vllm-project/vllm-ascend/pull/29060) | @duopingfang | 新增可选开关 ascend_compilation_config.enable_mla_output_gate_compile（默认 False）：带 output gate 的 MLA 层用 Inductor 与 triton_experimental NPU 后端在本地编译 gate，只有 attention 留在捕获图之外；正文在此截断。草稿。 |

#### Engram 权重加载与 Ascend 950 量化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29072](https://github.com/vllm-project/vllm-ascend/pull/29072) | @shiyuan680 | VeOmni 到 vLLM-Ascend 的权重同步（verl-project/verl#9513）需要查询 Ascend Engram 表是否绑定了 checkpoint 并流式读取该 checkpoint，而不访问私有字段 _checkpoint_path / _checkpoint_key；本 PR 暴露已有的绑定状态与加载器；正文在此截断。 |
| 🚧 [#29068](https://github.com/vllm-project/vllm-ascend/pull/29068) | @wang2001-hust | Ascend 950 上 aclnnInplaceCopy 收到 NPU float8_e8m0fnu 张量与 FP32 目标时权重更新会失败，native deepseek_v4_fp8 的 dense block scale 正是这种情况（VeOmni 导出为 E8M0）；本 PR 修正 DeepSeek V4 与 V4.1 的 E8M0 block scale 加载；正文在此截断。草稿。 |
| 🚧 [#29066](https://github.com/vllm-project/vllm-ascend/pull/29066) | @wang2001-hust | Ascend 950 上 layerwise reload 可能在 loader 写入 checkpoint 数据前因 aclnnInplaceZero 报 EZ1001，影响 native DeepSeek MXFP4 expert scale；本 PR 修复 E8M0 scale 的物化；正文在此截断。草稿。 |
| 🚧 [#29081](https://github.com/vllm-project/vllm-ascend/pull/29081) | @u626cyale | DeepSeek V4.1 的 PCP+DCP 预填充支持 PP：TP rank 持有不同分片时跨 pipeline stage 保持 DCP cache 行完整，Mooncake P2P 元数据只发布生成 stage 并拒绝重复 pull 源；用全局 cache layout 解析 pool group owner、保留本地 group ID 与 prefetch 偏移，并为每个复制的 DCP 分片选出一个 MLA writer；A3 部署…；正文在此截断。草稿，带 merge-conflicts 标签。 |

#### DeepSeek-V4.1 部署配方与测试基线

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29116](https://github.com/vllm-project/vllm-ascend/pull/29116) | @fangfeng-2006 | 记录 2 节点 910B PD 分离部署（DeepSeek-V4.1-Flash 的 ascend_a2_memcache_pool 预设、DRAM point、embedded LocalServices）在首次 decode 启动时 8 个 worker 中偶发一个 25 GiB DRAM 池分配失败（MapSlice … error:12 Cannot alloc…），Fixes #27988；正文在此截断。 |
| 🆕 [#29079](https://github.com/vllm-project/vllm-ascend/pull/29079) | @hwrenxi | DeepSeek-V4.1-Flash 的 ascend_a3_w4a8_colocated 预设没有渲染任何选择 HCCL NIC 的环境变量，RoCE NIC 不是默认路由的 Atlas A3 主机上引擎会在加载权重前数秒内崩溃；本 PR 补上这些变量。 |
| 🆕 [#29083](https://github.com/vllm-project/vllm-ascend/pull/29083) | @hwrenxi | ascend_a3_w4a8_colocated 预设传了 --no-swa-bounded-replay，把默认 True 且本配置可以遵守的 CacheConfig.swa_bounded_replay 关掉；本 PR 让 SWA bounded replay 保持开启。 |
| 🆕 [#29057](https://github.com/vllm-project/vllm-ascend/pull/29057) | @hwrenxi | DeepSeek-V4.1-Flash 的 A3 容器命令传了 --device /dev/loop0，而新装的 Atlas A3 主机没有 /dev/loopN（loop 以模块 CONFIG_BLK_DEV_LOOP=m 构建且未被加载），docker run 会在容器启动前失败；本 PR 去掉该参数；正文在此截断。 |
| 🆕 [#29073](https://github.com/vllm-project/vllm-ascend/pull/29073) | @LXX1122 | A5 mixed Nightly 在 #20338 的 1017 checkpoint 用例之外，新增 DeepSeek V4.1 Flash FP8 1214 用例 DeepSeek_V41_Flash_FP8_1214_A5_Mixed，两套配置都保留以便把失败归到正确的 checkpoint。 |
| 🆕 [#29104](https://github.com/vllm-project/vllm-ascend/pull/29104) | @LongbeeRan | 把 Step3_7_Flash_W8A8_A5 的第三个 MTP 接受率基线从 0.58 降到 0.57，跟进 #28431 与 #29055 报告的 12 月 28 日 A5 Daily 失败；正文在此截断。 |

#### 其他 DeepSeek 相关条目

标题或正文提到 DeepSeek 模型族或其专属组件（MLA、DSA、MTP、DSpark、DeepGEMM、indexer 等），按关键词规则归入 A；其中部分 PR 的主体是通用基础设施。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29089](https://github.com/vllm-project/vllm-ascend/pull/29089) | @YLlllllllllll | 修复 pull 式 Mooncake KV 传输（MooncakePullConnector 及其子类 MooncakeSFACompatibleConnector、_HiSparseMooncakePullConnector）的竞态：远端 Decode worker 可能通过单边 RDMA 读到 Prefill HBM 中陈旧或只写了一半的 KV block（含 target attention cache 与投机/MTP draft KV 写入），本 PR 在 wait_for_save 中同步 NPU 流。 |
| 🚧 [#29092](https://github.com/vllm-project/vllm-ascend/pull/29092) | @tyy0829 | layerwise AscendStore 把外部前缀复用向下取整到整页，即使 vLLM 能在页内续接：1152 token 页、128 token 匹配单位下，6400 token 的可恢复前缀会损失 640 token 复用；本 PR 在常驻 full-attention 与 Mamba cache 上支持前缀匹配单位。草稿；正文在此截断。 |
| 🆕 [#29065](https://github.com/vllm-project/vllm-ascend/pull/29065) | @yzeyu71 | 上游 vLLM #70743（2026-12-08 合入，main pin 15ed2a49 与 v0.36.0 release pin 都已包含）已在 MambaManager.get_num_blocks_to_allocate 中计入外部命中的 state block，Ascend monkey patch 的剩余分支已不可达或…；本 PR 移除该冗余补丁；正文在此截断。 |
| 🚧 [#29086](https://github.com/vllm-project/vllm-ascend/pull/29086) | @kitaikuyo421esfj-hub | （草稿）把 #28504 的 packed Triton 内核适配到 Qwen3.5 decode，融合 Q/K 归一化、RoPE、MXFP8 量化与 cache 写入，并在 attention 之后融合 sigmoid 与乘法，QuantFlashAttn 及其 metadata 仍走现有路径；不支持的布局与 MTP 保留现有路径。 |
| 🆕 [#28988](https://github.com/vllm-project/vllm-ascend/pull/28988) | @yghjn | 在 Ascend 950PR/950DT 上通过现有 ModelSlim 框架注册 W8A8_HIF8 线性与融合 MoE 方案，支持逐通道权重量化以及直接转换和动态逐张量激活量化；HiF8 覆盖 GLM-5.3-Flash 的 dense MLP、DSA/KDA 投影、共享专家与路由专家。 |
| 🆕 [#29034](https://github.com/vllm-project/vllm-ascend/pull/29034) / 🆕 [#29033](https://github.com/vllm-project/vllm-ascend/pull/29033) / 🆕 [#28992](https://github.com/vllm-project/vllm-ascend/pull/28992) | @xu12345dd | #29034 在 AscendAttentionMetadataBuilder.build 中复用 slot_mapping 与 query_start_loc 的裁剪视图，每次调用省去两次 NPU 切片（Ascend910B3 上每次约 4.9 us host 时间）；#29033 对 AscendSFAMetadataBuilder._build 的四个持久缓冲做同样处理（约 4.5 us）；#28992 覆盖 AscendFlashAttentionMetadataBuilder._build_metadata 的四个缓冲（约 4.5–5.2 us）。 |
| 🆕 [#29019](https://github.com/vllm-project/vllm-ascend/pull/29019) | @wslong36 | 修 HC Pre 向量核复用双缓冲 FP32 cast 槽的竞态：原跨核释放信号用 PIPE_FIX，而中间 K tile 不发 FIX 传输，后续向量写可能与未完成的 MTE2 读竞争并破坏 y、p…；改为在 MTE2 读完后释放；release note 写明 Ascend A3 上使用 DeepSeek V4 HC Pre 的用户不再受影响。 |
| 🆕 [#29012](https://github.com/vllm-project/vllm-ascend/pull/29012) | @youlituao | Ascend 910B3 + vllm-ascend v0.34.0rc1 + Model Runner V2 下，用独立草稿模型（--speculative-config method=draft_model）启动会在引擎初始化阶段失败，standalone 自回归投机解码无法使用；本 PR 修复 MRV2 的 standalone_ar 输入缓冲与图管理器；正文在此截断。 |
| 🆕 [#28905](https://github.com/vllm-project/vllm-ascend/pull/28905) | @ZYY-ing | 在 A5 镜像固定 FlashInfer-Ascend 0.1.0.dev20261223 后，下线被取代的 HY4 IndexPool 内核（key_pool_norm、pool_key_indexer、pool_key_indexer_metadata 的实现与 vendor 算子清单）并简化 QSFA dispatch。 |
| 🚧 [#28965](https://github.com/vllm-project/vllm-ascend/pull/28965) | @Kunkun066 | 把 Qwen3.6-35B BF16 TileLang RecoverSSM 的原工作搬到 e514d3c 并加入 8 位置目标验证，可直接测试而无需叠加补丁（原 PR 不变，增量窗口改动在 b0d87ae），草稿，正文在此截断。 |

#### DeepSeek 相关的文档、配方与 CI

与 DeepSeek 相关的文档、配方、CI 与测试，按同一规则收录。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29119](https://github.com/vllm-project/vllm-ascend/pull/29119) | @bnbryan | 把 packed INT8 KV 接到 FlashInfer Ascend C，让 GLM-5.4 在 A2/A3 上用一次 QSMLA 调用完成对保留历史与滑窗的稀疏注意力（此前分两次调用再合并 softmax 统计量）；正文注明已被 #29122 取代（分支改名）。 |
| 🆕 [#29002](https://github.com/vllm-project/vllm-ascend/pull/29002) | @SOMEONEUNSEEN | docker_ub 快捷方式把 /lib/route.conf、/etc/hccl_rootinfo.json 与 /etc/hixlep 一起挂载，使生成的 950DT Docker 命令依赖多份模型指南里没有的主机文件；本 PR 按六份模型部署指南对齐挂载，包括 DeepSeek 的 MemCache preset 里的显式挂载（正文在此截断）。 |
| 🆕 [#28954](https://github.com/vllm-project/vllm-ascend/pull/28954) | @EliasKaslan | 为 Ascend 950 上 Kimi-K3 的 MXFP8 权重更新加测试：传输成功仍可能让 decode 用旧权重或旧 scale，本测试用两种不同 payload 对照独立的冷加载；四层文本模型含三层 KDA、一层 MLA、一个 dense MLP 与三个 MoE 块（正文在此截断）。 |

#### MLA 与稀疏注意力路径

MLA 草稿窗口的调度开销，以及带 KPool indexer 的稀疏注意力 PD 支持。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29051](https://github.com/vllm-project/vllm-ascend/pull/29051) | xu12345dd | MLADraftWindow.prepare 用 torch.tensor(..., device=...) 从 Python 列表构造 first_pages 与 prefix，Ascend 上阻塞式 H2D 拷贝会触发 aclrtSynchronizeStream，host 必须等前面 stream 的工作完成才能入队后续算子；改为异步 H2D，prepare 在每个草稿步执行一次；正文在此截断。 |
| 🆕 [#29048](https://github.com/vllm-project/vllm-ascend/pull/29048) | alex7092 | 修正 deepseek_v41_qli_candidate.md 中 SparseFlashMla 段落的失效路径：该段对比 A2/A3 与 A5（Ascend 9…）的路径已改名，文档仍指向旧路径；正文在此截断。 |
| 🆕 [#28964](https://github.com/vllm-project/vllm-ascend/pull/28964) | @willi4869 | Mistral Small 4 在 Ascend 上用 512 宽的物理 MLA KV cache 而语义 kv_lora_rank 为 256，开启 DCP 后 AscendMla 路径有两处不兼容；本 PR 让 DCP decode 与 prefill 支持带 padding 的物理 MLA KV cache。 |
| 🆕 [#28918](https://github.com/vllm-project/vllm-ascend/pull/28918) | @LinQinLiang | 把 AICPU SDMA follower prefetch 扩展到 Ascend A3 INT8 C8 稀疏 MLA：协同部署与 MemFabric P/D Decode worker 在固定 MemFabric 版本下可选用 LOCAL+AICPU 预取（hisparse_sdma_prefetch），A5 保持 SHARED 策略与回退行为。 |
| 🚧 [#28884](https://github.com/vllm-project/vllm-ascend/pull/28884) | @xbwcj | 实现 A3 非量化 dense MLA prefill 计划 Phase 4 的 P-A3-non-quant：A3 dense MLA prefill 用 FlashAttention-NPU varlen 处理 QK/V 宽度 192/128 的 BF16/FP16，历史 chunk 复用 packed query 与各自累积 KV offset 且不加 causal mask，当前 chunk 用 causal（草稿）。 |
| 🆕 [#28909](https://github.com/vllm-project/vllm-ascend/pull/28909) | @Cynthia0w0 | GLM-Next 的 HiF4 indexer 缓存支持；分支基于 b5ed24b0eea611fb18502aeafd8eafd91d932aa3，前 17 个提交是四个上游 PR（HiF4 公共接口、W4A4/DSpark、indexer C4 缓存、W4A8_HIFP4_MXFP8）的 cherry-pick，正文在此截断。 |

#### 权重加载与主机内存注册

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29050](https://github.com/vllm-project/vllm-ascend/pull/29050) | jackgogo360 | Ascend 950PR 驱动/CANN 上 aclrtHostRegisterV2 不支持 _ACL_HOST_REG_READONLY（0x8），cpu_offload=True 加载 BF16 HY4 Flash Engram 权重时主机注册返回 rc=207000（ACL_ERROR_RT_FEATURE_NOT_SUPPORT）而失败；本 PR 在该返回码下回退；正文在此截断。 |
| 🚧 [#28967](https://github.com/vllm-project/vllm-ascend/pull/28967) | Hartwell666 | 专家并行下 DeepSeek V4、V4 MTP 与 V4.1 会把其他 rank 的 checkpoint 权重报告为已加载：跳过非本地专家时内层 chunk 循环前进，外层循环仍记录原名，被跳过的 extra bias 走同一路径；本 PR 只上报本地加载的专家权重（草稿）；正文在此截断。 |
| 🚧 [#28986](https://github.com/vllm-project/vllm-ascend/pull/28986) | Davida1999 | 复用精简版 DeepSeek-V4 用例，在两张 Ascend 950 上比较两次 unpacked 在线更新与各自的冷启动，只把直接 IPC 用例注册进 CI；作者注明首个在线更新在 vLLM 15ed2a49 上与冷启动参考结果不一致（草稿）。 |

#### DeepSeek 文档与配方修正

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29018](https://github.com/vllm-project/vllm-ascend/pull/29018) | YickelFuboo | 渲染出的 DeepSeek-V4-Flash A3 配方存在启动阻塞：ascend_a3_w8a8_pd 的基础配方把 KV cache dtype 设为 fp8，而 A3 未注册 HardwareCapability.FP8_ATTENTION，两个 PD 角色都在 VllmConfig 阶段中止；本 PR 增加 strategy_overrides.pd_cluster.ascend_910c 把 --kv-cache-dtype 固定为 auto；正文在此截断。 |
| 🆕 [#29005](https://github.com/vllm-project/vllm-ascend/pull/29005) | hwrenxi | DeepSeek-V4-Pro 教程第 9.1 节只给了 PD 分离的 A3 与 Ascend 950DT 推荐配置（表 1、表 2），第 5.1 节的 A2 共置 DP4/TP8 示例没有对应条目，读者无法对照调优建议；本 PR 补上 A2 多节点 DP 的批处理上限说明；正文在此截断。 |
| 🆕 [#29000](https://github.com/vllm-project/vllm-ascend/pull/29000) | xiaobang2019 | 把 Qwen3.8-27B A2 部署示例里 --speculative-config 的 method 名修正（qwen3_5_mtp → mtp）回移到 releases/v0.34.0。 |

#### DeepSeek-V4.1 元数据与内核性能

围绕 AscendDSAV41MetadataBuilder 的每步开销与 NZ 权重布局。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28962](https://github.com/vllm-project/vllm-ascend/pull/28962) | @xu12345dd | AscendDSAV41MetadataBuilder._new_req_metadata 每个前向步按 KV 缓存组执行一次（DeepSeek-V4.1 约 25 组），持久 block table 行数多于 num_reqs 时每次都重新 block_table[:num_reqs] 裁剪，多出一次约 5-7 us 的 NPU slice dispatch；改为复用裁剪后的视图。 |
| 🆕 [#28933](https://github.com/vllm-project/vllm-ascend/pull/28933) | @Eurasia32 | 非 A5 NPU（910B3/A2/A3）上 DeepSeek-V4.1-Flash-1214 的 FULL decode 每步调用 _build_cache_slots 25 次；改用单次启动的 packed_cache_slot_mapping Triton 内核消除逐组 PyTorch eager dispatch 开销。 |
| 🆕 [#28947](https://github.com/vllm-project/vllm-ascend/pull/28947) | @delabench | DeepSeek V4.1 PCP prefill 同时为本地 chunk 与全局 batch 构建 C2 compressor 状态，而本地池化只读 ring、缓存写入用全局 source positions 与 RoPE 表；跳过未使用的本地 C2 token metadata 以减少每次元数据构建的工作量。 |
| 🚧 [#28949](https://github.com/vllm-project/vllm-ascend/pull/28949) | @YujianGuo | DeepSeek V4.1 的 QLI 后处理把按时间序的 Top-K 索引写入后续 attention 层共用的 buffer，调用方却把同一视图拷回自身；改为复用传给 select_projected 的视图，仅在返回对象不是该视图时拷贝（草稿）。 |
| 🆕 [#28939](https://github.com/vllm-project/vllm-ascend/pull/28939) | @Eurasia32 | 此前为修复 aclnnTransposeBatchMatMulWeightNz 的 5D 物理形状崩溃而保留 3D NZ 存储后，weight_nz_mode=2 下单组 BF16 wo_a（n_local_groups==1，如 DeepSeek-V4.1 Flash TP8）性能回退；改用 2D FRACTAL_NZ matmul 恢复并扩展 decode/prefill 性能，正文在此截断。 |

#### PD 分离、加载与多模态

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28963](https://github.com/vllm-project/vllm-ascend/pull/28963) | @zyz111222 | DeepSeek-V4.1 FLASHMLA_MEGA_ATTN_DSV41 的 PD decode worker 在 recompute_scheduler_enable=true 时，prompt_len==1 的单 token 请求会从 FULL_DECODE_ONLY ACLGraph 回退到 eager（CUDAGraphMode.NONE）；本 PR 让这类请求保持可用。 |
| 🆕 [#28880](https://github.com/vllm-project/vllm-ascend/pull/28880) | @Big-BlackCat | DeepSeek V4.1 同时开 DSpark、流水并行与 --load-format dummy 时启动失败：最后一级没有可共享的 target input embedding，dummy 加载又跳过基于 checkpoint 的归属检测；修复 dummy 加载与辅助状态槽位。 |
| 🆕 [#28906](https://github.com/vllm-project/vllm-ascend/pull/28906) | @lcg1215 | DeepSeek V4.1 的共享多模态处理器接受预计算 image_embeds 与 llm_grid，而 Ascend wrapper 只处理 pixel patches，导致 embedding-only 输入返回空列表而非每图一个 embedding 张量；补上预计算输入的处理。 |
| 🆕 [#28890](https://github.com/vllm-project/vllm-ascend/pull/28890) | @elvisqy | 文档：DeepSeek V4.1 Flash A3 的 Prefill 与 Decode 命令（含带 Memcache KV 缓存池的 1P1D）把 weight_nz_mode 设为 2，使 NZ 转换覆盖受支持的 BF16 与 FP16 权重。 |

#### MTP 投机解码

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28929](https://github.com/vllm-project/vllm-ascend/pull/28929) | @Kunkun066 | 用 MegaGDN V4 加速 Qwen3.6-35B 的 MTP3 decode（草稿），基于 Qwen3.6-35B BF16 TileLang RecoverSSM 的前置改动并解决与 main 的 warmup 测试冲突，正文在此截断。 |

#### 构建与文档翻译

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28934](https://github.com/vllm-project/vllm-ascend/pull/28934) / 🆕 [#28908](https://github.com/vllm-project/vllm-ascend/pull/28908) | @vllm-ascend-ci | 自动翻译：#28934 用 deepseek-v4.1-flash 翻译 18 个 zh_CN 文档 po 文件，#28908 为 v0.34.0 分支翻译 10 个（含 DeepSeek-V4-Flash 与 DeepSeek-V4-Pro 教程）。 |
| 🆕 [#28912](https://github.com/vllm-project/vllm-ascend/pull/28912) | @QwertyJack | 把 main 上固定的 6 个 deep-build 预编译算子 wheel 与 A5 JIT 缓存统一到 p4 修订（vllm-ascend/deep-build@d799cbb，含其配套修复），涉及 Dockerfile.a5、Dockerfile.a5.openEuler 与 _selected_tests.yaml，正文在 deep-gemm-p 处截断。 |

### B1 · 公共模块 · 已合入（16）

**[#20559](https://github.com/vllm-project/vllm-ascend/pull/20559) / [#28185](https://github.com/vllm-project/vllm-ascend/pull/28185) KV 卸载：混合模型支持与加急传输隔离**　`✅`　`@HF-001`

Ascend 上的混合 Attention/GDN（Mamba）模型（Qwen3.5、Qwen3.6-35B-A3B、Qwen3.8-27B 等）在原生 KV 卸载（OffloadingConnector 配 CPUOffloadingSpec / TieringOffloadingSpec）下失败或行为异常，原因有三（正文在此截断），本 PR 支持交错 kernel block 与共享混合池 / 上游 OffloadingConnectorWorker 以 expedited=True 提交步同步 KV 加载并阻塞当前步直到完成，而 CPUOffloadingWorker 用独立的 _expedited_load_handler（自有 stream 队列）隔离这些传输，本 PR 在 NPUOffloadingWorker 中为加急传输引入专用 load handler，正文在此截断

**[#25741](https://github.com/vllm-project/vllm-ascend/pull/25741) / [#25739](https://github.com/vllm-project/vllm-ascend/pull/25739) A2 W4A8 MoE 预填充的两项优化**　`✅`　`@QwertyJack`

新增微批 SDMA 通信/计算重叠流水线（vllm_ascend/ops/fused_moe/ffn_dual_overlap.py），用于 eager 模式下 A2 AllGather W4A8 MoE 预填充（stride > 2048），由 HardwareProfile.moe_allgather_microbatch_min_tokens = 2048 严格门控，A3/A5/310P 为 None，对其他架构零影响 / A2 上 rows >= 6145 的大批量 apply_gmm2（torch_npu.npu_grouped_matmul）传入 tuning_config=[0, 0, -1]（放开 CANN 的额外 workspace 上限）时明显更快，本 PR 新增 HardwareProfile.w4a8_gmm2_tuning_min_rows 门控启用该配置，正文在此截断

**[#27577](https://github.com/vllm-project/vllm-ascend/pull/27577) / [#28907](https://github.com/vllm-project/vllm-ascend/pull/28907) HiSparse 多节点前缀复用与 TP 共享内存池**　`✅`　`@Esir98 / @weiguihua2`

HiSparse 同机预填充/解码此前会在复用缓存前缀之前就拒绝多节点 AscendStore 部署，本 PR 允许一台主机上的请求通过 MemCache 或 HIXL 上的实验性 Mooncake Store 复用另一台主机保存的前缀，正文在此截断 / plan_shared_host_pool() 此前只在 uses_memfabric_pd(transfer) 时可用，配置 transfer_backend=memfabric 的独立 HiSparseConnector 于是退化为每个 TP rank 各自分配私有 MemFabric Host 池（allocate_mapped_host(..., memfabric=True)），本 PR 为其启用 TP 共享的 MemFabric Host 池，正文在此截断

**[#27566](https://github.com/vllm-project/vllm-ascend/pull/27566) [BugFix][QFA] Fix static-kernel graph capture failure with INT8 KV cache**　`✅`　`@nicokickcpython`

修复 --kv-cache-dtype int8（QK_INT8_DYNAMIC_V_INT8）与 enable_static_kernel=true、enable_npugraph_ex=true 同开时暴露的捕获窗口状态复用 bug（已与 enable_super_kernel=true 一起验证）；静态内核算子收集时首次前向在临时……内被 trace，正文在此截断

#### 多模态、EPLB 与 LoRA 的跨 rank 正确性

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28476](https://github.com/vllm-project/vllm-ascend/pull/28476) | @harrisonyhq | 修复多模态模型（如 image+video、audio+image+video）在 TP > 1 且使用默认权重并行编码器（mm_encoder_tp_mode=weights）时偶发的启动失败：各 TP rank 张量尺寸不一致导致 HcclAllreduce 报 Invalid_Argument(EI0005)；本 PR 让 MultiModalBudget 的模态映射在各 worker 间按确定性顺序排序，正文在此截断 |
| [#28433](https://github.com/vllm-project/vllm-ascend/pull/28433) | @Arno-Barry | 修复 EPLB 专家迁移阻塞：TorchNPU 共享任务队列下 stream.synchronize() 会等整个 host 队列排空，而前台推理持续提交任务，导致 EPLB 迁移停滞；本 PR 保留现有 gpu_sync_allowed() 作用域，改用 stream event 为专家迁移做栅栏，正文在此截断 |
| [#28007](https://github.com/vllm-project/vllm-ascend/pull/28007) | @Davida1999 | 把跨 DP 的 token 对齐拆出单独实现：空闲或只有 base 权重的 worker 可能持有某个远端 LoRA token 选中的专家，但本地 adapter 映射识别不了该 token；EP 路径在 AllGather 前屏蔽 padding，按 hidden-state 顺序收集 LoRA 槽位并映射回本地专家行，正文在此截断 |

#### KV 缓存分配、前缀命中与缩放页

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27791](https://github.com/vllm-project/vllm-ascend/pull/27791) | @q664171689 | 混合目标模型可复用部分 Mamba/GDN checkpoint，但 DFlash 窗口管理器要求整块，导致 --prefix-match-unit 取 64 这类有效配置在启动时被拒绝；本 PR 调整窗口行为以支持细粒度前缀命中，正文在此截断 |
| [#27734](https://github.com/vllm-project/vllm-ascend/pull/27734) | @Spicy-Stick | Step-3.5 与 Step-3.7 同时使用全注意力与滑动窗口注意力，本 PR 让两者改用统一的 KV cache 分配；正文注明该 PR 已被取代、其改动与测试并入后续提交，正文在此截断 |
| [#28919](https://github.com/vllm-project/vllm-ascend/pull/28919) | @Karryking3 | chunked prefill 期间 MXFPScalePages.refill 用 torch.tensor(..., device=device) 从 Python 的 block ID 列表构造 device tensor，Ascend 上这个阻塞式 H2D 拷贝会触发 aclrtSynchronizeStream，使主机在入队后续算子前等待流上早先的工作完成；本 PR 消除该同步，正文在此截断 |

#### 工作进程、调试与流水线并行

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27898](https://github.com/vllm-project/vllm-ascend/pull/27898) | @MingjieXu2026 | NPUWorker 在设备初始化阶段会做垃圾回收，但直到 warmup 之后才首次冻结堆，导致启动期对象留在权重加载与内存 profiling 期间被循环 GC 扫描的集合里；本 PR 把冻结堆提前到加载 NPU 模型权重之前（只含 GC freeze，KV cache 绑定修复另行跟踪），正文在此截断 |
| [#27612](https://github.com/vllm-project/vllm-ascend/pull/27612) | @djh95 | v2 model runner 此前负责整个 msprobe dump 生命周期：按 cudagraph 模式选择 PrecisionDebugger 或 AclGraphDumper、把 AclGraphDumper 导入失败转成可操作的报错、用 self.debugger / self._debugger_started 跟踪 dump 窗口；这些都不属于 model-runner 语义，本 PR 将其移入 observability，正文在此截断 |
| [#25930](https://github.com/vllm-project/vllm-ascend/pull/25930) | @millerluo18 | 把 Ascend 流水线并行通信对齐到上游 vLLM 的 PPTransport 抽象以减少重复通信逻辑；在 vllm_ascend/distributed/pp_transport/ 下新增 HcclTransport 与 create_pp_transport()，正文在此截断 |

### B2 · 公共模块 · 新提出（69）

**[#29101](https://github.com/vllm-project/vllm-ascend/pull/29101) / [#29109](https://github.com/vllm-project/vllm-ascend/pull/29109) / [#29110](https://github.com/vllm-project/vllm-ascend/pull/29110) AscendC 融合算子系列：BF16 decode 的 QKV+RoPE、AddRMSNorm+QKV、gate_up+SwiGLU**　`🆕`　`@youlituao`

三者在 Ascend 910B3 上把 BF16 Llama 式 decode 的相邻算子合进一次 kernel 启动：#29101 把 QKV 投影与 Q/K half-style RoPE 融合，省掉每层一次 GEMM 与两次 npu_rotary_mul 启动；#29109 把 residual 相加、RMSNorm 与 QKV 投影融合，省掉单独的 npu_add_rms_norm 与 matmul 启动；#29110 把 gate_up 投影与 SwiGLU 融合，省掉 MLP 阶段单独的 matmul 与 npu_swiglu 启动。三处正文均在此截断。

**[#29123](https://github.com/vllm-project/vllm-ascend/pull/29123) Mooncake layerwise 发送去重**　`🆕`　`@LfWhat`

让 Mooncake layerwise producer 跨层复用 block 位置映射，32 请求、1024 个唯一 block、15 个暂存层时原本为 1024 条映射插入 491,520 条字典项。

**[#28983](https://github.com/vllm-project/vllm-ascend/pull/28983) / [#28985](https://github.com/vllm-project/vllm-ascend/pull/28985) EPLB HIXL 权重迁移：零拷贝直写槽位与带宽限流**　`🚧`　`@freyfwt`

#28983 让异步 HIXL EPLB 跳过每 rank 的中间 expert_buffer（大型 MoE 模型约 472–944 MiB/卡）及其回拷，改为零拷贝直写在线槽位，并引入只读直到分离的 wave 协议（草稿）；#28985 给后台 HIXL 专家权重迁移加带宽限流与 wave 节奏控制，避免所有变更层同时突发、与前台 MoE all-to-all 争抢带宽（草稿）。

**[#28977](https://github.com/vllm-project/vllm-ascend/pull/28977) Ascend 950 MXFP4/MXFP8 MoE 权重加载**　`🆕`　`@freyfwt`

为 compressed-tensors 的 MXFP4 方案（W4A4MXFP、W4A8MXFP、W4A16MXFP）重写 AscendRoutedExperts.load_weights() 以兼容打包权重键名，并加入 MXFP8 token 动态检测；正文在此截断。

**[#28923](https://github.com/vllm-project/vllm-ascend/pull/28923) / [#28922](https://github.com/vllm-project/vllm-ascend/pull/28922) / [#28946](https://github.com/vllm-project/vllm-ascend/pull/28946) Prefill 上下文并行（PCP）：自适应验证与注意力支持**　`🆕`　`@Sunny66888 / @shenyunyang / @ShawnZL`（28946 为首次贡献者 PR）

#28923 让自适应验证（每个请求可采纳不同数量的 draft token）在 PCP 下可用，解决 scheduler 原始计数高估单个 rank 工作量、rank 之间请求边界不一致的问题；#28922 为 A3 INT8 GQA + QuantFlashAttn 补上 PCP 支持（承接此前的 A3 INT8 GQA PCP 草稿，与另一份重叠改动并行，GDN 与序列并行不变）；#28946 复用 PCP forward context 中已对齐的连续 token IDs，消除 eager embedding exchange 前的零宽 padding 分配与拷贝。

**[#28915](https://github.com/vllm-project/vllm-ascend/pull/28915) / [#28894](https://github.com/vllm-project/vllm-ascend/pull/28894) / [#28924](https://github.com/vllm-project/vllm-ascend/pull/28924) KV 缓存池与传输：SSD 直读、按需预取与 Mooncake 心跳**　`🆕`　`@Q1uqh / @luoxiaolin712 / @real-CLiang`

#28915（草稿）重写此前的调度方案：外部 KV 命中可能早于 SSD 到 DRAM 回填完成，整段前缀预取又会读到被本地命中或 load mask 排除的块，改为对 MemCache 与 Mooncake 分离前缀查找并按需预取；#28894（草稿）让 memcache/ascend_store 的 layerwise KV 池支持 NDS（NPU Direct Storage），仅存在于 SSD 的 KV 对象可直读进 HBM，由 ubsio.nds.enabled=true 开启；#28924 让 Mooncake 在下一次周期续租前先发出首次心跳，避免请求在 router 排队后首次续租最多等待近 20 秒。

#### 调度器、负载均衡与线程绑定

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29138](https://github.com/vllm-project/vllm-ascend/pull/29138) | @LfWhat | DyntraLB 中每个 DP rank 在汇总请求长度后跑同一个 CPU 负载均衡器，每次规划迭代最轻与最重的 rank 都可能对每个 running/waiting 组合做搜索；本 PR 用索引化的 waiting block 计数给 swap 搜索设上界；正文在此截断。 |
| 🆕 [#29133](https://github.com/vllm-project/vllm-ascend/pull/29133) | @LfWhat | Scheduler.finish_requests 一次性收集并移除 waiting 请求，而 BatchJobAwareRequestQueue 对每次取消调用一次 deque.remove，固定长度 prompt 的 job 里成批无序 abort 会反复扫描幸存者，清空多个 prompt 长度还会移动…；本 PR 改为批量取消；正文在此截断。 |
| 🆕 [#29118](https://github.com/vllm-project/vllm-ascend/pull/29118) | @LfWhat | 默认 num_redundant_experts=0 且不限制迁移时，STAIR 仍为回溯排序并保存每个可能的 rank 选择，还反复扫描 placement 找每个专家的来源，在每个符合条件的层都花 CPU 时间；本 PR 减少零冗余专家场景下的 STAIR CPU 规划时间；正文在此截断。 |
| 🆕 [#29127](https://github.com/vllm-project/vllm-ascend/pull/29127) | @zhenwenqi2024 | v0.34.0：回退 #27480（patch_token_budget.py），改为对 Scheduler._update_request_with_output 打最小平台补丁，在 schedule() 把验证宽度裁到 1 + num_spec_tokens 以下之前用 FINISHED_LENGTH_CAPPED 结束请求（FULL_DECODE_ONLY + graph-only fine-grained TP）；带 merge-conflicts 标签。 |
| 🆕 [#29128](https://github.com/vllm-project/vllm-ascend/pull/29128) | @LfWhat | MRV2 主机路径 _calc_next_seq_lens_cpu 用了完整验证长度，而投机验证拒绝 token 后设备按 target_seq_len - num_rejected 推进 draft 位置；目标长度 10、拒绝 3 个 token 时首个后续 draft query 会…；本 PR 从多步 draft 的 FIA 长度中排除被拒绝的 token；正文在此截断。 |
| 🆕 [#29100](https://github.com/vllm-project/vllm-ascend/pull/29100) | @YLlllllllllll | x86_64 Linux 主机上 vllm_ascend.cpu_binding.bind_cpus() 之前因 if not is_arm_cpu(): return 直接空转，导致高活跃的 CANN 运行时后台线程（RT_RECYCLE*、acl*、release_thread、Plog*、drv_*、Atrace*、MONITOR*、REPORT*、adx_*）与 worker 热循环线程混在一起；本 PR 把 worker 热循环线程隔离出来；正文在此截断。 |

#### KV 缓存、KV 池与 PD 传输

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29106](https://github.com/vllm-project/vllm-ascend/pull/29106) | @YLlllllllllll | 高 QPS PD 分离下 MooncakePullConnectorScheduler.request_finished 对每个 prefill 请求在调度器主线程以 INFO 打印 Delaying free of %d blocks for request %s，带来同步 Python 日志锁与 I/O 开销和大量稳态日志；本 PR 把该日志降到 DEBUG 并让 ZMQ 超时可配置；正文在此截断。 |
| 🆕 [#29080](https://github.com/vllm-project/vllm-ascend/pull/29080) | @tediousalgorithm | AscendStore 需要在请求拆除后保持异步保存的源页存活，connector 目前直接操作 Python block pool；本 PR 把所有权操作移到 KVCacheManager，改用 vllm-project/vllm#74533 引入的公共 API（Part of #28316）；正文在此截断。 |
| 🆕 [#29112](https://github.com/vllm-project/vllm-ascend/pull/29112) | @LinQinLiang | Ascend 950 HiSparse decode（#26131 的后续）想用单 rank 本地决策同时处理两处延迟来源：一是让 follower 的 URMA 预取留在计算重叠窗口内（miss 少或中等时 URMA 能在 attention 需要这些行之前完成），二是…；本 PR 在 URMA 预取与融合 C8 attention 之间拆分 follower KV 回填；正文在此截断。 |

#### GDN、算子编译与量化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#29087](https://github.com/vllm-project/vllm-ascend/pull/29087) | @kitaikuyo421esfj-hub | 为 Ascend 950 提供 GDN RecoverSSM Verify 与 Commit 的可选源码构建：Verify 把 #27137 适配到 A5，对支持的 6 token BF16 checkpoint 负载使用原生内核，库缺失或输入不支持时保留现有路径；未对齐 batch 的 Commit 跨…；正文在此截断。草稿。 |
| 🆕 [#29074](https://github.com/vllm-project/vllm-ascend/pull/29074) | @huangwanjian | gdn_internal_prefill_checkpoints 开启时，带 checkpoint 的 GDN prefill 走 run_gdn_checkpoint_prefill()，当前 main 在有融合 FLA 内核时用它、否则回退 Triton，从不使用 CANN 内置的 ChunkGatedDeltaRule；本 PR 让该路径使用 CANN 内置分段 prefill（#26460 的后续）；正文在此截断。 |
| 🚧 [#29111](https://github.com/vllm-project/vllm-ascend/pull/29111) | @Kunkun066 | Ascend 950 上独立与残差两条 Gemma RMSNorm 路径每个 decode step 都为同一个 1 + weight 发起逐元素加法，Qwen3.6-35B 的 profile 显示每 rank 每步对 2048 元素权重有 96 次这样的启动；本 PR 在参数 dtype 下预先算好 scale；正文在此截断。草稿。 |
| 🆕 [#29061](https://github.com/vllm-project/vllm-ascend/pull/29061) | @xu12345dd | update_cos_sin（vllm_ascend/ops/rotary_embedding.py）在 GQA 路径每步从 RoPE cache 刷新常驻 cos/sin 缓冲，由 V2 输入准备（_310p/worker/v2/model_runner.py，非 MRoPE）调用，并被列为 profiling 符号 rotary.update_cos_sin；本 PR 改为一次性 gather 并展开 cos/sin；正文在此截断。 |
| 🚧 [#29059](https://github.com/vllm-project/vllm-ascend/pull/29059) | @duopingfang | 新增可选开关 ascend_compilation_config.enable_situ_compile（默认 False），在本地编译非融合 MoE routed expert 使用的 SITU 激活，目的是融合 SITU 公式并保持 A5 CANN 的数值约定，而不是接受…；正文在此截断。草稿。 |
| 🚧 [#29058](https://github.com/vllm-project/vllm-ascend/pull/29058) | @duopingfang | 新增可选开关 ascend_compilation_config.enable_swiglu_limit_compile（默认 False），带 clamp 的独立 SwiGLU 路径改用 Inductor 与 triton_experimental NPU 后端本地编译，不再用就地 clamp 拼 npu_swiglu；正文在此截断。草稿。 |
| 🆕 [#29113](https://github.com/vllm-project/vllm-ascend/pull/29113) | @LfWhat | 加载 compressed-tensors W4A8 MoE 层时可能临时需要每份本地 W13 专家的两份 FP32 拷贝：16 专家、hidden size 4096、本地 intermediate size 1024 时，仅 cast 与乘积就占 1 GiB，打包 INT4 时还会多留一份打包输出的拷贝；本 PR 降低加载峰值内存；正文在此截断。 |

#### 多模态与采样器

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29139](https://github.com/vllm-project/vllm-ascend/pull/29139) | @LingYi-Liang | GLM-5.3-Flash 与 GLM-5.4 在引擎启动时设置了采样选项（如 videos_kwargs 的 max_frame_count_dynamic=4）会拒绝原始视频，10 秒 2 fps 的输入产生两个时间 patch，而 prompt 构造用的是默认采样设置；本 PR 构建 prompt placeholder 时遵循 GLM 的视频采样默认值；正文在此截断。 |
| 🆕 [#29131](https://github.com/vllm-project/vllm-ascend/pull/29131) | @fandadi | VLLM_USE_MODELSCOPE=True 时 get_hf_image_processor_config() 返回空字典，Qwen4-VL 等多模态模型的 processor_config.json 可能只有 processor_class 而没有图像归一化参数，_load_norm_params() 会回退到空…；本 PR 补上使用 ModelScope 时缺失的图像归一化；正文在此截断。 |
| 🆕 [#29097](https://github.com/vllm-project/vllm-ascend/pull/29097) | @johnnysluckydays | 310P sampler 从首个 logits 推断词表大小时，top_k=1 可能采到分数更低的 token，大于词表的 limit 还会在参考 filter 中越界；本 PR 在词表大小确定前用 0 表示无限制采样（Fixes #29096）；正文在此截断。 |

#### EPLB 专家负载均衡

异步 EPLB 的状态维护、提交前校验与 Triton 融合。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29042](https://github.com/vllm-project/vllm-ascend/pull/29042) | freyfwt | Ascend 异步 EPLB 路径的 publish_async_load_stats()、_wrap_async_worker() 与 _move_changed_layer_to_workspace() 没有维护上游 EplbModelState.num_committed_layers 和 worker_progress，导致上游均衡进度日志与 _wa… 失效；本 PR 补上维护；正文在此截断。 |
| 🆕 [#28979](https://github.com/vllm-project/vllm-ascend/pull/28979) | freyfwt | _commit_ascend_maps_for_layer() 先把 physical_to_logical_map 拷进已上图的稳定目标，再校验 logical_to_physical_map.shape，且未校验 logical_replica_count.shape 就改动另外两张表，形状异常时会污染在线映射；本 PR 改为先校验全部形状再提交。 |
| 🆕 [#28975](https://github.com/vllm-project/vllm-ascend/pull/28975) | freyfwt | 新增两个 Triton 融合内核用于 NPU 上的 EPLB 负载统计与均衡度遥测：vllm_ascend/ops/triton/eplb.py 中的 _batched_record_and_clear_kernel 与 batched_record_and_clear_triton(slab, expert_load_pass, record_enabled, local_expert_start=0)；正文在此截断。 |
| 🆕 [#28972](https://github.com/vllm-project/vllm-ascend/pull/28972) | freyfwt | 每次 EPLB 迁移在 NPU 上提交一层时，AscendEplbLayerState.refresh_expert_replica_routing_table() 用约 10 个 eager PyTorch 算子（arange、clamp_min、remainder、gather、转置、to、contiguous、copy_）重建 [1024, num_logical_experts] 的周期副本路由表；本 PR 融合为单个 Triton 内核；正文在此截断。 |

#### 注意力元数据与后端

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#29032](https://github.com/vllm-project/vllm-ascend/pull/29032) | kitaikuyo421esfj-hub | 量化目标与 BF16 草稿需要不同的注意力后端；本 PR 允许 Ascend A5 上兼容的 DFlash 草稿层选用已有的 flash_attn_npu_3 后端及其设备侧调度更新，仅针对 A5 草稿，可独立评审（草稿）；正文在此截断。 |
| 🆕 [#28984](https://github.com/vllm-project/vllm-ascend/pull/28984) | Probiotics5333 | Ascend 910B/910_93 上按当前 FLA GDN prefill 调用约定，首次真实 prefill 可能报 161002（ACLNN_ERR_PARAM_INVALID）：fla_npu 组合算子把 use_qk_l2norm_in_kernel=True 或 state_v_first=True 路由到仅 Ascend950 支持的 prepare 路径；本 PR 恢复 Ascend910 安全的调用约定；正文在此截断。 |

#### KV 缓存与 HiSparse

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29052](https://github.com/vllm-project/vllm-ascend/pull/29052) | yangsiqt | _FineGrainedDFlashManager.find_longest_cache_hit 里 end = cdiv(limit, block_size) 向上取整到整块，按 block_hashes[first * stride : end * stride] 切片并把 (end - first) * block_size 作为 max_length 传给 FullAttentionManager.find_longest_cache_hi…，前缀命中长度会越界；本 PR 把查找上界限制在 max_length（#27791 的后续修复）；正文在此截断。 |
| 🚧 [#29010](https://github.com/vllm-project/vllm-ascend/pull/29010) | kitaikuyo421esfj-hub | 把 #28423 的页压缩思路搬到 MXFP8 目标加 BF16 DFlash 草稿的组合上：长上下文解码时为每个滑动窗口 ID 占一个完整后备槽会浪费显存，本 PR 把 DFlash 滑动窗口分配与 MXFP8 全注意力分配拆开；改动全部在 vllm-ascend，使用未修改的 vLLM（草稿）；正文在此截断。 |
| 🆕 [#29029](https://github.com/vllm-project/vllm-ascend/pull/29029) | yaya159456 | 等待中的 HiSparse 解码请求可能在运行中请求跨页边界前抢走最后一个空闲 Host 页：16 token 页下，15 token 提示加 12 token 准入即可在两页 Host 池上复现，随后分配失败而设备侧仍有 123 页空闲；本 PR 为在途解码请求预留可写 Host KV 页（关联 #28592）；正文在此截断。 |
| 🆕 [#28989](https://github.com/vllm-project/vllm-ascend/pull/28989) | eillon | HiSparse 把稀疏注意力模型的 KV 放在主机、每请求只把部分页放设备，Core 为每个请求铺设一个设备块…；本 PR 按角色分层 KV 驻留，先释放 follower 页再释放 leader 页；正文在此截断。 |

#### PD 分离、KV 传输与分布式通信

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29041](https://github.com/vllm-project/vllm-ascend/pull/29041) | Karryking3 | A5 producer 在可复用的 GDN 状态落在最后一个 chunk 内时会把一次 prefill 拆成两个完整模型步；本 PR 把 #26460 扩展到 eager TP1 的 MooncakeConnectorV2 producer（chunk32 FLA），仅在融合内核可用时通告内部检查点，并传原始 beta；正文在此截断。 |
| 🚧 [#29015](https://github.com/vllm-project/vllm-ascend/pull/29015) | Mouse27-bit | 开启前缀缓存时 prefill 调度器可能在同一步准入 A 与 B，并让 B 复用 A 将在前向中写入的页；Mooncake V2 layerwise Push 可能在这些写入完成前就发送 B 的前缀，WRITE 完成后发送游标前移，Decode 侧会保留陈旧 KV；本 PR 推迟同一步的前缀命中（草稿）；正文在此截断。 |
| 🚧 [#28987](https://github.com/vllm-project/vllm-ascend/pull/28987) | freyfwt | MoE DP 部署中每个 decode/prefill 步都要通过 Gloo TCP socket 做小规模 CPU 集合通信（cpu_all_reduce_）同步元数据；本 PR 增加节点内共享内存传输，并讨论容器 /dev/shm 限制与上游 vLLM 协同（草稿）；正文在此截断。 |

#### 投机解码与调度

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#29009](https://github.com/vllm-project/vllm-ascend/pull/29009) | SkychenLee | 让已发布的 Qwen3.8-27B-UBTree 草稿模型在 Ascend 950DT 上可用，其训练出的选择器对 token 转移打分；本 PR 给出 Ascend 侧的验证与缓存设计，并引用 #29036 的 UBTree 流程与节点预算问题（草稿）；正文在此截断。 |
| 🆕 [#29011](https://github.com/vllm-project/vllm-ascend/pull/29011) | Elias-wyq | PreemptOffloadScheduler._prepare_preempt_load_after_alloc 用 self.num_spec_tokens - (state.num_computed_tokens - request.num_tokens + 1) 推导 accept_token_idx，该式只在被抢占请求带有 K 个草稿的在途验证步时成立，否则会恢复错误的 Mamba 槽位；本 PR 在同步与异步调度下都修正；正文在此截断。 |

#### 权重重载与显存边界

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#29040](https://github.com/vllm-project/vllm-ascend/pull/29040) | wang2001-hust | W4A8 MXFP4 为 EPLB 或 CANN MegaMoE 拆分权重后会删除 W13、W2 及两个 scale，直接重载会丢失 checkpoint 目标与 loader；Layerwise 能重建参数但一次性守卫会跳过重新打包，而新分配列表会让已捕获的图失效；本 PR 原地刷新专家列表（草稿）；正文在此截断。 |
| 🚧 [#28974](https://github.com/vllm-project/vllm-ascend/pull/28974) | terrygl | 131,072 token 的导出、6 层 6144 宽 BF16 会申请 9 GiB gather 加 9 GiB 主机 pinned 内存，下游 NPU 运行在 gather 阶段显存不足；本 PR 为长隐藏状态导出限制 NPU gather 与 pinned 内存规模，面向 releases/v0.34.0（草稿）；正文在此截断。 |
| 🚧 [#28968](https://github.com/vllm-project/vllm-ascend/pull/28968) | floatlibai | 对齐上游四个 sleep-mode 改动（vllm#64465、vllm#73836、vllm#74578、vllm#76185）：检查 CaMemAllocator._copy… 中 acl.rt.memcpy 的返回码，并让 NPUWorker.sleep 与上游一致（草稿）；正文在此截断。 |

#### EPLB 专家并行负载均衡

STAIR 异步 EPLB 的设备侧集合通信、主机内存与 CPU 规划开销。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28938](https://github.com/vllm-project/vllm-ascend/pull/28938) | @freyfwt | 默认 async STAIR EPLB 路径中 AscendEplbState.collect_global_load_stats() 在每个重排窗口边界做前台设备 all_reduce（hcom_allReduce_），随后后台线程才把归约结果拷走；改为把归约卸载到主机 CPU Gloo。 |
| 🆕 [#28935](https://github.com/vllm-project/vllm-ascend/pull/28935) | @freyfwt | 高并发下 KV 缓存或主机 offload 占满 CANN pinned host memory pool 时，async EPLB 里的 pin_memory() / pin_memory=True 会抛 MemoryError、torch.OutOfMemoryError 或 RuntimeError（ACL_ERROR_RT_MEMORY_ALLOCATION / 207001）并终止进程；增加回退到非 pinned 主机缓冲。 |
| 🆕 [#28930](https://github.com/vllm-project/vllm-ascend/pull/28930) | @freyfwt | 上游 copy_rows() 只加速 CUDA 张量，NPU 上退化为逐张量逐行的 Python 循环 d[i].copy_(s[j])，在 move_from_buffer() 前台提交时带来逐行调度与 aclnn 提交开销、FRACTAL_NZ 权重 HBM 带宽利用不足；新增融合的 Ascend NPU copy_rows 实现。 |
| 🆕 [#28877](https://github.com/vllm-project/vllm-ascend/pull/28877) | @run1999 | 冗余专家且传输预算不限时，STAIR CPU 规划器约一半时间花在批量专家放置上，每步分配都重建占用掩码并为每个候选、rank 与 slot 收集协方差；缓存扁平索引以复用协方差索引。 |
| 🆕 [#28870](https://github.com/vllm-project/vllm-ascend/pull/28870) | @run1999 | 开启冗余专家后 STAIR 搜索布局时反复把整份副本数数组转成 tuple，数百专家时每次比较或去重都会为每个计数创建 NumPy 标量对象；改用单个不可变结构降低副本搜索开销。 |

#### DFlash 投机解码优化

围绕 DFlash 草稿模型的输入准备、权重预取与 KV 写入。

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28903](https://github.com/vllm-project/vllm-ascend/pull/28903) | @BLANKETusers | 尝试在草稿输出投影及其张量并行归约执行期间预取下一个常驻 MLP 分片；选项默认为零，与通用 dense MLP 预取工作分开，按 additional_config 中的每分片字节上限限制（草稿）。 |
| 🚧 [#28902](https://github.com/vllm-project/vllm-ascend/pull/28902) | @BLANKETusers | DFlash 可对个别层省略缓存写入，为这些层准备 keys 会浪费归一化计算与临时存储；改为按参与的层在投影 dtype 下预分配空间，并在现有融合 rotary 调用前逐层填充（草稿）。 |
| 🚧 [#28900](https://github.com/vllm-project/vllm-ascend/pull/28900) | @BLANKETusers | Ascend 输入内核在每个 draft 步都独立切分几乎相同的 query offset 与序列长度尾部；改为一次均衡切分加单循环，最后一个 query offset 即使满批也有效，标量单独写出（草稿）。 |
| 🚧 [#28878](https://github.com/vllm-project/vllm-ascend/pull/28878) | @kitaikuyo421esfj-hub | 把 V7 实验移植到 main：长上下文 DFlash decode 存在重复的主机长度读取、重复的 page 回填与首次 MoE dispatch 到达不均；改用设备侧长度、用 A5 FlashAttn 处理兼容的 dense draft head，并保留草稿自有的 attention group（草稿），正文在此截断。 |

#### ACLGraph、编译与调度

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28959](https://github.com/vllm-project/vllm-ascend/pull/28959) | @hongwei-2026 | sleep 的额外清理在尚未确定本轮是否重建 HCCL 前就使 ACL graph 失效，单 rank worker 以及保留现有 HCCL 组的周期里这些 graph 仍然有效却仍被 wake 重新捕获；改为先判定 HCCL 重建再决定是否失效。 |
| 🆕 [#28932](https://github.com/vllm-project/vllm-ascend/pull/28932) | @yyl-ayit | vllm_ascend/compilation/passes/noop_elimination.py 匹配 call_method view 节点时只比较输入输出形状就消除 view/reshape，未校验 dtype，x.view(torch.int16) 这类同宽 bitcast 会被误消；补上 dtype 判定并加单测。 |
| 🚧 [#28899](https://github.com/vllm-project/vllm-ascend/pull/28899) | @BLANKETusers | 交互式变长验证会把 batch 向上取整到已捕获的 token 数，dense head 之后较粗的区间在 Ascend 上浪费行数；保留上游所有尺寸并在 32-128 token 区间最多补 8 个中点（草稿）。 |
| 🚧 [#28901](https://github.com/vllm-project/vllm-ascend/pull/28901) | @BLANKETusers | 混合 eager attention 目前先分配各阶段输出再把结果拷进合并输出缓冲，而 decode 与 prefill 区域本来就不重叠；改为把两个 TND 目标视图传给 batch-invariant FIA 的 out 变体直接写入，多请求场景仍保留 causal mask（草稿）。 |
| 🚧 [#28961](https://github.com/vllm-project/vllm-ascend/pull/28961) / 🆕 [#28898](https://github.com/vllm-project/vllm-ascend/pull/28898) | @Dawn952 | 细粒度 TP 输出长度限制的两个替代方案（都替换此前 OnlineRenderer token 预算补丁的行为，二选一）：#28898 移除该补丁，改由原生 vLLM 截断输出长度并在上下文上限附近缩短投机验证，重算调度器按实际剩余空间决定是否下发；#28961（草稿）保留平台补丁、不动调度器，在生成前对使用投机解码的客户端装包装器做保守限制。 |

#### HiSparse 与 KV 缓存准入

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28944](https://github.com/vllm-project/vllm-ascend/pull/28944) | @LifeOfCoffee | HiSparse Decode 的 TP 组跨主机时，共享 MemFabric 分配器在 TP rank 0 起 loopback store，其他主机的 rank 去连自己的 loopback 地址而超时；按 rank 回退能避免超时但会在每个本地 rank 上重复整份 Host cache（草稿），正文在此截断。 |
| 🆕 [#28921](https://github.com/vllm-project/vllm-ascend/pull/28921) | @yyl-ayit | vLLM v0.36.0 上 patch_kv_cache_admission.py 用直接委托给 SingleTypeKVCacheManager 的包装器替换 SlidingWindowManager.get_num_blocks_to_allocate，绕过了 SlidingWindowManager 的 defers_hit 同一步命中延后逻辑；本 PR 保留该延后行为。 |

#### 量化与采样内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28953](https://github.com/vllm-project/vllm-ascend/pull/28953) | @hechengkai | Kimi K3.1 Pro 在 scheduler 与 worker 的 @layout 摘要不一致时丢失 warm Memcache 前缀；上游 vLLM 传入 HF 量化字典使 MXFP4 scheme 检测改变模型 hash，本 PR 修正使模型 hash 不再随 scheme 检测变化（草稿），正文在此截断。 |
| 🆕 [#28937](https://github.com/vllm-project/vllm-ascend/pull/28937) | @lenghuixing0330 | 为纯 top-p 过滤（top_k is None）新增独立 TileLang 路径，不再排序整个词表找阈值，而是用累积 softmax 概率质量搜索边界；现有 top-k、top-k/top-p 组合与不支持的纯 top-p 调用保持原路径。 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| 🚧 [#29125](https://github.com/vllm-project/vllm-ascend/pull/29125) / 🚧 [#29056](https://github.com/vllm-project/vllm-ascend/pull/29056) | 新模型支持与模型专属优化 | #29125（草稿）为 GLM-5.4 在 Ascend 上实现 Fireworks 的异构 PP 布局（当前 main 要求 PP1），文本路径跟踪 #28085，两遍 loop 保持在一起并拆分其 query 与 exp…；正文在此截断。#29056（草稿）在 Ascend 950 上为 Mistral 5 Nano BF16 eager TP4 prefill 把投影 AllReduce 拆成 ReduceScatter 与 AllGather，各 rank 更新、读取并归一化自己的 residual 行，只对归一化后的输入做 AllGather，routed expert 保持原有归约。 |
| 🚧 [#28990](https://github.com/vllm-project/vllm-ascend/pull/28990) / 🚧 [#29003](https://github.com/vllm-project/vllm-ascend/pull/29003) / 🚧 [#28994](https://github.com/vllm-project/vllm-ascend/pull/28994) / 🚧 [#28997](https://github.com/vllm-project/vllm-ascend/pull/28997) | Qwen4 BF16 优化系列：投影融合与调度 | #28990（1/8）把已加载的 BF16 本地 QKVZ 与 BA 分片合并成一个非持久 GDN 投影权重并返回两个输出视图，通过 enable_fused_gdn_projection 开启；#29003（2/8）在 A3 BF16 Prefill 上用 npu_all_gather_base_mm 融合 GDN AllGather 与打包投影，由 enable_gdn_sp_projection 控制；#28994（3/8）在纯 Prefill 下把 MoE 索引 dispatch 的元数据/切分准备、隐藏状态异步 gather 与 FP32 行 ID 路由重叠；#28997（5/8）让小批量 BF16 MC2 Decode 的共享专家分支省去 dispatch/GMM2/combine 三个路由阶段里程碑，独立推进。四条均为草稿且默认关闭。 |
| 🚧 [#28998](https://github.com/vllm-project/vllm-ascend/pull/28998) / 🚧 [#29001](https://github.com/vllm-project/vllm-ascend/pull/29001) / 🚧 [#28996](https://github.com/vllm-project/vllm-ascend/pull/28996) / 🚧 [#28993](https://github.com/vllm-project/vllm-ascend/pull/28993) | Qwen4 BF16 优化系列：Union GBSA 与 HC 内核 | #28998（8/8）新增源码构建、默认关闭的 A3 BF16 Union Attention 后端，把缓存布局、raw-LI/pack 消除、设备侧 Union 元数据、BF16 原生 reader、G=1 reader、离线构建清单与框架路由合成一个评审单元；#29001（4/8）为原生 Union 后端加 A3 BF16 Prefill 的 SIMD 元数据/连续片段生成器与 Lookahead2 reader；#28996（6/8）把 Qwen4 HC 合并 Prefill 窗口移植为常规可选路径，2049–4096 本地行用一个对齐的 norm/down/激活窗口替代两个 2048 行窗口；#28993（7/8）用私有 padded NZ 投影权重与四流 gate-mix 内核优化小行 HC 门控与投影。四条均为草稿。 |
| 🆕 [#29017](https://github.com/vllm-project/vllm-ascend/pull/29017) / 🆕 [#29016](https://github.com/vllm-project/vllm-ascend/pull/29016) / 🆕 [#28995](https://github.com/vllm-project/vllm-ascend/pull/28995) | Qwen4Exp 内核融合与图捕获 | #29017 在 Atlas A2/A3 的 Qwen4-35B-A3B 与 Qwen3.8-Flash-Next INT8 C8 QSA 部署上，把主注意力的 Q/K/V/Gate 准备（split_qkv_rmsnorm_mrope）、主 query 动态量化（quantize_qsa_query）与分页 INT8 C8 KV 写入（store_qsa_c8_kv_rows）融合；#29016 在 QSA 层把多头 Union GBSA prefill 原本每层三个动态 BroadcastTo 内核与单独的 GBSA 输出拷贝，改为输入广播加直接输出 sigmoid 门控；#28995 为 Qwen4-35B-A3B 短 prefill（主示例 39 token）补上精确 39 token 的 PIECEWISE ACL 图捕获，避免运行时无匹配候选而回退到 NONE、42 个分段子图全部 eager 执行；正文在此截断。 |
| 🚧 [#28969](https://github.com/vllm-project/vllm-ascend/pull/28969) | GDN 内核 | #28969 在 Ascend 950DT 上用 SimdVF 与 2D DMA 向量化 TileLang ChunkedVerifyJitKernel（gdn_recoverssm_verify_chunked），该内核占 Qwen4（HK=16、HV=32、D=128、W=4，BF16 GDN）RecoverSSM 算子 4 个内核耗时的约 75.7%，有效 MBU 仅 10.26%（398.93 µs…）；正文在此截断。 |
| 🚧 [#28978](https://github.com/vllm-project/vllm-ascend/pull/28978) / 🆕 [#28971](https://github.com/vllm-project/vllm-ascend/pull/28971) | Mistral 5 与 310P LoRA | #28978 在 Ascend 950 上为 Mistral 5 FFN 融合 tanh clamp、ReLU 与平方：Triton 内核把中间值留在片上，并为路由专家保留 BF16 舍入点，稠密与共享 FFN 在平方后舍入，连续 BF16 投影走融合路径（草稿）；#28971 加速 310P 上的 LoRA prefill 与 decode，正文为 PR 模板，细节未验证。 |
| 🆕 [#29023](https://github.com/vllm-project/vllm-ascend/pull/29023) / 🆕 [#28980](https://github.com/vllm-project/vllm-ascend/pull/28980) | 工具与构建修复 | #29023 修 nightly 采集脚本：serve 命令用 --profiler-config=JSON 时会追加第二份 profiler 配置并丢掉 torch_profiler_with_memory 等选项，改为在第一个 = 处切分内联参数并复用已有合并逻辑；#28980 让构建缓存把非法 UTF-8 和根节点非对象的 JSON 都当作未命中、并在成功构建后替换坏条目，避免一条损坏的 L1 条目中止构建，Protobuf 的 CMake 选项也改为从同一份列表派生。 |
| 🆕 [#28928](https://github.com/vllm-project/vllm-ascend/pull/28928) / 🆕 [#28873](https://github.com/vllm-project/vllm-ascend/pull/28873) | Qwen 系列注意力与算子优化 | #28928 让 Qwen4Exp prefill 的 Union GBSA 直接消费 INT8/MXFP8/MXFP4 KV 缓存（省去中间 BF16 KV 重建）并跨层复用 C8 prefill 元数据；#28873 合并 Gemma norm、MXFP8 激活量化、LM head NZ 与 GDN 路径的优化，面向 Qwen3.8-27B 的 W8A8C8-MXFP8 与 BF16 部署。 |
| 🚧 [#28927](https://github.com/vllm-project/vllm-ascend/pull/28927) | HY4-Flash 内核与算子整理 | #28927（草稿）让 HY4-Flash decode worker 全程可选 CatCCOS LatentMoE，融合内核覆盖 latent 投影、路由与共享专家、EP 通信与最终 RMSNorm，每层保留一种可用专家布局。 |
| 🆕 [#28889](https://github.com/vllm-project/vllm-ascend/pull/28889) | GLM-5.3-Flash prefill 状态收集 | GLM-5.3-Flash 的 chunked KDA prefill 需要连续 FP32 初始状态，BF16 SSM 缓存下当前路径先 gather BF16 临时张量再读回做 .float()，8 个 size 128×128 的本地 head 每次每序列要多占 256 KiB；改为直接以 FP32 gather。 |
| [#28881](https://github.com/vllm-project/vllm-ascend/pull/28881) | Qwen4Exp QSA 编译与分段回放 | Qwen4 C8 上单请求预热后的首次 128K 预填充平均 TTFT 为 10.42 s，在同一服务上重放相同到达序列降到 8.16 s；首次测量出现两个新 QSA 二进制而重放时没有；本 PR 避免请求数变化触发 QSA Triton 重编译，正文在此截断。 |
| [#28879](https://github.com/vllm-project/vllm-ascend/pull/28879) | MiniMax M3 预填充融合 | A3 TP4 上 MiniMax M3 超过 32768 行的纯预填充批次此前拆成独立 GEMM 与 ReduceScatter，而 BF16 输出投影在更大行数下仍能从融合中受益；本 PR 允许 SequenceParallelMMReduceScatterOp 接受 max_tokens=None 并用于 MiniMax M3，正文在此截断 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
