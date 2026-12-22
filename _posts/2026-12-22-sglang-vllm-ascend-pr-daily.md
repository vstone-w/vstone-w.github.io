---
title: "sglang & vllm-ascend PR 日报 2026-12-22"
date: 2026-12-22 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-21 08:00 → 2026-12-22 08:00（UTC+8，周二）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 300 | 102 | 49 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 214 | 83 | 34 |

- **sgl-project/sglang**：DeepSeek API 官方 chat prefix completion 约定（`prefix: true`）支持合入；DSML 工具调用健壮性三连修复（溢出数字、失败保留后续调用、DSv3.2 按 ID 配对 tool results）落地；DSv4.1-Flash Xeon AMX CPU kernel [1/N][2/N] 合入。新提出端火热：AMD gfx950/gfx1250 DSA/DSv4「单 launch 化」8 连投、NVIDIA FlashMLA 复用到 Kimi-K3.1 prefill、SAIL GLM-5.3-Flash DSA 三连（PD+MTP / NextN-CP / 压缩 KPool）。公共模块：EGM host-memory KV store 新体系 4 连、@ch-wan mem_cache checkpoint 重构 4 连、@merrymercy 安全修复 2 连。
- **vllm-project/vllm-ascend**：DSv4.1 **MQA 双线合入**（mixed eager 批改走 MQA+DeepSelect、paged MQA 行特化限界+预热，均 v0.35.0rc）；昨日被回退的 wo_a BF16 方案由 **#26487 分组 NZ storage 修复当日接棒合入**。🚧 新提出：DSv4.1 原生 FlashMLA TP 1/2/4/8、A3 block-outermost KV + SWA32、TP8 低延迟 decode；Engram INT8 host 表压缩。公共模块：SJF 短队列调度、HiSparse decode in-graph HostTask、KV Pool AscendStore 修复 5 连、MoE MXFP4 两连合入。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（15）

**[#59665](https://github.com/sgl-project/sglang/pull/59665) deepseek：兼容 DeepSeek API 的 chat prefix completion 官方写法**　`✅`　`@whybeyoung`

DeepSeek API 文档规定前缀补全以最后一条 assistant 消息携带 `"prefix": true` 声明。此前 sglang 只支持自家 `continue_final_message` 开关，`prefix` 字段虽在 OpenAI SDK 类型里声明但无人读取——现在直接支持官方写法（`highest-priority` 标签）。

**[#57200](https://github.com/sgl-project/sglang/pull/57200) + [#57213](https://github.com/sgl-project/sglang/pull/57213) [CPU] DeepSeek-V4.1-Flash Xeon AMX [1/N][2/N]**　`✅`　`@xinguozhu-2026`

`fused_sqrtsoftplus_topk_cpu`（indexer 打分融合核）与 `apply_rotary_emb_cpu`（交错布局 RoPE）两颗 CPU kernel 合入，DSv4.1-Flash 在 Xeon AMX 上的完整 CPU 路径又进一步。

**[#58071](https://github.com/sgl-project/sglang/pull/58071) mistral-large-4：DSpark MLA draft 优化**　`✅`　`@vincentzed`

融合 MLA QKV/RoPE/padding、堆叠 context KV 投影、Markov head 跨 TP 分片并就地位刷新共享 MXFP8 head；draft KV 用滑动窗口 ring 代替全长 pool，验证 epilogue 静态化。

**[#56519](https://github.com/sgl-project/sglang/pull/56519) + [#54707](https://github.com/sgl-project/sglang/pull/54707) dspark：host 开销与量化融合双降**　`✅`　`@weireweire`

decode host CPU 开销与图间 GPU 气泡削减；RMSNorm+MXFP8 量化融合并零拷贝 commit-KV 投影。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#59012](https://github.com/sgl-project/sglang/pull/59012) / [#59011](https://github.com/sgl-project/sglang/pull/59011) | @YangChen-pro | DSML 工具调用：拒绝 `1e999` 类溢出数字（Qwen4 同款 `_parse_finite_float`）/ 单个 invoke 解析失败保留后续有效调用 |
| [#58777](https://github.com/sgl-project/sglang/pull/58777) | @LightRadiance | DSv3.2 tool results 按 ID 而非位置配对——修复 Lima/Oslo 天气查询结果串位 |
| [#58621](https://github.com/sgl-project/sglang/pull/58621) | @nvsamlu | mimo：attention DP 下 MTP head 块量化 fused QKV 正确加载（补 deferred-scale 字典） |
| [#57013](https://github.com/sgl-project/sglang/pull/57013) | @akao-amd | [AMD] dsa：TileLang decode Q 驻留寄存器，修 32+ heads/rank 共享内存超限崩溃（gfx942） |
| [#56652](https://github.com/sgl-project/sglang/pull/56652) | @nvjullin | dsa：投机解码 CUDA graph 移除 page_size=1 表，图体积收缩 |
| [#55746](https://github.com/sgl-project/sglang/pull/55746) | @mickqian | MiniMax-M3 / DSv4.1 的逐图 work 挪出 tokenizer 事件循环 |
| [#59333](https://github.com/sgl-project/sglang/pull/59333) | @JustinTong0323 | pd-decode：纯 decode 批跳过 vision tower 与 VLM cache 预留 |
| [#49815](https://github.com/sgl-project/sglang/pull/49815) | @aarnetalman | deterministic：DSA indexer k-pool top-k 确定化（radix-select 平票原子序问题） |

### A2 · DeepSeek 相关 · 新提出（34）

**🆕 [#60282](https://github.com/sgl-project/sglang/pull/60282) lora：Blackwell MXFP4 W4A16 + DeepSeek-V4.1 replay 优化**　`@jybsuper`

**🆕 [#60214](https://github.com/sgl-project/sglang/pull/60214) [NPU] deepseek-v4.1：decoder SWA bounded replay**　`@xiedeyantu`

**🆕 [#59985](https://github.com/sgl-project/sglang/pull/59985) deepseek：DP-local shared experts 只算一次，与 routed MoE 并行**　`@jybsuper`

**🆕 [#60143](https://github.com/sgl-project/sglang/pull/60143) sail：GLM-5.3-Flash DSA 的 PD 分离 + MTP**　`@linkewy`

#### NVIDIA DSA / FlashMLA 系列

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60151](https://github.com/sgl-project/sglang/pull/60151) | @YaoleWu | dsa：整段 Kimi-K3.1 prefill chunk 复用 fixed-top-k FlashMLA schedule |
| 🆕 [#60029](https://github.com/sgl-project/sglang/pull/60029) | @YaoleWu | dsa：Prims-TS workspace 跨 prepared batch sizes 复用 |
| 🆕 [#60078](https://github.com/sgl-project/sglang/pull/60078) | @ACEEE-1222 | dsv41：SM120 上静态 verify indexer 行分片 |
| 🆕 [#60257](https://github.com/sgl-project/sglang/pull/60257) | @Miya-315 | dsa：deterministic k-pool top-k 按列破 signed-zero 平票（跟进 #49815） |
| 🆕 [#60129](https://github.com/sgl-project/sglang/pull/60129) | @Sallery-X | kernels：AOT/JIT 跳过空 MLA 拼接 launch |

#### DSv4.1 修复与特性

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60191](https://github.com/sgl-project/sglang/pull/60191) | @phphlio1 | 连续 text parts 拼接为答案（多段解析） |
| 🆕 [#60190](https://github.com/sgl-project/sglang/pull/60190) | @phphlio1 | assistant 历史接受 thinking content parts |
| 🆕 [#60137](https://github.com/sgl-project/sglang/pull/60137) | @SovietPower | 多图输入独立注意力并行编码 |
| 🆕 [#60125](https://github.com/sgl-project/sglang/pull/60125) | @AlexMa616 | prefill Indexer score tile 预算 opt-in 上限 |
| 🚧 [#59983](https://github.com/sgl-project/sglang/pull/59983) | @xiuhu17 | r3 (sglang-miles)：捕获/返回/强制 DSv4.1 indexer top-k |
| 🆕 [#60255](https://github.com/sgl-project/sglang/pull/60255) | @Viror-Huang | dsv4：attention DP 下只 replay 一个候选图变体 |

#### AMD 主线（gfx942/gfx950）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60241](https://github.com/sgl-project/sglang/pull/60241) | @yuychang | dsa：gfx950 DCP8 decode 优化（bmm96、gated dcp_a2a、q_b+wq_b 合并） |
| 🆕 [#60069](https://github.com/sgl-project/sglang/pull/60069) | @zhaoan12-prc | dsv4：gfx950 attention-block 快路径 + wqkv_a/o_proj GEMM 调优 |
| 🆕 [#60068](https://github.com/sgl-project/sglang/pull/60068) | @zhaoan12-prc | dsv4：MegaMoE router 前置融合 + shared expert 进 MegaMoE（DEP8） |
| 🚧 [#60184](https://github.com/sgl-project/sglang/pull/60184) | @LightRadiance | dsa：gfx942 k-pool FP8 负零规范化 |

#### AMD gfx1250/gfx950「单 launch」连投（全 🚧）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#60089](https://github.com/sgl-project/sglang/pull/60089) | @tomjen12 | DSv4.1 Flash：TP4 prefill encoder HIP graph replay（gfx1250） |
| 🚧 [#60088](https://github.com/sgl-project/sglang/pull/60088) | @tomjen12 | DSv4.1 Flash：target VERIFY metadata 融合（gfx1250） |
| 🚧 [#60082](https://github.com/sgl-project/sglang/pull/60082) | @tomjen12 | DSv4.1 Flash：BF16 Mega-MHC 融合（gfx1250） |
| 🚧 [#60081](https://github.com/sgl-project/sglang/pull/60081) | @tomjen12 | dspark：draft 投影优化（gfx1250） |
| 🚧 [#60087](https://github.com/sgl-project/sglang/pull/60087) | @tomjen12 | dspark：Markov 采样优化（gfx1250） |
| 🚧 [#60093](https://github.com/sgl-project/sglang/pull/60093) | @Jacob0226 | DSpark：fp8 draft lm_head 输入单 launch 量化（gfx950） |
| 🚧 [#60092](https://github.com/sgl-project/sglang/pull/60092) | @Jacob0226 | DSV4.1：request-window KV 布局单 launch 构建（gfx950） |
| 🚧 [#60091](https://github.com/sgl-project/sglang/pull/60091) | @Jacob0226 | DSV4：verify/draft-block metadata 行单 launch（gfx950） |
| 🚧 [#60154](https://github.com/sgl-project/sglang/pull/60154) | @vorapolsiloai | inkling2：MTP draft 的 target-hidden KV 3 launch 注入 |

#### NPU / SAIL（GLM-5.3-Flash DSA）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60204](https://github.com/sgl-project/sglang/pull/60204) | @lizhenfc | glm5：NoPE-MLA 准备与 DSA indexer 在 950 上 alt-stream 重叠 |
| 🚧 [#60182](https://github.com/sgl-project/sglang/pull/60182) | @AndyLi429 | DSv4.1 replay 序列长度留在 device 上 |
| 🚧 [#60008](https://github.com/sgl-project/sglang/pull/60008) | @qybnb | DCP：小 batch Kimi K3.1 target 验证优化 |
| 🚧 [#59994](https://github.com/sgl-project/sglang/pull/59994) | @Zzyiiii18 | SSD Engram offload |
| 🆕 [#60141](https://github.com/sgl-project/sglang/pull/60141) | @linkewy | sail：NextN draft prefill 置于 target context parallel 下 |
| 🆕 [#60140](https://github.com/sgl-project/sglang/pull/60140) | @linkewy | sail：压缩 DSA index KPool + FlashMLA topk_length 链 |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#60100](https://github.com/sgl-project/sglang/pull/60100) | @merrymercy | security：Transformers 回退 / processor / ModelOpt 路径尊重 `--trust-remote-code` |
| [#60099](https://github.com/sgl-project/sglang/pull/60099) | @merrymercy | security：`--fastapi-root-path` 下 API key 按路由路径校验 |
| [#60312](https://github.com/sgl-project/sglang/pull/60312) | @Qiaolin-Yu | spec：DMTP BF16 RoPE + T1 采样 + draft 准备三合一融合（当日提出当日合入） |
| [#59662](https://github.com/sgl-project/sglang/pull/59662) | @DarkSharpness | NVIDIA moe：SM100/103 JIT MXFP4 prefill MoE kernel（`SGLANG_USE_CUDA_MXFP4_PREFILL_MOE`） |
| [#59976](https://github.com/sgl-project/sglang/pull/59976) | @Oasis-Git | server_args：auto KV sizing 并行白名单按模型划分（12-20 新提今日合入） |
| [#58933](https://github.com/sgl-project/sglang/pull/58933) | @weireweire | unified_cache：Full+SWA MHA pool 与 MooncakeDirectLinker post-capture VMM backing |
| [#59065](https://github.com/sgl-project/sglang/pull/59065) | @Bo-Vincent | sgl-router：允许无初始 worker 启动（12-19 新提今日合入） |
| [#59893](https://github.com/sgl-project/sglang/pull/59893) / [#59891](https://github.com/sgl-project/sglang/pull/59891) / [#59890](https://github.com/sgl-project/sglang/pull/59890) | @ix-48 | 三连合入（12-19 新提）：TBO padded idle ranks 路由行对齐 / Triton FP8 native tail fusion 形状校验 / Triton DCP prefix extend 保留完整 KV head 数 |
| [#58892](https://github.com/sgl-project/sglang/pull/58892) | @leejnau | deps：FlashInfer 升 0.7.8 |
| [#58684](https://github.com/sgl-project/sglang/pull/58684) | @hanwlax | [NPU] longcat：Ascend 950 支持 LongCat 2.0 FP8 |
| [#58909](https://github.com/sgl-project/sglang/pull/58909) | @Soda4542 | [PPU] sgl-kernel：补注册缺失的 SAIL KV cache bindings |
| [#58110](https://github.com/sgl-project/sglang/pull/58110) | @airMeng | xpu：简单 XPU 使能项归并 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#60229](https://github.com/sgl-project/sglang/pull/60229) attention：接入 FlashInfer POD-Attention（mixed chunked prefill）**　`@zhaoyizhang-ai`

**🆕 [#60326](https://github.com/sgl-project/sglang/pull/60326) hicache：nixl_segment 预分配段环本地 NVMe 存储后端（1/3）**　`@bijouvj`

**🆕 [#60308](https://github.com/sgl-project/sglang/pull/60308) startup：Engine & ServerArgs 延迟 child-only / 注册表 / 重型 import**　`@akhilg-nv`

**🆕 [#60000](https://github.com/sgl-project/sglang/pull/60000) pp/spec：消除每步 CPU seq_lens 同步，relay 接受改异步 D2H**　`@wjinxu`

**🆕 [#60098](https://github.com/sgl-project/sglang/pull/60098) disaggregation：KV transfer range 复用，Mooncake 大批转数组提交**　`@HaoyangPing0324`

#### EGM host-memory 新体系（@zhengd-nv 4 连）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#60127](https://github.com/sgl-project/sglang/pull/60127) | @zhengd-nv | 独立 EGM host-memory KV store + kv_peer_read 扩展 |
| 🚧 [#60128](https://github.com/sgl-project/sglang/pull/60128) | @zhengd-nv | EGMDirectLinker：并发预取、NVLink fanout、异步写回 |
| 🚧 [#60126](https://github.com/sgl-project/sglang/pull/60126) | @zhengd-nv | 硬件无关异步逐出写回 + MooncakeDirectLinker 接入 |
| 🆕 [#60124](https://github.com/sgl-project/sglang/pull/60124) | @zhengd-nv | SupernodeLinker：SlotGuard / 共识门 / 预取调度加固 |

#### mem_cache / prefill checkpoint 重构（@ch-wan 4 连）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60051](https://github.com/sgl-project/sglang/pull/60051) | @ch-wan | prefill checkpoint 选择与 attention 编码解耦 |
| 🆕 [#60050](https://github.com/sgl-project/sglang/pull/60050) | @ch-wan | prefill 资源定价并入 memory budgets |
| 🆕 [#60046](https://github.com/sgl-project/sglang/pull/60046) | @ch-wan | decode checkpoint 绑定到写入它的 launch |
| 🆕 [#60049](https://github.com/sgl-project/sglang/pull/60049) | @ch-wan | scheduler：临时前缀匹配限定在 prefill 准入阶段 |
| 🆕 [#60173](https://github.com/sgl-project/sglang/pull/60173) | @ch-wan | 前一 checkpoint 防重叠写入 |
| 🆕 [#60148](https://github.com/sgl-project/sglang/pull/60148) | @DillonnCN | post-capture buffer span 查找修复（MLATokenToKVPool / HybridLinearKVPool） |

#### KV 准入 / 调度修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#59991](https://github.com/sgl-project/sglang/pull/59991) | @yorha2B0826 | KV 准入计入投机解码分配 |
| 🆕 [#59992](https://github.com/sgl-project/sglang/pull/59992) | @Smallfu666 | chunked ignore_eos 请求不进 decode 投影 |
| 🆕 [#60054](https://github.com/sgl-project/sglang/pull/60054) | @kevin-mii | 冷 prefill 分组计入 host 命中 |
| 🆕 [#60055](https://github.com/sgl-project/sglang/pull/60055) | @kevin-mii | 预留 prefill token 时保留 Mamba checkpoint |
| 🆕 [#60330](https://github.com/sgl-project/sglang/pull/60330) | @metamergebot | post-capture 投机 probe 的 setup prefill 限制在 chunked_prefill_size 内 |
| 🆕 [#60307](https://github.com/sgl-project/sglang/pull/60307) | @chunfangamd | chunked 续段按截断网格切齐，QSA extends 对齐 |

#### attention / sampling

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60121](https://github.com/sgl-project/sglang/pull/60121) | @Viror-Huang | FlashInfer cascade 在 backend 初始化时预热 |
| 🆕 [#60269](https://github.com/sgl-project/sglang/pull/60269) | @qazi0 | flashinfer SWA 用 per-wrapper CUDA graph custom_mask_buf |
| 🆕 [#60114](https://github.com/sgl-project/sglang/pull/60114) | @colman08 | init_forward_metadata 里预对齐 req_to_token gather 与 SWA 映射 |
| 🆕 [#60015](https://github.com/sgl-project/sglang/pull/60015) | @yixiaodapeng | NVIDIA：复制式 DP 输入按 attention TP rank gather |
| 🆕 [#60048](https://github.com/sgl-project/sglang/pull/60048) | @Viror-Huang | argmax 网格上限与 1D 温度 softmax 防护（#60212/#60158 为后续拆分跟进） |
| 🆕 [#60297](https://github.com/sgl-project/sglang/pull/60297) | @VitalyAnkh | NewGELU / QuickGELU JIT unary kernel |
| 🆕 [#60315](https://github.com/sgl-project/sglang/pull/60315) | @VitalyAnkh | triton_scaled_mm M>128 消除寄存器溢出 |

#### MoE / 量化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60244](https://github.com/sgl-project/sglang/pull/60244) | @leejnau | FlashInfer MegaMoE 在线量化 MXFP8 expert |
| 🆕 [#60256](https://github.com/sgl-project/sglang/pull/60256) | @Viror-Huang | MXFP4 Marlin expert token 排序稳定化 |
| 🆕 [#60047](https://github.com/sgl-project/sglang/pull/60047) | @Woody-Hu | pre-SM89 上 block-FP8 MoE 的 block-wise INT8 W8A8 回退 |
| 🆕 [#60231](https://github.com/sgl-project/sglang/pull/60231) | @sam123456598 | ep_scatter slot 计数器改 relaxed atomics |
| 🚧 [#60275](https://github.com/sgl-project/sglang/pull/60275) | @Foriv | MXFP4 权重解码改字节查找表 |
| 🚧 [#60281](https://github.com/sgl-project/sglang/pull/60281) | @Foriv | NVFP4 反量化广播 block scales |

#### spec / rust / tokenizer

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60299](https://github.com/sgl-project/sglang/pull/60299) | @DiQu1997 | adaptive decoding 按 verify 步累积 proposed drafts |
| 🆕 [#60032](https://github.com/sgl-project/sglang/pull/60032) | @wjinxu | pd：PP local-result prefill 路径启用异步 EAGLE draft D2H |
| 🆕 [#60254](https://github.com/sgl-project/sglang/pull/60254) | @Viror-Huang | rust-server：默认 tokenizer worker pool 自动定容 |
| 🆕 [#60298](https://github.com/sgl-project/sglang/pull/60298) | @DiQu1997 | rust-server：OpenAI 路由支持 return_spec_tokens_details |
| 🆕 [#60268](https://github.com/sgl-project/sglang/pull/60268) | @JustinTong0323 | rust：Dynamo 解析器 v2 流式原生 tool calls |
| 🆕 [#60213](https://github.com/sgl-project/sglang/pull/60213) | @Miya-315 | tokenizer：context 裁剪前校验原生 max_new_tokens |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#60283](https://github.com/sgl-project/sglang/pull/60283) / [#60294](https://github.com/sgl-project/sglang/pull/60294) | GLM-5.3 | [AMD] GLM-5.3 MXFP4 decode 提速与 bringup / docker 镜像 pin 到 TP16 C=1 修复版 |
| [#60044](https://github.com/sgl-project/sglang/pull/60044) / [#60096](https://github.com/sgl-project/sglang/pull/60096) | Intel GLM-5.3-Flash | mHC CPU kernel [4/N] / KDA prefill + GDN/KDA 优化 [5/N] |
| [#60323](https://github.com/sgl-project/sglang/pull/60323) / [#60322](https://github.com/sgl-project/sglang/pull/60322) / [#60321](https://github.com/sgl-project/sglang/pull/60321) / [#60320](https://github.com/sgl-project/sglang/pull/60320) | dllm @ch-wan 4 连 | 拒绝小于一个去噪块的 prefill 预算 / 块检查与上下文计算分离 / KV stall 安全重试恢复 / 块调度与 prefill 记账分离 |
| [#60245](https://github.com/sgl-project/sglang/pull/60245) | 新模型 | EKA-1 原生推理支持 |
| [#60105](https://github.com/sgl-project/sglang/pull/60105) | Intel | Muse-Glimmer-1.5-30B-INT4 上 Xeon 与 BMG |
| [#60211](https://github.com/sgl-project/sglang/pull/60211) | AMD | MegaMoE 登陆 gfx942（aiter FP8，Qwen3 / Qwen3.5 / Qwen3-Next） |
| [#60310](https://github.com/sgl-project/sglang/pull/60310) / [#60309](https://github.com/sgl-project/sglang/pull/60309) | plugins | 零重捕获 CUDA graph Triton kernel 热补丁（opt-in）/ forward_hot_reload 候选网格扩到 TP1..32 × K1..8 |
| [#60331](https://github.com/sgl-project/sglang/pull/60331) / [#60324](https://github.com/sgl-project/sglang/pull/60324) / [#60316](https://github.com/sgl-project/sglang/pull/60316) / [#60306](https://github.com/sgl-project/sglang/pull/60306) / [#60302](https://github.com/sgl-project/sglang/pull/60302) / [#60301](https://github.com/sgl-project/sglang/pull/60301) / [#60300](https://github.com/sgl-project/sglang/pull/60300) / [#60296](https://github.com/sgl-project/sglang/pull/60296) / [#60293](https://github.com/sgl-project/sglang/pull/60293) | nemotron_shortcut @NVShreyas 9 连 | FlashInfer a2a 后端（attention DP）/ 跨 TP 共享 HiCache host KV pool / BF16/FP8 KV 采样阈值 extend selector / SM103 NVFP4 KV 直读（Cake）/ SDSA decode CP / NVFP4 HiCache 双 host pool / NVFP4 index key offload / 融合 decode select |
| [#60332](https://github.com/sgl-project/sglang/pull/60332) / [#60219](https://github.com/sgl-project/sglang/pull/60219) / [#60167](https://github.com/sgl-project/sglang/pull/60167) / [#60164](https://github.com/sgl-project/sglang/pull/60164) | multimodal | vision_rope 复 2D RoPE 按 1 CTA/token 向量化 / Qwen3.5 帧组视频编码 / token 化与媒体加载重叠 / NumPy 图像 M-RoPE 复用 Qwen 策略 |
| [#60053](https://github.com/sgl-project/sglang/pull/60053) | Ascend | MiniMax-H3-Image A3 纯 BF16 LaserAttention v6b + Equal4 overlap + Triton VAE 调优指南 |
| [#60220](https://github.com/sgl-project/sglang/pull/60220) / [#60064](https://github.com/sgl-project/sglang/pull/60064) | CPU | FP8→BF16 快速转换统一 + 精确 LUT 路径优化 / SWA workload extend attention 优化 🚧 |
| [#60057](https://github.com/sgl-project/sglang/pull/60057) / [#60110](https://github.com/sgl-project/sglang/pull/60110) / [#60111](https://github.com/sgl-project/sglang/pull/60111) | diffusion | sglang-miles 零步 rollout + 免加载 DiT 权重 / zimage 原生图生图 / 异步图像任务进度回报 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（13）

**[#26487](https://github.com/vllm-project/vllm-ascend/pull/26487) DeepSeek V4.1：weight_nz_mode=2 下保留分组 wo_a storage**　`✅`　`@zhao-stack`

A3 上 DSv4.1 Flash W4A8 以 `weight_nz_mode=2` 能启动但首个请求 HTTP 500：BF16 `wo_a` 投影以 4 个物理维度进入 `aclnnTransposeBatchMatMulWeightNz`，而该算子要求 5 维（错误码 161002）——`replace_parameter` 会把 reshape 后的权重拷回原 2D storage。改为保留分组 NZ storage，正式接替 12-21 被回退的 #26410 直接重载方案（昨日 🚧，今日合入）。

**[#27531](https://github.com/vllm-project/vllm-ascend/pull/27531) DeepSeek-V4.1：paged MQA 行特化限界 + 服务前预热**　`✅`　`@dragondream-chen`（v0.35.0rc）

paged MQA 的行特化内核数量设上界并在服务前预热，避免运行时首用编译毛刺；main 分支版 #27408 同日新提。

**[#27325](https://github.com/vllm-project/vllm-ascend/pull/27325) DeepSeek-V4.1：mixed eager prefill+decode 批改用 MQA**　`✅`　`@rikakuhi`（v0.35.0rc）

950 `deep_select` 后端下，批里只要混入一条 decode 行加长 prefill chunk，整个 batch 就会走 QLI/QSLI 并在单个 rank 触发首用编译——现在满足 eager/causal/形状/ packed-cache 条件时改走既有 MQA + DeepSelect 路径；main 分支版 #27455 同日新提。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27446](https://github.com/vllm-project/vllm-ascend/pull/27446) | @Dawn952 | Kimi：GQA/MLA DSpark 辅助捕获对齐 vLLM（按 draft checkpoint 决定 AttnRes/残量和，v0.34.0） |
| [#27286](https://github.com/vllm-project/vllm-ascend/pull/27286) | @jcy1112 | DSpark graph replay 保持 FA3 tiling storage 稳定（v0.34.0） |
| [#27335](https://github.com/vllm-project/vllm-ascend/pull/27335) | @hust17yixuan | Kimi：非分片 GQA DSpark 跳过 host length 等待（v0.34.0） |
| [#27223](https://github.com/vllm-project/vllm-ascend/pull/27223) | @rikakuhi | Engram：DeepEP 找不到本地域时回退 HostRegister UVA（main 版，昨日 v0.35.0rc 版 #27235 已合入） |
| [#26734](https://github.com/vllm-project/vllm-ascend/pull/26734) / [#27059](https://github.com/vllm-project/vllm-ascend/pull/27059) / [#27060](https://github.com/vllm-project/vllm-ascend/pull/27060) | @pgzddxx | DeepSeek-V4.1-Flash 950DT DeepInfer 教程三连：1P1D + Memcache 部署 / v0.35.0rc 移植 / fp8_1214 直连与 Memcache 预设 |
| [#27013](https://github.com/vllm-project/vllm-ascend/pull/27013) | @doubinfx | 文档：DSA-CP 仅限 MRV1，引导迁移 PCP 并移除 `enable_dsa_cp` |
| [#27381](https://github.com/vllm-project/vllm-ascend/pull/27381) | @365614318 | recipe：DSv4-Flash 单机 A3 用 auto KV cache dtype（修 A3 nightly 启动失败） |
| [#27362](https://github.com/vllm-project/vllm-ascend/pull/27362) | @yangly0754 | 文档：DeepSeek V4 服务验证示例解释 node0_ip |

### A2 · DeepSeek 相关 · 新提出（21）

**🚧 [#27517](https://github.com/vllm-project/vllm-ascend/pull/27517) [A3] DeepSeek V4.1 block-outermost KV cache + SWA32**　`@Angazenn`

**🚧 [#27398](https://github.com/vllm-project/vllm-ascend/pull/27398) DeepSeek-V4.1 原生 FlashMLA 支持 TP 1/2/4/8**　`@xxzz1105`

**🚧 [#27451](https://github.com/vllm-project/vllm-ascend/pull/27451) [DSV4.1] opt-in TP8 低延迟 decode 集成**　`@linfeng-yuan`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27408](https://github.com/vllm-project/vllm-ascend/pull/27408) | @dragondream-chen | paged MQA 行特化限界+预热（#27531 的 main 分支版） |
| 🆕 [#27455](https://github.com/vllm-project/vllm-ascend/pull/27455) | @dragondream-chen | 950 上 mixed eager prefill+decode 用 MQA（#27325 的 main 分支版） |
| 🆕 [#27513](https://github.com/vllm-project/vllm-ascend/pull/27513) | @rikakuhi | mixed eager 批 MQA 修复变体 |
| 🆕 [#27460](https://github.com/vllm-project/vllm-ascend/pull/27460) | @zzy-6666 | DSv4.1 PCP attention metadata 直接构造 |
| 🆕 [#27443](https://github.com/vllm-project/vllm-ascend/pull/27443) | @HXL0024 | DCP host lengths 仅在 MLA FIA decode 时计算 |
| 🆕 [#27377](https://github.com/vllm-project/vllm-ascend/pull/27377) / [#27416](https://github.com/vllm-project/vllm-ascend/pull/27416) | @TYYTao | MLA prefill 掩掉空 KV chunk——修输出重复感叹号（main + v0.34.0） |
| 🚧 [#27456](https://github.com/vllm-project/vllm-ascend/pull/27456) | @linfeng-yuan | FlashMLA prompt tails 保留在 MQA indexer 上 |
| 🚧 [#27351](https://github.com/vllm-project/vllm-ascend/pull/27351) | @jiajinzhu2 | 非量化 A3 MLA DCP decode 改用 FA3 |
| 🆕 [#27503](https://github.com/vllm-project/vllm-ascend/pull/27503) | @ShyRa1n | Triton：退役未使用的 DSA Q-RMS kernel |
| 🆕 [#27527](https://github.com/vllm-project/vllm-ascend/pull/27527) | @yeyida | 文档：澄清 MTP 不支持的混合量化组合 |
| 🆕 [#27423](https://github.com/vllm-project/vllm-ascend/pull/27423) | @pbhfcycssjlmm | Qwen4Exp：opt-in per-channel W8A8 FRACTAL_NZ MTP draft lm_head |
| 🆕 [#27393](https://github.com/vllm-project/vllm-ascend/pull/27393) | @pbhfcycssjlmm | Qwen4Exp：MTP hidden buffer 切片拷贝挪出 torch.compile |
| 🆕 [#27568](https://github.com/vllm-project/vllm-ascend/pull/27568) | @foraxe | Engram：单 owner 共享 Engram 打包进一个 MemFabric 对象 |
| 🚧 [#27546](https://github.com/vllm-project/vllm-ascend/pull/27546) | @brandonRong | Engram：A2 上无损 INT8 host 表压缩 |
| 🆕 [#27519](https://github.com/vllm-project/vllm-ascend/pull/27519) | @Dawn952 | Kimi GQA/MLA DSpark 辅助捕获对齐 vLLM（#27446 的 main 分支版） |
| 🆕 [#27548](https://github.com/vllm-project/vllm-ascend/pull/27548) / [#27547](https://github.com/vllm-project/vllm-ascend/pull/27547) | @shiyuan680 | DSv4.1-Flash BF16 A5 性能+双机精度 / DSV4-Flash DSpark BF16 A5 用例补充 |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26787](https://github.com/vllm-project/vllm-ascend/pull/26787) | @Angazenn | attention / TurboQuant / V2 metadata 迁移到原生 KVCacheGroup（上游 #61452 的 1B 重构） |
| [#26602](https://github.com/vllm-project/vllm-ascend/pull/26602) | @muziyuhui666 | MoE：MegaMoE 复用 packed MXFP4 expert weight views（12-20 🚧 今日合入） |
| [#26921](https://github.com/vllm-project/vllm-ascend/pull/26921) | @lijiahang226 | MoE：MXFP4 激活量化并入 AllGather routing（12-20 🚧 今日合入） |
| [#26452](https://github.com/vllm-project/vllm-ascend/pull/26452) | @SijieFu | xlite：前端适配器支持 EPLB（12-20 🚧 今日合入） |
| [#27069](https://github.com/vllm-project/vllm-ascend/pull/27069) / [#27080](https://github.com/vllm-project/vllm-ascend/pull/27080) | @faceItCalmly | 编译：npugraph_ex hook 限定 cached compilations + 失败恢复（v0.34.0 cherry-pick） |
| [#27183](https://github.com/vllm-project/vllm-ascend/pull/27183) | @ShySummer | HY4 Flash：expanded-window prefill 支持多 KV 页大小 |
| [#27553](https://github.com/vllm-project/vllm-ascend/pull/27553) | @cocobronie2333-dot | KV Pool：layerwise offload 共享 KV buffer 时跳过本地前缀查找（v0.34.0；main 版 #27502 同日新提） |
| [#26223](https://github.com/vllm-project/vllm-ascend/pull/26223) | @tomleeai | KV Pool：layerwise CP cache keys 用解析后 Mamba block size |
| [#27480](https://github.com/vllm-project/vllm-ascend/pull/27480) | @Dawn952 | 生成前校验 prompt/output/speculative tokens（v0.34.0） |
| [#27132](https://github.com/vllm-project/vllm-ascend/pull/27132) / [#27346](https://github.com/vllm-project/vllm-ascend/pull/27346) | @tangdafu / @Notics-L | FlashInfer Ascend 升 0.1.0b4 / CANN 基础镜像升 9.3.0_20261217 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#27375](https://github.com/vllm-project/vllm-ascend/pull/27375) Scheduler：ShortRequestFirst 短队列 opt-in SJF 排序**　`@Wwwtrrr`

**🆕 [#27508](https://github.com/vllm-project/vllm-ascend/pull/27508) HiSparse：decode 在图内 CPU HostTask gather**　`@linkunfei`

#### HiSparse / KV Pool / Mooncake

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27483](https://github.com/vllm-project/vllm-ascend/pull/27483) | @Lethobenthos20 | HiSparse：Store transfer 组合 + resolver 与 Host 启动改进 |
| 🆕 [#27482](https://github.com/vllm-project/vllm-ascend/pull/27482) | @Lethobenthos20 | HiSparse：避免页边界处的隐式 Indexer cache 拷贝 |
| 🆕 [#27481](https://github.com/vllm-project/vllm-ascend/pull/27481) | @Lethobenthos20 | HiSparse：多 KV head 的 TP1 PD 传输 |
| 🆕 [#27426](https://github.com/vllm-project/vllm-ascend/pull/27426) | @Lethobenthos20 | HiSparse：arch22 resolver tile 向量化（标量尾巴） |
| 🆕 [#27560](https://github.com/vllm-project/vllm-ascend/pull/27560) | @faceItCalmly | KV Pool：抢占长 prefill 前等待 AscendStore block 释放 |
| 🆕 [#27497](https://github.com/vllm-project/vllm-ascend/pull/27497) | @Dwight2458 | KV Pool：细粒度 AscendStore 查找跳过 HBM 缓存哈希 |
| 🆕 [#27502](https://github.com/vllm-project/vllm-ascend/pull/27502) | @cocobronie2333-dot | KV Pool：layerwise 共享 KV buffer 时跳过本地前缀查找（main 版） |
| 🆕 [#27493](https://github.com/vllm-project/vllm-ascend/pull/27493) | @cocobronie2333-dot | KV Pool：layerwise offload 本地前缀命中以可回收 MemCache 页为界 |
| 🆕 [#27542](https://github.com/vllm-project/vllm-ascend/pull/27542) | @cocobronie2333-dot | KV Pool：Mooncake PP keys 对齐解析后 Mamba block size |
| 🆕 [#27379](https://github.com/vllm-project/vllm-ascend/pull/27379) | @Spicy-Stick | KV Cache：移除遗留 QFA INT8 cache 分配 |
| 🆕 [#27357](https://github.com/vllm-project/vllm-ascend/pull/27357) | @real-CLiang | Mooncake：Push 写与下一 layerwise store 步重叠 |
| 🆕 [#27356](https://github.com/vllm-project/vllm-ascend/pull/27356) | @real-CLiang | Mooncake：Push 写前暂存轮换线性注意力状态 |
| 🆕 [#27433](https://github.com/vllm-project/vllm-ascend/pull/27433) | @FORFuture37 | Mooncake：HND 无法用 LBHNC 时优先 BLHNC |

#### EPLB / MoE / 量化

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27516](https://github.com/vllm-project/vllm-ascend/pull/27516) | @JudgingH | EPLB：STAIR 搜索纳入 rank 与跨节点传输上限 |
| 🆕 [#27421](https://github.com/vllm-project/vllm-ascend/pull/27421) | @baolongsun | EPLB：向量化 STAIR validate_plan，去除每步 Python 循环 |
| 🆕 [#27565](https://github.com/vllm-project/vllm-ascend/pull/27565) | @hualimin | EPLB：迁移期间保留 stacked BF16 NZ expert 矩阵布局 |
| 🆕 [#27404](https://github.com/vllm-project/vllm-ascend/pull/27404) | @pbhfcycssjlmm | MoE：decode shared-expert gate 投影与 sigmoid+mul 融合 |
| 🆕 [#27435](https://github.com/vllm-project/vllm-ascend/pull/27435) | @Liuchenbing-2026 | MoE：小 batch A8W4 grouped_matmul_swiglu_quant_v2 tiling 与同步优化 |
| 🆕 [#27428](https://github.com/vllm-project/vllm-ascend/pull/27428) | @AlanJager | MoE：TokenDispatcherWithAll2AllV 中 scale 与 token 异步 AllToAllV 流水化 |
| 🆕 [#27462](https://github.com/vllm-project/vllm-ascend/pull/27462) | @bzncu | 量化：shared W4A4 MXFP4 MoE 路径 W2 启用 NZ |
| 🆕 [#27395](https://github.com/vllm-project/vllm-ascend/pull/27395) | @weixuezheng0126 | MoE：GLM-5.3 950PR 的 UB 域分组 EP 传输 |
| 🚧 [#27569](https://github.com/vllm-project/vllm-ascend/pull/27569) | @Foriv | W4A16 MXFP4 expert 权重字节级 LUT 解包（与 sglang #60275 同思路） |

#### Spec / DFlash / GLM / 模型专项

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#27500](https://github.com/vllm-project/vllm-ascend/pull/27500) | @Wangbei25 | DFlash：削减 RecoverSSM metadata / commit / copy 开销 |
| 🚧 [#27476](https://github.com/vllm-project/vllm-ascend/pull/27476) | @q664171689 | attention：DFlash 支持 device-side FA3 调度 |
| 🚧 [#27475](https://github.com/vllm-project/vllm-ascend/pull/27475) | @zhangjinchi0013 | DSpark / DFlash draft 支持 INT8 常驻 KV cache |
| 🆕 [#27387](https://github.com/vllm-project/vllm-ascend/pull/27387) | @MaxWen2026 | spec-verify 行重批为单查询 FIA 调用 |
| 🆕 [#27391](https://github.com/vllm-project/vllm-ascend/pull/27391) | @Dawn952 | 细粒度 TP 下隔离短投机解码请求（v0.34.0） |
| 🚧 [#27520](https://github.com/vllm-project/vllm-ascend/pull/27520) | @lijiahang226 | GLM-5.3-Flash：mHC Post-Pre TileLang 融合（950） |
| 🆕 [#27468](https://github.com/vllm-project/vllm-ascend/pull/27468) | @panther-zhu | GLM-5.3-Flash：A2 上 mHC+RMSNorm Split-K 融合 |
| 🚧 [#27473](https://github.com/vllm-project/vllm-ascend/pull/27473) | @lijiahang226 | GLM-5.3-Flash：TileLang PoolKeyIndexer（950） |
| 🆕 [#27348](https://github.com/vllm-project/vllm-ascend/pull/27348) | @dogeByte | GLM：KDA prefill checkpoint 单次 FlashInfer 调用导出 |
| 🆕 [#27572](https://github.com/vllm-project/vllm-ascend/pull/27572) / [#27571](https://github.com/vllm-project/vllm-ascend/pull/27571) / [#27535](https://github.com/vllm-project/vllm-ascend/pull/27535) | @XuMinhan / @yingyingzizi | MiniMax M3 三连：ragged prefill 复用 C8 GBSA schedule / A3 packed prefill 投影与 KV 写 tiling / PA_BNBD 紧凑 A8C4 GBSA |
| 🆕 [#27545](https://github.com/vllm-project/vllm-ascend/pull/27545) / [#27509](https://github.com/vllm-project/vllm-ascend/pull/27509) / [#27380](https://github.com/vllm-project/vllm-ascend/pull/27380) | @dypforever / @ckyhhh / @ffggs | Qwen4Exp INT8 C8 融合 QSA prepare+output gate / QSA 压缩 work indices Triton 化 / Qwen3.8-Flash-Next 长 prefill query 跨 TP 分片 |
| 🚧 [#27484](https://github.com/vllm-project/vllm-ascend/pull/27484) / [#27469](https://github.com/vllm-project/vllm-ascend/pull/27469) | @ZYY-ing / @IMOK94 | HY4：A5 原生 KeyPool 与 PoolKeyIndexer kernel / HY4 Flash 实验性整页 KV 复用（AscendStore） |
| 🆕 [#27561](https://github.com/vllm-project/vllm-ascend/pull/27561) | @HustCGX | embedding TP：PD decode 引擎 decode-ceiling 交换跨度 |
| 🆕 [#27401](https://github.com/vllm-project/vllm-ascend/pull/27401) | @bupt-lxc | Batch Invariance：bmm 逐批循环改 3D Triton kernel |
| 🆕 [#27431](https://github.com/vllm-project/vllm-ascend/pull/27431) / [#27429](https://github.com/vllm-project/vllm-ascend/pull/27429) | @AlanJager | FusedQuantLightningIndexerManage cube tiling + union merge / arch22 QLI v2 block_size=128 预取修复 + mode=2 两级 bitmap 跳过 |
| 🆕 [#27344](https://github.com/vllm-project/vllm-ascend/pull/27344) | @sunny-rain-63 | FA3 在 A2 TP>1 启动报 0x2a 修复 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#27564](https://github.com/vllm-project/vllm-ascend/pull/27564) / [#27563](https://github.com/vllm-project/vllm-ascend/pull/27563) | Kimi | 原生 MXFP4 权重支持 K3/K3.1（v0.34.0 已合入；main 版 🆕） |
| [#26938](https://github.com/vllm-project/vllm-ascend/pull/26938) | Kimi | 950 上 TileLang 支持 FP32/BF16 KDA Verify records |
| [#26874](https://github.com/vllm-project/vllm-ascend/pull/26874) | 新模型 | Mistral 5 Nano（NemoChonk）Ascend 初始支持 ✅ |
| [#27440](https://github.com/vllm-project/vllm-ascend/pull/27440) | MiniMax M3 ✅ | INT8 prefill 复用 fused TopK counts 与 GBSA metadata（后续 🆕 #27572/#27571/#27535 见 B2） |
| [#27504](https://github.com/vllm-project/vllm-ascend/pull/27504) | 教程同步 ✅ | v0.35.0rc：Qwen4-35B-A3B 与 Qwen3.8-Flash-Next 教程对齐 main |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
