---
title: "sglang & vllm-ascend PR 日报 2026-12-17"
date: 2026-12-17 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-16 08:00 → 2026-12-17 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 283 | 105 | 52 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 191 | 90 | 23 |

- **sglang 侧**：两大 DSA 合入——**token sharding 与 DCP KV gathering 同时启用（长上下文 prefill TTFT −46%，1.85×）**、**HiSparse hybrid DSA/KDA 池进 PD serving（GLM-5.3-Flash 逻辑 KV 容量 +89%）**；Step5 三层 MTP 多层 EAGLE 合入；🆕 **TiDAR 投机框架四连**（suffix attention / rejection sampling / FA4 joint-decode / int8 Markov walk）；[AMD] dsv4 MXFP4 KV cache 双连（池+serving 与 attention kernels）；@feng397 prefill-CP 图捕获五连。
- **vllm-ascend 侧**：**DSv4.1 prefill 启用 MQA+DeepSelect**（950）与非 final chunk 跳过 decoder 层合入；triton-ascend 3.6.0 升级带 NumPy 2.3.5 修复**重新落地**（昨日回退反转）；🚧 Inkling 2 Mini 图形化四连与 Qwen4Exp 融合四连；310P 支持 Qwen4-35B-A3B TP4。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（14）

**[#44321](https://github.com/sgl-project/sglang/pull/44321) [NPU] DSA：token sharding 与 DCP KV gathering 同时启用**　`✅`　`@TamirBaydasov`

DSA token sharding 把 query token 按 attention TP rank 切分（而非切 head），此前与 DCP 互斥；#44320 的 KV gathering 路径让每个 rank 用收集到的 KV 上下文处理自己的 query token。长上下文 prefill TTFT 最高降 **46%（1.85×）**。

**[#43533](https://github.com/sgl-project/sglang/pull/43533) PD/HiSparse：hybrid DSA/KDA KV 池进入 PD serving**　`✅`　`@Jzz1943`

HiSparse 支持分离式 prefill/decode 的 hybrid DSA/KDA 模型（如 GLM-5.3-Flash）：NIXL 把 DSA KV 直送 decode 的 pinned host 内存，KDA recurrent state 留 GPU、按需加载选中的 DSA KV。同卡显存下**逻辑 KV 容量 +89%**。

**[#56992](https://github.com/sgl-project/sglang/pull/56992) Step5：多层 MTP 投机解码**　`✅`　`@yhyang201`

stepfun-ai Step-5-Preview 的三层 MTP（layers 92-94）以 multi-layer EAGLE 运行（`--speculative-num-steps 3`）；每层深度独立的 enorm/hnorm/eh_proj 与稠密滑窗 decoder 层。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#44899](https://github.com/sgl-project/sglang/pull/44899) | @tanth47 | disagg：CPU retraction 期间保留 EAGLE/MTP draft KV（此前 resume 会覆盖 draft 历史） |
| [#56661](https://github.com/sgl-project/sglang/pull/56661) | @nvjullin | dsa：prefill 稀疏 MLA 直接写调用方 attention output buffer（昨日新提今日合入） |
| [#56653](https://github.com/sgl-project/sglang/pull/56653) | @nvjullin | dsa：draft steps 按批大小共享同一 graph metadata（昨日新提今日合入） |
| [#56632](https://github.com/sgl-project/sglang/pull/56632) | @weireweire | mhc：SM103a early-PDL post-combine-norm decode kernel（昨日新提今日合入） |
| [#53503](https://github.com/sgl-project/sglang/pull/53503) | @xwzheng1020 | [NVIDIA] dsv41-flash：decode paged Indexer 的 fp4 keys 用 packed PTX 转 bf16 |
| [#55892](https://github.com/sgl-project/sglang/pull/55892) | @JinyanYi | [NPU] attention：arch35 支持 FP8 稀疏 KV offload |
| [#53221](https://github.com/sgl-project/sglang/pull/53221) | @HEX1A0A | [Ascend] deepseek-v4：设备布局与 checkpoint 处理从共享模型分离（重构，ModelSlim 专属行为归位） |
| [#58247](https://github.com/sgl-project/sglang/pull/58247) | @kabigoon | [NPU] dsv41：A3 graph SMLA metadata buffer 按 producer 输出动态 sizing（昨日新提今日合入） |
| [#58733](https://github.com/sgl-project/sglang/pull/58733) | @Lzy17 | [CI][AMD] MI355X 恢复 DSv4 Pro FP8 EP16 精度（定位两阶段 AITER FP8 MoE 的 padding 行精度污染） |
| [#58774](https://github.com/sgl-project/sglang/pull/58774) | @lihaoming45 | [Doc][NPU] Flash-1214 补 A3（W4A8 TP16）与 A5（TP8）启动配方 |

### A2 · DeepSeek 相关 · 新提出（24）

**🆕 [#58602](https://github.com/sgl-project/sglang/pull/58602) / [#58601](https://github.com/sgl-project/sglang/pull/58601) [AMD] dsv4：MXFP4 KV cache serving+HiCache 与 gfx950 attention kernels**　`🆕`　`@long10024070`

**🆕 [#58792](https://github.com/sgl-project/sglang/pull/58792) [NPU] deepseek_v4：支持 DeepSeek-V4-Flash-Vision-Exp**　`🆕`　`@mailcode`

**🆕 [#58800](https://github.com/sgl-project/sglang/pull/58800) [NPU] deepseek-v4.1：A2 上 prefill indexer 行按 TP 分片**　`🆕`　`@xiedeyantu`

**🆕 [#58721](https://github.com/sgl-project/sglang/pull/58721) [NVIDIA] dsv41：SM103a Split-K=2 2-CTA DSMEM MXFP8 wo_a_einsum kernel（权重预取 PDL）**　`🆕`　`@weireweire`

**🚧 [#58719](https://github.com/sgl-project/sglang/pull/58719) / [#58718](https://github.com/sgl-project/sglang/pull/58718) [NVIDIA] DeepSeek-V4.1 SM90：DSpark verify 长行分组 FP8 打分 / FP8 index K 跨 SM90 decode 层复用**　`🚧`　`@JIANGBOFENG`

#### DSv4 prefill-CP 图捕获系列（@feng397 五连）

| PR | 要点 |
| --- | --- |
| [#58755](https://github.com/sgl-project/sglang/pull/58755) | dsv4：图像 prefill 复用 prefill-CP breakable CUDA graphs |
| [#58754](https://github.com/sgl-project/sglang/pull/58754) | dsv4：decoder SWA bounded replay 跑进 prefill-CP breakable graphs |
| [#58667](https://github.com/sgl-project/sglang/pull/58667) | dsv4：prefill CP 下捕获 decoder-replay tail graphs（图内 KV gather） |
| [#58671](https://github.com/sgl-project/sglang/pull/58671) | dsv4：CP 低压缩比 compressor 本地投影 + SWA KV gather 打包 |
| [#58668](https://github.com/sgl-project/sglang/pull/58668) | disagg：连续 prefill overlap drain + 快 SWA page indices |

#### AMD / 多平台 DSA 系列

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58675](https://github.com/sgl-project/sglang/pull/58675) | @EricKing626 | [AMD] dsa：GLM-5.2 DCP decode 与稀疏 MLA prefill 提速（gfx950） |
| [#58640](https://github.com/sgl-project/sglang/pull/58640) | @EricKing626 | [AMD] pd：ROCm Mooncake 支持 GLM-5.x DSA DCP decode |
| [#58628](https://github.com/sgl-project/sglang/pull/58628) / [#58626](https://github.com/sgl-project/sglang/pull/58626) | @long10024070 | [AMD] dsa：GLM-5.3 MXFP4 KV-cache serving / KV pool + HiCache 支持 |
| [#58609](https://github.com/sgl-project/sglang/pull/58609) / [#58608](https://github.com/sgl-project/sglang/pull/58608) | @long10024070 | [AMD] dsa：gfx950 MXFP4 稀疏 MLA HIP kernels / MXFP4 decode absorb+RoPE+cache store 融合 |
| [#58748](https://github.com/sgl-project/sglang/pull/58748) | @chenxb002 | [MLU] attention：BF16 DSA 服务与图执行 |
| [#58615](https://github.com/sgl-project/sglang/pull/58615) | @arathi-hlab | [Intel] mla：XPU 上 fp8 w_kc/w_vc 用 bf16 upcast bmm |

#### 修复与 draft

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58677](https://github.com/sgl-project/sglang/pull/58677) | @moria97 | DeepSeek-V4：SM120 fused KV 写使用物理 SWA 页大小 |
| [#58571](https://github.com/sgl-project/sglang/pull/58571) | @guapisolo | dsa：eager 与 graph prefill 捕获序列相对的 indexer top-k |
| [#58788](https://github.com/sgl-project/sglang/pull/58788) | @ericyerongjun | layers：KPool 与 Mega mHC 延迟 DeepGEMM 导入 |
| [#58672](https://github.com/sgl-project/sglang/pull/58672) | @shiyang814-cpu | dsv4：FP4 index keys 用单次全宽点积打分 |
| [#58654](https://github.com/sgl-project/sglang/pull/58654) | @yz-wqf | attention/dsv4：就地 q/k RoPE kernel 增加向量化路径 |
| 🚧 [#58844](https://github.com/sgl-project/sglang/pull/58844) | @mickqian | multimodal：DeepSeek-OCR 与 Unlimited-OCR 共享视觉与权重加载（重构） |
| 🚧 [#58679](https://github.com/sgl-project/sglang/pull/58679) | @lilDss | [NPU] DeepSeek V4：复用 shared mhc_post（重构） |
| 🚧 [#58624](https://github.com/sgl-project/sglang/pull/58624) | @AndyLi429 | [NPU] DSv4.1 A3 可选 INT8 indexing |
| 🚧 [#58625](https://github.com/sgl-project/sglang/pull/58625) / 🚧 [#58622](https://github.com/sgl-project/sglang/pull/58622) | @guapisolo | kimi：K3.1 indexer top-k streams 按 DSA 层编号 / dsa indexer top-k plain CUDA TP 捕获 |

**DeepSeek 工具调用 / 语义修复九连（@phphlio1 领衔）**：[#58829](https://github.com/sgl-project/sglang/pull/58829) 尊重 parallel_tool_calls=false、[#58826](https://github.com/sgl-project/sglang/pull/58826) 禁用工具时抑制 DSML、[#58821](https://github.com/sgl-project/sglang/pull/58821) standalone parser 转发未知工具、[#58820](https://github.com/sgl-project/sglang/pull/58820) Chat Completions 尊重 assistant 前缀、[#58819](https://github.com/sgl-project/sglang/pull/58819) grammar gate 对齐 thinking 默认、[#58777](https://github.com/sgl-project/sglang/pull/58777) V3.2 tool results 按 ID 配对、[#58691](https://github.com/sgl-project/sglang/pull/58691) Responses 支持 no_stop_trim、[#58690](https://github.com/sgl-project/sglang/pull/58690) string stops 前保留拆分的 Unicode、[#58730](https://github.com/sgl-project/sglang/pull/58730) rust-processor 尊重 enable_thinking/thinking_mode。

### B1 · 公共模块 · 已合入（精选）

**调度 / 投机解码 / 服务**

**[#57119](https://github.com/sgl-project/sglang/pull/57119) scheduler：跳过未完成的 chunked prefill 一轮，让其他请求先准入**　`✅`　`@hnyls2002`（昨日新提今日合入）

**[#54314](https://github.com/sgl-project/sglang/pull/54314) scheduler：uniboost 策略的优先级调度**　`✅`　`@phphlio1`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#54229](https://github.com/sgl-project/sglang/pull/54229) | @avalliappan-nvidia | dflash：支持窄于 target 的 drafts |
| [#54255](https://github.com/sgl-project/sglang/pull/54255) | @xenshinu | cuda-graph：graph persistence 下用已存 FlashInfer tactics 捕获 |
| [#54472](https://github.com/sgl-project/sglang/pull/54472) | @jain-ria | rust-server：KV cache 事件经 gRPC 流式输出 |
| [#50991](https://github.com/sgl-project/sglang/pull/50991) | @acisseJZhong | linear-attn：已注册线性注意力后端的公共 extra_buffer 钩子与文档 |
| [#50966](https://github.com/sgl-project/sglang/pull/50966) | @thangquang09 | kda-replayssm：单 token verify 就地提交 |
| [#54679](https://github.com/sgl-project/sglang/pull/54679) | @nvpohanh | multimodal：CPU 图像预处理保留服务 GPU 内存 |
| [#58790](https://github.com/sgl-project/sglang/pull/58790) | @ch-wan | hicache：IO 停止后唤醒 prefetch 同步 |
| [#51581](https://github.com/sgl-project/sglang/pull/51581) / [#52095](https://github.com/sgl-project/sglang/pull/52095) | @emmericp / @lnkerr | moe：fused expert 张量单次拷贝加载 / CuTe DSL GDN decode kernel 向量化 |
| [#44363](https://github.com/sgl-project/sglang/pull/44363) | @TallMessiWu | [NPU] quantization：在线/离线 W4A8 执行共享（重构） |

### B2 · 公共模块 · 新提出（精选）

**🆕 TiDAR 投机框架四连（@rwang5203，新投机范式落地）**

| PR | 要点 |
| --- | --- |
| 🆕 [#58869](https://github.com/sgl-project/sglang/pull/58869) | attention：TiDAR suffix attention merge 与 static-mask 算子 |
| 🆕 [#58868](https://github.com/sgl-project/sglang/pull/58868) | speculative：TiDAR rejection sampling 与 canvas prep 算子 |
| 🆕 [#58867](https://github.com/sgl-project/sglang/pull/58867) | attention：FA4 SM100 TiDAR joint-decode 与 TMA GQA Q=1 算子 |
| 🆕 [#58865](https://github.com/sgl-project/sglang/pull/58865) | speculative：SM100 DSpark int8 Markov walk |

**function_call 修复潮（约 15 连）**：[#58870](https://github.com/sgl-project/sglang/pull/58870) GLM-4.7 additionalProperties、[#58835](https://github.com/sgl-project/sglang/pull/58835) Mistral 保留字面 [ARGS]、[#58814](https://github.com/sgl-project/sglang/pull/58814)/[#58756](https://github.com/sgl-project/sglang/pull/58756) Llama3.2 Python-dict 流式与规范化、[#58812](https://github.com/sgl-project/sglang/pull/58812)/[#58778](https://github.com/sgl-project/sglang/pull/58778) 大整数与 Decimal 精确解析、[#58799](https://github.com/sgl-project/sglang/pull/58799) Hunyuan list 类型、[#58776](https://github.com/sgl-project/sglang/pull/58776)/[#58743](https://github.com/sgl-project/sglang/pull/58743) 字符串内括号忽略、[#58779](https://github.com/sgl-project/sglang/pull/58779) 零参流式补全、[#58685](https://github.com/sgl-project/sglang/pull/58685) 重复 kwargs 跳过、[#58659](https://github.com/sgl-project/sglang/pull/58659) Hermes/Xing 文本保留、[#58784](https://github.com/sgl-project/sglang/pull/58784) tool_server anyOf 无类型分支。

**调度 / 准入**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58810](https://github.com/sgl-project/sglang/pull/58810) | @YaoleWu | scheduler：prefill 达请求上限即停止 prefix 匹配 |
| 🚧 [#58786](https://github.com/sgl-project/sglang/pull/58786) | @yz-wqf | dp：decode 准入用上下文长度打破请求数平局 |
| [#58697](https://github.com/sgl-project/sglang/pull/58697) | @DorianZi | scheduler：无 DP attention 的 MoE 跳过空闲 prefill 间隔 |
| [#58645](https://github.com/sgl-project/sglang/pull/58645) | @kpm6n88gdh-beep | scheduler：恢复 KV 快照时保留内嵌请求历史 |
| [#58670](https://github.com/sgl-project/sglang/pull/58670) | @feng397 | scheduler：HiCache load-back 增行时 clamp extend 长度 |
| [#58872](https://github.com/sgl-project/sglang/pull/58872) / [#58739](https://github.com/sgl-project/sglang/pull/58739) / [#58606](https://github.com/sgl-project/sglang/pull/58606) | 多人 | metrics：空闲清陈旧 retraction gauge / 首事件前暴露零值计数 / dp-attention 下冻结 decode gauge 归零 |

**HiCache / 内存 / KV 事件**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58661](https://github.com/sgl-project/sglang/pull/58661) | @tongguang666 | mem_cache：sleep/wakeup 跨越保留 prefix cache |
| 🆕 [#58682](https://github.com/sgl-project/sglang/pull/58682) | @lmyybh | scheduler：HiCache 与 direct linker 的 L3 prefetch 窗口 |
| 🆕 [#58785](https://github.com/sgl-project/sglang/pull/58785) | @jincg526 | hicache：attention TP 页经 Mooncake PiecePut 存储 |
| 🆕 [#58760](https://github.com/sgl-project/sglang/pull/58760) | @akatsukiwork0320 | hicache：out-of-tree host pool 绑定 draft SWA sidecar |
| [#58773](https://github.com/sgl-project/sglang/pull/58773) | @zjq6 | disagg：MLATokenToKVPoolFP4 packed KV stride 与 FP4 pool scale 导出修复 |
| [#58713](https://github.com/sgl-project/sglang/pull/58713) / [#58712](https://github.com/sgl-project/sglang/pull/58712) | @TwinklG | kv-events：SHA-256 与 Rust 事件解包移发布线程 / 辅助指标 IPC SNDHWM 限界 |
| 🆕 [#58815](https://github.com/sgl-project/sglang/pull/58815) | @Amrutha-M05 | vmm：设备无关的 VMM 后端接口（重构） |

**MoE / 性能 / 其他**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58871](https://github.com/sgl-project/sglang/pull/58871) | @AdamAlhousiki | moe：opt-in SGLANG_TP_BROADCAST_TOPK rank-0 路由同步 |
| 🆕 [#58644](https://github.com/sgl-project/sglang/pull/58644) | @niwehao | moe：Mooncake Elastic EP scale-down 支持 |
| [#58832](https://github.com/sgl-project/sglang/pull/58832) | @yz-wqf | eplb：专家权重拷贝融合并按 peer 分组传输 |
| [#58752](https://github.com/sgl-project/sglang/pull/58752) | @blankhoney | hc：大 M HyperConnection mix 上投影 tiling 适配 GPU L2 |
| [#58750](https://github.com/sgl-project/sglang/pull/58750) | @blankhoney | qsa：grouped verify MQA 泛化到 d∈{2,3,4,8} 与 SM80-SM120 |
| [#58714](https://github.com/sgl-project/sglang/pull/58714) | @blankhoney | logits：opt-in BF16 GraphSharedOutput logits buffer + lazy FP32 提升 |
| [#58651](https://github.com/sgl-project/sglang/pull/58651) | @kaitzu868 | spec：EAGLE topk=1 链快路径融合 hot_token_id 映射 |
| [#58627](https://github.com/sgl-project/sglang/pull/58627) | @yz-wqf | sampling：opt-in radix-select top-p renorm kernel |
| [#58595](https://github.com/sgl-project/sglang/pull/58595) | @YangXu1990uiuc | jit：记录已加载 JIT 模块，下次启动并行重建 |
| [#58584](https://github.com/sgl-project/sglang/pull/58584) / [#58573](https://github.com/sgl-project/sglang/pull/58573) | @zianglih / @yu-depend | FlashInfer MegaMoE EP 子组启动 autotune / megamoe EP 组大小校验 |
| [#58838](https://github.com/sgl-project/sglang/pull/58838) | @mickqian | multimodal：MLLM 与 Diffusion IPC 的 pickle 替换为 MessagePack |
| [#58836](https://github.com/sgl-project/sglang/pull/58836) | @kathy1207 | http：累计 /generate 流复用已编码 logprob 前缀 |
| [#58600](https://github.com/sgl-project/sglang/pull/58600) | @OttaL | memory saver 暂停期释放 attention workspace、R3 DeviceCache 与 graph scratch |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#58423](https://github.com/sgl-project/sglang/pull/58423) / [#54788](https://github.com/sgl-project/sglang/pull/54788) / [#54807](https://github.com/sgl-project/sglang/pull/54807) | ergo ✅ | Ergo LoRA + 在线 MXFP8 原位重载 / host-backed routed experts / guarded Prims-TS attention 与概率 kernel |
| [#58696](https://github.com/sgl-project/sglang/pull/58696) / [#58633](https://github.com/sgl-project/sglang/pull/58633) | ergo ✅ | [AMD] 融合 routed expert RMSNorm+weighted top-k / shared expert rmsnorm+routed 输出加法 |
| [#56302](https://github.com/sgl-project/sglang/pull/56302) / [#55138](https://github.com/sgl-project/sglang/pull/55138) / [#55137](https://github.com/sgl-project/sglang/pull/55137) / [#55132](https://github.com/sgl-project/sglang/pull/55132) | muse-spark ✅ | 129-256 verify 行 hipBLASLt BF16 QKV / Ulysses norm-gate+FP8 量化融合 / unpooler split-K 并入残差边界 / DFlash draft QKV 1-16 行确定性 |
| [#47636](https://github.com/sgl-project/sglang/pull/47636) | muse-spark | decode router logits 的 TF32 cluster split-K GEMM |
| [#58684](https://github.com/sgl-project/sglang/pull/58684) / 🚧 [#58612](https://github.com/sgl-project/sglang/pull/58612) | longcat | Ascend 950 支持 LongCat 2.0 FP8 / BF16 V2 验证（draft） |
| [#58852](https://github.com/sgl-project/sglang/pull/58852) | nemotron_parse | 支持 DFlash2 投机解码 |
| [#58831](https://github.com/sgl-project/sglang/pull/58831) | decision | PPLX-Decider v1.2 / v1.3 checkpoint 支持 |
| [#58663](https://github.com/sgl-project/sglang/pull/58663) | qwen4 | Cloudflare Clef-2 决策模型支持与 cookbook |
| [#58344](https://github.com/sgl-project/sglang/pull/58344) | qwen4 ✅ | SM120 单请求栈从 qwen4 分支移植 |
| [#45229](https://github.com/sgl-project/sglang/pull/45229) | LiLiCorr | GGUF draft checkpoints 支持 |
| [#58656](https://github.com/sgl-project/sglang/pull/58656) | minimax | M3.1 DSpark draft 支持 dummy 与 sharded_state 权重加载 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（17）

**[#25663](https://github.com/vllm-project/vllm-ascend/pull/25663) DeepSeek-V4.1：prefill 启用 MQA 与 DeepSelect（950）**　`✅`　`@dragondream-chen`

长 prefill 中同一请求的数千 query 行 attend 到重叠的 C2 压缩 index key 前缀——各行有独立 causal 上限但共享页表，改用非分页 MQA + DeepSelect 处理 eager causal prefill-only 批。

**[#26129](https://github.com/vllm-project/vllm-ascend/pull/26129) DeepSeek-V4.1：非 final prefill chunk 跳过 decoder 层（L20–L39）**　`✅`　`@wenshanchao`

基于 #25707 对齐 vLLM #65524 的 bounded SWA decoder replay，加 Ascend DP 协调与安全防护：远端非 final chunk 在全部 DP 副本一致时跳过 decoder replay 层。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26070](https://github.com/vllm-project/vllm-ascend/pull/26070) | @zzy-6666 | DSv4.1：O-proj padding 改用 F.pad（PCP 下只补尾部差行，不再全零填充，昨日新提今日合入） |
| [#26387](https://github.com/vllm-project/vllm-ascend/pull/26387) | @linfeng-yuan | DSv4.1：masked MC2 full graphs 跳过 MegaMHC（masked 行未写致 NaN 传播，选 mHC 回退，昨日 draft 今日合入） |
| [#26300](https://github.com/vllm-project/vllm-ascend/pull/26300) | @linfeng-yuan | EPLB：DeepGEMM 扁平专家权重与 ND receive buffers 布局对齐（昨日新提今日合入） |
| [#26359](https://github.com/vllm-project/vllm-ascend/pull/26359) | @hust17yixuan | SpecDecode：DSpark dense MLP 复用 O-projection local TP（昨日 draft 今日合入） |
| [#26588](https://github.com/vllm-project/vllm-ascend/pull/26588) | @Karryking3 | MRV2：graphs 禁用时丢弃 idle MTP uniform DP hint（修 vLLM 0.35.0 DP sync 断言） |
| [#26410](https://github.com/vllm-project/vllm-ascend/pull/26410) | @Davida1999 | v0.34.0：BF16 直接重载保留 DeepSeek-V4 wo_a storage |
| [#26489](https://github.com/vllm-project/vllm-ascend/pull/26489) | @365614318 | [CI] DSv4.1-Flash PD nightly 注册三个 GSM8K 数据集（共享前缀 prefill 等） |

DS 文档批（合入）：A2 四节点 DP start ranks 与 RPC 端口（[#26395](https://github.com/vllm-project/vllm-ascend/pull/26395)/[#26396](https://github.com/vllm-project/vllm-ascend/pull/26396)）、proxy host 占位符加引号（[#26341](https://github.com/vllm-project/vllm-ascend/pull/26341)/[#26342](https://github.com/vllm-project/vllm-ascend/pull/26342)）、950DT 1P1D 与 Memcache 设置（[#26373](https://github.com/vllm-project/vllm-ascend/pull/26373)）、A3 部署修复 backport（[#26338](https://github.com/vllm-project/vllm-ascend/pull/26338)）、A3 W4A8 Prefill 对齐主教程（[#26501](https://github.com/vllm-project/vllm-ascend/pull/26501)）。

### A2 · DeepSeek 相关 · 新提出（7）

**🚧 [#26393](https://github.com/vllm-project/vllm-ascend/pull/26393) DeepSeek V4.1：Ascend 上复用 image span gather**　`🚧`　`@YujianGuo`

**🚧 [#26487](https://github.com/vllm-project/vllm-ascend/pull/26487) DeepSeek V4.1：weight_nz_mode=2 保留分组 wo_a storage**　`🚧`　`@zhao-stack`

**🚧 [#26488](https://github.com/vllm-project/vllm-ascend/pull/26488) EPLB：修复 DSv4.1 DSpark 跨专家数注册与重平衡**　`🚧`　`@zhao-stack`

**🚧 [#26405](https://github.com/vllm-project/vllm-ascend/pull/26405) KV Pool：Mooncake Store layerwise pooling 支持 DSv4.1 PCP+DCP producers**　`🚧`　`@real-CLiang`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#26428](https://github.com/vllm-project/vllm-ascend/pull/26428) | @xiaogan1998-dafeiyu | [Test] DSv4 Flash A5 PD 分卡前先发现 HIXL endpoints |
| 🚧 [#26464](https://github.com/vllm-project/vllm-ascend/pull/26464) / [#26502](https://github.com/vllm-project/vllm-ascend/pull/26502) | @rikakuhi / @pgzddxx | recipe：950DT DP8 Decode 同步 / A3 W4A8 presets 与主教程同步 |

### B1 · 公共模块 · 已合入（精选）

**环境反转：triton-ascend 3.6.0 修复后重新落地**

**[#26397](https://github.com/vllm-project/vllm-ascend/pull/26397) / [#26381](https://github.com/vllm-project/vllm-ascend/pull/26381) triton-ascend 3.6.0+dev20261215 升级 + NumPy 2.3.5 typing 修复**　`✅`　`@tangdafu`（昨日回退，今日带修复重新落地 main + v0.34.0；另有 [#26446](https://github.com/vllm-project/vllm-ascend/pull/26446)/[#26447](https://github.com/vllm-project/vllm-ascend/pull/26447) torch-npu 2.13.0.post1+dev 升级）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26283](https://github.com/vllm-project/vllm-ascend/pull/26283) / [#26287](https://github.com/vllm-project/vllm-ascend/pull/26287) | @SOMEONEUNSEEN | SpecDecode：Entropy Verify 与 Block Verification 兼容（main + cherry-pick） |
| [#26358](https://github.com/vllm-project/vllm-ascend/pull/26358) | @dianWang325 | SpecDecode：对接上游融合 draft decode graphs（target-dependent AR，重构） |
| [#26584](https://github.com/vllm-project/vllm-ascend/pull/26584) | @MAyang38 | pipeline admission 与 backlog-based prefill sizing（v0.34.0 backport） |
| [#26027](https://github.com/vllm-project/vllm-ascend/pull/26027) / [#26303](https://github.com/vllm-project/vllm-ascend/pull/26303) | @bowgneo | KV Pool：layerwise Memcache GVA 读取跨 PCP rank 错峰（main + v0.34.0） |
| [#26591](https://github.com/vllm-project/vllm-ascend/pull/26591) | @Foriv | HiSparse：warmup/decode 支持 tuple 与 flat block IDs（v0.34.0） |
| [#26066](https://github.com/vllm-project/vllm-ascend/pull/26066) | @QwertyJack | 移除过时 xgrammar 分隔符 workaround，要求 xgrammar>=0.2.9 |
| [#25867](https://github.com/vllm-project/vllm-ascend/pull/25867) | @tangdafu | attention：C8 MXFP V-scale cache 管理移出 NPUModelRunner（重构） |
| [#26172](https://github.com/vllm-project/vllm-ascend/pull/26172) | @yihua-fan | embedding 后消除冗余就地拷贝与 masked fill |

### B2 · 公共模块 · 新提出（精选）

**🚧 Inkling 2 Mini 图形化四连（@do420）**

| PR | 要点 |
| --- | --- |
| 🚧 [#26559](https://github.com/vllm-project/vllm-ascend/pull/26559) | 支持 breakable PIECEWISE graphs |
| 🚧 [#26560](https://github.com/vllm-project/vllm-ascend/pull/26560) | 融合短卷积与 KV cache 写入 |
| 🚧 [#26561](https://github.com/vllm-project/vllm-ascend/pull/26561) | decode 改用 paged attention |
| 🚧 [#26562](https://github.com/vllm-project/vllm-ascend/pull/26562) | 长上下文 FULL decode graphs |

**Qwen4Exp 融合四连（@muziyuhui666，draft）**：[#26603](https://github.com/vllm-project/vllm-ascend/pull/26603) MXFP8 C8 QKV+Indexer 投影融合并写 planar KV、[#26604](https://github.com/vllm-project/vllm-ascend/pull/26604) E4M3 Indexer 量化与 scale 写并入 QSA 压缩、[#26605](https://github.com/vllm-project/vllm-ascend/pull/26605) GBSA 输入准备期计算 packed MXFP8 query 长度、[#26602](https://github.com/vllm-project/vllm-ascend/pull/26602) MoE 复用 packed MXFP4 专家权重视图。

**新硬件 / 模型支持**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26606](https://github.com/vllm-project/vllm-ascend/pull/26606) | @green-hand-shandong | 310P：支持 Qwen4-35B-A3B（GDN/QSA/MoE/HC hybrid），TP4 |
| 🚧 [#26425](https://github.com/vllm-project/vllm-ascend/pull/26425) | @aKiii017 | EPLB：新增 LPLB routing-time 负载均衡（对齐 sglang #25114 同名特性） |
| [#26452](https://github.com/vllm-project/vllm-ascend/pull/26452) | @SijieFu | xlite：frontend adapter 支持 EPLB |
| 🆕 [#26578](https://github.com/vllm-project/vllm-ascend/pull/26578) | @Lzih-ustc | Kernel：新增融合 Ascend C DS-Sample 自定义算子 |
| [#26568](https://github.com/vllm-project/vllm-ascend/pull/26568) | @XU2LIU | 新增 AgentHint |

**KV Pool / Mooncake / Worker**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#26427](https://github.com/vllm-project/vllm-ascend/pull/26427) | @Zyang123123 | KV Pool：GLM-5.3-Flash DCP 支持 Mooncake Pull/Push 与 layerwise MemCache |
| 🚧 [#26459](https://github.com/vllm-project/vllm-ascend/pull/26459) | @Mouse27-bit | KV Pool：shared-pool PD 支持独立 PCP 布局 |
| 🚧 [#26471](https://github.com/vllm-project/vllm-ascend/pull/26471) | @carsontung666 | KV Pool：固化 layerwise 支持矩阵、prefetch 校验与默认契约 |
| 🆕 [#26443](https://github.com/vllm-project/vllm-ascend/pull/26443) | @wangbiao0814 | HiSparse：A2/A3 新增复用优先的 Hot KV 驱逐 |
| [#26465](https://github.com/vllm-project/vllm-ascend/pull/26465) | @LifeOfCoffee | MooncakeV2：layerwise Push 跨 producer 副本组轮转 |
| [#26478](https://github.com/vllm-project/vllm-ascend/pull/26478) / [#26517](https://github.com/vllm-project/vllm-ascend/pull/26517) / [#26518](https://github.com/vllm-project/vllm-ascend/pull/26518) | @simon-147258 | kv-pool 发送线程死亡防死锁 / mooncake 线程可关闭并限 ACK 重试 / EC puts 失败记日志不再静默丢弃 |
| 🚧 [#26592](https://github.com/vllm-project/vllm-ascend/pull/26592) | @jiangkuaixue123 | KV Transfer：opt-in Mooncake pull drain 与 READ 回执 |
| [#26419](https://github.com/vllm-project/vllm-ascend/pull/26419) / [#26400](https://github.com/vllm-project/vllm-ascend/pull/26400) | @floatlibai / @faceItCalmly | Sleep Mode 复用上游 sleep allocator 钩子 / 移除 ForwardContext.capturing 遗留 flag（重构） |
| 🚧 [#26399](https://github.com/vllm-project/vllm-ascend/pull/26399) / [#26394](https://github.com/vllm-project/vllm-ascend/pull/26394) | @Angazenn | 原生适配 vLLM PR #61452：修 KVCacheGroup bugs 并移除 kv_cache_compat（1/10） |
| [#26461](https://github.com/vllm-project/vllm-ascend/pull/26461) 🚧 | @zsponly | Qwen4：RecoverSSM 支持 MemCache prefill pooling 与 Mooncake P/D |
| [#26460](https://github.com/vllm-project/vllm-ascend/pull/26460) | @qjgggsse | Qwen4/Qwen3.8：GDN prefill 融合 kernel + 内部前缀 cache checkpoints 提速 |
| [#26490](https://github.com/vllm-project/vllm-ascend/pull/26490) | @Dean11879 | Qwen4Exp：同步 Union prefill 避免 KV length readback |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#26444](https://github.com/vllm-project/vllm-ascend/pull/26444) / [#26475](https://github.com/vllm-project/vllm-ascend/pull/26475) 🚧 | Kimi | KDA prefill 跨代际用 chunk64 V2 / A5 用 chunk32（draft） |
| [#26512](https://github.com/vllm-project/vllm-ascend/pull/26512) | Kimi | chunk64 KDA prefill 融合 Q/K 归一化与 beta sigmoid |
| [#26470](https://github.com/vllm-project/vllm-ascend/pull/26470) 🚧 | Kimi | Kimi K3 DCP decode 使用 A3 MLA device lengths |
| [#26526](https://github.com/vllm-project/vllm-ascend/pull/26526) | Kimi RLHF | 修 Kimi-K3 KDA 权重加载并覆盖 TP2 IPC 重载（v0.34.0） |
| [#25924](https://github.com/vllm-project/vllm-ascend/pull/25924) | MiniMax ✅ | M3 DSpark decode 复用本地 BF16 页（昨日新提今日合入） |
| [#26522](https://github.com/vllm-project/vllm-ascend/pull/26522) | MiniMax | A5 融合 MXFP8 norm 与 QKV 投影（AGMM V3） |
| [#26311](https://github.com/vllm-project/vllm-ascend/pull/26311) / [#25730](https://github.com/vllm-project/vllm-ascend/pull/25730) / [#25715](https://github.com/vllm-project/vllm-ascend/pull/25715) | HY4 ✅ | sink-aware A5 CANN QSFA 接入 / 共享 target 优化执行 / DFly 运行时拆分（昨日新提今日合入） |
| [#26525](https://github.com/vllm-project/vllm-ascend/pull/26525) / [#26521](https://github.com/vllm-project/vllm-ascend/pull/26521) / [#26228](https://github.com/vllm-project/vllm-ascend/pull/26228) | GLM | GLM-5.3-Flash 图像缓存按 token 上限 / 图像视频 profiling 预算 / 流水线加载跳过非本地 FP8 indexer 权重（@doubinfx 三连） |
| [#26530](https://github.com/vllm-project/vllm-ascend/pull/26530) | MiniMax | A2 W4A8 六机 PD preset（M3.1-Flash） |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
