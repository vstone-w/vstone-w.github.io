---
title: "sglang & vllm-ascend PR 日报 2026-12-23"
date: 2026-12-23 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-22 08:00 → 2026-12-23 08:00（UTC+8，周二）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 290 | 108 | 37 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 206 | 98 | 22 |

- **sgl-project/sglang**：老牌特性 **#45729（DSv4.1 decode DP × prefill CP 共置部署）今日终获合入**，配套 ROCm 启动崩溃修复紧随其后；NPU DCP Replicate-Q（省一层 Q AllGather）、PD 分离异构 attn_tp 的 DSA KV 传输去重、FP8 KV amax 钳位、CuTe paged MQA logits 跨 worker 复用相继合入。🆕 端：DSv4.1 交错 KV 布局登陆 SM90、**DeepGEMM-Ascend 接入 DSV4.1 投影**、NPU 融合 FlashMLA decode、Mistral 5 三连 bringup、@dengyx21 Rust processor 管线 4 连。
- **vllm-project/vllm-ascend**：**Breakable ACLGraph [2/N] 合入——DSv4/V4.1 正式摆脱 torch.compile 默认路径**；DSv4.1 mixed eager MQA 与 Kimi DSpark 辅助捕获的 main 分支版补齐；XPress 投机解码 Ascend 端落地（与 sglang 同日合入）。🆕 端：DSv4.1 block-outermost KV 扩展到 A3+A5、producer DCP+SWA bounded replay+PP 组合、KV HBM UCE 故障恢复后请求重算、NDS 原生 KV 直存、FlashMLA PCP device-side tiling。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（16）

**[#45729](https://github.com/sgl-project/sglang/pull/45729) [NVIDIA] DeepSeek-V4.1：colocate worker 上启用 decode DP × prefill CP**　`✅`　`@SYChen123`

提交已久的 DSv4.1 部署形态特性今日合入：同一 worker 上 prefill 走 context parallel、decode 走 data parallel。合入当天就暴露了 HIP 后端缺属性的问题——见下一条修复。

**[#60546](https://github.com/sgl-project/sglang/pull/60546) [AMD] deepseek-v4.1：修复 #45729 引入的 ROCm 启动崩溃**　`✅`　`@Jacob0226`（当日提出当日合入）

HIP attention 后端只从 CUDA 后端借用个别函数、不继承类属性，`enable_decode_dp_for_prefill_cp` 缺失导致首个 decode 图捕获即崩（`DeepseekV4HipRadixBackend` AttributeError）。

**[#57933](https://github.com/sgl-project/sglang/pull/57933) [NPU] DCP：为 dense MLA 与 DSA decode/验证复制 Q**　`✅`　`@qybnb`

DCP 下每个 Ascend rank 都需要整组 Q 头去attend本地 KV 分片——图捕获前一次性 gather 投影权重，用额外显存与投影换掉每层一次 Q AllGather；Ascend DCP 默认改 `a2a`，覆盖 Kimi K3/K3.1 与 DSv4。

**[#54815](https://github.com/sgl-project/sglang/pull/54815) PD 分离：异构 attn_tp 下 DSA / DSA_TAIL Mooncake 传输去重**　`✅`　`@mattteochen`

prefill TP4/TP2 → decode DEP8 等异构注意力并行场景里，DSA indexer KV 与尾页在 prefill ranks 间冗余复制，Mooncake 传输按副本去重。

**[#55624](https://github.com/sgl-project/sglang/pull/55624) deepseek-v4.1：FP8 KV 缩放前钳位 amax**　`✅`　`@phphlio1`

FP8 KV writer 把 `amax/448` 下限在 `1e-4`（最小 scale 2^-13），checkpoint 推理侧先钳 amax 得到 2^-22——小 tile 的细粒度量化此前被 scale 下限吃掉。

**[#60383](https://github.com/sgl-project/sglang/pull/60383) dsa：CuTe paged MQA logits 编译产物跨 worker 复用**　`✅`　`@akhilg-nv`

编译内核存在 Python dict 里，每个新 worker 都重编译；接入 sglang 持久 CuTe 缓存后从磁盘加载兼容对象，后端选择与内核数学不变。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56648](https://github.com/sgl-project/sglang/pull/56648) | @nvjullin | spec：draft-extend graph 直接产出 top-1 提议与 DSA seed rows——EAGLE/MTP topk=1 时不再跟 eager argmax/ones_like/gather |
| [#60078](https://github.com/sgl-project/sglang/pull/60078) ✅ | @ACEEE-1222 | dsv41：SM120 静态 verify indexer 行分片（昨日 🆕 今日合入） |
| [#59985](https://github.com/sgl-project/sglang/pull/59985) ✅ | @jybsuper | DP-local shared experts 只算一次并与 routed MoE 并行——修 DSv4.1-Flash 长生成漂移（昨日 🆕 今日合入） |
| [#56494](https://github.com/sgl-project/sglang/pull/56494) | @stellaxcpeng | [NPU] MTP：prefill 期消除两次序列长度 D2H 传输 |
| [#55004](https://github.com/sgl-project/sglang/pull/55004) | @phphlio1 | 启动预热对齐 CUDA 图像请求资格，首张图不再冷启动 encoder replay |
| [#54638](https://github.com/sgl-project/sglang/pull/54638) / [#60404](https://github.com/sgl-project/sglang/pull/60404) | @phphlio1 / @ch-wan | rust-server fastokens 接管 DS recipe 文本段；tokenizers 1.0 下从 checkpoint JSON 构建 fastokens（后者当日提出当日合入） |
| [#50078](https://github.com/sgl-project/sglang/pull/50078) | @aarnetalman | [AMD] deterministic：gfx950 TileLang 内核就位后，GLM-5.3-Flash 允许 dsa attention backend |
| [#58151](https://github.com/sgl-project/sglang/pull/58151) | @DarkSharpness | attention：退役 JIT top-k v1，CUDA 稀疏注意力 top-k 统一路由到 v2 |
| [#51689](https://github.com/sgl-project/sglang/pull/51689) | @qybnb | [NPU] DCP：支持 Kimi K3.1 |

### A2 · DeepSeek 相关 · 新提出（21）

**🆕 [#60556](https://github.com/sgl-project/sglang/pull/60556) [NVIDIA] dsv4：SM90 上 opt-in 交错 V4.1 KV 布局**　`@pengmaokun`

**🆕 [#60552](https://github.com/sgl-project/sglang/pull/60552) [NPU] dsv41：DSV4.1 投影切换到 DeepGEMM-Ascend**　`@ShaqG`

**🚧 [#60483](https://github.com/sgl-project/sglang/pull/60483) [NPU] attention：DSv4.1 opt-in 融合 FlashMLA decode**　`@lilDss`

**🚧 [#60532](https://github.com/sgl-project/sglang/pull/60532) HiCache：SWA 状态缺失时复用 DeepSeek V4 FULL 前缀**　`@Shu970`

**🆕 [#60379](https://github.com/sgl-project/sglang/pull/60379) sglang-processor：GLM-5.3/4V、DeepSeek-V4.1、Qwen-VL/Qwen4、Inkling2、HY4VL 精确 visual token 计算**　`@yhyang201`

#### NVIDIA DSA / KV 修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60638](https://github.com/sgl-project/sglang/pull/60638) | @DarkSharpness | dsa：空 k-pool logits 行步长对齐 top-k v2 |
| 🆕 [#60449](https://github.com/sgl-project/sglang/pull/60449) | @hello-peter-tang | kvcache：MLA 槽位索引跨 stride 读写 |
| 🆕 [#60439](https://github.com/sgl-project/sglang/pull/60439) | @he-yufeng | dsa：确定性推理下保护 breakable prefill graphs |
| 🆕 [#60336](https://github.com/sgl-project/sglang/pull/60336) | @JackZeng0208 | qwen：多模态 Qwen3.5/Qwen4 MTP 传入 M-RoPE 位置 |

#### AMD DeepSeek 系列（@Jacob0226 / @kevinwang-gfx9）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#60418](https://github.com/sgl-project/sglang/pull/60418) | @Jacob0226 | DSV4.1：q_norm 融入 K norm-rope-store launch（gfx950） |
| 🚧 [#60417](https://github.com/sgl-project/sglang/pull/60417) | @Jacob0226 | DSV4.1：attention 与 wo_a MXFP8 输入量化融合（gfx950） |
| 🆕 [#60419](https://github.com/sgl-project/sglang/pull/60419) | @Jacob0226 | dsv4：静态 EPLB map 置入 ROCm router gate（gfx950） |
| 🆕 [#60508](https://github.com/sgl-project/sglang/pull/60508) | @kevinwang-gfx9 | aiter：MLA decode metadata 用真实 q dtype（gfx942） |
| 🆕 [#60656](https://github.com/sgl-project/sglang/pull/60656) | @kevinwang-gfx9 | Ling-3 在 ROCm 上带 MLA output gate 解码 |

#### NPU / DSpark / MoE

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60514](https://github.com/sgl-project/sglang/pull/60514) | @lilDss | [NPU] 950 上集成融合 DSpark KV commit |
| 🚧 [#60528](https://github.com/sgl-project/sglang/pull/60528) | @AndyLi429 | [NPU] 静态 DSpark target verify 捕获 fixed-k logprobs |
| 🆕 [#60371](https://github.com/sgl-project/sglang/pull/60371) | @wuxinyue-selene | [NPU] A5 Engram 与 DSV4.1 prefill metadata 优化 |
| 🆕 [#60361](https://github.com/sgl-project/sglang/pull/60361) | @stellaxcpeng | [NPU] megamoe 融合 shared experts，GLM-5.3-Flash prefill 用 FlashKDA |
| 🆕 [#60534](https://github.com/sgl-project/sglang/pull/60534) | @David-mXu | DSv4.1 启用 `--mm-enable-dp-encoder` 数据并行图像编码 |
| 🚧 [#60533](https://github.com/sgl-project/sglang/pull/60533) | @Foriv | MXFP4 幅值编码免逐值展开七阈值 |
| 🚧 [#60333](https://github.com/sgl-project/sglang/pull/60333) | @NVShreyas | moe：DeepGEMM MegaMoE 支持非门控 clamped ReLU2 NVFP4 |

### B1 · 公共模块 · 已合入（精选）

**[#46539](https://github.com/sgl-project/sglang/pull/46539) xpress：XPress 投机解码落地**　`✅`　`@HF-001`

**[#50467](https://github.com/sgl-project/sglang/pull/50467) PD 分离：prefill_start 延迟 decode 分配策略**　`✅`　`@weireweire`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#60051](https://github.com/sgl-project/sglang/pull/60051) / [#60050](https://github.com/sgl-project/sglang/pull/60050) / [#60049](https://github.com/sgl-project/sglang/pull/60049) / [#60046](https://github.com/sgl-project/sglang/pull/60046) | @ch-wan | mem_cache checkpoint 重构 4 连合入（昨日 🆕）：选择与编码解耦 / 资源定价入 budgets / 临时前缀匹配限 prefill 准入 / decode checkpoint 绑定写入 launch |
| [#60342](https://github.com/sgl-project/sglang/pull/60342) / [#60341](https://github.com/sgl-project/sglang/pull/60341) | @ch-wan | trtllm_mha 页表翻译进 CUDA graph / scheduler decode 结果处理每请求 CPU 削减（均当日提出当日合入） |
| [#60323](https://github.com/sgl-project/sglang/pull/60323) / [#60322](https://github.com/sgl-project/sglang/pull/60322) / [#60321](https://github.com/sgl-project/sglang/pull/60321) / [#60320](https://github.com/sgl-project/sglang/pull/60320) | @ch-wan | dllm 4 连合入（昨日 C 类）：拒绝过小 prefill 预算 / 块检查与上下文分离 / KV stall 安全恢复 / 块调度与记账分离 |
| [#60244](https://github.com/sgl-project/sglang/pull/60244) ✅ | @leejnau | FlashInfer MegaMoE 在线量化 MXFP8 expert（昨日 🆕） |
| [#60173](https://github.com/sgl-project/sglang/pull/60173) ✅ | @ch-wan | mem_cache：checkpoint 防重叠写入（昨日 🆕） |
| [#60529](https://github.com/sgl-project/sglang/pull/60529) / [#54882](https://github.com/sgl-project/sglang/pull/54882) | @ispobock / @Kh4L | hicache：HostPoolGroup.alloc 只回收 host 短缺 / 超大 buffer_only 存储恢复分块流式 |
| [#60450](https://github.com/sgl-project/sglang/pull/60450) | @ShangmingCai | PD：投机重发时重置 `_transfer_state_bytes`（当日提出当日合入） |
| [#58031](https://github.com/sgl-project/sglang/pull/58031) / [#58404](https://github.com/sgl-project/sglang/pull/58404) | @feih-nv / @Mengmj | deterministic：FlashInfer batch-invariant BF16 MoE / MXFP4 Marlin 小 batch 对齐恢复 |
| [#58266](https://github.com/sgl-project/sglang/pull/58266) / [#59307](https://github.com/sgl-project/sglang/pull/59307) | @MatsueYu / @McZyWu | [NPU] MegaMoE ascendc fast prep / eager FIA decode 用压缩滑窗 mask |
| [#56782](https://github.com/sgl-project/sglang/pull/56782) | @Kh4L | qsa：Qwen3.8 SM121 稀疏 decode 支到 TP4/TP8 并过 KDA 契约 |
| [#58898](https://github.com/sgl-project/sglang/pull/58898) | @shyeh25 | model/ergo：支持 ModelOpt NVFP4 routed experts |
| [#59459](https://github.com/sgl-project/sglang/pull/59459) / [#47561](https://github.com/sgl-project/sglang/pull/47561) | @wookjeHan | muse-spark：prefill 融合 QK-norm/RoPE/KV store / routing metadata 移到 router stream |
| [#58530](https://github.com/sgl-project/sglang/pull/58530) / [#59485](https://github.com/sgl-project/sglang/pull/59485) | @dataproblems / @janeyx99 | reduce_scatter 与 PP P2P 传连续张量 / SM90 跳过零字节 CUTLASS workspace |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#60401](https://github.com/sgl-project/sglang/pull/60401) scheduler：Liftoff prefill 调度策略**　`@SHEReunice`

**🆕 [#60453](https://github.com/sgl-project/sglang/pull/60453) speculative：sampled EAGLE draft trees 新增 DICE**　`@guanning03`

**🚧 [#60663](https://github.com/sgl-project/sglang/pull/60663) dp：KV 代价 Best-Fit DP attention 负载均衡器**　`@wookjeHan`

**🆕 [#60501](https://github.com/sgl-project/sglang/pull/60501) / [#60502](https://github.com/sgl-project/sglang/pull/60502) / [#60503](https://github.com/sgl-project/sglang/pull/60503) mistral_large_5 三连（@JustinTong0323）**：Nemotron Shortcut 上 Sparse MQA + MX experts + 融合内核 bringup / 文本 prefill BCG 与 Sparse MQA draft-extend CUDA graphs / HiCache L2/L3 + Direct Linker + PD 分离

**🆕 [#60388](https://github.com/sgl-project/sglang/pull/60388) / [#60387](https://github.com/sgl-project/sglang/pull/60387) / [#60385](https://github.com/sgl-project/sglang/pull/60385) / [#60384](https://github.com/sgl-project/sglang/pull/60384) sglang-processor 管线 4 连（@dengyx21）**：sgl-router 聊天渲染与分词切换到共享 processor 管线 / 暴露 router host 契约 / 便携 Rust tool schema 正则校验器 / 删除 dynamo-renderer 旧 workaround 解锁 22 个 parity 用例

#### mem_cache / HiCache / 调度

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60652](https://github.com/sgl-project/sglang/pull/60652) / [#60653](https://github.com/sgl-project/sglang/pull/60653) | @metamergebot | SWA 内部 resume 点跨 chunk 与乐观 prefill 保留 / L3 备份期间保持 device-only（L1） |
| 🆕 [#60490](https://github.com/sgl-project/sglang/pull/60490) | @zihao-kernels | 部分 radix 命中时未触及 KV 后缀保持 cold |
| 🆕 [#60551](https://github.com/sgl-project/sglang/pull/60551) / [#60505](https://github.com/sgl-project/sglang/pull/60505) / [#60634](https://github.com/sgl-project/sglang/pull/60634) | @kvnloo / @thanhht2 / @THUzxj | radix 按 offset 行走+全节点 fast-path / 存储自管 host pool 外部分配器钩子 / 预取终止后释放未读尾部 |
| 🚧 [#60426](https://github.com/sgl-project/sglang/pull/60426) | @lizhongliang1031 | mem_cache：INT8 Mamba checkpoint pool 支持 HiCache L2/L3 |
| 🆕 [#60414](https://github.com/sgl-project/sglang/pull/60414) / [#60410](https://github.com/sgl-project/sglang/pull/60410) / [#60600](https://github.com/sgl-project/sglang/pull/60600) | @Kh4L / @Viror-Huang / @KeBbboy | 截断完成长度时预留 draft 槽位 / retract 前结算延迟 chunked abort / 终止最后一个 decode 请求前排空在途 HiCache 备份 |
| 🆕 [#60496](https://github.com/sgl-project/sglang/pull/60496) | @Tracy625 | 多 rank DSpark 下 grammar 请求 opt-in 隔离 |
| 🆕 [#60651](https://github.com/sgl-project/sglang/pull/60651) / [#60650](https://github.com/sgl-project/sglang/pull/60650) | @WyattJia | PD 分离：自适应多源 KV 传输选择 / decode 缺失 KV 页拆不相交 range |

#### attention / kernel / MoE

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#60495](https://github.com/sgl-project/sglang/pull/60495) / [#60460](https://github.com/sgl-project/sglang/pull/60460) / [#60478](https://github.com/sgl-project/sglang/pull/60478) | @zihao-kernels / @hello-peter-tang / @njh1205 | Triton extend sink 归一化稳定 / split-K decode 尊重 LSE head stride / draft-extend pad/unpad 缓冲尺寸与连续性防护 |
| 🆕 [#60360](https://github.com/sgl-project/sglang/pull/60360) / [#60506](https://github.com/sgl-project/sglang/pull/60506) | @cognaiger9 / @hexronuspi | 跳过未用的 FlashInfer decode host indptr 并复用缓冲 / 小 KV 行 sub-warp 拷贝 |
| 🆕 [#60498](https://github.com/sgl-project/sglang/pull/60498) | @zihao-kernels | DCP：extend collectives 保留空 Triton prefix shards |
| 🆕 [#60640](https://github.com/sgl-project/sglang/pull/60640) / [#60632](https://github.com/sgl-project/sglang/pull/60632) / [#60637](https://github.com/sgl-project/sglang/pull/60637) | @lizhongliang1031 | B300 SXM6 AC block-FP8 Triton 3.9.0 MoE / GEMM 调优配置 / SM103 直连 decode MoE LoRA 快路径 |
| 🆕 [#60510](https://github.com/sgl-project/sglang/pull/60510) / [#60445](https://github.com/sgl-project/sglang/pull/60445) / [#60590](https://github.com/sgl-project/sglang/pull/60590) | 在线 W4A16 Marlin decode 量化 / marlin thread_n=64 小-N 大-batch / per_token_quant_fp8 单遍寄存器分层 |
| 🆕 [#60536](https://github.com/sgl-project/sglang/pull/60536) / [#60530](https://github.com/sgl-project/sglang/pull/60530) / [#60492](https://github.com/sgl-project/sglang/pull/60492) | @hello-peter-tang / @zihao-kernels | FP8 gather 缓冲跨 hidden 宽度复用 / 裁词表前 gather 补齐 TP 分片 / PP send-allgather 只分配本地 TP shard |
| 🆕 [#60494](https://github.com/sgl-project/sglang/pull/60494) | @zihao-kernels | eplb：优先存活 expert 副本再回退重载 |
| 🚧 [#60664](https://github.com/sgl-project/sglang/pull/60664) / 🆕 [#60497](https://github.com/sgl-project/sglang/pull/60497) / 🆕 [#60413](https://github.com/sgl-project/sglang/pull/60413) | @wookjeHan / @Adex1927 / @Kh4L | MHA DFlash draft KV ring 支持 DP attention / adaptive spec 解码支持 attention-DP / CUDA EAGLE 与 EAGLE3 链允许 min_p |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#60639](https://github.com/sgl-project/sglang/pull/60639) / [#60367](https://github.com/sgl-project/sglang/pull/60367) / [#60358](https://github.com/sgl-project/sglang/pull/60358) / [#60359](https://github.com/sgl-project/sglang/pull/60359) / [#60355](https://github.com/sgl-project/sglang/pull/60355) | AMD gfx942 BF16@decode-M 5 连 @kevinwang-gfx9 | GLM-5.3-Flash 小 batch MoE 1.14–2.83× / GLM KDA o_proj 1.28–1.79× / KDA 输入投影 1.18–1.61× / Llama-3.1-8B o_proj 1.27–1.61× / Qwen3-30B-A3B o_proj 1.30–1.92×（均 opt-in，误差不大于默认） |
| [#60591](https://github.com/sgl-project/sglang/pull/60591) / [#60624](https://github.com/sgl-project/sglang/pull/60624) / [#60625](https://github.com/sgl-project/sglang/pull/60625) / [#60622](https://github.com/sgl-project/sglang/pull/60622) / [#60621](https://github.com/sgl-project/sglang/pull/60621) | nemotron_shortcut | Hopper 支持 + GDP verify 融合 4 连（dense q/k/v 直写、glue Triton 化、decay 输入钳位、soft-clamped relu2 单 launch） |
| [#60619](https://github.com/sgl-project/sglang/pull/60619) / [#60424](https://github.com/sgl-project/sglang/pull/60424) | LFM3 | DFlash2 投机解码支持 / ROCm Triton gated short-conv 内核 |
| [#60438](https://github.com/sgl-project/sglang/pull/60438) | Intel | GLM-5.3-Flash [6/N]：任意 num_experts + CPU MoE top-k 内核优化 |
| [#60550](https://github.com/sgl-project/sglang/pull/60550) / [#60539](https://github.com/sgl-project/sglang/pull/60539) | MLU / XPU | MLU INT8 KV cache / XPU compressed-tensors W4A16 MoE 走 sgl-kernel grouped GEMM |
| [#60555](https://github.com/sgl-project/sglang/pull/60555) / [#60645](https://github.com/sgl-project/sglang/pull/60645) / [#60644](https://github.com/sgl-project/sglang/pull/60644) | 模型 | MiniCPM-V-4.7 上 Ascend NPU / Ernie4.5 原生模型修复 / qwen3_next 加载 Transformers 5 存档 |
| [#60500](https://github.com/sgl-project/sglang/pull/60500) / [#60554](https://github.com/sgl-project/sglang/pull/60554) / [#60633](https://github.com/sgl-project/sglang/pull/60633) | diffusion | MAGI-2 Cache-DiT / ABot-World Iris 实时交互生成 / 离散主机权重落盘 |
| [#60525](https://github.com/sgl-project/sglang/pull/60525) / [#60351](https://github.com/sgl-project/sglang/pull/60351) / [#60479](https://github.com/sgl-project/sglang/pull/60479) | multimodal | GLM-5.3 图像策略进 token-space processor / 逐图预处理缓存 single-flight / Qwen3-VL ViT 按时间块分片 |
| [#60370](https://github.com/sgl-project/sglang/pull/60370) / [#60369](https://github.com/sgl-project/sglang/pull/60369) | observability | /v1/loads 展示等待请求年龄 / 汇报每 worker detokenizer 分发负载 |
| [#60560](https://github.com/sgl-project/sglang/pull/60560) / [#56382](https://github.com/sgl-project/sglang/pull/56382) | mamba | SSD state reshape tensor views 当日合入当日回退（@BBuf） |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（8）

**[#25751](https://github.com/vllm-project/vllm-ascend/pull/25751) [Breakable ACLGraph 2/N] DeepSeek V4 / V4.1 迁离 torch.compile**　`✅`　`@shuomaster`

删除 import 时强设 `VLLM_USE_BREAKABLE_CUDAGRAPH=0` 的 Ascend 默认值——环境未设时上游 vLLM 可为合格架构（含 DSv4/V4.1）选择 Breakable ACLGraph，完成 Ascend 模型级 torch.compile 的迁移铺垫。

**[#27513](https://github.com/vllm-project/vllm-ascend/pull/27513) DeepSeek-V4.1：mixed eager prefill+decode 批用 MQA（main 分支）**　`✅`　`@rikakuhi`

昨日合入的 v0.35.0rc 版 #27325 今日移植 main：混入单条 decode 行即整批走 QLI/QSLI 触发单 rank 首用编译的问题修复，合格 eager 批保留在 MQA + DeepSelect 路径。

**[#27519](https://github.com/vllm-project/vllm-ascend/pull/27519) Kimi：GQA/MLA DSpark 辅助捕获对齐 vLLM（main 分支）**　`✅`　`@Dawn952`

#27446（v0.34.0）的 main 版：辅助流选择此前被 draft 架构硬编码覆盖，忽略 `VLLM_KIMI_K3_AUX_ATTN_RES_STREAM`，可能在最后一个 pipeline stage 改变所选流。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26975](https://github.com/vllm-project/vllm-ascend/pull/26975) | @GDzhu01 | MRV2：DSpark MoE drafting 保持 lockstep，KV consumer 侧免每步 DP all-reduce |
| [#27792](https://github.com/vllm-project/vllm-ascend/pull/27792) / [#27785](https://github.com/vllm-project/vllm-ascend/pull/27785) | @pgzddxx | DSv4.1-Flash A3 W4A8 PD/Memcache recipe：统一 HCCL_EXEC_TIMEOUT=3600 / 对齐 v0.34.0rc |
| [#27413](https://github.com/vllm-project/vllm-ascend/pull/27413) / [#27407](https://github.com/vllm-project/vllm-ascend/pull/27407) | @doubinfx | DSv4-Pro headless worker 解释 / DSpark eager 模式与 FULL_DECODE_ONLY 共存解释 |

### A2 · DeepSeek 相关 · 新提出（14）

**🚧 [#27583](https://github.com/vllm-project/vllm-ascend/pull/27583) DeepSeek V4.1 block-outermost KV cache 扩展到 A3 与 A5**　`@Angazenn`（昨日为 A3-only 版 #27517）

**🚧 [#27802](https://github.com/vllm-project/vllm-ascend/pull/27802) [950] producer DCP + SWA bounded replay 与 PP 组合**　`@real-CLiang`

**🆕 [#27646](https://github.com/vllm-project/vllm-ascend/pull/27646) Breakable ACLGraph 削减 DSv4 峰值激活内存**　`@faceItCalmly`（配套今日合入的 #25751）

**🆕 [#27642](https://github.com/vllm-project/vllm-ascend/pull/27642) / [#27773](https://github.com/vllm-project/vllm-ascend/pull/27773) DeepSeek V2 pipeline 传输在 vLLM 0.35 上恢复完整 token 行（main + v0.35.0rc backport）**　`@zhao-stack`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27817](https://github.com/vllm-project/vllm-ascend/pull/27817) | @yinxiaoyun-tech | DSv4 RoPE 表初始化内存削减 |
| 🚧 [#27815](https://github.com/vllm-project/vllm-ascend/pull/27815) | @YujianGuo | A2 上融合 native C2 batch lengths |
| 🆕 [#27687](https://github.com/vllm-project/vllm-ascend/pull/27687) / [#27623](https://github.com/vllm-project/vllm-ascend/pull/27623) | @lcg1215 | DSv4.1 PCP attention context 重复构造消除 / A2 decode replay 批处理 native cache slot mappings |
| 🆕 [#27795](https://github.com/vllm-project/vllm-ascend/pull/27795) | @tangdafu | replay 边界仅传给 SWA metadata builder |
| 🆕 [#27744](https://github.com/vllm-project/vllm-ascend/pull/27744) | @sunny-rain-63 | Qwen3.5 target + DSpark draft 改用 FA3，修 Mooncake PD 启动 |
| 🚧 [#27614](https://github.com/vllm-project/vllm-ascend/pull/27614) | @xbwcj | GLM-5.3-Flash：attention 后裁剪未用 MTP 行 |
| 🆕 [#27714](https://github.com/vllm-project/vllm-ascend/pull/27714) / [#27603](https://github.com/vllm-project/vllm-ascend/pull/27603) | @yeyida | DSpark 示例修正无效 indexer dtype / DSv4-Flash 文档补 NPU 占用检查 |

### B1 · 公共模块 · 已合入（精选）

**[#22520](https://github.com/vllm-project/vllm-ascend/pull/22520) XPress 投机解码 Ascend 端支持**　`✅`　`@shenyunyang`（与 sglang #46539 同日合入）

**[#27298](https://github.com/vllm-project/vllm-ascend/pull/27298) A6（ascend960）build 脚手架 + 自定义算子配置 + HardwareProfile 门控**　`✅`　`@wangyao-i`（昨日 🆕 今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#27620](https://github.com/vllm-project/vllm-ascend/pull/27620) / [#27757](https://github.com/vllm-project/vllm-ascend/pull/27757) | @RainyStone | SparseFlashMLA parameter sinks 以普通张量传入（main + v0.35.0rc） |
| [#26209](https://github.com/vllm-project/vllm-ascend/pull/26209) / [#27618](https://github.com/vllm-project/vllm-ascend/pull/27618) / [#27617](https://github.com/vllm-project/vllm-ascend/pull/27617) | @freyfwt | EPLB：950 上自动推导 HIXL 链路优先级修跨设备连接超时（main/v0.35.0rc/v0.34.0 三版本齐发） |
| [#27462](https://github.com/vllm-project/vllm-ascend/pull/27462) ✅ | @bzncu | shared W4A4 MXFP4 MoE 路径 W2 启用 NZ（昨日 🆕） |
| [#27572](https://github.com/vllm-project/vllm-ascend/pull/27572) ✅ | @XuMinhan | MiniMax M3 ragged prefill 跨层复用 C8 GBSA schedule（昨日 🆕） |
| [#27361](https://github.com/vllm-project/vllm-ascend/pull/27361) | @li1how | PCP：图捕获保留 upstream PCP input buffers |
| [#27525](https://github.com/vllm-project/vllm-ascend/pull/27525) / [#23674](https://github.com/vllm-project/vllm-ascend/pull/23674) / [#26647](https://github.com/vllm-project/vllm-ascend/pull/26647) | @Sunny66888 / @recky-c / @tangdafu | MRV2：Mamba KV 对齐与分配复用 / get_kv_cache_spec 对齐 upstream / DiffusionGemma 分发移出 model runner |
| [#26788](https://github.com/vllm-project/vllm-ascend/pull/26788) | @Angazenn | KVCacheGroup [1C]：310P / HiSparse / KV transfer leaf readers 迁移 |
| [#26419](https://github.com/vllm-project/vllm-ascend/pull/26419) / [#26253](https://github.com/vllm-project/vllm-ascend/pull/26253) | @floatlibai / @Annarine | Sleep Mode 复用 upstream sleep allocator hooks / EP LoRA 仅 FULL 图执行时回退 AllGather |
| [#25583](https://github.com/vllm-project/vllm-ascend/pull/25583) / [#27175](https://github.com/vllm-project/vllm-ascend/pull/27175) | @frankie-ys | CANN MegaMoe 活跃时保持 SP GEMM+ReduceScatter 融合关闭（main + v0.35.0rc） |
| [#27762](https://github.com/vllm-project/vllm-ascend/pull/27762) / [#27696](https://github.com/vllm-project/vllm-ascend/pull/27696) | @Esir98 / @LifeOfCoffee | HiSparse backports：recycled blocks tuple-aware Triton launch（v0.35.0rc）/ MemFabric pool 申请 host 共享内存（v0.34.0） |
| [#27543](https://github.com/vllm-project/vllm-ascend/pull/27543) / [#27788](https://github.com/vllm-project/vllm-ascend/pull/27788) | @tangdafu / @Notics-L | mindie-motor-coord / memfabric-hybrid / memcache-hybrid 升级 / CANN 基础镜像 9.3.0_20261222201300 |
| [#21698](https://github.com/vllm-project/vllm-ascend/pull/21698) | @yangsonglin13 | YuanRong KV pool 传输绑定 worker NPU 设备 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#27722](https://github.com/vllm-project/vllm-ascend/pull/27722) [A5] FlashMLA 支持 PCP（device-side tiling）**　`@FengkunYang1999`

**🚧 [#27639](https://github.com/vllm-project/vllm-ascend/pull/27639) [950] NDS 原生 KV Cache Direct Storage**　`@HF-001`

**🆕 [#27748](https://github.com/vllm-project/vllm-ascend/pull/27748) / [#27750](https://github.com/vllm-project/vllm-ascend/pull/27750) KV-cache HBM UCE 恢复后支持请求重算（main + v0.34.0）**　`@WZN-JJB`

**🆕 [#27719](https://github.com/vllm-project/vllm-ascend/pull/27719) MooncakePullConnector 支持 kv_role=kv_both**　`@pbhfcycssjlmm`

**🚧 [#27608](https://github.com/vllm-project/vllm-ascend/pull/27608) Qwen4 DMTP 投机解码 Ascend 支持**　`@HF-001`

#### KVCacheGroup 迁移 / KV Pool / KV Transfer

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27781](https://github.com/vllm-project/vllm-ascend/pull/27781) / [#27710](https://github.com/vllm-project/vllm-ascend/pull/27710) / [#27709](https://github.com/vllm-project/vllm-ascend/pull/27709) / [#27647](https://github.com/vllm-project/vllm-ascend/pull/27647) | @Angazenn | KVCacheGroup 迁移 4 连：Kimi K3/K3.1 cache planners [8] / AscendStore 共享 pool 布局与传输 [3C] / 核心配置与调度 [3B] / leaf helpers [3A] |
| 🆕 [#27806](https://github.com/vllm-project/vllm-ascend/pull/27806) / [#27786](https://github.com/vllm-project/vllm-ascend/pull/27786) / [#27749](https://github.com/vllm-project/vllm-ascend/pull/27749) / [#27740](https://github.com/vllm-project/vllm-ascend/pull/27740) | KV Pool | AscendStore attention 预取门控统一 / layerwise pre-PUT 失败 fail-closed / 拒绝不可整除 TP 布局传输 / 外部命中时刷新被跳过本地前缀块的 LRU |
| 🆕 [#27652](https://github.com/vllm-project/vllm-ascend/pull/27652) / [#27605](https://github.com/vllm-project/vllm-ascend/pull/27605) / [#27633](https://github.com/vllm-project/vllm-ascend/pull/27633) / [#27632](https://github.com/vllm-project/vllm-ascend/pull/27632) | KV Pool | Mooncake store buffer 注册失败部分回滚 / 仅当 saves 可释放 block 才延迟抢占 / packed QSA indexer block stride 修复 / PP layerwise KV offload 复用与空组修复 |
| 🚧 [#27686](https://github.com/vllm-project/vllm-ascend/pull/27686) / [#27672](https://github.com/vllm-project/vllm-ascend/pull/27672) | @hechengkai | shared MemCache DCP shards 免 2 MiB padding 打包 |
| 🚧 [#27598](https://github.com/vllm-project/vllm-ascend/pull/27598) / 🆕 [#27606](https://github.com/vllm-project/vllm-ascend/pull/27606) | KV Transfer | Mooncake V2 Push/Pull 注册 KV transforms / 原生 KV cache group 策略 |

#### EPLB / Spec / HiSparse / Qwen / 内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#27778](https://github.com/vllm-project/vllm-ascend/pull/27778) / [#27641](https://github.com/vllm-project/vllm-ascend/pull/27641) | @bupt-lxc | EPLB：同步 HCCL 重排跨步限速 / 同步 HCCL communicator + fail-fast HIXL 连接 |
| 🆕 [#27777](https://github.com/vllm-project/vllm-ascend/pull/27777) / [#27597](https://github.com/vllm-project/vllm-ascend/pull/27597) | @bupt-lxc / @JRHan729 | Ascend 拒绝采样内核屏蔽窄 draft logits / DSpark 免 placeholder 词表分配（昨日 #27389 的重提版） |
| 🚧 [#27577](https://github.com/vllm-project/vllm-ascend/pull/27577) / [#27770](https://github.com/vllm-project/vllm-ascend/pull/27770) / [#27738](https://github.com/vllm-project/vllm-ascend/pull/27738) | HiSparse | 双节点 DP + 节点内 TP/PCP（AscendStore）/ Qwen3.8-Flash-Next A5 原生 C8 host offload + TopK replay / resolver workspace 对齐 |
| 🆕 [#27706](https://github.com/vllm-project/vllm-ascend/pull/27706) / [#27700](https://github.com/vllm-project/vllm-ascend/pull/27700) / [#27713](https://github.com/vllm-project/vllm-ascend/pull/27713) | Qwen | Qwen4Exp PLE n-gram gather 移出 AICPU Index / 用 upstream Triton QSA metadata builder / fused infer attention 免重复 KV 拷贝 |
| 🆕 [#27724](https://github.com/vllm-project/vllm-ascend/pull/27724) / [#27730](https://github.com/vllm-project/vllm-ascend/pull/27730) | MoE | W8A8 DequantSwigluQuant 按行均衡 + 复用 MC2 counts / 放宽 W4A8 bf16 shared-expert 一致性检查 |
| 🆕 [#27735](https://github.com/vllm-project/vllm-ascend/pull/27735) / [#27794](https://github.com/vllm-project/vllm-ascend/pull/27794) | attention | Qwen3 950DT 可选 CANN FlashAttn backend / Step1 平方根 ALiBi |
| 🆕 [#27822](https://github.com/vllm-project/vllm-ascend/pull/27822) / [#27821](https://github.com/vllm-project/vllm-ascend/pull/27821) | @qhy991 | AscendC：FD copy-out 判断反转、InitOutputSingleCore 下溢、ProcessBalance 溢出三修 / Triton KDA p_gk 掩码 + int64 指针偏移 |
| 🆕 [#27790](https://github.com/vllm-project/vllm-ascend/pull/27790) / [#27754](https://github.com/vllm-project/vllm-ascend/pull/27754) / [#27761](https://github.com/vllm-project/vllm-ascend/pull/27761) / [#27676](https://github.com/vllm-project/vllm-ascend/pull/27676) | MRV2 | spec attention builder 间保留 draft prefill flags / AscendInputBatch.make_dummy 支持上游 InputBuffers / 单张量 KV binding 分发到非 AttentionLayerBase 钩子 / Triton 选中 token ranks 剔除词表 padding |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#27644](https://github.com/vllm-project/vllm-ascend/pull/27644) | 新模型 | dense Qwen4-27B 上 Ascend |
| [#26301](https://github.com/vllm-project/vllm-ascend/pull/26301) ✅ | 新模型 | Inkling 2 Mini Ascend 初始支持 |
| [#27634](https://github.com/vllm-project/vllm-ascend/pull/27634) / [#27628](https://github.com/vllm-project/vllm-ascend/pull/27628) | MoE | 动态 token 延迟、状态恢复与 MoE decode 重批（同题双 PR） |
| [#27147](https://github.com/vllm-project/vllm-ascend/pull/27147) / [#27145](https://github.com/vllm-project/vllm-ascend/pull/27145) ✅ | GLM-5.3-Flash | 动态视频帧上限生效 / processor 配置从 Hub cache 解析 |
| [#26472](https://github.com/vllm-project/vllm-ascend/pull/26472) ✅ | Qwen4Exp | PCP prefill 期交换 PLE 卷积边界 |
| [#27587](https://github.com/vllm-project/vllm-ascend/pull/27587) 🚧 | A6 | Qwen3.5-397B 与 GLM5.3 经 HardwareProfile 上 Ascend 960 |
| [#27702](https://github.com/vllm-project/vllm-ascend/pull/27702) / [#27745](https://github.com/vllm-project/vllm-ascend/pull/27745) | 构建/日志 | NPU-only 构建允许 torch 2.10..<2.12 / 尊重 VLLM_LOGGING_LEVEL 并加固文件/控制台配置 |
| [#27627](https://github.com/vllm-project/vllm-ascend/pull/27627) / [#26351](https://github.com/vllm-project/vllm-ascend/pull/26351) | 发布 | v0.35.0rc1 发布准备 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
