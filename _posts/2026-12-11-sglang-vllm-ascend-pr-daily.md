---
title: "sglang & vllm-ascend PR 日报 2026-12-11"
date: 2026-12-11 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-10 08:00 → 2026-12-11 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 251 | 111 | 42 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 136 | 84 | 23 |

- **sglang 侧**：调度准入大重构合入（SchedulePolicy 拆分为 per-policy rankers + SchedulePlanner）+ **Torch 2.15 / CUDA 13.4 基线升级**；DSA 索引器连发 4 条合入（HALOps 阈值按 B300 重调、FlashIndexer 构造期建 gate）；AMD gfx950 稀疏 MLA 64-bit 偏移落地——8×MI350X 实测 64k prefill 内核 810→370ms；🚧 DSv4-Flash 冲击 RDNA 消费级 GPU。
- **vllm-ascend 侧**：**DSv4.1 on 950 路线图（#24571）集中兑现，一天合入 5 条**——MegaMoE+MegaGate 集成、cross-DP HBM Engram、C1/C2 decode index 打分、BF16 LMHead 优化、MegaMHC 扩展到 36-Cube；🆕 DeepGEMM FP8 linear kernel 开放 opt-in；Mooncake layerwise pooling 支持堆叠 PCP+DCP（MLA/SFA）。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（17）

**[#56547](https://github.com/sgl-project/sglang/pull/56547) [AMD] dsa：gfx950 稀疏 MLA KV 行改 64-bit 偏移**　`✅`　`@kevin-mii`

8×MI350X A/B（Kimi-K3.1-Pro TP8 + DFlash）：原先 31-bit 回退走 Triton（64k prefill 810ms），现 `sparse_mla_prefill_kernel` 370ms，TTFT 3.76–3.88s → 3.25s+。

**[#55257](https://github.com/sgl-project/sglang/pull/55257) [NPU] engram：DeepSeek-V4.1 INT8 表支持 host 卸载**　`✅`　`@xiedeyantu`

ModelSlim checkpoint 的 Engram embedding（INT8 + per-group E8M0 scale）可让每个 TP rank 把分片放 host 内存、由 A2/A3 NPU 直接按行读取：`--engram-config '{"placement":"cpu"}'`。

#### DSA 索引器 / HALOps 系列（@hnyls2002 四连）

| PR | 要点 |
| --- | --- |
| [#57106](https://github.com/sgl-project/sglang/pull/57106) | dsa：HALOps prefill top-k 阈值按 B300 实测重调（8 头场景仅单请求批走 HALOps） |
| [#57104](https://github.com/sgl-project/sglang/pull/57104) | dsa：HALOps prefill top-k 工作量估计改为按本 rank ShardQ 行区间 |
| [#57103](https://github.com/sgl-project/sglang/pull/57103) | dsa：FlashIndexer 头选择 gate 移到 Indexer 构造期，HALOps 只预热一次（ERNIE 5.5 / DSv2 MLA 接线） |
| [#57101](https://github.com/sgl-project/sglang/pull/57101) | [AMD] dsa：ROCm fused-fp8 prefill graph 分支补传 hidden states（修 capture TypeError） |

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56537](https://github.com/sgl-project/sglang/pull/56537) | @kevin-mii | [AMD] dsa：gfx950 DCP top-k 的 localize-compact 折叠进 global select（寄存器/LDS 内完成） |
| [#53424](https://github.com/sgl-project/sglang/pull/53424) | @yuychang | [AMD] dsa：`--enable-dsa-fp4-indexer` 在 DCP1 放行（MXFP4 index-K，+7.6% 目标 KV 容量） |
| [#53474](https://github.com/sgl-project/sglang/pull/53474) | @zhang-peiqi | [NPU] dsv4.1：A3 融合 clipped INT8 MoE activation |
| [#56745](https://github.com/sgl-project/sglang/pull/56745) | @akao-amd | [AMD] dsv4：breakable prefill-graph metadata 行跨 captured buckets 共享（昨日新提今日合入） |
| [#52593](https://github.com/sgl-project/sglang/pull/52593) | @JustinTong0323 | models：Ling-3.2 VLM 原生支持（内置 MTP 层走 NEXTN 投机解码 + DSpark） |
| [#52590](https://github.com/sgl-project/sglang/pull/52590) | @G2uge | ernie55：FlashIndexer head selection + HALOps prefill indexer top-k |
| [#31604](https://github.com/sgl-project/sglang/pull/31604) | @rbrugaro-amd | [AMD] deepseek：`SGLANG_USE_MLA_ABSORB_BF16` 保留 DSv3/R1 quark checkpoint 的 MLA-absorb 权重为 BF16（不再强制压 MXFP4） |
| [#55025](https://github.com/sgl-project/sglang/pull/55025) | @weireweire | lm_head：NVLink subgroup vocab-parallel LM head（标签 deepseek） |
| [#54661](https://github.com/sgl-project/sglang/pull/54661) | @wuxinyue-selene | [Doc][Ascend] DSv4.1 Mooncake PD 教程更新并补 HiCache 设置 |
| [#56967](https://github.com/sgl-project/sglang/pull/56967) | @1am9trash | [Doc][AMD] DSv4.1-Flash MI355X AgentX 配方对齐 InferenceX（TP2/TP4/DP2/DEP2 档位） |
| [#56955](https://github.com/sgl-project/sglang/pull/56955) | @YZY00Raiser | [Test][NPU] dsv4-pro 只保留精度用例，移除已禁用的 off-CP/off-DSpark 变体 |

### A2 · DeepSeek 相关 · 新提出（25）

**🚧 [#57028](https://github.com/sgl-project/sglang/pull/57028) [AMD] DeepSeek-V4-Flash 上 RDNA（消费级 GPU）**　`🚧`　`@nemanjaudovic`

**🆕 [#56992](https://github.com/sgl-project/sglang/pull/56992) Step5：多层 MTP 投机解码**　`🆕`　`@yhyang201`

**🚧 [#57062](https://github.com/sgl-project/sglang/pull/57062) kvcache：FP8 MLA KV 分块量化 + scatter 融合进单个 Triton kernel**　`🚧`　`@Ronnie-Rui`

#### DSA / MLA 内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#57013](https://github.com/sgl-project/sglang/pull/57013) | @akao-amd | [AMD] dsa：TileLang decode 的 Q 在超出 shared memory 限额时驻留寄存器 |
| 🚧 [#57019](https://github.com/sgl-project/sglang/pull/57019) | @mqhc2020 | [AMD] DCP：push-combine reduce 上 ROCm MLA decode 路径 |
| 🚧 [#57036](https://github.com/sgl-project/sglang/pull/57036) | @liuyuhanalex | [NPU] attention：DSA DCP all-to-all 的 LSE combine 用 Triton 融合 |
| [#56948](https://github.com/sgl-project/sglang/pull/56948) | @cognaiger9 | [NVIDIA] dsv4：norm+RoPE kernel 直接输出 fp8 q |
| [#56995](https://github.com/sgl-project/sglang/pull/56995) | @yzk1989 | deepgemm：contiguous MoE 复用 dense SwiGLU-FP8 融合 |

#### DSA 存储 / 调度 / 修复

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56882](https://github.com/sgl-project/sglang/pull/56882) | @BytesLiang | [NPU] dsv4.1：A5 上融合 index cache 页 |
| [#57049](https://github.com/sgl-project/sglang/pull/57049) | @xiedeyantu | [NPU] disaggregation：DeepSeek-V4.1 启用 decode radix cache |
| [#56932](https://github.com/sgl-project/sglang/pull/56932) | @nvcnvn | hicache：DSv4 host 页补齐到整 O_DIRECT 块 |
| [#57041](https://github.com/sgl-project/sglang/pull/57041) | @Frank-whw | PP：跨 PP stage 保留 rank-local 的 DSA top-k 张量 |
| 🚧 [#57067](https://github.com/sgl-project/sglang/pull/57067) | @Ronnie-Rui | models：DeepseekV4ModelNextN 注入 mm_input_embeds 并重映射多模态哨兵 |
| [#56982](https://github.com/sgl-project/sglang/pull/56982) | @xuebwang | DeepSeek-V4：修复 attn-DP + dp-lm-head 下 int8 DSpark markov walk 崩溃 |
| [#56899](https://github.com/sgl-project/sglang/pull/56899) | @weireweire | deepseek-v4：compressor_ops plugin 绑定低压缩率 |
| [#56896](https://github.com/sgl-project/sglang/pull/56896) | @zianglih | dsa：Kimi-K3.1 的 top-k backend 与 tie-break 设置接线 |
| [#56871](https://github.com/sgl-project/sglang/pull/56871) | @1fanwang | deepseek_vl2：短独立图 image embeddings 修复 |
| 🚧 [#56976](https://github.com/sgl-project/sglang/pull/56976) / 🚧 [#56975](https://github.com/sgl-project/sglang/pull/56975) / 🚧 [#57081](https://github.com/sgl-project/sglang/pull/57081) | @amd-pedghazi | [AMD] dsv4(.1)：HIP prefill tail lengths / slot bounds 进 pinned memory；prefill metadata kernel 不再按新 batch size 重编译（改首次调用编译批变体） |
| [#56969](https://github.com/sgl-project/sglang/pull/56969) | @EdwardXuy | [Test][NPU] 恢复 DSV4 breakable prefill graph（昨日临时禁用），16P 精度任务迁 800i pool |
| 🚧 [#57117](https://github.com/sgl-project/sglang/pull/57117) | @xiuhu17 | engram：DSv4.1 peer shards 用 dummy 权重初始化（sglang-miles） |
| [#57118](https://github.com/sgl-project/sglang/pull/57118) / [#56867](https://github.com/sgl-project/sglang/pull/56867) | @xiuhu17 / @fantasist | engram：`--enable-memory-saver` 下禁用 peer_read lookup（两人同题，注意收敛） |
| [#56993](https://github.com/sgl-project/sglang/pull/56993) | @donghyq | engram：CUDA host 表内存按 64 MiB 块注册 |

### B1 · 公共模块 · 已合入（精选）

#### 调度 / 基线

**[#51667](https://github.com/sgl-project/sglang/pull/51667) scheduler：SchedulePolicy 拆分为 per-policy rankers + SchedulePlanner**　`✅`　`@hnyls2002`

**[#51372](https://github.com/sgl-project/sglang/pull/51372) 依赖基线升级：Torch 2.15 + CUDA 13.4**　`✅`　`@em-dreyer`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56979](https://github.com/sgl-project/sglang/pull/56979) / [#56937](https://github.com/sgl-project/sglang/pull/56937) / [#56849](https://github.com/sgl-project/sglang/pull/56849) / [#49855](https://github.com/sgl-project/sglang/pull/49855) | @hnyls2002 | 调度准入系列：ignore_eos 单一准入路径（decode 投影替代总量检查）/ 拒绝 ignore_eos 上的第二个 chunked 请求 / 清理准入死代码 / Retract 统一走 RequestRetirer.retract |

#### PD 分离 / 通信

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#55730](https://github.com/sgl-project/sglang/pull/55730) | @livingshade | pd：NIXL 上说版本化控制面 wire format |
| [#55733](https://github.com/sgl-project/sglang/pull/55733) | @livingshade | pd：NIXL legacy 控制消息解析为 typed structs（重构） |
| [#56590](https://github.com/sgl-project/sglang/pull/56590) | @YAMY1234 | disagg：prefill PP stage 不均时 MHA KV 保持在各自层（昨日新提今日合入） |
| [#54413](https://github.com/sgl-project/sglang/pull/54413) | @YAMY1234 | [AMD] disagg：MORI 拒绝不匹配的 QSA pending-ring 布局 |
| [#56848](https://github.com/sgl-project/sglang/pull/56848) | @Fridge003 | spec/dflash：CP-TP 共享 PD prefill 上服务 MHA draft KV ring 并默认开启 |

#### KV 缓存 / 会话 / 权重

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56835](https://github.com/sgl-project/sglang/pull/56835) | @ziqifan617 | hicache：从 KVCR 对端拉取带提示的 SWA/Mamba state（昨日新提今日合入） |
| [#54622](https://github.com/sgl-project/sglang/pull/54622) | @hzh0425 | super_node_sharing 2/N：UnifiedCacheLinker peer-sharing hooks + 预取去重 |
| [#56853](https://github.com/sgl-project/sglang/pull/56853) | @ShangmingCai | weight_cache：同文件不同格式的 loads 互相匹配 |
| [#56332](https://github.com/sgl-project/sglang/pull/56332) | @ShangmingCai | checkpoint：KV cache 释放期间在调度器内 hold 请求 |
| [#56861](https://github.com/sgl-project/sglang/pull/56861) / [#56614](https://github.com/sgl-project/sglang/pull/56614) / [#56698](https://github.com/sgl-project/sglang/pull/56698) | @ch-wan | linear-attn：verify writer 行按 commit scratch source 选择（重构）/ 请求单元统一解析 / FlashInfer KDA 拒绝无法寻址的 state pool |

#### 投机解码 / Attention / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56601](https://github.com/sgl-project/sglang/pull/56601) | @kpham-sgl | trtllm_mla：decode/verify CUDA graph metadata 图内刷新（昨日新提今日合入，Blackwell） |
| [#56376](https://github.com/sgl-project/sglang/pull/56376) | @leejnau | flashinfer-autotune：per-rank managed v2 stores 跨节点（昨日新提今日合入） |
| [#54222](https://github.com/sgl-project/sglang/pull/54222) | @shuwang21 | layers：training-free looped transformer |
| [#53817](https://github.com/sgl-project/sglang/pull/53817) | @Monstertail | plugins：RSI opt-in forward 热重载（kernel-agent 评估用） |
| [#53968](https://github.com/sgl-project/sglang/pull/53968) | @Oasis-Git | kernel_plugins：K3.1 sparse-verify binding + topk_v2 PDL 入口触发 |
| [#55682](https://github.com/sgl-project/sglang/pull/55682) | @Qiaolin-Yu | paged-experts：支持 Qwen4 NEXTN draft |
| [#56901](https://github.com/sgl-project/sglang/pull/56901) | @metamergebot | load-report：/v1/loads 从 /generate 受理起计 unreceived 请求 |
| [#56385](https://github.com/sgl-project/sglang/pull/56385) | @xiedeyantu | [NPU] moe：W4A8/W8A8 experts 启用 fused GMM1 时强制要求 |

### B2 · 公共模块 · 新提出（精选）

#### 路由 / 服务端

**🆕 [#56952](https://github.com/sgl-project/sglang/pull/56952) router：adaptive TTFT-aware load_based 调度 + L3 遥测**　`🆕`　`@hzh0425`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56947](https://github.com/sgl-project/sglang/pull/56947) | @vicoooo26 | router：opt-in OpenTelemetry OTLP 追踪 |
| 🆕 [#57110](https://github.com/sgl-project/sglang/pull/57110) | @xinnywinne | rust-server：支持入站 HTTPS |
| [#56866](https://github.com/sgl-project/sglang/pull/56866) | @junguanghe | observability：/metrics 默认移出事件循环（昨日 draft #56147 落地） |
| 🆕 [#57032](https://github.com/sgl-project/sglang/pull/57032) | @dini-decagon | startup：--flashinfer-autotune-mode（tune/replay/off）+ ReplayCoverage |
| [#57095](https://github.com/sgl-project/sglang/pull/57095) | @ltan0136 | openai：拒绝服务端会静默丢弃的 chat completion 字段 |
| [#57044](https://github.com/sgl-project/sglang/pull/57044) | @emirsoyturk | json：请求/响应 JSON 弃用 orjson |
| [#56970](https://github.com/sgl-project/sglang/pull/56970) | @guodongliao | sgl-router：/v1/responses decode_reasoning_state 限界 zlib 解压 |

#### PP / 通信 / 编码器

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#57048](https://github.com/sgl-project/sglang/pull/57048) / 🆕 [#57047](https://github.com/sgl-project/sglang/pull/57047) | @garry569 | pp：PP stage 间代理张量走 NCCL one-sided RMA / pynccl 绑定 put_signal·signal·wait_signal |
| 🆕 [#57075](https://github.com/sgl-project/sglang/pull/57075) / 🆕 [#56894](https://github.com/sgl-project/sglang/pull/56894) | @luckyq | encoder：外部编码器经 mooncake/nixl 交接 / NIXL 传输 embeddings |
| [#57039](https://github.com/sgl-project/sglang/pull/57039) | @FridayyyyyShun | disagg/mooncake：CP 复制的 aux 传输去重 |
| 🚧 [#56884](https://github.com/sgl-project/sglang/pull/56884) | @deepankerk | scheduler：用小 bootstrap 拉起 ranks，避免逐 rank 启动停顿 |
| 🆕 [#57119](https://github.com/sgl-project/sglang/pull/57119) | @hnyls2002 | scheduler：未完成的 chunked prefill 暂停一轮，让其他请求先准入 |

#### KV 控制 / 内存池

**🆕 [#57065](https://github.com/sgl-project/sglang/pull/57065) kv-control：后端无关的 Engine KV cache 控制面**　`🆕`　`@zhhangBian`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#56997](https://github.com/sgl-project/sglang/pull/56997) | @xiaguan | mem_cache：跨 legacy/unified KV 与 state pool 的只读 PoolView |
| [#57031](https://github.com/sgl-project/sglang/pull/57031) | @ZeXi0308 | mem_cache：PD decode slot 从 free-list 尾部分配 |
| [#56987](https://github.com/sgl-project/sglang/pull/56987) | @YaoleWu | mem_cache：只回收 static paged decode 实际需要的页 |
| [#57012](https://github.com/sgl-project/sglang/pull/57012) | @chilltongx | mem_cache：decode window 需求计入 forward-cadenced 驱逐 |
| [#56864](https://github.com/sgl-project/sglang/pull/56864) | @ejhuang1 | disaggregation：SWA resume_units 传输跨度对齐 keep_insert_boundary |
| [#57051](https://github.com/sgl-project/sglang/pull/57051) | @lnkerr | hisparse：MHA 全层 D2H KV backup 批处理 |
| [#57007](https://github.com/sgl-project/sglang/pull/57007) / [#56994](https://github.com/sgl-project/sglang/pull/56994) | @Chen-0210 / @wangshan21 | linker：prefetch GET 准备流水线化 / kvcr resume_boundaries 尾路径 O(N) |

#### 投机解码 / Attention / 采样

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#56903](https://github.com/sgl-project/sglang/pull/56903) / 🚧 [#56907](https://github.com/sgl-project/sglang/pull/56907) | @dmtri35 | logits：统一 LogitsLayout 契约 + VerifyLogitsExchange hook（重构）/ dflash target-verify 采样经 LogitsLayout 行分片 |
| [#56904](https://github.com/sgl-project/sglang/pull/56904) | @dmtri35 | dflash：跳过中间 chunk aux capture，只投影存活的 draft KV ring 尾行 |
| 🚧 [#57068](https://github.com/sgl-project/sglang/pull/57068) | @7rah | dspark：有界 top-k / top-p 的 sparse accept |
| [#57026](https://github.com/sgl-project/sglang/pull/57026) | @Sylvan820 | spec：融合 DMTP 原生 BF16 RoPE 与 T1 state 准备 |
| [#57037](https://github.com/sgl-project/sglang/pull/57037) | @LDD19 | sampling：TP decode steps 从 LM-head 词表分片采样 |
| [#57052](https://github.com/sgl-project/sglang/pull/57052) / [#57009](https://github.com/sgl-project/sglang/pull/57009) | @LDD19 / @chilltongx | qsa：QSA 模型跳过被替换的 full-attention backend / 3-D topk_indices 回退 packed prefill |
| [#57070](https://github.com/sgl-project/sglang/pull/57070) / [#57034](https://github.com/sgl-project/sglang/pull/57034) | @dini-decagon | [NVIDIA] gdn：Blackwell CuTeDSL kernel 进 CuTe AOT cache 并预热 / 支持 inplace_update=False |
| [#56965](https://github.com/sgl-project/sglang/pull/56965) | @hfitzybu | gdn：循环状态随机舍入（--enable-mamba-cache-stochastic-rounding） |
| [#57000](https://github.com/sgl-project/sglang/pull/57000) | @T-prog123 | [SM120] gemm：单 token decode 的 FP8 block-128 GEMV |
| [#57024](https://github.com/sgl-project/sglang/pull/57024) | @0x412e42 | processor：读取 thinking object 驱动 thinking 开关与 effort |

#### 量化 / 权重 / 多模态

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56869](https://github.com/sgl-project/sglang/pull/56869) | @alex0dd | [NVIDIA] diffusion：新增 --quantization convrot_fp8（ConvRot W8A8 FP8 + 融合 kernel） |
| 🚧 [#56870](https://github.com/sgl-project/sglang/pull/56870) | @JunwenWang-MaxInsights | quantization：在线 FP8 可选量化 Qwen3-VL vision encoder |
| [#56998](https://github.com/sgl-project/sglang/pull/56998) | @LUX-ETVERITAS | quantization：Marlin MoE scale 布局修正 + 窄 AWQ experts 补齐 |
| 🚧 [#56958](https://github.com/sgl-project/sglang/pull/56958) | @vincentzed | fp8：权重重载前恢复 UE8M0 重排的 block-FP8 scales |
| [#56856](https://github.com/sgl-project/sglang/pull/56856) | @dreamtalen | radix-tree：Torch-free RadixValue 后端 + 后缀续插 |
| [#56872](https://github.com/sgl-project/sglang/pull/56872) / [#56851](https://github.com/sgl-project/sglang/pull/56851) / [#56847](https://github.com/sgl-project/sglang/pull/56847) | @1fanwang / @bowenwan6 | multimodal：MultimodalDataItem 传递预计算 embeddings / Qwen-VL 图 prompt 与图片准备并行 tokenize / position ids 不占 intra-op 线程池 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#56919](https://github.com/sgl-project/sglang/pull/56919) – [#56928](https://github.com/sgl-project/sglang/pull/56928) / [#57078](https://github.com/sgl-project/sglang/pull/57078) | muse-spark | @zijiecode 一天 9 连：MI355X TP8 默认 breakable prefill graphs、MXFP4 expert gather 与 router 重叠、64 列 waves、hipBLASLt 预热、SK=7 FP8 QKV、列切 TP8 finalize、BF16 流式 MoE、a4w4 prefill、TLX 集合通信 + TP MXFP4 experts |
| [#56889](https://github.com/sgl-project/sglang/pull/56889) | minimax_m3 | [NVIDIA] QKV+index GEMM 以 head norms/RoPE/NVFP4 store 为 epilogue |
| [#56934](https://github.com/sgl-project/sglang/pull/56934) | moe | [NVIDIA] SM90 BF16/FP16 swap_ab + 内置 E=256 N=320 配置 |
| [#56757](https://github.com/sgl-project/sglang/pull/56757) / [#56939](https://github.com/sgl-project/sglang/pull/56939) / 🚧 [#56876](https://github.com/sgl-project/sglang/pull/56876) | ideogram | 支持 ideogram 4.6 / MI350X dev 优化 / Blackwell MXFP8·NVFP4 kernel 优化（draft） |
| [#53047](https://github.com/sgl-project/sglang/pull/53047) / [#53044](https://github.com/sgl-project/sglang/pull/53044) / [#53042](https://github.com/sgl-project/sglang/pull/53042) / [#48173](https://github.com/sgl-project/sglang/pull/48173) | AMD diffusion ✅ | Wan 三连（MHA v4、FP32 LayerNorm scale/shift、原生 BF16 conv3d）+ MXFP6/A6W4 在线 GEMM 量化 |
| [#51282](https://github.com/sgl-project/sglang/pull/51282) / [#57053](https://github.com/sgl-project/sglang/pull/57053) / [#57027](https://github.com/sgl-project/sglang/pull/57027) / [#57094](https://github.com/sgl-project/sglang/pull/57094) | 新模型 ✅ | Step-5-Preview / infix-v1 / Lara Mini / flung-8b（语言流模型） |
| [#56874](https://github.com/sgl-project/sglang/pull/56874) | mistral-large-4 | 模型 fast path、tiled SSMax、KV-sharing PP stages、混合 NVFP4/FP8 experts（含 2 条 reload 修复 draft） |
| [#57108](https://github.com/sgl-project/sglang/pull/57108) / [#57097](https://github.com/sgl-project/sglang/pull/57097) | activation-monitors | Nemotron-H 捕获与批量 standardized-linear 打分 / prompt 适用性 RFC |
| [#56983](https://github.com/sgl-project/sglang/pull/56983) / [#47973](https://github.com/sgl-project/sglang/pull/47973) / [#57040](https://github.com/sgl-project/sglang/pull/57040) | kernel 修复 | fused_sigmoid_gating int32 指针溢出 + KDA tuple cache 防护 / layernorm_gated·fused_qk int64 偏移 / 空 batch 与 16 字节对齐防护 |
| [#56911](https://github.com/sgl-project/sglang/pull/56911) – [#56914](https://github.com/sgl-project/sglang/pull/56914) | Intel XPU | W8A8 int8 走 torch._int_mm / GGUF linear+embedding 加载期反量化 / 8-bit 对称 GPTQ / 压缩张量 pin 0.18.0 |
| [#41573](https://github.com/sgl-project/sglang/pull/41573) / [#46648](https://github.com/sgl-project/sglang/pull/46648) | AMD ✅ | mimo-v2.6 ROCm 启用 MXFP4 / DFlash draft split-KV 滑窗 verify kernel |
| [#56850](https://github.com/sgl-project/sglang/pull/56850) | kimi-k3 | LayerNorm-SP 对称 buffer 加载期绑定 + NCCL 回退 |
| [#56974](https://github.com/sgl-project/sglang/pull/56974) / [#51173](https://github.com/sgl-project/sglang/pull/51173) | parser | kimi-k3 流结束时剥离截断 thinking 标记 / Muse 结构化输出框定受限答案 |
| [#56985](https://github.com/sgl-project/sglang/pull/56985) / [#56859](https://github.com/sgl-project/sglang/pull/56859) | 权重更新 | [AMD] gfx942 拒绝 group32-FP8 在线更新 / [sglang-miles] dummy FP8 权重初始化内存限界 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（10）

DSv4.1 on 950 路线图（#24571）单日兑现 5 条：

**[#24148](https://github.com/vllm-project/vllm-ascend/pull/24148) 集成 11 月 DeepGEMM MegaMoE 与 MegaGate（Ascend 950）**　`✅`　`@linfeng-yuan`

DSv4.1 的 MegaMoE 后端：MegaMHC 出 BF16 交 MegaGate、MXFP8 激活与打包 scale 直接写对称 buffer；MegaGate 写路由 id/权重；混合批用预计算图像 token mask 选视觉路由偏置。

**[#24606](https://github.com/vllm-project/vllm-ascend/pull/24606) cross-DP HBM Engram（DSv4.1 on 950）**　`✅`　`@GDzhu01`

路线图 step 3：哈希头不整除时按行分片展平 embedding 表，跨 DP 共享 HBM Engram。

**[#24482](https://github.com/vllm-project/vllm-ascend/pull/24482) DSv4.1 C1/C2 MQA decode index 准备与打分（950）**　`✅`　`@dragondream-chen`

路线图 step 6：DeepGEMM paged MQA 打分 + DeepSelect Top-K；C1 producer 选出兼容 C1 层复用的候选块，C2 用 dense paged MQA。

**[#24480](https://github.com/vllm-project/vllm-ascend/pull/24480) DSv4.1 复制式 BF16 LMHead 优化（950）**　`✅`　`@dragondream-chen`

路线图 step 4 的 LMHead 部分：TP=1 时 192/256 行输入走 DeepGEMM（target 与 DSpark 模型）。

**[#25519](https://github.com/vllm-project/vllm-ascend/pull/25519) MegaMHC 启用于 36-Cube Ascend 950**　`✅`　`@linfeng-yuan`

32/36-Cube 统一走既有 runtime loader（仍要求硬件能力 + 可用的 DeepGEMM `mega_mhc` 导出）。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#24865](https://github.com/vllm-project/vllm-ascend/pull/24865) | @Akine-Ko | DSv4.1：普通多图 `embed_multimodal` 打包走 encoder ACL graph pool（eager image encoding） |
| [#24210](https://github.com/vllm-project/vllm-ascend/pull/24210) | @FengkunYang1999 | MLA：sharded PCP decode 改用 PrologV3（512 维 absorbed query），纯 prefill 保持原生路径（Kimi-K2.6 场景） |
| [#25311](https://github.com/vllm-project/vllm-ascend/pull/25311) / [#25375](https://github.com/vllm-project/vllm-ascend/pull/25375) | @caozq99 | MLA/SFA：Mooncake block-key layerwise pooling 支持堆叠 PCP+DCP（DCP=PCP 或 DCP=TP×PCP；main + v0.34.0，昨日新提今日合入） |
| [#25421](https://github.com/vllm-project/vllm-ascend/pull/25421) | @shiyuan680 | [CI] DSv4.1 weight-transfer 用例暂跳（checkpoint header 读取仍走远端镜像） |

### A2 · DeepSeek 相关 · 新提出（13）

**🆕 [#25529](https://github.com/vllm-project/vllm-ascend/pull/25529) DeepGEMM FP8 linear kernel 开放 opt-in（Ascend）**　`🆕`　`@voidAlex`

**🚧 [#25534](https://github.com/vllm-project/vllm-ascend/pull/25534) A2/A3 上 batch-invariant 的 Triton DSA 算子**　`🚧`　`@mengyuanuom`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#25527](https://github.com/vllm-project/vllm-ascend/pull/25527) | @linfeng-yuan | DSv4.1：decode replay 批处理 packed-cache slot 映射 |
| 🚧 [#25518](https://github.com/vllm-project/vllm-ascend/pull/25518) | @YChange01 | DSv4-Flash 支持 W2A8 |
| [#25511](https://github.com/vllm-project/vllm-ascend/pull/25511) | @lsy0214 | deepseek_v41：打包 A5 attention 改用 CANN MQSMLA 算子 |
| 🚧 [#25462](https://github.com/vllm-project/vllm-ascend/pull/25462) | @linfeng-yuan | DSv4.1：decode attention metadata 准备精简 |
| [#25496](https://github.com/vllm-project/vllm-ascend/pull/25496) / [#25497](https://github.com/vllm-project/vllm-ascend/pull/25497) | @nwpu-zxr | MRV2：DSv4 投机解码跳过 CPU length sync（main + v0.34.0 两份，注意收敛） |
| [#25456](https://github.com/vllm-project/vllm-ascend/pull/25456) | @MAyang38 | MLA：FP8 KV writer scales 移到 QuantFlashMLA 外初始化 |
| [#25455](https://github.com/vllm-project/vllm-ascend/pull/25455) | @hualimin | EPLB：DSv4.1 DSpark 与 GLM MTP draft 加载冗余专家权重 |
| 🚧 [#25545](https://github.com/vllm-project/vllm-ascend/pull/25545) | @Wfd567 | Qwen4Exp：MTP drafts 的 opt-in QSA QKV 融合 |
| [#25504](https://github.com/vllm-project/vllm-ascend/pull/25504) | @ZhouTangjun | [Doc] A2 单机 DSv4-Flash recipe 的 gpu-memory-utilization 提到 0.95 |
| [#25486](https://github.com/vllm-project/vllm-ascend/pull/25486) | @XiaoLi0915 | [Test] DSv4.1 Flash A5 单机精度 + 性能覆盖 |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25452](https://github.com/vllm-project/vllm-ascend/pull/25452) / [#25472](https://github.com/vllm-project/vllm-ascend/pull/25472) | @chenzhh69 | fp32/ND matmul 从向量高精度路径切回 cube（main + v0.34.0 backport） |
| [#25125](https://github.com/vllm-project/vllm-ascend/pull/25125) | @li1how | PCP indexer gathers 与 query projection 重叠（昨日新提今日合入） |
| [#25101](https://github.com/vllm-project/vllm-ascend/pull/25101) | @weiguihua2 | HiSparse：A3 residency 协作波加速 + 私有 Host PD mirror 重叠（昨日新提今日合入） |
| [#25171](https://github.com/vllm-project/vllm-ascend/pull/25171) | @danziheng1024 | PCP 下 MXFP8 O-projection 权重保持 ND |
| [#24979](https://github.com/vllm-project/vllm-ascend/pull/24979) | @faceItCalmly | MoE 使用显式 MulsAdd 融合 |
| [#24885](https://github.com/vllm-project/vllm-ascend/pull/24885) | @lqh-hh | MegaMoe 容错 scale-down（v0.34.0 cherry-pick，与昨日 #24398 同族） |
| [#24500](https://github.com/vllm-project/vllm-ascend/pull/24500) | @xiayingqing | EPLB 专家重排支持 per-layer 混合量化 |
| [#25276](https://github.com/vllm-project/vllm-ascend/pull/25276) | @bowgneo | AscendStore scheduler lookup + read leases（v0.34.0 backport） |
| [#25487](https://github.com/vllm-project/vllm-ascend/pull/25487) / [#25509](https://github.com/vllm-project/vllm-ascend/pull/25509) | @yFeng-dev | KV Transfer：Mooncake lease 过期带 coordinator 重试上下文告警（main + backport） |
| [#24160](https://github.com/vllm-project/vllm-ascend/pull/24160) | @RonnieWang0223 | pinned host 卸载区域跳过进程级 NUMA 迁移 |
| [#25220](https://github.com/vllm-project/vllm-ascend/pull/25220) | @QwertyJack | A5 预构建 deep-build wheels + JIT cache（昨日新提今日合入） |
| [#25067](https://github.com/vllm-project/vllm-ascend/pull/25067) | @ffggs | A2/A3 整数分组 matmul SwiGLU 量化同步 |
| [#25030](https://github.com/vllm-project/vllm-ascend/pull/25030) | @xiayingqing | EPLB：additional_config.eplb_config 改在 derive_and_validate 校验 |

### B2 · 公共模块 · 新提出（精选）

#### Mooncake × GLM DCP 系列（@Zyang123123 四连 draft）

| PR | 要点 |
| --- | --- |
| 🚧 [#25411](https://github.com/vllm-project/vllm-ascend/pull/25411) | Pull：跨非对称 P/D 布局拉取 GLM 分片 KPool 页 |
| 🚧 [#25412](https://github.com/vllm-project/vllm-ascend/pull/25412) | Push：推送 GLM DCP 分片 KPool 页 |
| 🚧 [#25413](https://github.com/vllm-project/vllm-ascend/pull/25413) | AscendStore：从 layerwise MemCache 恢复 GLM DCP shards |
| 🚧 [#25414](https://github.com/vllm-project/vllm-ascend/pull/25414) | 测试：跨两个 Prefill pipeline stage 的 GLM DCP Pull |

#### KV Pool / HiSparse / EC

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#25560](https://github.com/vllm-project/vllm-ascend/pull/25560) | @LinQinLiang | [A5] HiSparse：follower URMA prefetch（SIMT descriptors + MemFabric 多通道） |
| [#25555](https://github.com/vllm-project/vllm-ascend/pull/25555) | @weiguihua2 | HiSparse：A3 residency resolver 动态 UB/窗口 + 硬编码清理 |
| 🆕 [#25562](https://github.com/vllm-project/vllm-ascend/pull/25562) | @yancqiang | GLM SFA 异构 P/D KV 导出（C8/BF16 → TQ4/C8；昨日 DSv4.1 同系列续作） |
| [#25503](https://github.com/vllm-project/vllm-ascend/pull/25503) | @Dwight2458 | KV Pool：保持 Prefill producer pool hit 边界 |
| [#25466](https://github.com/vllm-project/vllm-ascend/pull/25466) | @Dwight2458 | v0.34.0：Prefill producer 上恢复 cold hybrid prefixes |
| [#25495](https://github.com/vllm-project/vllm-ascend/pull/25495) | @Alicewithrabbit | Mooncake Pull worker 按逻辑组位置配对缺失 KV 页 |
| 🆕 [#25531](https://github.com/vllm-project/vllm-ascend/pull/25531) | @Alicewithrabbit | HiSparse：A2 经 aclrtHostRegisterV2 支持 2MiB memfd 共享 Host pool |
| 🚧 [#25476](https://github.com/vllm-project/vllm-ascend/pull/25476) | @Akine-Ko | EC：Mooncake Store SSD 搭配 Ascend NPU pools |
| [#25417](https://github.com/vllm-project/vllm-ascend/pull/25417) | @sustech-lz | Mooncake EC loads 与 text prefill 重叠 |

#### 性能 / 算子 / 调度

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25429](https://github.com/vllm-project/vllm-ascend/pull/25429) | @WEIXILIN0307 | categorical_sample 去掉全词表 return_indices 归约，改两级前缀扫描 |
| [#25430](https://github.com/vllm-project/vllm-ascend/pull/25430) | @WEIXILIN0307 | SpecDecode：rejected_draft_token 保持 int32 比较，resample 元数据上提 |
| [#25428](https://github.com/vllm-project/vllm-ascend/pull/25428) | @WEIXILIN0307 | Mamba：dim-first conv_state 预拷贝/后处理向量化 + Triton 3.2.1 编译崩溃修复 |
| [#25427](https://github.com/vllm-project/vllm-ascend/pull/25427) | @WEIXILIN0307 | KDA：修 EE1003 grid 溢出，RecoverSSM 在 A2/A3 启用持久 commit + decay cache |
| [#25426](https://github.com/vllm-project/vllm-ascend/pull/25426) | @WEIXILIN0307 | SpecDecode：is_padding 写入融合进 prepare_dflash_inputs Triton kernel |
| [#25523](https://github.com/vllm-project/vllm-ascend/pull/25523) | @VelvetEvening | GDN：grouped mixed outputs 直写各自 token 范围 |
| [#25524](https://github.com/vllm-project/vllm-ascend/pull/25524) | @VelvetEvening | SpecDecode：每次 draft graph replay 只转换一次 host KV lengths |
| [#25464](https://github.com/vllm-project/vllm-ascend/pull/25464) | @MingASA | A3 融合 QFA INT8 KV scatter 写入 |
| [#25419](https://github.com/vllm-project/vllm-ascend/pull/25419) | @MingASA | MoE：A3 小 BF16 批用 key-value groups |
| [#25551](https://github.com/vllm-project/vllm-ascend/pull/25551) | @saltyfishlbl-boop | fused MoE routing 按 expert 数（而非 hidden_size）门控 |

#### LoRA / EPLB / 重构

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#25447](https://github.com/vllm-project/vllm-ascend/pull/25447) | @Windfeng8 | LoRA：fused MoE LoRA 的 grouped-matmul 与分块回退 |
| [#25446](https://github.com/vllm-project/vllm-ascend/pull/25446) | @Windfeng8 | LoRA：DP idle dummy steps 期间保持活跃 LoRA 权重 |
| [#25445](https://github.com/vllm-project/vllm-ascend/pull/25445) | @Windfeng8 | Qwen4Exp 启用 3D MoE LoRA metadata |
| [#25440](https://github.com/vllm-project/vllm-ascend/pull/25440) | @JudgingH | EPLB：load history 只存本地专家 slots |
| 🚧 [#25535](https://github.com/vllm-project/vllm-ascend/pull/25535) | @floatlibai | AuxOutput：routed experts 经共享对象仓库下发 |
| [#25532](https://github.com/vllm-project/vllm-ascend/pull/25532) / [#25492](https://github.com/vllm-project/vllm-ascend/pull/25492) | @zouzy5137 / @ShyRa1n | Triton Op 重构 1/N、2/N：selected-token logprobs 与采样过滤/温度移入 Triton sampling 包 |
| [#25553](https://github.com/vllm-project/vllm-ascend/pull/25553) | @wenjinhust | refactor：vllm-ascend 日志体系重构 |
| [#25548](https://github.com/vllm-project/vllm-ascend/pull/25548) | @wangxiyuan | 清理已删除 VLLM_ASCEND_* env 残留引用，移除 FLASHCOMM1 通道 |
| [#25463](https://github.com/vllm-project/vllm-ascend/pull/25463) | @real-CLiang | 非 worker 入口路径懒派生 AscendConfig |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#25457](https://github.com/vllm-project/vllm-ascend/pull/25457) | Kimi | A3 上经 910 FA3 启用 Kimi GQA DSpark |
| [#25478](https://github.com/vllm-project/vllm-ascend/pull/25478) / 🚧 [#25556](https://github.com/vllm-project/vllm-ascend/pull/25556) / 🚧 [#25444](https://github.com/vllm-project/vllm-ascend/pull/25444) | Kimi | 批处理 DSpark history KV 投影 / 统一 TileLang chunk64 KDA prefill 后端（A5 draft）/ 融合 KDA chunk32 prefill（A5 draft） |
| [#25540](https://github.com/vllm-project/vllm-ascend/pull/25540) / [#25538](https://github.com/vllm-project/vllm-ascend/pull/25538) | Kimi backport ✅ | v0.34.0：A3 KDA record commit + GLM Chunked Verify / KDA record commit 路径 |
| [#25396](https://github.com/vllm-project/vllm-ascend/pull/25396) / [#25394](https://github.com/vllm-project/vllm-ascend/pull/25394) | Kimi backport ✅ | GQA DSpark cache planning 修复 / RecoverSSM Verify 并行（v0.34.0） |
| [#24901](https://github.com/vllm-project/vllm-ascend/pull/24901) / [#24943](https://github.com/vllm-project/vllm-ascend/pull/24943) | Kimi ✅ | GQA DSpark cache planning 修复（main）/ DSpark 设备长度复用给 DFlash2 target DCP |
| [#25077](https://github.com/vllm-project/vllm-ascend/pull/25077) / [#24709](https://github.com/vllm-project/vllm-ascend/pull/24709) / [#24686](https://github.com/vllm-project/vllm-ascend/pull/24686) | Kimi ✅ | latent MoE stages 重叠（main + backport）/ A5 RecoverSSM Verify 并行 |
| [#25482](https://github.com/vllm-project/vllm-ascend/pull/25482) | 新模型 | Mistral-Small-4 登陆 Ascend |
| 🚧 [#25528](https://github.com/vllm-project/vllm-ascend/pull/25528) | HY4 | 950 上 Hy4 KeyPool FP32 支持（draft） |
| [#25481](https://github.com/vllm-project/vllm-ascend/pull/25481) / [#25420](https://github.com/vllm-project/vllm-ascend/pull/25420) | MiniMax | A3 融合 RMSNorm + AGMM 动态量化 / M3 C8 融合优化 |
| [#25480](https://github.com/vllm-project/vllm-ascend/pull/25480) / [#25448](https://github.com/vllm-project/vllm-ascend/pull/25448) | GLM 🚧 | 减少 KDA token gathers 与 KPool rollback 投影 / GLM5.3 KPool PKI compact |
| [#25461](https://github.com/vllm-project/vllm-ascend/pull/25461) | Qwen4Exp 🚧 | opt-in 单块 GQA DSpark draft rings |
| [#24717](https://github.com/vllm-project/vllm-ascend/pull/24717) | Qwen4 ✅ | 修复 950DT 上常驻 FP8 PLE lookup |
| [#24381](https://github.com/vllm-project/vllm-ascend/pull/24381) | Qwen4Exp ✅ | A5 MXFP8 C8 + 预留 A2/A3 INT8 接口 |
| [#25439](https://github.com/vllm-project/vllm-ascend/pull/25439) 🚧 / [#25501](https://github.com/vllm-project/vllm-ascend/pull/25501) | KVPool | QFA INT8 metadata AICPU 包先于 AscendStore 部署 / Mooncake Store 独立部署指南 + 零内存 worker local_buffer_size 默认 0 |
| [#25537](https://github.com/vllm-project/vllm-ascend/pull/25537) | RFork | 修复 PP MoE target 下 draft 加载挂起 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
