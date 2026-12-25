---
title: "sglang & vllm-ascend PR 日报 2026-12-25"
date: 2026-12-25 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-24 08:00 → 2026-12-25 08:00（UTC+8，周四，圣诞）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 295 | 116 | 47 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 234 | 106 | 23 |

- **sgl-project/sglang**：**DSv4.1 截图命中预处理缓存**（computer-use 重发不重复解码，`/dev/shm` 零共享）、**AMD DCP8 XGMI all-to-all + LSE 合并融合**、**DSA/MHA KV pool 固定 FABRIC 分配**（EGM 多机 NVLink 栈）与 **DSv4.1-Flash Gluon paged Indexer（fp4 keys 直喂 mma_v2）**合入；🆕 端：DSv4.1 **编码器分离部署**、@BBuf 单日 20+ 连内核风暴（sparse MLA split merge、topk_v2 TopKSplit、NGRAM 长上下文 prompt index、TP1 DFlash UMMA+Top-K 融合）、Tencent **Hy4.1-flash Day-0**。
- **vllm-project/vllm-ascend**：**Mistral 5 Nano 原生 MTP 合入**（昨日 🆕 今日 ✅）；**GLM-5.2/5.3 MoE DSA 冗余 MTP 专家权重加载修复**与 MLA prefill 空 KV chunk 掩蔽（重复感叹号）main 分支补齐；🆕 端：**HiFloat4 (HiF4) 量化家族 5 连**、**GLM-5.4 target 模型 + Loop attention 上 Ascend**、DSv4.1 PrefillLayerWindow 限界 eager PCP prefill、@colorful-lollipop 基础设施 10 连；⚠️ A6 build 脚手架等三个近期合入被回退。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（11）

**[#58559](https://github.com/sgl-project/sglang/pull/58559) multimodal/cache：DeepSeek-V4.1 重发截图直接命中预处理缓存**　`✅`　`@mickqian`

computer-use agent 反复回传同一张截图时不再重复解码/patchify、调度 rank 也不再逐个哈希：每张 1708×961 截图以 4.7 MiB uint8 存储，`/dev/shm` CPU 零拷贝共享命中，只有真正进入批次时才在 GPU 上解包 packed patches（`--mm-preprocess-cache-size-mb`）。

**[#55362](https://github.com/sgl-project/sglang/pull/55362) [AMD] dsa：DCP8 XGMI 拉取 all-to-all 与 LSE 合并融合（HIP）**　`✅`　`@yuychang`

ROCm DCP8 decode 每层原来要跑「本地输出+LSE 打包 → RCCL all_to_all_single → Triton 8 路 LSE 加权合并」三步；融合后合并为关键 decode 路径上的单次往返。

**[#52439](https://github.com/sgl-project/sglang/pull/52439) mem_cache：DSA 与普通 MHA KV pool 改用固定 FABRIC 分配**　`✅`　`@zhengd-nv`

多机 L1 NVLink + EGM KV 共享栈（#60128 概览）的一环：对端读取器通过 CUDA FABRIC handle 导入源 pool 内存，pool 地址必须稳定——改用固定 FABRIC 分配打底。

**[#53504](https://github.com/sgl-project/sglang/pull/53504) dsv41-flash：Gluon paged Indexer kernel——fp4 keys 直喂 mma_v2**　`✅`　`@xwzheng1020`

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58748](https://github.com/sgl-project/sglang/pull/58748) | @chenxb002 | [MLU] 支持 deepseek sparse attention（DSA 登陆寒武纪） |
| [#61173](https://github.com/sgl-project/sglang/pull/61173) | @Jacob0226 | [AMD] sgl-amd-mono 重新 pin 到 454c36b3——#58151 改名与 #54707 删除导致 `--enable-amd-monokernel` 下 DSv4.1 无法启动 |
| [#57638](https://github.com/sgl-project/sglang/pull/57638) | @Lei9Yang | MLA FP8 KV packing 支持非 2 幂 head dims（(192,48,96) 等 constexpr 补齐） |
| [#55366](https://github.com/sgl-project/sglang/pull/55366) | @mqhc2020 | [AMD] gfx1250：DCP 叠加在 ASM MLA 之上（页 64 kernel + seg-packed 分片 + 跨 rank LSE 合并） |
| [#54848](https://github.com/sgl-project/sglang/pull/54848) | @yuychang | [AMD] dsa：verify/DCP 冗余双图捕获移除，select 去 D2H 同步 |
| [#58234](https://github.com/sgl-project/sglang/pull/58234) | @zhaoan12-prc | [AMD] dsv4：TP8 融合 MoE router（gate/hash top-k + stage1 量化 + 排序）+ aiter 调优行 |
| [#52504](https://github.com/sgl-project/sglang/pull/52504) | @yuychang | [AMD] GQA DSpark 逐请求滑窗 draft KV ring（ROCm） |

### A2 · DeepSeek 相关 · 新提出（36）

**🆕 [#61213](https://github.com/sgl-project/sglang/pull/61213) dsv41：DeepSeek-V4.1 Flash 编码器分离部署**　`@SovietPower`

**🚧 [#61190](https://github.com/sgl-project/sglang/pull/61190) [NPU] attention：950 上 DSv4.1 decode/verify 用 paged MQA**　`@BourneSun0527`（vllm-ascend 同款路线在 sglang 侧落地）

**🆕 [#61209](https://github.com/sgl-project/sglang/pull/61209) [NPU] DeepSeek-V4.1：950 上融合相邻 mHC 边界**　`@kyrotiko`

**🆕 [#61053](https://github.com/sgl-project/sglang/pull/61053) [NPU] dsv41：DSV4.1 投影切 DeepGEMM-Ascend（昨日 #60552 重提）**　`@ShaqG`

#### NVIDIA / 核心（@BBuf 内核风暴）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61060](https://github.com/sgl-project/sglang/pull/61060) | @BBuf | DSv4 topk_v2：TopKSplit 路径开放到非集群 CUDA GPU |
| 🆕 [#61061](https://github.com/sgl-project/sglang/pull/61061) | @BBuf | dsv4：core 与 indexer 的 C4 compressor wkv_gate 投影合并 |
| 🆕 [#61087](https://github.com/sgl-project/sglang/pull/61087) | @BBuf | TileLang BF16 稀疏 MLA split merge 优化 + SM10x split 分发 |
| 🆕 [#61124](https://github.com/sgl-project/sglang/pull/61124) | @sam0532 | FlashInfer MLA prefill：host 侧构建 indptr、死 paged planning 延迟 |
| 🆕 [#61277](https://github.com/sgl-project/sglang/pull/61277) | @Kylinny | dsa：indexer K store 防 out_cache_loc 越界 |
| 🆕 [#61266](https://github.com/sgl-project/sglang/pull/61266) / [#61227](https://github.com/sgl-project/sglang/pull/61227) / [#61228](https://github.com/sgl-project/sglang/pull/61228) / [#61226](https://github.com/sgl-project/sglang/pull/61226) | @torpedo-leaf | dsa_indexer 四连：store 前 out_cache_loc 裁到 CP live 行 / RAGGED MTP seed 索引 CP gather 前转译 / M-RoPE 禁用融合 FP8 RoPE / alt_stream 张量 record_stream |
| 🆕 [#61334](https://github.com/sgl-project/sglang/pull/61334) / [#61323](https://github.com/sgl-project/sglang/pull/61323) | server_args | DS 专用 attention backend（dsa/dsv4）提前校验 + 不兼容模型拒绝 |
| 🆕 [#61240](https://github.com/sgl-project/sglang/pull/61240) / [#61238](https://github.com/sgl-project/sglang/pull/61238) / [#61164](https://github.com/sgl-project/sglang/pull/61164) | DSv3.1 | 工具调用带引号尾标记三连修复 |
| 🆕 [#61030](https://github.com/sgl-project/sglang/pull/61030) | @Oasis-Git | B200 e2e：预留 MLA KV→query cast buffer + auto KV sizing |
| 🆕 [#61110](https://github.com/sgl-project/sglang/pull/61110) | @ZTCNO0NE | NextN：weight-name mapper 按 `num_hidden_layers` 推导并保留子类覆写 |

#### AMD 系列

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#61186](https://github.com/sgl-project/sglang/pull/61186) | @Jacob0226 | DSV4.1：wo_b MXFP8 输入直接从 wo_a BMM 发射（gfx950） |
| 🚧 [#61185](https://github.com/sgl-project/sglang/pull/61185) | @Jacob0226 | DSV4.1：压缩 top-k CSR 跨 Reuse 层复用（gfx950） |
| 🚧 [#61200](https://github.com/sgl-project/sglang/pull/61200) | @kkHuang-amd | DSv4.1-Flash c1 优化（gfx1250） |
| 🆕 [#61119](https://github.com/sgl-project/sglang/pull/61119) | @EricKing626 | MHA one-shot 重取的 latent KV 不量化投影 |

#### NPU / Engram / HiCache / OCR

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61166](https://github.com/sgl-project/sglang/pull/61166) | @kyrotiko | A3 上独立 INT8 KV 与 index cache |
| 🆕 [#61282](https://github.com/sgl-project/sglang/pull/61282) | @konst42r | dsa：token 分片长上下文 prefill 流式传 q_b/w_kc |
| 🆕 [#61123](https://github.com/sgl-project/sglang/pull/61123) | @BBuf | DeepSeekV4PagedHostPool 跨层复用物理页索引 |
| 🆕 [#61135](https://github.com/sgl-project/sglang/pull/61135) / [#61139](https://github.com/sgl-project/sglang/pull/61139) | @BBuf | Engram：纯 TP 提升的 all-reduce 跨层合并 / DP≥4 只交换自有 hash 列 |
| 🆕 [#61062](https://github.com/sgl-project/sglang/pull/61062) | @w1ida | [NPU] hicache 传输压缩 QSA index 页 |
| 🆕 [#61301](https://github.com/sgl-project/sglang/pull/61301) | @wucongkai | [NPU] dspark 消除 DSV4.1 compact-verify D2H 同步并重构 replay metadata |
| 🆕 [#61281](https://github.com/sgl-project/sglang/pull/61281) / [#61055](https://github.com/sgl-project/sglang/pull/61055) / [#61076](https://github.com/sgl-project/sglang/pull/61076) | @lihaoming45 / @kabigoon | dspark：draft metadata glue 融合 + NPUGraph 捕获 / `dspark_static_accept_tail` 静态验证 / DeepSelect greedy spec Top-5 logprobs |
| 🆕 [#61038](https://github.com/sgl-project/sglang/pull/61038) / [#61019](https://github.com/sgl-project/sglang/pull/61019) | @yihao-liang | deepseek_ocr：OCR-2 像素 uint8 化并在 tokenizer worker 哈希 / vision encoder CUDA graph 重放 |

### B1 · 公共模块 · 已合入（精选）

**[#61143](https://github.com/sgl-project/sglang/pull/61143) vlm：FP8 视觉编码器量化覆盖多 VLM 家族**　`✅`　`@mickqian`

**[#53217](https://github.com/sgl-project/sglang/pull/53217) pd：Transport 控制面落地，Mooncake 迁移其上**　`✅`　`@livingshade`（highest-priority，PD 传输架构级重构）

**[#59476](https://github.com/sgl-project/sglang/pull/59476) kernels：Blackwell CuTe-DSL MXFP4 MoE + SM12x b12x MXFP8 linear + NVLS 宽残差 push**　`✅`　`@JustinTong0323`

**[#46927](https://github.com/sgl-project/sglang/pull/46927) clover：原生服务 + 自投机解码**　`✅`　`@WilliamZR`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#61016](https://github.com/sgl-project/sglang/pull/61016) ✅ | @ShangmingCai | PD 分离：AuxDataCodec 反序列化 aux_index 越界校验（昨日 🆕 highest-priority） |
| [#60985](https://github.com/sgl-project/sglang/pull/60985) / [#60612](https://github.com/sgl-project/sglang/pull/60612) / [#60590](https://github.com/sgl-project/sglang/pull/60590) ✅ | 昨日 🆕 今日 ✅ | RMSNorm+UE8M0 FP8 融合 / Triton FP4 KV 即时 decode+选择性 extend / per_token_quant_fp8 单遍分层 |
| [#60501](https://github.com/sgl-project/sglang/pull/60501) ✅ | @JustinTong0323 | Mistral 5（Nano & Flash）Nemotron Shortcut 支持（昨日 🆕 卡片） |
| [#59345](https://github.com/sgl-project/sglang/pull/59345) / [#59855](https://github.com/sgl-project/sglang/pull/59855) / [#58572](https://github.com/sgl-project/sglang/pull/58572) / [#60525](https://github.com/sgl-project/sglang/pull/60525) / [#60527](https://github.com/sgl-project/sglang/pull/60527) / [#60167](https://github.com/sgl-project/sglang/pull/60167) | @mickqian / @JustinTong0323 | multimodal 管线六连合入：特征段并行写 / 流式会话多模态载荷限额 / /dev/shm 在飞字节上限 / GLM-5.3 图像策略 / token-space 事件循环降载 / 分词与媒体加载重叠 |
| [#59725](https://github.com/sgl-project/sglang/pull/59725) / [#59727](https://github.com/sgl-project/sglang/pull/59727) / [#59728](https://github.com/sgl-project/sglang/pull/59728) / [#59730](https://github.com/sgl-project/sglang/pull/59730) / [#58845](https://github.com/sgl-project/sglang/pull/58845) / [#58849](https://github.com/sgl-project/sglang/pull/58849) / [#58853](https://github.com/sgl-project/sglang/pull/58853) | @mickqian | diffusion 架构重构 7 连：视频编码移出 serving / 层传输与 offload 解耦 / 并行执行与注意力路由分离 / VLA 模块按族分组 / 回放 conditioning 保持 / 组件加载策略共享 / Sana 双 DiT 块共享 |
| [#60779](https://github.com/sgl-project/sglang/pull/60779) ✅ | @JinyanYi | [NPU] PD 分离 resident KV 准入用 decode loop overlap 模式 |
| [#60136](https://github.com/sgl-project/sglang/pull/60136) / [#60271](https://github.com/sgl-project/sglang/pull/60271) / [#57871](https://github.com/sgl-project/sglang/pull/57871) | 修复 | 混合 prefill 前折叠 ReplaySSM decode 更新 / 冗余运行时开关清理 / PD 角色切换时从 bootstrap 注销 ranks |
| [#52981](https://github.com/sgl-project/sglang/pull/52981) / [#45823](https://github.com/sgl-project/sglang/pull/45823) | kernel | Gemma-4 fp8 K/V cast 融合进 pool store + RoPE kernel 出 fp8 q / Triton MoE clamped SwiGLU+FP8 激活量化融合 |
| [#54686](https://github.com/sgl-project/sglang/pull/54686) / [#52794](https://github.com/sgl-project/sglang/pull/52794) / [#56371](https://github.com/sgl-project/sglang/pull/56371) | attention | QSA SM86/89（<128 KiB SMEM）路由 Triton packed decode / SM12x FA4 K/V 读取在 TMA stage 释放前 fence / SM120 FA4 verify 按重放边界规划 |
| [#56282](https://github.com/sgl-project/sglang/pull/56282) / [#52719](https://github.com/sgl-project/sglang/pull/52719) / [#53962](https://github.com/sgl-project/sglang/pull/53962) | 其他 | runai_streamer 权重单 rank 流式上 GPU / min-free-slots 延迟在等待请求可容纳时限界 / L20X FP8 W8A8 逐通道 MoE 配置 |

### B2 · 公共模块 · 新提出（精选）

**🚧 [#61343](https://github.com/sgl-project/sglang/pull/61343) fp8：Blackwell 上 TP AllReduce + 残差 + RMSNorm + 1x128 UE8M0 量化四合一**　`@lizhongliang1031`

**🆕 [#61214](https://github.com/sgl-project/sglang/pull/61214) quantization：compressed-tensors W4A8 FP8 与混合精度 MoE scheme**　`@JustinTong0323`

**🆕 [#61265](https://github.com/sgl-project/sglang/pull/61265) speculative：Mistral 5 Nano 在 SM120 上用 NVFP4 draft head**　`@AlexWortega`

**🚧 [#61072](https://github.com/sgl-project/sglang/pull/61072) mem_cache：post-capture auto KV sizing 支持统一显存与投机解码**　`@Oasis-Git`

**🆕 [#61152](https://github.com/sgl-project/sglang/pull/61152) attention-DP：prefill wave 借 MLP-sync 状态搭车对齐**　`@BBuf`

#### @BBuf 内核风暴（其余）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61131](https://github.com/sgl-project/sglang/pull/61131) / [#61132](https://github.com/sgl-project/sglang/pull/61132) | @BBuf | 投机：SM≥8.9 draft 私有逐行 FP8 lm_head 拷贝 / SM100/103 lm_head UMMA 与块级 Top-K 融合（TP1 DFlash） |
| 🆕 [#61091](https://github.com/sgl-project/sglang/pull/61091) | @BBuf | 长上下文 NGRAM drafting 的每请求有界 prompt index |
| 🆕 [#61070](https://github.com/sgl-project/sglang/pull/61070) / [#61071](https://github.com/sgl-project/sglang/pull/61071) | @BBuf | DFLASH 滑窗 draft KV ring 接 FlashInfer 后端 / 紧 VRAM 下裁 auto prefill 图 bucket |
| 🆕 [#61106](https://github.com/sgl-project/sglang/pull/61106) / [#61078](https://github.com/sgl-project/sglang/pull/61078) / [#61151](https://github.com/sgl-project/sglang/pull/61151) / [#61141](https://github.com/sgl-project/sglang/pull/61141) | @BBuf / @THUzxj | M=1..16 小 batch BF16 routed MoE 快路径 / KPool decode Hadamard+FP8+gate 缩放融合 / eplb 纯双射 static dispatch / retract 请求中止时退还未发 token |

#### HiCache / 路由 / NPU / 多模态

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#61218](https://github.com/sgl-project/sglang/pull/61218) | @pockers21 | hicache：直传 KV 合并连续页 |
| 🆕 [#61155](https://github.com/sgl-project/sglang/pull/61155) / [#61167](https://github.com/sgl-project/sglang/pull/61167) / [#61176](https://github.com/sgl-project/sglang/pull/61176) / [#61184](https://github.com/sgl-project/sglang/pull/61184) / [#61205](https://github.com/sgl-project/sglang/pull/61205) / [#61168](https://github.com/sgl-project/sglang/pull/61168) | hicache 六连 | DP 副本免 metadata server 独立文件 / NIXL 存储 conv-only Mamba 状态 / 本地 checkpoint 变更间隔离持久页 / load_back 以 LayerDoneCounter 生产者槽门控 / 失败辅助写保持 write-through 资格 / alloc_decode 先查两个 pool |
| 🆕 [#61231](https://github.com/sgl-project/sglang/pull/61231) / [#61336](https://github.com/sgl-project/sglang/pull/61336) / [#61331](https://github.com/sgl-project/sglang/pull/61331) | @ShangmingCai / @warrenzhu25 | router：冷 prefill 跨副本确定性 stripe / HashTree 每节点紧凑存储 + worker ID intern / sgl-kv-indexer tokio RwLock 分块扫描防饿死 |
| 🚧 [#61286](https://github.com/sgl-project/sglang/pull/61286) / [#61285](https://github.com/sgl-project/sglang/pull/61285) / [#61284](https://github.com/sgl-project/sglang/pull/61284) / [#61283](https://github.com/sgl-project/sglang/pull/61283) / [#61170](https://github.com/sgl-project/sglang/pull/61170) | NPU/KDA | glm5_next eager prefill 在飞层 NPU event 跑道限流 / GLM-5.3-Flash CP ReduceScatter embedding / KDA o_proj AllToAll interleave CP 输出路径 / 紧凑 ragged verify 融合 CuTeDSL kernel / strided Q/K L2-norm 融合 |
| 🆕 [#61144](https://github.com/sgl-project/sglang/pull/61144) / [#61137](https://github.com/sgl-project/sglang/pull/61137) / [#61148](https://github.com/sgl-project/sglang/pull/61148) / [#61114](https://github.com/sgl-project/sglang/pull/61114) | multimodal | 共置 IPC 成对只读 /dev/shm 特征缓存 / Qwen-VL 单帧 uint8 无损 patch 打包 / 高并发下限制 VLM 动态 VRAM 增长 / 视频+混合 M-RoPE 位置索引 NumPy 向量化 |
| 🆕 [#61311](https://github.com/sgl-project/sglang/pull/61311) / [#61305](https://github.com/sgl-project/sglang/pull/61305) | HiSparse | N-D int32 slot translation 融合进 KV cache / padded 投机 swap-in 行标记无效 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#61121](https://github.com/sgl-project/sglang/pull/61121) / [#61216](https://github.com/sgl-project/sglang/pull/61216) / [#61207](https://github.com/sgl-project/sglang/pull/61207) | **Hy4.1-flash Day-0** | 腾讯 Hy4.1-flash 当日支持（IndexPool/Engram cache + 融合 MLA/iHC kernel + `--engram-config` host 放置） |
| [#61224](https://github.com/sgl-project/sglang/pull/61224) | Qwen3.5/3.8 | 启用 full-attention loops |
| [#61263](https://github.com/sgl-project/sglang/pull/61263) | diffusion | SSA2 块稀疏视频注意力（含省略块补偿） |
| [#61097](https://github.com/sgl-project/sglang/pull/61097) / [#61098](https://github.com/sgl-project/sglang/pull/61098) / [#61127](https://github.com/sgl-project/sglang/pull/61127) | OCR | unlimited_ocr_v2 三连：attention+router 投影合一 GEMM / DASH 解码掩码扫描止于活跃块 / vision encoder CUDA graph 重放 |
| [#61095](https://github.com/sgl-project/sglang/pull/61095) / [#61111](https://github.com/sgl-project/sglang/pull/61111) / [#61162](https://github.com/sgl-project/sglang/pull/61162) | MiniMax | M3.1 本地算子与集合通信分离 / gfx950 稀疏页选择与单页 decode 开销削减 / M3 无工具请求文本模式 |
| [#61261](https://github.com/sgl-project/sglang/pull/61261) / [#61069](https://github.com/sgl-project/sglang/pull/61069) / [#61188](https://github.com/sgl-project/sglang/pull/61188) | IQuestLoopCoder | 混合 SWA KV pool / gate 权重加载修复 + loop-2 gate 融合 / 滑窗报告与 KV 层计数 |
| [#61203](https://github.com/sgl-project/sglang/pull/61203) | 新模型 | MiniCPM-o 5.5 支持 |
| [#61316](https://github.com/sgl-project/sglang/pull/61316) / [#61102](https://github.com/sgl-project/sglang/pull/61102) / [#61039](https://github.com/sgl-project/sglang/pull/61039) 🚧 / [#61197](https://github.com/sgl-project/sglang/pull/61197) 🚧 | 平台 | gfx1150/115x RDNA 3.5 Wave32 / MUSA dllm paged FA3 块扩展 / CPU graph 标准 DP / Gemma-4 TP+DP CPU graph |
| [#61057](https://github.com/sgl-project/sglang/pull/61057) ⚠️ | diffusion | #60903/#60906/#60907 三连昨日合入今日被撤（@BBuf） |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（10）

**[#27913](https://github.com/vllm-project/vllm-ascend/pull/27913) Mistral 5 Nano：Ascend 原生 MTP**　`✅`　`@do420`（昨日 🆕 今日合入）

用 checkpoint 自带 draft layer 实现顺序 MTP：继承 Core 的 MTP head/model/decoder forward，复用输入投影、checkpoint mapper 与 target embedding/LM head 共享，Nano 注意力与 MoE 层本地构建，两个 loader 用同一 TP 分片。

**[#26918](https://github.com/vllm-project/vllm-ascend/pull/26918) EPLB：GLM-5.2 / GLM-5.3 MoE DSA 加载冗余 MTP 专家权重**　`✅`　`@hualimin`

**[#27377](https://github.com/vllm-project/vllm-ascend/pull/27377) MLA prefill 掩蔽空 KV chunk——修重复感叹号（main 分支）**　`✅`　`@TYYTao`（昨日 🆕 今日合入；不同历史长度的请求共享 chunked MLA prefill 批时，空 range 输出被清零而 LSE 未写，Kimi-K3 会连续输出 `!`）

其余 DeepSeek 相关合入（文档/配方为主）：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28045](https://github.com/vllm-project/vllm-ascend/pull/28045) / [#28035](https://github.com/vllm-project/vllm-ascend/pull/28035) | @rikakuhi | DSv4.1-Flash 教程新增「固定接受长度与峰均负载比」基准设置说明 |
| [#28126](https://github.com/vllm-project/vllm-ascend/pull/28126) / [#28127](https://github.com/vllm-project/vllm-ascend/pull/28127) / [#28128](https://github.com/vllm-project/vllm-ascend/pull/28128) | @pgzddxx | DSpark A3 固定接受率基准文档三连（main/v0.34.0rc/recipe） |
| [#27857](https://github.com/vllm-project/vllm-ascend/pull/27857) | @chaosv598 | DSv4-Pro 950DT 双机/PD/Memcache 预设（1M 上下文 + 五 token DSpark） |
| [#28124](https://github.com/vllm-project/vllm-ascend/pull/28124) | @rikakuhi | 950DT PCP/wide-EP/pool 实验预设从 DSv4.1-Flash overlay 移除 |

### A2 · DeepSeek 相关 · 新提出（13）

**🆕 [#28345](https://github.com/vllm-project/vllm-ascend/pull/28345) / [#28346](https://github.com/vllm-project/vllm-ascend/pull/28346) / [#28347](https://github.com/vllm-project/vllm-ascend/pull/28347) / [#28348](https://github.com/vllm-project/vllm-ascend/pull/28348) / [#28080](https://github.com/vllm-project/vllm-ascend/pull/28080) HiFloat4 (HiF4) 量化家族 5 连**　`@ksiyuan`：公共接口 / W4A4 + DSpark 支持 / indexer C4 cache / W4A8_HIF4_MXFP8 量化

**🆕 [#28115](https://github.com/vllm-project/vllm-ascend/pull/28115) [Model] GLM-5.4 target 模型与 Loop attention 上 Ascend**　`@bnbryan`

**🆕 [#28130](https://github.com/vllm-project/vllm-ascend/pull/28130) [DS] DeepSeek-V4.1：PrefillLayerWindow 限界在飞 eager PCP prefill attention 层**　`@colorful-lollipop`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28132](https://github.com/vllm-project/vllm-ascend/pull/28132) | @colorful-lollipop | DSv4.1：启动期预编译融合 indexer QW prologue 模板 |
| 🆕 [#28173](https://github.com/vllm-project/vllm-ascend/pull/28173) | @muma378 | 大 eager 步在 CPU 上批处理 shared MXFP8 Engram 查找 |
| 🚧 [#28163](https://github.com/vllm-project/vllm-ascend/pull/28163) | @zouyida2052 | Engram：DSv4.1 Mooncake CPU offload |
| 🚧 [#28289](https://github.com/vllm-project/vllm-ascend/pull/28289) | @shiyuan680 | RLHF：DSv4.1 MXFP8 权重重载修复 + E2E 覆盖 |
| 🆕 [#28251](https://github.com/vllm-project/vllm-ascend/pull/28251) | @QwertyJack | 前端：DSv4.1 leading system prompt 渲染修复 |
| 🆕 [#28234](https://github.com/vllm-project/vllm-ascend/pull/28234) | @yancqiang | SFA：NoPE 稀疏 MLA 输出未写行清零 |

### B1 · 公共模块 · 已合入（精选）

**[#28083](https://github.com/vllm-project/vllm-ascend/pull/28083) HY4 Flash：layerwise KV cache pooling 支持**　`✅`　`@CXY-Katrina`

**[#28167](https://github.com/vllm-project/vllm-ascend/pull/28167) SpecDecode：HY4.1 BF16 DFly 六查询验证**　`✅`　`@jiajinzhu2`

**[#28072](https://github.com/vllm-project/vllm-ascend/pull/28072) / [#28049](https://github.com/vllm-project/vllm-ascend/pull/28049) Mistral 5：Nano/Flash 图像输入 (7/N) 与 Flash 文本生成 (6/N)**　`✅`　`@tgrhn` / `@do420`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28061](https://github.com/vllm-project/vllm-ascend/pull/28061) / [#28059](https://github.com/vllm-project/vllm-ascend/pull/28059) ✅ | @GDzhu01 | MegaMoE DP 同步在 A2/A3 上恢复（昨日 🆕） |
| [#28017](https://github.com/vllm-project/vllm-ascend/pull/28017) ✅ / [#27484](https://github.com/vllm-project/vllm-ascend/pull/27484) | HY4 | target 模型 EPLB 上 950DT（昨日 🆕）/ FlashInfer-Ascend KeyPoolNorm + PoolKeyIndexer（A5） |
| [#28005](https://github.com/vllm-project/vllm-ascend/pull/28005) ✅ / [#27996](https://github.com/vllm-project/vllm-ascend/pull/27996) ✅ / [#27497](https://github.com/vllm-project/vllm-ascend/pull/27497) ✅ / [#27502](https://github.com/vllm-project/vllm-ascend/pull/27502) ✅ / [#27516](https://github.com/vllm-project/vllm-ascend/pull/27516) ✅ / [#27675](https://github.com/vllm-project/vllm-ascend/pull/27675) ✅ | 昨日/前日 🆕 今日 ✅ | SFA 清零未写行 / NPU worker 生命周期交 GPUWorker / 细粒度查找跳过 HBM 缓存哈希 / layerwise offload 本地 APC 以前缀为界 / EPLB STAIR rank 与跨节点传输限 / PCP input 复用在 target 与 draft 捕获间排序 |
| [#28029](https://github.com/vllm-project/vllm-ascend/pull/28029) | @drslark | SpecDecode：DFlash QuaRot 对齐与 tied target 权重查找简化 |
| [#28103](https://github.com/vllm-project/vllm-ascend/pull/28103) / [#28214](https://github.com/vllm-project/vllm-ascend/pull/28214) | 基建 | A5 镜像安装 FlashInfer Ascend / 稀疏 KV offload 与旧 C8 量化加弃用警告 |
| [#27890](https://github.com/vllm-project/vllm-ascend/pull/27890) / [#27715](https://github.com/vllm-project/vllm-ascend/pull/27715) / [#27784](https://github.com/vllm-project/vllm-ascend/pull/27784) | 修复 | AscendConfig 提前复用 vLLM 校验 / detector 模块潜 import 环 / MXFP8 Engram dequant tl.where 用布尔条件 |
| [#27245](https://github.com/vllm-project/vllm-ascend/pull/27245) | attention | 因果 FIA 滑窗计入当前 token（2/N） |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#28323](https://github.com/vllm-project/vllm-ascend/pull/28323) 负载均衡代理支持 PD 节点容错**　`@hongweiyi2026`

**🆕 [#28253](https://github.com/vllm-project/vllm-ascend/pull/28253) 独立 KV cache offload 算子 + Host SDMA H2D 传输**　`@Fencyee`

**🚧 [#28312](https://github.com/vllm-project/vllm-ascend/pull/28312) GLM-5.4：context parallelism + MTP draft replay + EPLB（R06）**　`@vrooml`

#### @colorful-lollipop 基础设施 10 连

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28139](https://github.com/vllm-project/vllm-ascend/pull/28139) | @colorful-lollipop | Scheduler：thin-wrapper PrefillPackingScheduler（整请求打包 + 均衡 chunk 切分） |
| 🆕 [#28138](https://github.com/vllm-project/vllm-ascend/pull/28138) / [#28134](https://github.com/vllm-project/vllm-ascend/pull/28134) | @colorful-lollipop | MoE：4-rank UB 域交换原语 + 流水化 AG combine / A5 上 950PR 跨 UB 域 flat MC2 防护 |
| 🆕 [#28136](https://github.com/vllm-project/vllm-ascend/pull/28136) / [#28135](https://github.com/vllm-project/vllm-ascend/pull/28135) / [#28133](https://github.com/vllm-project/vllm-ascend/pull/28133) | @colorful-lollipop | Mooncake：Push 小 delta 自适应层合并 / 可配置传输协议与 RDMA 设备名 / store 建立线程本地 NUMA 绑定 |
| 🆕 [#28131](https://github.com/vllm-project/vllm-ascend/pull/28131) | @colorful-lollipop | MoE：W4A8MXFP/W4A4MXFP 激活提前到非 SP PCP AllGather 前量化 |
| 🆕 [#28137](https://github.com/vllm-project/vllm-ascend/pull/28137) | @colorful-lollipop | Profiler：torch_npu 数据简化 opt-in 开关 |

#### GLM-5.4 / KV Pool / Qwen 内核 / spec

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28293](https://github.com/vllm-project/vllm-ascend/pull/28293) / 🚧 [#28164](https://github.com/vllm-project/vllm-ascend/pull/28164) / 🚧 [#28254](https://github.com/vllm-project/vllm-ascend/pull/28254) | GLM-5.4 | PP 展开执行槽 / loop passes 四级流水交错 / 分离 prefill + 跨层 KV 复用 |
| 🆕 [#28259](https://github.com/vllm-project/vllm-ascend/pull/28259) / [#28266](https://github.com/vllm-project/vllm-ascend/pull/28266) / [#28271](https://github.com/vllm-project/vllm-ascend/pull/28271) / [#28272](https://github.com/vllm-project/vllm-ascend/pull/28272) / [#28273](https://github.com/vllm-project/vllm-ascend/pull/28273) / [#28274](https://github.com/vllm-project/vllm-ascend/pull/28274) / [#28276](https://github.com/vllm-project/vllm-ascend/pull/28276) / [#28270](https://github.com/vllm-project/vllm-ascend/pull/28270) / [#28268](https://github.com/vllm-project/vllm-ascend/pull/28268) / [#28267](https://github.com/vllm-project/vllm-ascend/pull/28267) | @caimingshuo | KV Pool/WeightTransfer 十连：事件保留已接受投机 token / 本地拒绝 reset 时保留 pending 块事件 / 跨 TP 保留 lookahead token / 共享 KV 读不越未发布本地 save / 可读性探测失败后兄弟请求仍可存前缀 / 排队接收取消时释放 PD handoff pin / SSIM 顶嵌入被逐出时复用合格替代 / IPC 更新失败停止 peer trainer / HCCL+NPU IPC 打包跨步单例 shard / Memcache 批共享 encoder embedding 只取一次 |
| 🆕 [#28188](https://github.com/vllm-project/vllm-ascend/pull/28188) / [#28194](https://github.com/vllm-project/vllm-ascend/pull/28194) / [#28176](https://github.com/vllm-project/vllm-ascend/pull/28176) / [#28175](https://github.com/vllm-project/vllm-ascend/pull/28175) / [#28220](https://github.com/vllm-project/vllm-ascend/pull/28220) / [#28171](https://github.com/vllm-project/vllm-ascend/pull/28171) / [#28247](https://github.com/vllm-project/vllm-ascend/pull/28247) / [#28341](https://github.com/vllm-project/vllm-ascend/pull/28341) / [#28342](https://github.com/vllm-project/vllm-ascend/pull/28342) / [#28343](https://github.com/vllm-project/vllm-ascend/pull/28343) | Qwen 内核 | 融合 GDN prepare+共享 gate-add+QSA store / gated LayerNorm 持久连续 token 路径 / QSA 压缩缓存 2D 4-tap burst（5.3×）/ split_qkv_rmsnorm_mrope 2D gate + 直接半旋转 / PLE prefill conv 持久调度 + 3-tap 移位寄存器 / TextGatedResidual 2D-burst opt-in / MMRS 回退 GEMM 写零尾 TP 对齐缓冲免逐层 pad cat / 4x-DMA HC combine_final + 延迟 SharedExpert 融合 / QSA 持久 2 幂 index packing + 早退组压缩 / A3 HyperConnection CV-fusion + 多流流水线 |
| 🆕 [#28340](https://github.com/vllm-project/vllm-ascend/pull/28340) / [#28183](https://github.com/vllm-project/vllm-ascend/pull/28183) / 🚧 [#28156](https://github.com/vllm-project/vllm-ascend/pull/28156) / [#28154](https://github.com/vllm-project/vllm-ascend/pull/28154) | GDN | K-first fla_gdn_prefill + 零拷贝混合批切片 + 异步 H2D index race 修复 / 连续混合 spec/非 spec 批免 GatherV2/IndexPutV2 / 950 上 LeapQuant recurrent state（opt-in）/ 950 输入准备 + 门控 norm launch 开销削减 |
| 🆕 [#28296](https://github.com/vllm-project/vllm-ascend/pull/28296) / [#28161](https://github.com/vllm-project/vllm-ascend/pull/28161) / [#28160](https://github.com/vllm-project/vllm-ascend/pull/28160) / 🚧 [#28299](https://github.com/vllm-project/vllm-ascend/pull/28299) / 🚧 [#28093](https://github.com/vllm-project/vllm-ascend/pull/28093) | spec | 多步投机器 QSA draft decode metadata 就地更新 / A5 启用 FUSED_CATEGORICAL_SAMPLING / spec-decode 步不被长 prefill 阈值封顶 / 投机前向 benchmark 支持 / AR 投机 attention metadata 准备简化 |
| 🆕 [#28165](https://github.com/vllm-project/vllm-ascend/pull/28165) / [#28295](https://github.com/vllm-project/vllm-ascend/pull/28295) / [#28147](https://github.com/vllm-project/vllm-ascend/pull/28147) / [#28309](https://github.com/vllm-project/vllm-ascend/pull/28309) / [#28355](https://github.com/vllm-project/vllm-ascend/pull/28355) / [#28207](https://github.com/vllm-project/vllm-ascend/pull/28207) / [#28339](https://github.com/vllm-project/vllm-ascend/pull/28339) | MoE/量化 | A5 MegaMoE topkIds=-1 跳过 padding 行 / MiniMax M3 NZ 权重策略扩到 MegaMoE shared experts/LM head/DSpark Markov W2 / M3 DSpark 激活跨 PP 分片 / packed MXFP4 expert 可选 A4/A8/A16 / W4A4 MXFP4 动态激活量化 round_mode 可配 / EPLB 逐专家 MXFP8 权重 / W8A8 MoE init_routing 免冗余 cumsum |
| 🆕 [#28353](https://github.com/vllm-project/vllm-ascend/pull/28353) / [#28332](https://github.com/vllm-project/vllm-ascend/pull/28332) / [#28192](https://github.com/vllm-project/vllm-ascend/pull/28192) / [#28226](https://github.com/vllm-project/vllm-ascend/pull/28226) / [#28215](https://github.com/vllm-project/vllm-ascend/pull/28215) / [#28168](https://github.com/vllm-project/vllm-ascend/pull/28168) / [#28326](https://github.com/vllm-project/vllm-ascend/pull/28326) / [#28333](https://github.com/vllm-project/vllm-ascend/pull/28333) | Triton 修复 | Lightning Attention prefill 衰减 off-by-one / 跨块衰减+特征分裂+因果 NaN / indexer 与 MiniMax cache INT8 舍入 / Qwen C8 KV、MXFP4 indexer、PLE lookup 尊重 stride / FLA [B,H,T] 衰减/beta 索引 / swiglu_quant 1.07–1.88×+零 scale 防护+宽 K UB 崩溃 / fla_npu import 错误延迟到调用 / HiSparse invalidate_kernel 原子 min 防 RMW race |
| 🆕 [#28282](https://github.com/vllm-project/vllm-ascend/pull/28282) / [#28146](https://github.com/vllm-project/vllm-ascend/pull/28146) / [#28098](https://github.com/vllm-project/vllm-ascend/pull/28098) / [#28178](https://github.com/vllm-project/vllm-ascend/pull/28178) / 🚧 [#28284](https://github.com/vllm-project/vllm-ascend/pull/28284) / 🚧 [#28185](https://github.com/vllm-project/vllm-ascend/pull/28185) | KV offload | AscendStore 强制 KVCacheConfig / 只租 AscendStore+Mooncake 恢复的滑窗 / 混合 Mamba 查找注入 shared_prefix_boundary / pageable 共享 offload mmap 免 NUMA 迁移 / 异步 SSD 预取调度优化 / NPUOffloadingWorker 加急传输专用 load handler |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#28224](https://github.com/vllm-project/vllm-ascend/pull/28224) / [#28222](https://github.com/vllm-project/vllm-ascend/pull/28222) / [#28291](https://github.com/vllm-project/vllm-ascend/pull/28291) ⚠️ | 回退三连 | A6 build 脚手架（#27298，12-23 刚合入）、#25747、「适配 vLLM main c966421b」当日合入当日回退 |
| [#28091](https://github.com/vllm-project/vllm-ascend/pull/28091) | kernel | Mamba-2 / EKA-1 Mixer2RMSNormGated 融合并限界 UB tiling |
| [#28246](https://github.com/vllm-project/vllm-ascend/pull/28246) | 310P | 异步调度 + chunked prefill 下首 token 错误修复 |
| [#28129](https://github.com/vllm-project/vllm-ascend/pull/28129) / [#28225](https://github.com/vllm-project/vllm-ascend/pull/28225) | 修复 | batch_invariant_ops 适配 PyTorch 2.13（+v0.34.0 backport） |
| [#28279](https://github.com/vllm-project/vllm-ascend/pull/28279) / [#28162](https://github.com/vllm-project/vllm-ascend/pull/28162) | Qwen4 | token-keyed ACL graph 重放批回退 eager / ModelSlim 量化 checkpoint MTP draft 加载失败修复 |
| [#28237](https://github.com/vllm-project/vllm-ascend/pull/28237) / [#28239](https://github.com/vllm-project/vllm-ascend/pull/28239) | Qwen | MegaGDN 投机解码支持 TP2/TP4（A3，同题双 PR） |
| [#28327](https://github.com/vllm-project/vllm-ascend/pull/28327) / [#28190](https://github.com/vllm-project/vllm-ascend/pull/28190) 🚧 / [#28177](https://github.com/vllm-project/vllm-ascend/pull/28177) 🚧 | attention | SparseFlashMlaVllm A5 优化 / 全有效 CSA 行跳过二分查找 / FA3 metadata 与 tiling 未变批复用 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
