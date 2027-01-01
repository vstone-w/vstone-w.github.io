---
title: "sglang & vllm-ascend PR 日报 2027-01-01"
date: 2027-01-01 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-31 08:00 → 2027-01-01 08:00（UTC+8，周四，元旦）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 330 | 200 | 35 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 123 | 87 | 16 |

- **sgl-project/sglang**（年末合并潮，合入 200 创纪录）：**DSv4.1 DP 视觉编码器默认开启**、**NPU DSA 消除 seq_lens D2H 同步**、**HiCache direct_kernel IO 后端（MLA/DSA 池）**与融合 MLA FP8 cast 扩展到零 RoPE 宽度合入；MLU DSA 投机解码、DSv4 topk_v2 TopKSplit 落地。🚧 端：**FP8 keys + FP4 values Triton KV cache**、DSv4.1-Flash 上 gfx1250、dspark NVFP4 draft head SM120；@zcnrex 跨年 30+ 连冲刺、@hachimitu-6221 Blackwell 256-bit 内核 10 连合入。
- **vllm-project/vllm-ascend**：**28-Cube Ascend 950DT 合入 main 并 cherry-pick 进 v0.36.0rc**（DeepGEMM MegaMHC/MegaMoE + DeepEP Engram）；DSv4.1 KVCacheGroup 迁移系列与 token-interleaved MLA 布局推进；Kimi K3 DSpark draft FA3 落地。🚧 端：GLM-5.3-Flash DeepGEMM MegaMHC on 950、DSv4.1 FlashInfer MLA 投影融合、零宿主同步 suffix→draft 级联；**kv_cache_compat 删除、KVCacheGroup 切换完成**。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（14）

**[#62815](https://github.com/sgl-project/sglang/pull/62815) deepseek-v4.1：DP 视觉编码器默认开启 + 延迟 IPC/VMM 租约 + 零同步 span**　`✅`　`@mickqian`（12-29 🆕，今日合入）

DSv4.1 视觉塔（ViT+Aligner 约 926 MiB BF16）本就按 TP 复制——#60534 加了数据并行编码路径后，此 PR 把 `--mm-enable-dp-encoder` 默认打开并消除同步 span，多图高并发下视觉编码不再随 TP 劣化。

**[#58695](https://github.com/sgl-project/sglang/pull/58695) [NPU] dsa：消除 seq_lens D2H 同步并精简 AscendDSAAttnBackend 元数据**　`✅`　`@IceShip423`

默认启用 mirrorless（`needs_cpu_seq_lens=False`）执行，decode 不再每步等 seq_lens 回读；同时删掉重复的父/子设置与未用的 dense MLA/FIA 路径。

**[#48340](https://github.com/sgl-project/sglang/pull/48340) hicache：MLA/DSA 池新增 direct_kernel IO 后端**　`✅`　`@nvjullin`

HiCache 的 `direct` 后端每次传输前要同步 token 槽索引到 CPU 并按 (page, layer) 逐条建拷贝描述符——GLM-5.x/DSv3.2 这类带 DSA indexer 的 MLA 模型上 host 侧开销主导传输（每页每层约 0.5 µs CPU 下发）。`page_row` 布局的 `direct_kernel` 后端用单个 kernel 消掉这笔开销。

**[#62675](https://github.com/sgl-project/sglang/pull/62675) attention：融合 MLA FP8 cast 扩展到零 RoPE 宽度**　`✅`　`@sam123456598`（昨日 🆕，今日合入）

#61882 的融合 MLA Q/KV FP8 cast 此前要求非零 RoPE 宽度——GLM-5.3-Flash 这类无 RoPE 维度的模型仍走分离转换拷贝；现在编译期跳过 RoPE 载入/存储。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#63336](https://github.com/sgl-project/sglang/pull/63336) ✅ | @jybsuper | post_reorder_deepgemm 启动网格优化 + TOPK constexpr 特化（昨日 🆕） |
| [#63089](https://github.com/sgl-project/sglang/pull/63089) ✅ | @Cao-Xing-Yu | SM90 逐 token 稀疏 MLA prefill tile 按 Triton 3.9 重调——修 torch 2.15 升级后约 40% 的回退（昨日 🆕） |
| [#61060](https://github.com/sgl-project/sglang/pull/61060) ✅ | @BBuf | DSv4 topk_v2：TopKSplit 两遍路径开放到非集群 CUDA GPU（昨日 🆕） |
| [#62045](https://github.com/sgl-project/sglang/pull/62045) ✅ | @chenxb002 | [MLU] DSA 投机解码：DSv3.2/GLM-5.2 单次前向验证 draft 链（昨日 🆕 卡片） |
| [#62034](https://github.com/sgl-project/sglang/pull/62034) ✅ | @ychu824 | deepseek_ocr：本地 tile 按 vision tower dtype 编码——修 `--dtype float16` 一页 A4 即崩（昨日 🆕） |
| [#59099](https://github.com/sgl-project/sglang/pull/59099) | @xiongkai666 | BF16 单遍 TileLang 注意力掩蔽 KV 行清零（row-0 NaN 第三连，跟进 #44541/#58103） |
| [#58101](https://github.com/sgl-project/sglang/pull/58101) | @phphlio1 | DSv4.1：compact verify 图选择改用 committed 长度（58+6 不再错选 fallback 图） |
| [#53316](https://github.com/sgl-project/sglang/pull/53316) | @Vinsmoke86 | sail：MegaMoE 融合 MoE 与 MegaGate 路由 [6/N] |
| [#53966](https://github.com/sgl-project/sglang/pull/53966) | @Oasis-Git | model_executor：VerifyMetadataRunner 把图捕获的 target-verify 元数据准备与计算重叠 |
| [#61415](https://github.com/sgl-project/sglang/pull/61415) | @zhaoan12-prc | [AMD] GLM-5.x：gfx950 上单 launch MoE 前端 + EP 下条带 shared-expert 融合 |

### A2 · DeepSeek 相关 · 新提出（21）

**🆕 [#63547](https://github.com/sgl-project/sglang/pull/63547) deepseek_v41：SM12x 上 dense GEMM 默认走 flashinfer_cutlass MXFP8**　`@rynwang`

**🚧 [#63442](https://github.com/sgl-project/sglang/pull/63442) [AMD] deepseek_v4：DeepSeek-V4.1-Flash 登陆 gfx1250**　`@kkHuang-amd`

**🚧 [#63599](https://github.com/sgl-project/sglang/pull/63599) Triton KV cache：FP8 keys + FP4 values**　`@zupengwang`

**🆕 [#63685](https://github.com/sgl-project/sglang/pull/63685) [Ascend] attention：DSv4.1 静态 verify metadata 捕获进 NPUGraph（A2/A3）**　`@xiedeyantu`

**🚧 [#63412](https://github.com/sgl-project/sglang/pull/63412) [NVIDIA] dspark：SM120 上 opt-in NVFP4 draft head**　`@Noir-Lime`（呼应 12-28 #61265 的 Mistral 版）

#### @zcnrex 跨年冲刺（DS 部分）

| PR | 要点 |
| --- | --- |
| 🆕 [#63591](https://github.com/sgl-project/sglang/pull/63591) | dsv4：稀疏 C4 缓冲用压缩注意力元数据初始化 |
| 🆕 [#63587](https://github.com/sgl-project/sglang/pull/63587) | dspark：prefill SWA ring 位置单 Triton launch 构建 |
| 🆕 [#63648](https://github.com/sgl-project/sglang/pull/63648) | dsv4：topk_bf16_small 载入合并 + 修 PDL/空批 |
| 🆕 [#63655](https://github.com/sgl-project/sglang/pull/63655) | FP4-MX 前缀反量化融入 Triton tree verification |
| 🆕 [#63600](https://github.com/sgl-project/sglang/pull/63600) | draft 执行期间保留 target indexer 捕获 |
| 🆕 [#63590](https://github.com/sgl-project/sglang/pull/63590) / [#63588](https://github.com/sgl-project/sglang/pull/63588) / [#63578](https://github.com/sgl-project/sglang/pull/63578) | GDN verify arena 索引表单遍构建 / EAGLE 树接受行单遍紧凑化 / 块验证跳过无用残差质量归约 |

#### 修复与其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63653](https://github.com/sgl-project/sglang/pull/63653) | @zupengwang | DSv4.1 投机解码检查对齐 + KV move 限制说明 |
| 🆕 [#63453](https://github.com/sgl-project/sglang/pull/63453) / [#63451](https://github.com/sgl-project/sglang/pull/63451) | @phphlio1 | HiCache 按 token 跨层上报 DSv4 host pool 容量 / hisparse 检查逻辑池的 DSv4 decode 容量 |
| 🆕 [#63450](https://github.com/sgl-project/sglang/pull/63450) | @phphlio1 | sglang-processor：丢弃未声明与被禁用的 DSv4/V4.1 tool calls |
| 🆕 [#63370](https://github.com/sgl-project/sglang/pull/63370) | @fingermelody | DS streaming 消除 O(n²) invoke 重扫 |
| 🆕 [#63518](https://github.com/sgl-project/sglang/pull/63518) | @phphlio1 | responses：引擎拒绝的流返回 HTTP 400 |
| 🆕 [#63636](https://github.com/sgl-project/sglang/pull/63636) | @DarkSharpness | deep_select：-inf 尾部越界与零初始化 launch attrs 修复 |
| 🆕 [#63366](https://github.com/sgl-project/sglang/pull/63366) | @AkiYangDev | [NPU] AscendOps prefill 逐 token 应用视觉路由 bias |

### B1 · 公共模块 · 已合入（精选）

**[#63264](https://github.com/sgl-project/sglang/pull/63264) + [#63265](https://github.com/sgl-project/sglang/pull/63265) diffusion：运行时跟随空闲显存（OOM 回退）+ 启动期自动驻留编排与两点黑盒探测**　`✅`　`@mickqian`（12-29 🆕，今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| @hachimitu-6221 ✅ | Blackwell 256-bit 十连 | [#63409](https://github.com/sgl-project/sglang/pull/63409) fused_fp8_qkv_kv_cache 平坦向量化 / [#63408](https://github.com/sgl-project/sglang/pull/63408) e2m1x2 PTX MXFP4 反量化 / [#63407](https://github.com/sgl-project/sglang/pull/63407) MiniMax NVFP4 KV-index 256-bit 写 / [#63406](https://github.com/sgl-project/sglang/pull/63406) ue8m0_scatter v16 / [#63405](https://github.com/sgl-project/sglang/pull/63405)+[#63404](https://github.com/sgl-project/sglang/pull/63404) 量化持久路径 / [#63403](https://github.com/sgl-project/sglang/pull/63403)+[#63401](https://github.com/sgl-project/sglang/pull/63401) mxfp8 量化双路 / [#63400](https://github.com/sgl-project/sglang/pull/63400) FP8 块 GEMV 集群归约 / [#63253](https://github.com/sgl-project/sglang/pull/63253) NVFP4 PLE ngram 融合查找 |
| [#62381](https://github.com/sgl-project/sglang/pull/62381) ✅ / [#63372](https://github.com/sgl-project/sglang/pull/63372) ✅ | @hnyls2002 | per-runner execution_config（昨日 🆕）/ 跨步 spec_info 状态入池化 relay 表（昨日 🆕） |
| [#62900](https://github.com/sgl-project/sglang/pull/62900) / [#62904](https://github.com/sgl-project/sglang/pull/62904) | @Julian-Zhu-Coder | EAGLE retrieval 初始化并入树构建 / gguf top-8 路由加权+归约 CUDA 融合 |
| [#62908](https://github.com/sgl-project/sglang/pull/62908) / [#62898](https://github.com/sgl-project/sglang/pull/62898) | @metamergebot | PD 分离：SWA 状态非阻塞 pinned 元数据回读 + 延迟 decode 发布 / decode 无 retract 备份时按整窗口 hold back |
| [#63127](https://github.com/sgl-project/sglang/pull/63127) / [#61526](https://github.com/sgl-project/sglang/pull/61526) / [#63452](https://github.com/sgl-project/sglang/pull/63452) ✅ | @metamergebot / @nvsamlu / @zanes-ops | 等待 prefill 负载把确认 storage span 前的 prompt 计为缓存 / 统一显存下准入长 prompt / live_update 阶段标记函数定义处声明（highest-priority，昨日 🆕） |
| [#62446](https://github.com/sgl-project/sglang/pull/62446) / [#61652](https://github.com/sgl-project/sglang/pull/61652) / [#61653](https://github.com/sgl-project/sglang/pull/61653) / [#63418](https://github.com/sgl-project/sglang/pull/63418) | kernel | RTX 6000D block-FP8 配置 / Blackwell MXFP4 prefill MoE 泛化到 TP/EP + decode 到 M=512 / SM 分区宏波 NVLS pull AR + AttnRes 融合 / H100 E=512 MoE down 投影调优 |
| [#62221](https://github.com/sgl-project/sglang/pull/62221) / [#62142](https://github.com/sgl-project/sglang/pull/62142) / [#62065](https://github.com/sgl-project/sglang/pull/62065) / [#62075](https://github.com/sgl-project/sglang/pull/62075) | 修复/优化 | GLM-4 MoE 融合 shared expert 按 1/EP 缩放 / FlashInfer sentinel dispatch 小批 BF16/FP16 / ergo 推理边界裁 stop / DFlash Mamba commit 免 Triton 重编译 |

### B2 · 公共模块 · 新提出（精选）

**🆕 WeightCache 三连（@Shunkangz）**：[#63205](https://github.com/sgl-project/sglang/pull/63205) Qwen3 MoE VMM 快照（静态 EP + dense FP16）/ [#63503](https://github.com/sgl-project/sglang/pull/63503) 从字节存储直接打包 VMM 槽位 / [#63505](https://github.com/sgl-project/sglang/pull/63505) 小张量批量 load-diff 指针表检查

**🆕 [#63711](https://github.com/sgl-project/sglang/pull/63711) / [#63710](https://github.com/sgl-project/sglang/pull/63710) hicache：host 后端可拒绝备份与加载 / 分配前选择 host pool 类**　`@Jiminator`

**🆕 [#63616](https://github.com/sgl-project/sglang/pull/63616) / [#63597](https://github.com/sgl-project/sglang/pull/63597) SID beam search：completion 端点暴露原生实现 / 调度步间重载 SID beam trie 目录**　`@zupengwang`

#### @zcnrex 冲刺（其余）

| PR | 要点 |
| --- | --- |
| 🆕 [#63607](https://github.com/sgl-project/sglang/pull/63607) / [#63604](https://github.com/sgl-project/sglang/pull/63604) / [#63603](https://github.com/sgl-project/sglang/pull/63603) / [#63602](https://github.com/sgl-project/sglang/pull/63602) / [#63601](https://github.com/sgl-project/sglang/pull/63601) | FlashAttention draft extend metadata 图重放期融合 / 跳过无用最终 EAGLE 选择并融合 hot-token 映射 / TRT-LLM FP8 prefill 图跳过 padded 路由 / 宽 CUDA verify 行拆分 + shard argmax 融合 / SM100/103 GDN 用 FlashInfer 索引化 prefill 状态 |
| 🆕 [#63596](https://github.com/sgl-project/sglang/pull/63596) / [#63593](https://github.com/sgl-project/sglang/pull/63593) / [#63583](https://github.com/sgl-project/sglang/pull/63583) / [#63581](https://github.com/sgl-project/sglang/pull/63581) / [#63579](https://github.com/sgl-project/sglang/pull/63579) / [#63586](https://github.com/sgl-project/sglang/pull/63586) / [#63580](https://github.com/sgl-project/sglang/pull/63580) / [#63585](https://github.com/sgl-project/sglang/pull/63585) / [#63582](https://github.com/sgl-project/sglang/pull/63582) | grammar 统一块跳过 / DFlash mask embedding cast 与 selector 路径复用 / DFlash 跨 draft 前向复用非 padding token 数 / EAGLE 图输出拷入最终表 / OCR n-gram 扫描提速 / prefill decode 间隔随排队自适应 / whisper 权重流式加载 / TinyVideoDecoder 帧打包 / 渐进分辨率半谱逆 FFT |
| 🆕 [#63679](https://github.com/sgl-project/sglang/pull/63679) / [#63661](https://github.com/sgl-project/sglang/pull/63661) | scheduler：FCFS 与 LPM 优先级排序下沉 Rust / LPM 竞争风险有界计算 |

#### mem_cache / PD 分离 / Mistral 5

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63619](https://github.com/sgl-project/sglang/pull/63619) / [#63618](https://github.com/sgl-project/sglang/pull/63618) / [#63709](https://github.com/sgl-project/sglang/pull/63709) | @alphabetc1 / @metamergebot | PageInterleavePoolAllocator 按页粒度循环取用 / 已缓存 finish 插入走 refresh_cached_path 快路径 / 请求要求时保留额外 SWA checkpoint |
| 🆕 [#63672](https://github.com/sgl-project/sglang/pull/63672) / [#63610](https://github.com/sgl-project/sglang/pull/63610) / [#63608](https://github.com/sgl-project/sglang/pull/63608) / [#63513](https://github.com/sgl-project/sglang/pull/63513) / [#63504](https://github.com/sgl-project/sglang/pull/63504) | hicache | 终止最后一个 decode 前栅栏在途 KV 备份 / LRUFileEvictor 替换时计净字节 / 跳过零长 kvcacheio kernel / 混合前缀查找按需探测文件组件 / 跨 PP 削减 Mooncake 页命中 |
| 🆕 [#63676](https://github.com/sgl-project/sglang/pull/63676) / [#63434](https://github.com/sgl-project/sglang/pull/63434) | PD 分离 | decode KV offload 免逐步全 token 拷贝 / NIXL DCP 重排下保持 PP 层 span |
| 🆕 [#63636](https://github.com/sgl-project/sglang/pull/63636) – [#63640](https://github.com/sgl-project/sglang/pull/63640) | @NickLucche | Mistral 5 四连：clamped_relu2+MXFP8 swizzled 量化融合 / routed latent all-reduce 与 fc2_norm 融合 / B200 W4A8 CuTe-DSL MoE 预调 fallback tactics / Shortcut MoE 重叠用有界图节点优先级与 green contexts |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#63674](https://github.com/sgl-project/sglang/pull/63674) / [#63675](https://github.com/sgl-project/sglang/pull/63675) / [#63682](https://github.com/sgl-project/sglang/pull/63682) ⚠️ | diffusion 拉锯 | SM100 cuBLASLt 与 SenseNova-U1 两连昨日合入今日回退，#63682 当日重提 |
| [#63466](https://github.com/sgl-project/sglang/pull/63466) – [#63492](https://github.com/sgl-project/sglang/pull/63492) | AMD gfx1250 大潮 🚧 @dorado269 ~25 连 | QSA MQA scoring、GDN chunk/归一化、Mamba 状态散射、FP8 KV 写融合、Quark 逐通道 FP8、hicache Mamba 拷贝分流等 |
| [#63433](https://github.com/sgl-project/sglang/pull/63433) / [#63395](https://github.com/sgl-project/sglang/pull/63395) / [#63382](https://github.com/sgl-project/sglang/pull/63382) / [#63368](https://github.com/sgl-project/sglang/pull/63368) 🚧 | JIT 边界加固 @DarkSharpness 4 连 | Core Attention/MLA/DSA/KV-Cache/HiCache、Kimi-K3/Inkling/Muse Spark、Diffusion/Multimodal-Gen、GEMM/量化/路由/LoRA/EPLB |
| [#63440](https://github.com/sgl-project/sglang/pull/63440) ⚠️ | Intel | #62369（量化 MoE prefill 调度三连）当日合入当日回退 |
| [#63662](https://github.com/sgl-project/sglang/pull/63662) / [#63397](https://github.com/sgl-project/sglang/pull/63397) / [#63631](https://github.com/sgl-project/sglang/pull/63631) / [#63630](https://github.com/sgl-project/sglang/pull/63630) / [#63692](https://github.com/sgl-project/sglang/pull/63692) | 其他 | Ideogram SP 序列分片与 SP 配方 / Anthropic opt-in message threads / Keenable 网页搜索 / 引擎镜像向后兼容 ENTRYPOINT / Granian 3 HTTP/2 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（4）

**[#29530](https://github.com/vllm-project/vllm-ascend/pull/29530) [A5] 28-Cube Ascend 950DT 支持 DeepGEMM MegaMHC/MegaMoE 与 DeepEP Engram**　`✅`　`@QwertyJack`（昨日 🚧 卡片，今日合入并 cherry-pick 进 v0.36.0rc [#29661](https://github.com/vllm-project/vllm-ascend/pull/29661)）

把 Ascend 950DT（A5）从 32 核/36 核泛化到 28 核（`Ascend950DT_9572`，28 AIC / 56 AIV，L0 full-mesh）：共享 Cube 核 helper + DeepGEMM MegaMHC 走 `get_n...` 维度推导，MegaMoE 与 DeepEP Engram 同步适配。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#28967](https://github.com/vllm-project/vllm-ascend/pull/28967) ✅ | @Hartwell666 | 只上报本地加载的 DeepSeek expert 权重——EP 下跨 rank 误报曾让直接重载完整性检查拒绝完整本地更新（12-29 🚧） |
| [#28802](https://github.com/vllm-project/vllm-ascend/pull/28802) ✅ | @QwertyJack | 移除过时 Qwen3.5 MTP forward backport 与死 GDN helper（12-29 🆕） |

### A2 · DeepSeek 相关 · 新提出（12）

**🆕 [#29661](https://github.com/vllm-project/vllm-ascend/pull/29661) 28 核 950DT cherry-pick 进 v0.36.0rc**　`@QwertyJack`（#29530 的发布分支版，与 A1 同日）

**🚧 [#29669](https://github.com/vllm-project/vllm-ascend/pull/29669) GLM-5.3-Flash：950 上启用 DeepGEMM MegaMHC**　`@zzzzzz198`

**🆕 [#29563](https://github.com/vllm-project/vllm-ascend/pull/29563) + [#29562](https://github.com/vllm-project/vllm-ascend/pull/29562) token-interleaved MLA 布局：AscendStore MemCache 层键隔离 + Mooncake V2 握手校验**　`@Au21ke-1`

**🚧 [#29557](https://github.com/vllm-project/vllm-ascend/pull/29557) [DSV4.1] 950 上融合 FlashInfer MLA 投影并保持 C2 native**　`@Zhourmiao`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29574](https://github.com/vllm-project/vllm-ascend/pull/29574) | @jiajinzhu2 | GLM-5.2 DSpark draft MLA 在 A3 上启用 FA3（Kimi K3 同款路线） |
| 🆕 [#29535](https://github.com/vllm-project/vllm-ascend/pull/29535) | @mantuoluozk | 剪掉 attention 后已死的 MTP MoE 计算 |
| 🚧 [#29569](https://github.com/vllm-project/vllm-ascend/pull/29569) | @youngjayson261-hash | DSv4.1 DSpark 在 950 上复用 MegaTree |
| 🚧 [#29629](https://github.com/vllm-project/vllm-ascend/pull/29629) | @Zhourmiao | A5：DSv4.1 Flash indexer 改用 CANN QW prologue |
| 🆕 [#29549](https://github.com/vllm-project/vllm-ascend/pull/29549) / [#29548](https://github.com/vllm-project/vllm-ascend/pull/29548) | @zongbobao | Ascend MLA 转发并应用 llama_4_scaling / DeepseekV2MLAAttention RoPE scaling 尊重 attention_factor=1.0 |
| 🚧 [#29585](https://github.com/vllm-project/vllm-ascend/pull/29585) | @renren123 | xlite full 模式支持 MTP 状态表与 draft ACL graphs |

### B1 · 公共模块 · 已合入（精选）

**[#27722](https://github.com/vllm-project/vllm-ascend/pull/27722) [A5] FlashMLA 支持 PCP（device-side tiling）**　`✅`　`@FengkunYang1999`（12-26 🆕 卡片，今日合入）

**[#25511](https://github.com/vllm-project/vllm-ascend/pull/25511) DeepSeek V4.1：A5 packed 混合量化注意力路径换 CANN MQSMLA 算子**　`✅`　`@lsy0214`（DSL wheel 算子 → `cann_ops_transformer.mixed_quant_sparse_flash_mla` 打包 FP8/FP4 kernel）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#29404](https://github.com/vllm-project/vllm-ascend/pull/29404) ✅ / [#29400](https://github.com/vllm-project/vllm-ascend/pull/29400) ✅ / [#29376](https://github.com/vllm-project/vllm-ascend/pull/29376) ✅ / [#28807](https://github.com/vllm-project/vllm-ascend/pull/28807) ✅ / [#28806](https://github.com/vllm-project/vllm-ascend/pull/28806) ✅ / [#28801](https://github.com/vllm-project/vllm-ascend/pull/28801) ✅ | 反猴子补丁潮收官 | patch_mamba_manager 退役 / KV Pool put_step 解析共享 / Qwen4 config/renderer/parser 旧补丁移除 / HAS_TRITON 改校验方法 / glm5_next_mtp 等 DSpark shim 删除 / Qwen3-VL-MoE PP 层范围补丁移除（均 12-29 🆕） |
| [#29252](https://github.com/vllm-project/vllm-ascend/pull/29252) ✅ / [#28922](https://github.com/vllm-project/vllm-ascend/pull/28922) ✅ / [#27717](https://github.com/vllm-project/vllm-ascend/pull/27717) ✅ | 昨日/12-26 🆕 今日 ✅ | Mistral Large 4 QSFA prefill 查询跨 TP 重分配 / A3 INT8 GQA QuantFlashAttn 支持 PCP / MiniMax M3 与 M3.1-Flash 统一 KV cache 分配 |
| [#29214](https://github.com/vllm-project/vllm-ascend/pull/29214) ✅ / [#28665](https://github.com/vllm-project/vllm-ascend/pull/28665) ✅ / [#27000](https://github.com/vllm-project/vllm-ascend/pull/27000) | HiSparse | URMA 模块归并 hisparse/urma / Kimi K3.1 打包 C8 Indexer 页降 padding / 950 decode KV cache 管理优化 |
| [#25580](https://github.com/vllm-project/vllm-ascend/pull/25580) / [#26775](https://github.com/vllm-project/vllm-ascend/pull/26775) / [#28026](https://github.com/vllm-project/vllm-ascend/pull/28026) / [#27946](https://github.com/vllm-project/vllm-ascend/pull/27946) | GLM/MiniMax ✅ | GLM-5.3-Flash TileLang QSFA（packed FP8 KV）/ MiniMax QK norm+RoPE+cache 写 tiling / CP 页候选按头交换 / 分片 indexer metadata decode 融合 |
| [#29537](https://github.com/vllm-project/vllm-ascend/pull/29537) ⚠️ / [#29668](https://github.com/vllm-project/vllm-ascend/pull/29668) / [#29545](https://github.com/vllm-project/vllm-ascend/pull/29545) | 依赖 | v0.34.0 分支把 FlashInfer Ascend 回退到 0.1.0b4 / v0.34 分支 CANN 镜像升 9.3.0 / A5 deep-build wheels p6 + deep-gemm-pod p4 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#29606](https://github.com/vllm-project/vllm-ascend/pull/29606) 完成 KVCacheLayerConfig/KVCacheGroup 原生切换并删除 kv_cache_compat**　`@Angazenn`（#61452 适配收官）

**🚧 [#29640](https://github.com/vllm-project/vllm-ascend/pull/29640) SpecDecode：MRV2 上零宿主同步的 NPU suffix → draft-model 级联**　`@HF-001`

**🚧 [#29595](https://github.com/vllm-project/vllm-ascend/pull/29595) Qwen4 DFlash 树 + 延迟 QSA 状态**　`@Lethobenthos20`

**🚧 [#29577](https://github.com/vllm-project/vllm-ascend/pull/29577) HiSparse：共置 prefill/decode 支持流水线并行**　`@xujiaz2000`

#### KV / Qwen / spec / GLM

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#29571](https://github.com/vllm-project/vllm-ascend/pull/29571) / [#29541](https://github.com/vllm-project/vllm-ascend/pull/29541) / [#29538](https://github.com/vllm-project/vllm-ascend/pull/29538) / [#29540](https://github.com/vllm-project/vllm-ascend/pull/29540) | KV Pool/Transfer | Mooncake save key 免读租约探测 / MemCache 软 pin 用于 layerwise offload 与 pool PD 交接 / Mooncake Push 免逐层轮询在途写 / Mooncake Pull 支持 prefill_start 与 just_in_time 预留（呼应 sglang #48205） |
| 🆕 [#29635](https://github.com/vllm-project/vllm-ascend/pull/29635) 🚧 / [#29675](https://github.com/vllm-project/vllm-ascend/pull/29675) / [#29680](https://github.com/vllm-project/vllm-ascend/pull/29680) / [#29587](https://github.com/vllm-project/vllm-ascend/pull/29587) | Qwen | PLE 状态与 QSA raw-key 环并入 GDN state groups / Qwen4Exp HyperConnection prefill A3 优化 / Qwen3-VL DeepStack 行在 MoE all-gather 后对齐 / `_hc_combine_final_kernel` 免冗余 CTA tiling |
| 🚧 [#29621](https://github.com/vllm-project/vllm-ascend/pull/29621) / 🚧 [#29657](https://github.com/vllm-project/vllm-ascend/pull/29657) | spec | Ascend draft 执行适配上游 vocabulary groups / DSpark 批分片 draft logits |
| 🆕 [#29614](https://github.com/vllm-project/vllm-ascend/pull/29614) / [#29598](https://github.com/vllm-project/vllm-ascend/pull/29598) | GLM | flash_kda 接入 KDA prefill（可选 checkpoint 导出）/ A2 上 KDA 投影与 PCP token 重排融合 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#29537](https://github.com/vllm-project/vllm-ascend/pull/29537) ⚠️ | 依赖 | v0.34.0 分支 FlashInfer Ascend 回退 0.1.0b4（正式版 0.1.0 在 main 侧 12-29 亦曾回退，版本钉选择仍在摇摆） |
| [#29661](https://github.com/vllm-project/vllm-ascend/pull/29661) / [#29662](https://github.com/vllm-project/vllm-ascend/pull/29662) / [#29666](https://github.com/vllm-project/vllm-ascend/pull/29666) | v0.36.0rc | 28 核 950DT / A5 wheels p6 / FlashInfer 与 ops-transformer 12-29 构建 cherry-pick 进发布分支 |
| [#29485](https://github.com/vllm-project/vllm-ascend/pull/29485) ✅ / [#29247](https://github.com/vllm-project/vllm-ascend/pull/29247) ✅ ✅ | 工程 | Qwen4Exp QSA 校验清理与控制流扁平化 / A5 Mooncake/Memcache nightly 退出五组 A3 weekly |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
