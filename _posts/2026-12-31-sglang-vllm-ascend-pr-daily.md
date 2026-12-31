---
title: "sglang & vllm-ascend PR 日报 2026-12-31"
date: 2026-12-31 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-30 08:00 → 2026-12-31 08:00（UTC+8，周三）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 310 | 148 | 56 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 148 | 82 | 15 |

- **sgl-project/sglang**（合入 148 创新高）：**kv-canary KV 内容校验体系 12 连齐发合入**（跨 prefill→decode 传输带标签、静态池指纹、调度器提交校验、CPU retraction 保持）；A5 MXFP4 KV cache、GLM-5.3-Flash W4A4C8+HiF8 DSA、DSv4 混合 NVFP4 MoE 修复落地；🚧 端：DSv4/V4.1 **思考预算处理器**、DSv4.1 EPD（编码器分离）系列、@huaiyu-jiang SM90 DSv4.1 内核四连、WeightCache 分布式快照 4 连（Mooncake/NIXL）。
- **vllm-project/vllm-ascend**：**28-Cube Ascend 950DT 支持开启**（DeepGEMM MegaMHC/MegaMoE）；DSv4.1 KVCacheGroup 迁移 [6]/[7] 与 Kimi K3 DSpark draft FA3 合入；GLM-5.4 CATLASS QLI+MLA Prolog 与 INT8 QSMLA 落地。🚧 端：Qwen4 MTP terminal-tree 投机、GLM-5.3 FlashInfer Prolog 系列 opt-in、Kimi K3.1 PP+PCP+DCP layerwise KV pooling；⚠️ PPTransport 重构两日内回退。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（25）

**[#57766](https://github.com/sgl-project/sglang/pull/57766) kv-canary：KV 内容校验体系 12 连齐发合入**　`✅`　`@caihuali95`

KV 金丝雀整套落地——为 PD 分离与投机解码提供端到端 KV 正确性验证，全系列见下表。

| PR | 要点 |
| --- | --- |
| [#57765](https://github.com/sgl-project/sglang/pull/57765) | CPU retraction 与恢复期间保持标签 |
| [#57766](https://github.com/sgl-project/sglang/pull/57766) | 强制受支持的 serving 模式，暂拒 Elastic EP |
| [#57767](https://github.com/sgl-project/sglang/pull/57767) | 分页标签与分段 KV 指纹 |
| [#57768](https://github.com/sgl-project/sglang/pull/57768) | 标签随 KV 页在 prefill→decode 间传输 |
| [#57769](https://github.com/sgl-project/sglang/pull/57769) | 转发检查与 KV 传输共享单一标签 |
| [#57770](https://github.com/sgl-project/sglang/pull/57770) | 静态 KV 池的标签行与指纹源选择 |
| [#57772](https://github.com/sgl-project/sglang/pull/57772) | 记账活跃 band、padded 批与在飞结果 |
| [#57773](https://github.com/sgl-project/sglang/pull/57773) | 调度器提交时校验 target token 前缀 |
| [#57774](https://github.com/sgl-project/sglang/pull/57774) | 在注意力实际读取的槽位上校验缓存内容 |
| [#57776](https://github.com/sgl-project/sglang/pull/57776) | 最后一个 forward reader 之后释放共享表 |
| [#57779](https://github.com/sgl-project/sglang/pull/57779) | 校验保留的 target 前缀与已知 draft token |
| [#57780](https://github.com/sgl-project/sglang/pull/57780) | 通过 IterationIds 共享 prepared 物理行 |

**[#62780](https://github.com/sgl-project/sglang/pull/62780) [NPU] dsa：A5 上支持 MXFP4 KV cache**　`✅`　`@wanerlee`（昨日 🆕 卡片，今日合入）

`--kv-cache-dtype mxfp4` opt-in：512 latent + 64 RoPE 下每层每 token 主 KV 记录从 BF16 的 1,152 字节降到 400 字节（E2M1 打包），index keys 单独核算。

**[#56604](https://github.com/sgl-project/sglang/pull/56604) [NVIDIA] deepseek_v4：SM110/SM120 混合 NVFP4 MoE 改走 flashinfer_cutlass**　`✅`　`@Kh4L`

`nvidia/DeepSeek-V4(-Flash/-Pro)-NVFP4` 混合 FP8+NVFP4 checkpoint 在 DGX Spark（SM121）上加载完即崩——trtllm-gen 批处理 GEMM 只有 SM100/103/107 cubin，改按架构选 flashinfer_cutlass。

**[#62666](https://github.com/sgl-project/sglang/pull/62666) [NPU] GLM-5.3-Flash：W4A4C8 量化 + HiF8 DSA 上 Ascend 950**　`✅`　`@stellaxcpeng`（昨日 🆕 卡片，今日合入）

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62262](https://github.com/sgl-project/sglang/pull/62262) ✅ | @JustinTong0323 | dsa：图捕获期钉住跨流 indexer 张量生命周期（修 #61988 非法访问；昨日 🆕） |
| [#62804](https://github.com/sgl-project/sglang/pull/62804) ✅ | @mingfeima | [Intel] GDN/KDA prefill、decode 与 MTP verify 优化 + intel_amx linear attention 后端（昨日 🆕） |
| [#62723](https://github.com/sgl-project/sglang/pull/62723) ✅ | @leoliujunlin | masked DeepGEMM 路由间复用 FP8 scales——8192 tokens 预处理 57.10→49.74 µs（昨日 🆕） |
| [#56622](https://github.com/sgl-project/sglang/pull/56622) | @nvjullin | dsa：decode/draft-extend 页表元数据网格限界（空请求段不再占满程序网格） |
| [#58709](https://github.com/sgl-project/sglang/pull/58709) | @phphlio1 | DSv4.1：Chat Completions 尊重 unknown tool 转发开关（此前原生工具路径会漏放行） |
| [#58747](https://github.com/sgl-project/sglang/pull/58747) | @jarvaini | [AMD] dflash：MLA fp8 draft 走 split-KV 窗口 verify kernel（Kimi-K3.1-Dflash2 慢路径修复） |
| [#59785](https://github.com/sgl-project/sglang/pull/59785) ✅ | @amd-Wang-TianLe | [AMD] GLM-5.3-Flash k-pool prefill indexer 用 FlyDSL fp8_mqa_logits 打分并削减 decode launch（gfx942；12-21 🆕） |
| [#60827](https://github.com/sgl-project/sglang/pull/60827) ✅ | @Johnsonms | dsv4：deterministic top-k v2 pool 顺序、B200 pool 准入与 cluster floor（12-25 🆕） |
| [#61922](https://github.com/sgl-project/sglang/pull/61922) ✅ | @mickqian | 多模态缓存消除 VLM processor 间冗余双重哈希（12-26 🆕） |
| [#50322](https://github.com/sgl-project/sglang/pull/50322) ✅ | @zooeyQAQ | Engram：all-to-all 查找扩展到 prefill CP（12-28 🚧） |

### A2 · DeepSeek 相关 · 新提出（31）

**🆕 [#63245](https://github.com/sgl-project/sglang/pull/63245) sampling：DeepSeek-V4/V4.1 思考预算 LogitProcessor**　`@wayfind`（配套 🚧 [#63170](https://github.com/sgl-project/sglang/pull/63170) 零开销 thinking loop 与动态预算防护）

**🚧 [#63325](https://github.com/sgl-project/sglang/pull/63325) DeepSeek-V4.1 EPD、预计算 embedding 与 replay-window 支持**　`@kflansburg`

**🆕 SM90 DSv4.1 内核四连（@huaiyu-jiang）**：[#63044](https://github.com/sgl-project/sglang/pull/63044) 融合 prefill index kernel（kernel 内 top-k）/ [#63043](https://github.com/sgl-project/sglang/pull/63043) DSpark verify 步 index 层 SM90 内核 / [#63262](https://github.com/sgl-project/sglang/pull/63262) PD prefill 服务器融合通信 MoE / [#63046](https://github.com/sgl-project/sglang/pull/63046) PD decode 服务器同款

**🆕 [#63333](https://github.com/sgl-project/sglang/pull/63333) PD 分离：DeepSeek V4.1 共享 KV 在源层排队**　`@HaoyangPing0324`

#### NVIDIA / AMD DSA

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63144](https://github.com/sgl-project/sglang/pull/63144) | @qhy991 | dsa：融合 Triton 稀疏 MLA softmax 排除 masked keys |
| 🆕 [#63089](https://github.com/sgl-project/sglang/pull/63089) | @Cao-Xing-Yu | SM90 逐 token 稀疏 MLA prefill tile 按 Triton 3.9 重调 |
| 🆕 [#63185](https://github.com/sgl-project/sglang/pull/63185) | @adenzhou1350 | DeepSeek torch_native prefill 改用 absorbed MLA |
| 🚧 [#63252](https://github.com/sgl-project/sglang/pull/63252) | @matthewygf | [AMD] gfx950 融合 indexer 行上限 48→64 |
| 🚧 [#63159](https://github.com/sgl-project/sglang/pull/63159) | @chushic | [AMD] DSA MTP draft 的 prefill KV 免注意力填充（gfx950） |
| 🆕 [#63316](https://github.com/sgl-project/sglang/pull/63316) / [#63259](https://github.com/sgl-project/sglang/pull/63259) | @abhiksark | [AMD] GLM-5.3-Flash k-pool prefill indexer 用 FlyDSL fp8_mqa_logits（gfx950）/ GLM prefill indexer 行跨 TP 分片 |
| 🆕 [#63246](https://github.com/sgl-project/sglang/pull/63246) | @tnguyeng | [AMD] 无 FP4 硬件时先解包 MXFP4 kv_b_proj 再做 MLA absorb split |
| 🆕 [#63192](https://github.com/sgl-project/sglang/pull/63192) | @abhiksark | [AMD] gfx950 小-M FP8 block-scale GEMM 扩到 GLM-5.3 / GLM-5.3-Flash / Qwen3-235B |
| 🆕 [#63128](https://github.com/sgl-project/sglang/pull/63128) | @abhiksark | [AMD] dsv4/cp：gfx950 上 prefill、CP gather 与 strided verify 快路径 |
| 🆕 [#63129](https://github.com/sgl-project/sglang/pull/63129) | @kkHuang-amd | DSv4.1：decoder SWA bounded replay 下保留运行中请求自己的窗口行 |
| 🆕 [#63119](https://github.com/sgl-project/sglang/pull/63119) | @Woody-Hu | PD 分离：校验 DSA index-K preshuffle 布局 |
| 🆕 [#63291](https://github.com/sgl-project/sglang/pull/63291) / [#63184](https://github.com/sgl-project/sglang/pull/63184) | @under-stand / @passionworkeer | DSv3/V3.1 streaming 丢弃未定义 tools / whole_tool_calls 容忍仅参数增量 |

#### NPU / 其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63153](https://github.com/sgl-project/sglang/pull/63153) / [#63231](https://github.com/sgl-project/sglang/pull/63231) | @iridiumine / @AndyLi429 | [NPU] dsv4：A3 上 V4.1 走 device seq_lens 路径 / 复用 A3 C2 LI metadata 并跳过 all-live masked_fill |
| 🆕 [#63242](https://github.com/sgl-project/sglang/pull/63242) | @AkiYangDev | [NPU] CANN MegaMoE padding 分散到物理 expert shard |
| 🚧 [#63217](https://github.com/sgl-project/sglang/pull/63217) | @iwantknow1 | [NPU] routed_scaling_factor 折入 moe_gating_top_k，免 post-MoE 缩放 |
| 🆕 [#63195](https://github.com/sgl-project/sglang/pull/63195) | @wangzhao-11a | [NPU] ling31-flash：A3 ModelSlim W4A8 MoE 支持 |
| 🚧 [#63114](https://github.com/sgl-project/sglang/pull/63114) / [#63113](https://github.com/sgl-project/sglang/pull/63113) | @AkiYangDev | AscendOps 接入 DeepGEMM MegaMoE / shared-expert MegaMoE 的 DeepGEMM 适配器 |
| 🚧 [#63189](https://github.com/sgl-project/sglang/pull/63189) | @iwantknow1 | [NPU] KDA decode 用 CANN AscendC recurrent_kda kernel |
| 🆕 [#63258](https://github.com/sgl-project/sglang/pull/63258) | @HyosungSink | [NPU] AllGather prefill expert 计算用 SDMA 微批流水 |

### B1 · 公共模块 · 已合入（精选）

**[#63211](https://github.com/sgl-project/sglang/pull/63211) + [#63121](https://github.com/sgl-project/sglang/pull/63121) 采样：冻结 `SamplingBatchInfo` 并缓存进 `DecodeRows`，削减 launch 与分发 host 开销**　`✅`　`@hnyls2002`（昨日 🆕，今日合入）

**[#62981](https://github.com/sgl-project/sglang/pull/62981) models：Ling-3.3-flash 混合注意力与视觉语言模型支持**　`✅`　`@JustinTong0323`（昨日 🆕，今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62445](https://github.com/sgl-project/sglang/pull/62445) / [#62459](https://github.com/sgl-project/sglang/pull/62459) / [#63151](https://github.com/sgl-project/sglang/pull/63151) | diffusion ✅ | 零字节 loader stub 免加载 DiT/VAE / encoder_only VAE 模式 / MAGI-2 EP rank 保留自家 heads 行（均 12-28/29 🆕） |
| [#60094](https://github.com/sgl-project/sglang/pull/60094) ✅ | @feih-nv | FlashInfer batch-invariant MoE 扩展到 FP8/MXFP8/NVFP4/MXFP4 与 SiTU（12-25 🆕） |
| [#60268](https://github.com/sgl-project/sglang/pull/60268) ✅ | @JustinTong0323 | rust 流式与单次工具调用解析迁移 Dynamo parsers v2（12-22 🆕） |
| [#60414](https://github.com/sgl-project/sglang/pull/60414) / [#60413](https://github.com/sgl-project/sglang/pull/60413) / [#61054](https://github.com/sgl-project/sglang/pull/61054) / [#48205](https://github.com/sgl-project/sglang/pull/48205) ✅ | 昨日/前日 🆕 今日 ✅ | 截断完成长度时预留 draft 槽位 / CUDA EAGLE 链允许 min_p / ≥80GB 上限缩放默认 max_running_requests / PD 分离 just_in_time decode 分配策略 |
| [#63093](https://github.com/sgl-project/sglang/pull/63093) | @Fridge003 | model_loader：移除 SGLANG_ENABLE_WEIGHT_LOADER_V2 与 v2 demo 路径 |
| [#62759](https://github.com/sgl-project/sglang/pull/62759) / [#63172](https://github.com/sgl-project/sglang/pull/63172) | @mingfeima / @XiaoyuanWang111 | [Intel] gelu_tanh_and_mul 与 extend/decode attention 优化 / GDN prefill 强衰减 NaN 修复 |
| [#62619](https://github.com/sgl-project/sglang/pull/62619) / [#62731](https://github.com/sgl-project/sglang/pull/62731) / [#61868](https://github.com/sgl-project/sglang/pull/61868) | kernel ✅ | `_verify_combine_stage2` num_warps 1→8 / 单 chunk decode 图跳过 split-KV merge / 统一因果 SWA 免冗余 tile 归约 / SM80 score_mod 寄存器溢出 |
| [#52139](https://github.com/sgl-project/sglang/pull/52139) / [#51068](https://github.com/sgl-project/sglang/pull/51068) / [#59535](https://github.com/sgl-project/sglang/pull/59535) | 修复 | DCP 混合批行前缀选择 / NVLink-C2C 主机 Mamba 拷贝 CTA 配额 + 64 KiB 载入 / PP 跳过中段 chunk 输出时清本地 draft |

### B2 · 公共模块 · 新提出（精选）

**🆕 WeightCache 分布式快照四连（@Shunkangz）**：[#63196](https://github.com/sgl-project/sglang/pull/63196) Mooncake 加载对端 Qwen3 快照（1/4）/ [#63197](https://github.com/sgl-project/sglang/pull/63197) 快照与 IPC 传输归并为一包（2/4）/ [#63198](https://github.com/sgl-project/sglang/pull/63198) 从远端实例加载 Qwen3 快照（3/4）/ [#63194](https://github.com/sgl-project/sglang/pull/63194) 远端 Qwen3 快照 NIXL 传输（4/4）

**🆕 [#63083](https://github.com/sgl-project/sglang/pull/63083) mem_cache：MongrelKV v1/v2 稀疏 KV 与混合状态支持**　`@visorcraft`

**🚧 @kflansburg P/D 多模态分离系列**：[#63327](https://github.com/sgl-project/sglang/pull/63327) 隐私安全的 residency_only KV 事件 + `--trust-caller-mm-hashes` / [#63326](https://github.com/sgl-project/sglang/pull/63326) token 输入 + 仅元数据多模态 ingress / [#63323](https://github.com/sgl-project/sglang/pull/63323) 独立 CPU 渲染服务 sglang-renderer / [#63324](https://github.com/sgl-project/sglang/pull/63324) 外部编码器编排（Mooncake RDMA、DP>1、KV-load 重叠）

#### scheduler / PD 分离 / kernel

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63300](https://github.com/sgl-project/sglang/pull/63300) / [#63299](https://github.com/sgl-project/sglang/pull/63299) / [#63179](https://github.com/sgl-project/sglang/pull/63179) / [#63183](https://github.com/sgl-project/sglang/pull/63183) / [#63296](https://github.com/sgl-project/sglang/pull/63296) / [#63345](https://github.com/sgl-project/sglang/pull/63345) | scheduler 性能潮 | preempt_list 用 id 集合 / 长队列 LPM 只计有离场的 pass / O(P·D) decode 扫描改 id 集合 / 输入 token logprobs 免列表拷贝 / top logprob 批解码 + filter_batch 提速 / LPM 长队列计新头匹配 /  |
| 🚧 [#63363](https://github.com/sgl-project/sglang/pull/63363) / [#63362](https://github.com/sgl-project/sglang/pull/63362) / [#63346](https://github.com/sgl-project/sglang/pull/63346) / 🚧 [#63051](https://github.com/sgl-project/sglang/pull/63051) / 🚧 [#63359](https://github.com/sgl-project/sglang/pull/63359) / [#63357](https://github.com/sgl-project/sglang/pull/63357) / [#63077](https://github.com/sgl-project/sglang/pull/63077) | @dlal-sgl / @yhyang201 | PD 分离六连：CPU metadata 拷贝与 KV 就绪归约重叠 / 本地就绪检查走共享内存 / 先处理就绪 prefill 结果再发下一批 / 先轮询在途 decode 传输 / 注册时拒绝缺失 NIXL 状态分量 / decode rebootstrap 保留 prompt cache 计数 / transfer-only prefill WAR 屏障延迟 + HiCache 回载栅栏 |
| 🆕 [#63353](https://github.com/sgl-project/sglang/pull/63353) / [#63350](https://github.com/sgl-project/sglang/pull/63350) / [#63348](https://github.com/sgl-project/sglang/pull/63348) / [#63306](https://github.com/sgl-project/sglang/pull/63306) / [#63095](https://github.com/sgl-project/sglang/pull/63095) | @zijiexia / @gezhe-hub / @chenqi-hkustgz | 紧凑 verify 候选 FP4 indexer + stacked-dot WGMMA + SM90 TP4 verify 行分片 / SM90 小-M W8A8 block-32 GEMV / SM90 直接发射 TMA 对齐列主序 FP32 scales / SM80 QSA opt-in 成对 FP16 prefill / 短 extend 长缓存前缀复用 Triton split-KV |
| 🆕 [#63254](https://github.com/sgl-project/sglang/pull/63254) / [#63080](https://github.com/sgl-project/sglang/pull/63080) / [#63079](https://github.com/sgl-project/sglang/pull/63079) | kernel 修复/调优 | 融合 MoE Triton tuner 候选按 batch 区间校验 / gemma4 路由全双调排序改迭代 top-k / SWA 前缀与非因果循环限界 |

#### multimodal / Rust / 采样 / 平台

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#63066](https://github.com/sgl-project/sglang/pull/63066) | @moria97 | Qwen3-Coder 字符串工具参数 Python 与 Rust 双侧增量流式 |
| 🆕 [#63052](https://github.com/sgl-project/sglang/pull/63052) / [#63050](https://github.com/sgl-project/sglang/pull/63050) | @xuhuan51 | sp_collective TP2/TP4 扩表 + TP8 B300 AC 调优 / Kimi-K3 B300 SXM6 AC moe_front epilogue 与策略表 |
| 🆕 [#63042](https://github.com/sgl-project/sglang/pull/63042) / [#63123](https://github.com/sgl-project/sglang/pull/63123) | @acisseJZhong / @Noridom1 | 捕获采样 mask 时保留有界 top-k 排序 / 混入 greedy 请求时保持紧凑 verify 采样 |
| 🆕 [#63261](https://github.com/sgl-project/sglang/pull/63261) / [#63037](https://github.com/sgl-project/sglang/pull/63037) / [#63036](https://github.com/sgl-project/sglang/pull/63036) | XPU/AMD | XPU 在线 MXFP4（MoE experts）/ gfx115x W8A8 INT8 dense+MoE decode 优化 / ROCm 支持 compressed-tensors W8A8 INT8 |
| 🆕 [#63186](https://github.com/sgl-project/sglang/pull/63186) – [#63141](https://github.com/sgl-project/sglang/pull/63141) | @liangkw16 | Ascend NPU VAE 质量门控快路径五连：NormScaleShift 融合 / MAGI-2 turbo VAE / FLUX.2+KL / Wan+Qwen-Image / AutoencoderDC |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#63343](https://github.com/sgl-project/sglang/pull/63343) / [#63341](https://github.com/sgl-project/sglang/pull/63341) / [#63335](https://github.com/sgl-project/sglang/pull/63335) / [#63329](https://github.com/sgl-project/sglang/pull/63329) | JIT 清理 @DarkSharpness 4 连 | elementwise/norm/mamba/spec/sampling CUDA JIT、DeepSeek-V4 专项、SM90 与 NVRTC、SM120/SM107 内核大扫除 |
| [#63354](https://github.com/sgl-project/sglang/pull/63354) 🚧 / [#63298](https://github.com/sgl-project/sglang/pull/63298) / [#63249](https://github.com/sgl-project/sglang/pull/63249) / [#63239](https://github.com/sgl-project/sglang/pull/63239) / [#63088](https://github.com/sgl-project/sglang/pull/63088) / [#63060](https://github.com/sgl-project/sglang/pull/63060) | AMD @tnguyeng 连载 🚧 | glm_loop 双 KV bank 单 launch / GLM-5.4 W4A16 TP4 小批 kernel + AITER 分组 GEMM / 六个 MXFP4 checkpoint tile / GLM-5.4 MXFP4 TP4/TP8 / gpt-oss clamped SwiGLU+偏置融合 / Mistral-large-4 W4A16 大批 AITER |
| [#63138](https://github.com/sgl-project/sglang/pull/63138) 🚧 / [#63222](https://github.com/sgl-project/sglang/pull/63222) / [#63208](https://github.com/sgl-project/sglang/pull/63208) / [#63190](https://github.com/sgl-project/sglang/pull/63190) | AMD gfx950 | GLM-5.3-Flash LayerNorm SP prefill 集合通信与计算重叠 / MXFP8 量化+GEMM launch 重放 / MXFP8 linear tile 按网格填充选择 / QuickReduce buffer 按 workgroup 精确分配 |
| [#63276](https://github.com/sgl-project/sglang/pull/63276) – [#63272](https://github.com/sgl-project/sglang/pull/63272) | Ascend @wei2026go 5 连 | 启动连接失败重试 freeze_gc / GDN 初始状态转激活 dtype / logprob 拒绝非有限分数 / weight_update 暴露版本 + 无会话更新 / npu_tms 保持图集合通信缓冲 |
| [#63173](https://github.com/sgl-project/sglang/pull/63173) / [#63171](https://github.com/sgl-project/sglang/pull/63171) / [#63133](https://github.com/sgl-project/sglang/pull/63133) / [#63223](https://github.com/sgl-project/sglang/pull/63223) 🚧 / [#63227](https://github.com/sgl-project/sglang/pull/63227) 🚧 | Intel CPU @XiaoyuanWang111 | KDA prefill/decode 修复 / CPU 上应用 routed_scaling_factor / 无 AMX-FP16 时回退 bfloat16 / CPU 引擎 LoRA / Transformers 5 用 CPU 图像预处理 kernel |
| [#63157](https://github.com/sgl-project/sglang/pull/63157) 🚧 | 发布 | GLM-5.3 分支构建（draft，明确不合并） |
| [#63061](https://github.com/sgl-project/sglang/pull/63061) | 依赖 | FlashInfer 升 0.7.8.post1 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（5）

**[#27351](https://github.com/vllm-project/vllm-ascend/pull/27351) Kimi K3 DSpark draft MLA 在 A3 上启用 FA3**　`✅`　`@jiajinzhu2`

合格的 Kimi K3 DSpark draft MLA decode 走 FlashAttention 3；target 注意力与 K3.1 选择规则不变，MLA 后端拆分留待 #29260（A3 FA3 与 A5 FlashMLA 分离为独立后端类）。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#29286](https://github.com/vllm-project/vllm-ascend/pull/29286) ✅ | @panther-zhu | A2：W8A8 target 与 GLM-5.4 MTP 启用 INT8 Indexer caches——ModelSlim checkpoint 只标 `indexer.wq_b` 为 W8A8_DYNAMIC 时不再回退 BF16（昨日 🆕 卡片） |
| [#29039](https://github.com/vllm-project/vllm-ascend/pull/29039) ✅ | @TaoChen-M | GLM-5.4：CATLASS QLI 与 MLA Prolog（FP8 producer 设备驻留页路径 + MXFP8 indexer 加载修复；12-27 🆕） |
| [#28673](https://github.com/vllm-project/vllm-ascend/pull/28673) ✅ / [#28663](https://github.com/vllm-project/vllm-ascend/pull/28663) ✅ | @Angazenn | KVCacheGroup [7]：DSv4.1 cache 层与 planner 迁移，删除 kv_cache_compat / [6]：DSv4 + TurboQuant 迁移（12-27 🆕） |

### A2 · DeepSeek 相关 · 新提出（10）

**🚧 [#29530](https://github.com/vllm-project/vllm-ascend/pull/29530) + 🆕 [#29525](https://github.com/vllm-project/vllm-ascend/pull/29525) [A5] 28-Cube Ascend 950DT 全线支持**　`@QwertyJack` / `@zyz111222`：DeepGEMM MegaMHC 与 MegaMoE 启用 28 核（fast-track 已合入），🚧 扩展到 FlashMLA Wo 与 DeepEP Engram

**🆕 [#29384](https://github.com/vllm-project/vllm-ascend/pull/29384) Qwen4 MTP terminal-tree 投机解码**　`@Lethobenthos20`

**🆕 [#29394](https://github.com/vllm-project/vllm-ascend/pull/29394) DeepSeek V4.1：MRV2 Engram 查找移入 model forward（PIECEWISE 用 device hash IDs 重放）**　`@yiz-liu`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29531](https://github.com/vllm-project/vllm-ascend/pull/29531) | @DiWeQi | HYV4：稀疏 MLA 初始化与序列并行执行修复 |
| 🆕 [#29518](https://github.com/vllm-project/vllm-ascend/pull/29518) | @wucongkai | arch22 稀疏 flash MLA HEAD_RATIO_ONE 竞态与 ori_kv 头检查修复 |
| 🆕 [#29424](https://github.com/vllm-project/vllm-ascend/pull/29424) | @radelladou | DSv4.1：配置期拒绝全局 int8/fp8 KV cache dtype |
| 🆕 [#29452](https://github.com/vllm-project/vllm-ascend/pull/29452) | @dsxsteven | MTP draft prefill 前释放已恢复的 PCP hidden states |
| 🆕 [#29510](https://github.com/vllm-project/vllm-ascend/pull/29510) | @twohappy | Qwen3.5 SFT checkpoint 缺 MTP 权重时 fail fast |
| 🚧 [#29387](https://github.com/vllm-project/vllm-ascend/pull/29387) | @Mouse27-bit | Mooncake V2 transforms 扩展到异构 DeepSeek V4 Pull |

### B1 · 公共模块 · 已合入（精选）

**[#28749](https://github.com/vllm-project/vllm-ascend/pull/28749) Qwen4Exp：Ascend backbone 启用 torch.compile**　`✅`　`@Lethobenthos20`（12-27 🆕 卡片，今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#29122](https://github.com/vllm-project/vllm-ascend/pull/29122) ✅ | @bnbryan | GLM-5.4 接入 FlashInfer Ascend C INT8 QSMLA（12-29 🆕） |
| [#29078](https://github.com/vllm-project/vllm-ascend/pull/29078) / [#29017](https://github.com/vllm-project/vllm-ascend/pull/29017) / [#29016](https://github.com/vllm-project/vllm-ascend/pull/29016) / [#28928](https://github.com/vllm-project/vllm-ascend/pull/28928) ✅ | @dypforever / @Dean11879 | Qwen4Exp 四连合入：QLI 查询准备+4:1 key 组压缩融合 / QSA 主 Q/Gate 拆分+查询量化+KV 页写融合 / Union GBSA 输入广播+sigmoid 门控融合 / 原生 C4/C8 Union GBSA + 跨层复用 C8 prefill metadata |
| [#28658](https://github.com/vllm-project/vllm-ascend/pull/28658) ✅ | @ZYY-ing | HY4.1 Flash 支持七个 DFly proposals（12-27 🚧） |
| [#28345](https://github.com/vllm-project/vllm-ascend/pull/28345) ✅ | @ksiyuan | HiFloat4 (HiF4) 公共接口（12-28 🆕） |
| [#28460](https://github.com/vllm-project/vllm-ascend/pull/28460) / [#28327](https://github.com/vllm-project/vllm-ascend/pull/28327) / [#28519](https://github.com/vllm-project/vllm-ascend/pull/28519) | 模型/attention | Ling-3.x-flash 上 A2/A3 / SparseFlashMlaVllm A5 优化 / Gemma4 512 维全注意力改 FA3 + 统一 KV cache |
| [#28817](https://github.com/vllm-project/vllm-ascend/pull/28817) / [#28803](https://github.com/vllm-project/vllm-ascend/pull/28803) / [#28800](https://github.com/vllm-project/vllm-ascend/pull/28800) / [#28799](https://github.com/vllm-project/vllm-ascend/pull/28799) ✅ | @QwertyJack 等 | 反猴子补丁潮收尾：DSpark vocab-TP skip_drafts 冗余覆写移除 / 310P ar_speculator 死补丁 / gather_mm_embeddings 补丁 / patch_worker_profiler 改校验方法（均昨日 🆕） |
| [#29495](https://github.com/vllm-project/vllm-ascend/pull/29495) | @tangdafu | v0.34.0：MemFabric、Memcache、MindIE Motor、FlashInfer、FLA 升级到稳定版 |
| [#29195](https://github.com/vllm-project/vllm-ascend/pull/29195) ✅ / [#29145](https://github.com/vllm-project/vllm-ascend/pull/29145) ✅ / [#28968](https://github.com/vllm-project/vllm-ascend/pull/28968) ✅ | 昨日 🆕 今日 ✅ | HiSparse A5 URMA 预取改 opt-in / GLM-5.3-Flash 跳过 ChunkFwdH 静态编译 / Sleep 模式 memcpy 返回码检查 |
| [#29507](https://github.com/vllm-project/vllm-ascend/pull/29507) ⚠️ | @xujiaz2000 | Ascend PPTransport 重构（#25930，12-27 合入）被回退 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#29476](https://github.com/vllm-project/vllm-ascend/pull/29476) [EPD] 跳过未构建 LM stages 并修复 meta-device MoE 加载初始化**　`@zhengyinhu-pro`（与 sglang 侧 EPD 系列 #63325 呼应）

**🆕 [#29388](https://github.com/vllm-project/vllm-ascend/pull/29388) Kimi K3.1：PP+PCP+DCP layerwise MemCache KV pooling（feature stacking 适配）**　`@Au21ke-1`

**🚧 [#29392](https://github.com/vllm-project/vllm-ascend/pull/29392) GLM-5.3：950 上 opt-in FlashInfer MLAProlog / QLIProlog / QLI / QSFA**　`@Wyz-134`

**🆕 [#29464](https://github.com/vllm-project/vllm-ascend/pull/29464) GLM-5.3：PP 与 PCP 下启用 hidden state 提取**　`@ligx191667`

#### LoRA / Mooncake / Engram / Qwen / 内核

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#29447](https://github.com/vllm-project/vllm-ascend/pull/29447) / [#29444](https://github.com/vllm-project/vllm-ascend/pull/29444) / [#29455](https://github.com/vllm-project/vllm-ascend/pull/29455) / [#29385](https://github.com/vllm-project/vllm-ascend/pull/29385) | @xcn111 / @Liuchenbing-2026 / @LfWhat | LoRA 大潮：跨 DP 非 EP MoE routed-expert LoRA（图重放 + slot 缓存）/ 零同步 metadata + 48-AIV Triton 融合 kernel / MoE W13 48-AIV SwiGLU-quant 融合 / AllToAll 反查表直用 |
| 🆕 [#29477](https://github.com/vllm-project/vllm-ascend/pull/29477) / [#29454](https://github.com/vllm-project/vllm-ascend/pull/29454) / [#29421](https://github.com/vllm-project/vllm-ascend/pull/29421) / [#29474](https://github.com/vllm-project/vllm-ascend/pull/29474) / [#29374](https://github.com/vllm-project/vllm-ascend/pull/29374) | Mooncake | MiniMax M3.1 FP8 wire K/V 按 slot 打包 / V1 合并 packed KV 页组件 / 合并连续传输 range / decode 接收取消先于 prefill 分派完成 / Push 跳过空 cache 组件 |
| 🆕 [#29379](https://github.com/vllm-project/vllm-ascend/pull/29379) / [#29526](https://github.com/vllm-project/vllm-ascend/pull/29526) | @QwertyJack / @zyz111222 | Engram：HostUvaBuffer/SharedUvaBuffer 用 1GiB/2MiB HugeTLB + THP 回退 / L0 mesh 拓扑允许 DeepEP host offload |
| 🆕 [#29519](https://github.com/vllm-project/vllm-ascend/pull/29519) / [#29453](https://github.com/vllm-project/vllm-ascend/pull/29453) / [#29485](https://github.com/vllm-project/vllm-ascend/pull/29485) / [#29420](https://github.com/vllm-project/vllm-ascend/pull/29420) / [#29367](https://github.com/vllm-project/vllm-ascend/pull/29367) | Qwen | Qwen4Exp：INT8 C8 decode QSA 主准备与 indexer 准备合一 kernel / QSA Union 免 D2H 同步 + pinned 暂存环 / QSA 控制流扁平化 / routed AllGather 复用 shared-expert W8A8 动态量化 / A3 MC2 decode 图一次 gather W4A8 expert 输出 |
| 🆕 [#29491](https://github.com/vllm-project/vllm-ascend/pull/29491) / [#29398](https://github.com/vllm-project/vllm-ascend/pull/29398) / [#29439](https://github.com/vllm-project/vllm-ascend/pull/29439) / [#29430](https://github.com/vllm-project/vllm-ascend/pull/29430) / [#29488](https://github.com/vllm-project/vllm-ascend/pull/29488) | 内核 | Matmul-SwiGLU 与 LayerNorm+MatMul aclnn 算子 / VocabParallelEmbedding 查找+掩蔽单 Triton kernel / A3 单机 DP=1 EP 走 AllGather / N=6144 decode 投影 NK-NZ MXFP8 QBMM / GLM5Next KDA in_proj 64 维 Cube 对齐 |
| 🆕 [#29508](https://github.com/vllm-project/vllm-ascend/pull/29508) / 🚧 [#29505](https://github.com/vllm-project/vllm-ascend/pull/29505) | Mistral | Large 4 indexer Q 投影在 TopK 前分片 / Nano GDP 验证与宽残差 Triton 融合 |
| 🚧 [#29512](https://github.com/vllm-project/vllm-ascend/pull/29512) / [#29503](https://github.com/vllm-project/vllm-ascend/pull/29503) / 🚧 [#29501](https://github.com/vllm-project/vllm-ascend/pull/29501) | spec | MegaTree 选择限制在活跃 frontier / DSpark 支持动态 draft 宽度 / MiniMax DSpark draft KV 准备与 greedy Markov 采样融合（A5） |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#29507](https://github.com/vllm-project/vllm-ascend/pull/29507) / [#29362](https://github.com/vllm-project/vllm-ascend/pull/29362) ⚠️ | PP 拉锯 | PPTransport 对上游的重构与回退在两日内反复（先 #25930 合入，12-29 回退，今日再次回退其回退） |
| [#29410](https://github.com/vllm-project/vllm-ascend/pull/29410) / [#29373](https://github.com/vllm-project/vllm-ascend/pull/29373) / [#29404](https://github.com/vllm-project/vllm-ascend/pull/29404) / [#29376](https://github.com/vllm-project/vllm-ascend/pull/29376) / [#29375](https://github.com/vllm-project/vllm-ascend/pull/29375) | 重构 | Triton 请求形状变化时减少重编译 / CANN ops-transformer 算子懒加载集中 / patch_mamba_manager 猴子补丁退役 / Qwen4 config/renderer/parser 旧补丁移除 / BatchJobAwareScheduler 改用 KVCacheManager |
| [#29429](https://github.com/vllm-project/vllm-ascend/pull/29429) / [#29445](https://github.com/vllm-project/vllm-ascend/pull/29445) | EPLB/MoE | 批量专家权重写回 + 逐层地址注册 / EPLB 支持堆叠内部格式 NPU expert 权重 |
| [#29415](https://github.com/vllm-project/vllm-ascend/pull/29415) 🚧 / [#29432](https://github.com/vllm-project/vllm-ascend/pull/29432) / [#29425](https://github.com/vllm-project/vllm-ascend/pull/29425) | 310P/A5 | decode 图捕获期 TP AllReduce 上计算流 / 新 Blaze 头文件下 GMM SwiGLU OAI MX 编译修复（两份） |
| [#29386](https://github.com/vllm-project/vllm-ascend/pull/29386) 🚧 / [#29371](https://github.com/vllm-project/vllm-ascend/pull/29371) 🚧 | GLM/KV | GLM-5.4 INT8 窗口注意力 PCP16 prefill 融合 / GLM-5.4 prefill worker Mooncake layerwise pooling |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
