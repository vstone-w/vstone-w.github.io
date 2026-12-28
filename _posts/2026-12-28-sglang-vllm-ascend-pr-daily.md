---
title: "sglang & vllm-ascend PR 日报 2026-12-28"
date: 2026-12-28 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-27 08:00 → 2026-12-28 08:00（UTC+8，周一）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 250 | 92 | 22 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 64 | 11 | 6 |

- **sgl-project/sglang**：**DSA TRT-LLM 稀疏 prefill 查询按注意力 rank 分片**（Mistral Large 4 p90 交互性 27.1→51.4 tok/s/user）与 **NPU 上 DSv4.1 验证期注意力准备重叠**合入；DSA/MLA 登陆 MLU 投机解码；GLM prefill indexer 行跨 CUDA TP 分片。公共模块：@hnyls2002 KV 启动/配置重构潮合入 7 连、CPU AMX flash-attn 3.30×、PP 张量消息改走 copy engine；🆕 端：@Jiminator Muse Glimmer SM12x 内核 11 连。
- **vllm-project/vllm-ascend**（假期低谷，量显著回落）：当日无 DeepSeek 相关合入；🆕 端：**DSv4.1 PCP>1 非末段 prefill chunk 解码器尾跳过**、**剩余 MLA/SFA 模型迁入统一分配器并删除遗留 MLA 路径**、Inkling 2 DSpark 投机解码、@QwertyJack 反猴子补丁重构 8 连；Main2Main v0.36.0 与 vLLM main 适配（a2bf3a18）合入。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（7）

**[#59285](https://github.com/sgl-project/sglang/pull/59285) DSA：TRT-LLM 稀疏 prefill 查询按注意力 rank 分片**　`✅`　`@vincentzed`

TRT-LLM 稀疏 prefill 此前每个注意力 rank 重复读同一批 top-k KV 行——按行分片查询后每 rank 只读一次、Prims-TS 交换汇聚各 rank 头。Mistral Large 4 并发 8 实测：p90 交互性 27.1→51.4 tokens/s/user，吞吐 8,606→9,433 tokens/GPU·s。

**[#59149](https://github.com/sgl-project/sglang/pull/59149) [NPU] attention：DSv4.1 验证期注意力准备与 SWA 写重叠**　`✅`　`@xiedeyantu`

多流模式下压缩此前仍要等 SWA cache 写完才启动——现在输入 hidden states 就绪即可开始，验证期注意力准备与目标计算重叠。

**[#60534](https://github.com/sgl-project/sglang/pull/60534) deepseek-v4.1：`--mm-enable-dp-encoder` 数据并行图像编码**　`✅`　`@David-mXu`（昨日 🆕 今日合入）

此前每个 attention-TP rank 都冗余编码整批图像；改为数据并行视觉分片后多图请求与高并发下 vision 编码不再随 TP 线性劣化。

其余 DeepSeek 相关合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#47872](https://github.com/sgl-project/sglang/pull/47872) / [#47276](https://github.com/sgl-project/sglang/pull/47276) | @dorado269 | [AMD] dsa：长上下文 decode 行 opt-in 单遍 Triton top-k / gfx950 融合 indexer logits + MTP verify 行 top-k |
| [#55411](https://github.com/sgl-project/sglang/pull/55411) | @huaiyu-jiang | [NVIDIA] gdn：SM90 上 bf16 state pool 跑通 FlashInfer MTP verify（Qwen4 H200 配方不再回退 eager） |
| [#48594](https://github.com/sgl-project/sglang/pull/48594) | @Noridom1 | flashattention：frozen-KV MTP draft 正确解析窗口 KV pool——修 Gemma-4 长提示非法内存访问与接受率塌到 1.01 |

### A2 · DeepSeek 相关 · 新提出（15）

**🆕 [#62045](https://github.com/sgl-project/sglang/pull/62045) [MLU] attention：DSA 支持投机解码**　`@chenxb002`

**🆕 [#62104](https://github.com/sgl-project/sglang/pull/62104) [NVIDIA] dsa：GLM prefill indexer 行跨 CUDA TP 分片**　`@zcnrex`

**🚧 [#62102](https://github.com/sgl-project/sglang/pull/62102) / [#62103](https://github.com/sgl-project/sglang/pull/62103) [NPU] deepseek_v41：图像打包并分摊视觉工作到注意力 rank / 可选融合视觉块 + 图重放**　`@AkiYangDev`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62101](https://github.com/sgl-project/sglang/pull/62101) | @Ankit847234 | bailing_moe_v3：PP 载入时跳过跨 stage 的 MLA 投影 |
| 🆕 [#62108](https://github.com/sgl-project/sglang/pull/62108) | @AkiYangDev | 按 ViT 网格计数 DSv4.1 图像 patch |
| 🆕 [#62133](https://github.com/sgl-project/sglang/pull/62133) | @Sptbr | [NPU] dsa：图捕获期间刷新 indexer RoPE 值 |
| 🆕 [#62126](https://github.com/sgl-project/sglang/pull/62126) / ✅ [#62111](https://github.com/sgl-project/sglang/pull/62111) | @xiedeyantu / @zcnrex | deepseek-v4：late-layer tail helper 改从定义模块导入（后者为 lint 修复当日合入） |
| 🆕 [#62176](https://github.com/sgl-project/sglang/pull/62176) | @ceshihao | deepseek_ocr：张量复用与更新时失效缓存相对位置表 |
| 🆕 [#62034](https://github.com/sgl-project/sglang/pull/62034) | @ychu824 | deepseek_ocr：本地 tile 按 vision tower 的 dtype 编码 |
| 🆕 [#62230](https://github.com/sgl-project/sglang/pull/62230) | @dryu-nv | [NVIDIA] dspark：验证期尊重确定性请求种子 |
| 🆕 [#62252](https://github.com/sgl-project/sglang/pull/62252) | @ykakade | dspark：允许 draft 长度短于 checkpoint 块 |
| 🆕 [#62041](https://github.com/sgl-project/sglang/pull/62041) | @nankingjing | lora：部分 MLA qkv_a 投影 adapter 归一化 |
| 🆕 [#62007](https://github.com/sgl-project/sglang/pull/62007) | @qhy991 | dsv4：Triton 3.2 下移位 RoPE uint16 先收窄再 bfloat16 位转换 |

### B1 · 公共模块 · 已合入（精选）

**[#61366](https://github.com/sgl-project/sglang/pull/61366) [CPU] flash-attn：AMX flash_attn_varlen_func 提速 3.30×（geomean）并统一 FA2/FA3 API**　`✅`　`@mingfeima`

**[#56649](https://github.com/sgl-project/sglang/pull/56649) pp：PP 张量消息改走 copy engine 而非 NCCL**　`✅`　`@nvjullin`

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#62145](https://github.com/sgl-project/sglang/pull/62145) / [#62109](https://github.com/sgl-project/sglang/pull/62109) / [#62144](https://github.com/sgl-project/sglang/pull/62144) / [#62123](https://github.com/sgl-project/sglang/pull/62123) / [#61990](https://github.com/sgl-project/sglang/pull/61990) / [#61976](https://github.com/sgl-project/sglang/pull/61976) | @hnyls2002 | KV 启动与配置重构潮：KV 启动阶段扁平化 + tree_cache_builder 改名 / KV setup 移出 ModelRunner 入 KVCacheBuilder / post-capture KV resize 拆出 kv_pool_setup / UnifiedRadixCache 复用 PPSyncSendWindow / draft pools 移入 HiCacheDraftPlan 并统一 retraction / MultimodalRequestProcessor 从 request receiver 抽出 |
| [#61951](https://github.com/sgl-project/sglang/pull/61951) ✅ / [#61966](https://github.com/sgl-project/sglang/pull/61966) ✅ / [#62082](https://github.com/sgl-project/sglang/pull/62082) / [#62110](https://github.com/sgl-project/sglang/pull/62110) | @hnyls2002 | CUDA graph 用量从活跃 graph runner 推导（昨日 🆕）/ leader 单调钟进 RequestReceiver（昨日 🆕）/ PP 事件循环优雅关停 / 移除废弃 `/get_*_info` HTTP 端点 |
| [#62091](https://github.com/sgl-project/sglang/pull/62091) | @dengyx21 | sglang-processor：删除 dynamo-renderer 旧防护，解锁 18 个 parity 用例 |
| [#61363](https://github.com/sgl-project/sglang/pull/61363) | @livingshade | pd：NIXL 传输改同步（与 Mooncake 一致） |
| [#39815](https://github.com/sgl-project/sglang/pull/39815) | @Shunkangz | hicache：direct linker 支持页统一布局 |
| [#57503](https://github.com/sgl-project/sglang/pull/57503) | @JustinTong0323 | AcceptSampling 接受调用方提供的均匀样本与目标概率 |
| [#62121](https://github.com/sgl-project/sglang/pull/62121) / [#61148](https://github.com/sgl-project/sglang/pull/61148) ✅ / [#61105](https://github.com/sgl-project/sglang/pull/61105) / [#61066](https://github.com/sgl-project/sglang/pull/61066) | @mingfeima / @mickqian / @BBuf | CPU INT4 W4A8 GEMM 优化 / VLM 高并发 VRAM 增长限制（12-25 🆕）/ small-K GEMM 融合 / Gemma 3/4 tanh-GeGLU+NVFP4 融合 |
| [#45992](https://github.com/sgl-project/sglang/pull/45992) / [#60557](https://github.com/sgl-project/sglang/pull/60557) / [#56646](https://github.com/sgl-project/sglang/pull/56646) | @yzk1989 / @colman08 / @sunlight798 | kda：QKV 准备与 QK L2 归一化融合 / Triton causal_conv1d 零 padding 行 / zero-expert 恒等 kernel 尺寸校验 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#61997](https://github.com/sgl-project/sglang/pull/61997) muse-glimmer：SM12x 默认 FA4 + CUTLASS FP4 + Humming W4A16**　`@Jiminator`（同日 11 连内核冲刺：[#61998](https://github.com/sgl-project/sglang/pull/61998) SM120 FA4 统一 verify 调度、[#61999](https://github.com/sgl-project/sglang/pull/61999) 融合 QK-Norm/RoPE/KV-store、[#62000](https://github.com/sgl-project/sglang/pull/62000) NVFP4 draft KV-only 投影、[#62001](https://github.com/sgl-project/sglang/pull/62001) NVFP4 embedding gather、[#62002](https://github.com/sgl-project/sglang/pull/62002) DFlash ring 裁剪、[#62003](https://github.com/sgl-project/sglang/pull/62003) CUTLASS FP4 autotune 扩桶、[#62004](https://github.com/sgl-project/sglang/pull/62004) token-ID 内联、[#62005](https://github.com/sgl-project/sglang/pull/62005) flush_cache 保留分配块、[#62060](https://github.com/sgl-project/sglang/pull/62060) sandwich RMSNorm+NVFP4 融合、[#62061](https://github.com/sgl-project/sglang/pull/62061) BF16 SwiGLU 直包 NVFP4）

**🆕 [#62243](https://github.com/sgl-project/sglang/pull/62243) tokenizer：在已验证 o200k 词边界并行处理长 NFC prompt**　`@kevin-mii`

**🆕 [#62135](https://github.com/sgl-project/sglang/pull/62135) hisparse：周期性 KV 检索复用（retrieve_stride / StrideKV）**　`@xuebingchibubao`

**🚧 [#62156](https://github.com/sgl-project/sglang/pull/62156) scheduler：按首 token 与流式延迟提示给等待请求排序**　`@HaoyangPing0324`

#### scheduler / mem_cache / PD 分离

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62147](https://github.com/sgl-project/sglang/pull/62147) | @hnyls2002 | mem_cache：统一 `kv_cache_configurator` 与 `pool_configurator` 包 |
| 🆕 [#62204](https://github.com/sgl-project/sglang/pull/62204) / [#62175](https://github.com/sgl-project/sglang/pull/62175) / [#62124](https://github.com/sgl-project/sglang/pull/62124) / [#62232](https://github.com/sgl-project/sglang/pull/62232) | scheduler | 给 KV pool 定容的投机步编号 / 混合批 decode 行不计入未缓存 prefill token / prefill 准入 decode 上限保持线性 / 拒绝非有限 prefill delayer 队列比 |
| 🆕 [#62203](https://github.com/sgl-project/sglang/pull/62203) / [#62211](https://github.com/sgl-project/sglang/pull/62211) / [#62210](https://github.com/sgl-project/sglang/pull/62210) / [#62129](https://github.com/sgl-project/sglang/pull/62129) / [#62136](https://github.com/sgl-project/sglang/pull/62136) / [#62089](https://github.com/sgl-project/sglang/pull/62089) | mem_cache | publish 无新节点时冲刷延迟未发布 SWA 内部点备份 / 强制 radix miss 丢 staged Mamba 拷贝 / FORCE_MISS 下流式会话私有命中保持 / 拷贝等待失败时释放完成 embedding 读 / Rust 侧投影 prefill 准入前缀 token 数 / HybridSWAPool 计入 attn_dcp_size |
| 🆕 [#62139](https://github.com/sgl-project/sglang/pull/62139) / [#62138](https://github.com/sgl-project/sglang/pull/62138) / [#62200](https://github.com/sgl-project/sglang/pull/62200) / [#62097](https://github.com/sgl-project/sglang/pull/62097) | PD 分离 | 复用 Mooncake Mamba state slice range / 拒绝不兼容 Mamba slice 布局 / NIXL room 台账在失败与并发清理时结算 / NixlTransport 同步轮询加有界退避 |
| 🆕 [#62159](https://github.com/sgl-project/sglang/pull/62159) / [#62172](https://github.com/sgl-project/sglang/pull/62172) / [#62158](https://github.com/sgl-project/sglang/pull/62158) / [#62100](https://github.com/sgl-project/sglang/pull/62100) | hicache | L1/L2 冷启动 free-list 分级限界 + L3 备份写合并 / SiMM 与 NPU memcache 键按模型与 TP 宽度加命名空间 / Mooncake rank 后缀 MHA 对象按 TP 宽度键控 / File 启动扫描不触碰其他模型页面 |

#### attention / kernel / 采样

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#62202](https://github.com/sgl-project/sglang/pull/62202) | @DarkSharpness | FP32 LiteTopK prefill top-k：3×2048 TMA ring + 32 位合并直方图 |
| 🆕 [#62222](https://github.com/sgl-project/sglang/pull/62222) | @bupt-lxc | kvcache：HND 与 ROCm FP8 KV 写融合 |
| 🆕 [#62174](https://github.com/sgl-project/sglang/pull/62174) / [#62143](https://github.com/sgl-project/sglang/pull/62143) / [#62160](https://github.com/sgl-project/sglang/pull/62160) / [#62155](https://github.com/sgl-project/sglang/pull/62155) / [#62173](https://github.com/sgl-project/sglang/pull/62173) | attention 修复 | merge_state 空 split NaN 与 int32 溢出 / GDN chunk prefill 保留零 log-decay / GDP draft state 在自适应验证时留在正确请求行 / k1_body pTt 载入独立 mbarrier / KDA chunk prefill 无界 gate 下对角融合修复 |
| 🆕 [#62162](https://github.com/sgl-project/sglang/pull/62162) / [#62131](https://github.com/sgl-project/sglang/pull/62131) / [#62084](https://github.com/sgl-project/sglang/pull/62084) / [#62040](https://github.com/sgl-project/sglang/pull/62040) | kernel | 融合 QK-norm 在 PDL 等待前预取静态权重 / `_verify_combine_stage2` num_warps 1→8 / fp32 Triton extend tile 限共享内存 / multicast 拷贝跨 GPU 排序 |
| 🆕 [#62142](https://github.com/sgl-project/sglang/pull/62142) / [#62219](https://github.com/sgl-project/sglang/pull/62219) / [#62221](https://github.com/sgl-project/sglang/pull/62221) | MoE | FlashInfer sentinel dispatch 支持小 batch BF16/FP16 路由权重 / sigmoid gate top-k 打包时掩蔽符号扩展位 / GLM-4 MoE 与 MiniCPM5 融合 shared expert 按 1/EP 缩放 |
| 🆕 [#62137](https://github.com/sgl-project/sglang/pull/62137) / [#61993](https://github.com/sgl-project/sglang/pull/61993) / [#62024](https://github.com/sgl-project/sglang/pull/62024) | 采样 | 仅 min_new_tokens 时跳过词表计数 / 并行采样确定性预热批处理 / stop 匹配改用客户端实际收到文本 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#61977](https://github.com/sgl-project/sglang/pull/61977) – [#62090](https://github.com/sgl-project/sglang/pull/62090) | @nankingjing 修复潮 | 单日 30+ 连：sglang-processor/renderer、rust-server、diffusion、multimodal、function_call、observability、配置校验等 |
| [#62141](https://github.com/sgl-project/sglang/pull/62141) – [#62247](https://github.com/sgl-project/sglang/pull/62247) | AMD @tnguyeng 调优 10 连 🚧 | gfx942 W4A16 MoE tile 调优（GLM-5.3-Flash / Qwen4-35B / Qwen3.8-Flash-Next / MiniMax-M3.1 TP2/TP8）、muse-spark FlyDSL 小批 MXFP4、HC mix 提速、FP8 block-scale GEMM 行等 |
| [#62246](https://github.com/sgl-project/sglang/pull/62246) / [#62227](https://github.com/sgl-project/sglang/pull/62227) / [#62182](https://github.com/sgl-project/sglang/pull/62182) / [#62154](https://github.com/sgl-project/sglang/pull/62154) / [#62130](https://github.com/sgl-project/sglang/pull/62130) | 新模型 | SenseNova-Decision-4B / Dexmal DM1-Flash VLA / Hy4-preview 上 Ascend NPU / Inkling-2 NPU 推理 / Ling-3.1-flash（BailingMoeV3）适配 A3/A5 |
| [#62178](https://github.com/sgl-project/sglang/pull/62178) / [#62189](https://github.com/sgl-project/sglang/pull/62189) / [#62164](https://github.com/sgl-project/sglang/pull/62164) / 🚧 [#62165](https://github.com/sgl-project/sglang/pull/62165) / [#62201](https://github.com/sgl-project/sglang/pull/62201) | simulator @WEIXILIN0307 | 多实例共置集群基准 / 重复 serving 校准 / 跨进程共享 L3 HiCache 键存储 / 共享 L3 容量逐出与时序建模 / 平台存储容量接线 |
| [#62115](https://github.com/sgl-project/sglang/pull/62115) / [#62120](https://github.com/sgl-project/sglang/pull/62120) / [#62122](https://github.com/sgl-project/sglang/pull/62122) / [#62012](https://github.com/sgl-project/sglang/pull/62012) – [#62010](https://github.com/sgl-project/sglang/pull/62010) | 平台修复 | AMD quick-reduce HIP 句柄导出前查 peer 布局 / Gluon gfx950 调度提示兼容 / ROCm 容器旧 glibc 重建 PD router / MUSA 内核修复 3 连 |
| [#62148](https://github.com/sgl-project/sglang/pull/62148) / [#62149](https://github.com/sgl-project/sglang/pull/62149) / [#62216](https://github.com/sgl-project/sglang/pull/62216) / [#62207](https://github.com/sgl-project/sglang/pull/62207) / [#62212](https://github.com/sgl-project/sglang/pull/62212) | benchmark | 单次流量比较多个命名 goodput profile / 稳态 token 分桶免逐 chunk 保留 / server_batch 按请求预热缓存前缀 / 预热与 trace 参数校验 / Mooncake 重放 trace pacing |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（0）

当日窗口内 ascend 无 DeepSeek 相关合入（假期周日，合入总量 11 条均为通用模块/模型项，见 B1）。

### A2 · DeepSeek 相关 · 新提出（6）

**🆕 [#28815](https://github.com/vllm-project/vllm-ascend/pull/28815) DeepSeek-V4.1：非末段 prefill chunk 启用 PCP>1 解码器尾跳过**　`@QwertyJack`

**🚧 [#28859](https://github.com/vllm-project/vllm-ascend/pull/28859) KV Cache：剩余 MLA/SFA 模型迁入统一分配器，删除遗留 MLA 路径**　`@Angazenn`（KVCacheGroup 统一化收官段）

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#28849](https://github.com/vllm-project/vllm-ascend/pull/28849) | @xiaohaifeng1999 | V4.1：breakable PIECEWISE 重放前刷新 Engram 查找 |
| 🆕 [#28842](https://github.com/vllm-project/vllm-ascend/pull/28842) | @zabr1314 | SpecDecode：Inkling 2 DSpark 投机解码上 MRV2 |
| 🆕 [#28802](https://github.com/vllm-project/vllm-ascend/pull/28802) | @QwertyJack | 移除过时的 Qwen3.5 MTP forward backport 与死 GDN helper |
| 🆕 [#28812](https://github.com/vllm-project/vllm-ascend/pull/28812) | @zhangjinchi0013 | 窗口化 DFlash draft block 适配 packed 混合 KV 页 |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26556](https://github.com/vllm-project/vllm-ascend/pull/26556) / [#28782](https://github.com/vllm-project/vllm-ascend/pull/28782) | @jixuanlu / @submitter-dev | **Main2Main v0.36.0**：vLLM release tag 升级合入 / 适配 vLLM main（a2bf3a18） |
| [#24867](https://github.com/vllm-project/vllm-ascend/pull/24867) | model | Amazon Ergo MXFP8 上 Ascend |
| [#27955](https://github.com/vllm-project/vllm-ascend/pull/27955) | @HXL0024 | attention：GLM / Kimi / Qwen 共享头并行投影与权重分片 |
| [#26460](https://github.com/vllm-project/vllm-ascend/pull/26460) / [#25878](https://github.com/vllm-project/vllm-ascend/pull/25878) | @qjgggsse / @qijiajin | Qwen4/3.8 GDN prefill 融合 kernel + 内部前缀 cache checkpoint / Qwen3.5 MRoPE 查找与 RMSNorm 偏移并入 Triton QKV split |
| [#28093](https://github.com/vllm-project/vllm-ascend/pull/28093) / [#27701](https://github.com/vllm-project/vllm-ascend/pull/27701) / [#27379](https://github.com/vllm-project/vllm-ascend/pull/27379) | 重构 | AR 投机解码 attention metadata 准备简化 / PCP+DCP prefill 移除 Ascend PCP 分区补丁 / 移除遗留 QFA INT8 cache 分配 |
| [#28498](https://github.com/vllm-project/vllm-ascend/pull/28498) / [#27499](https://github.com/vllm-project/vllm-ascend/pull/27499) | @RonnieWang0223 | EPLB：HIXL 回滚失败记录原始错误 / 慢 rank 初始化提高 HIXL 会话超时 |

### B2 · 公共模块 · 新提出（精选）

**🆕 [#28807](https://github.com/vllm-project/vllm-ascend/pull/28807) – [#28800](https://github.com/vllm-project/vllm-ascend/pull/28800) @QwertyJack 反猴子补丁重构 8 连**：HAS_TRITON 补丁改 `NPUWorker._validate_triton` / 删除 glm5_next_mtp、ptd_token_id、旧 Qwen3 DSpark shim / 删除 patch_eplb 无用配置补丁 / 删除 310P ar_speculator 死补丁 / 删除 Qwen3-VL-MoE PP 层范围补丁 / 删除 gather_mm_embeddings 补丁 / patch_worker_profiler 改 `_validate_profiler_config`

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🚧 [#28869](https://github.com/vllm-project/vllm-ascend/pull/28869) / [#28855](https://github.com/vllm-project/vllm-ascend/pull/28855) / [#28843](https://github.com/vllm-project/vllm-ascend/pull/28843) / 🚧 [#28840](https://github.com/vllm-project/vllm-ascend/pull/28840) | KV Pool | pool PD 分组写与前缀重叠简化 / AscendStore scheduler 处理无 prompt_token_ids 的纯 embedding 提示 / 共享池尊重解析后 KV 布局 / preempt offload 改用公开 KVCacheManager API |
| 🆕 [#28832](https://github.com/vllm-project/vllm-ascend/pull/28832) / [#28858](https://github.com/vllm-project/vllm-ascend/pull/28858) / [#28829](https://github.com/vllm-project/vllm-ascend/pull/28829) | KV 基础设施 | 压缩混合 KV 的前缀哈希与恢复解耦 / Mooncake Pull 握手拒绝不匹配 kernel block size / Mooncake pull 允许更大 decode TP |
| 🚧 [#28851](https://github.com/vllm-project/vllm-ascend/pull/28851) / [#28822](https://github.com/vllm-project/vllm-ascend/pull/28822) / [#28817](https://github.com/vllm-project/vllm-ascend/pull/28817) / 🚧 [#28868](https://github.com/vllm-project/vllm-ascend/pull/28868) | spec | Qwen4 DSpine2 b8 draft ACLGraph 捕获 / dense DFlash draft KV 与 MXFP8 target kernel 分离 / DFlash vocab-TP skip_drafts 对齐 / 免逐步重建 attn_vllm_config |
| 🆕 [#28846](https://github.com/vllm-project/vllm-ascend/pull/28846) / [#28830](https://github.com/vllm-project/vllm-ascend/pull/28830) / [#28818](https://github.com/vllm-project/vllm-ascend/pull/28818) 🚧 / [#28823](https://github.com/vllm-project/vllm-ascend/pull/28823) | Qwen/A5 | A5 融合 Qwen4 MXFP8 Union prefill 准备与 indexer 状态更新 / qwen4_exp TP 分片 bf16 LightningIndexerV2 prefill 打分 / 全注意力输出门控+逐 token INT8 量化融合 / 全投机 decode 批免冗余 padding 检查 |
| 🆕 [#28827](https://github.com/vllm-project/vllm-ascend/pull/28827) / [#28816](https://github.com/vllm-project/vllm-ascend/pull/28816) / [#28798](https://github.com/vllm-project/vllm-ascend/pull/28798) / 🚧 [#28850](https://github.com/vllm-project/vllm-ascend/pull/28850) | MoE/310P | Inkling 2 Mini MoE 融合 softcapped SwiGLU + AiCore 路由 + opt-in 在线 W8A8 / A3 本地 INT8 shared-expert Down 先于 AllToAll 排队 / 310P softmax MoE 路由跳过恒等缩放 / 310P 预打包 N16 MoE expert + INT4 直分发 |
| 🆕 [#28853](https://github.com/vllm-project/vllm-ascend/pull/28853) / [#28854](https://github.com/vllm-project/vllm-ascend/pull/28854) / [#28826](https://github.com/vllm-project/vllm-ascend/pull/28826) / [#28797](https://github.com/vllm-project/vllm-ascend/pull/28797) | 修复 | 零 token 行在 draft 前时 gather 非前缀投机行 / enforce_eager 下跳过未用 TextGR FRACTAL_NZ 拷贝 / OMP_NUM_THREADS 按 cgroup CPU 配额封顶 / 免 worker 解析 Ascend 编译器选项 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#28838](https://github.com/vllm-project/vllm-ascend/pull/28838) / [#28836](https://github.com/vllm-project/vllm-ascend/pull/28836) / [#28834](https://github.com/vllm-project/vllm-ascend/pull/28834) | CPU binding | /proc OSError 跳过 IRQ 绑定 / npu-smi 输出异常兜底 / 运行时读取 ASCEND_RT_VISIBLE_DEVICES |
| [#28841](https://github.com/vllm-project/vllm-ascend/pull/28841) / [#28839](https://github.com/vllm-project/vllm-ascend/pull/28839) | 构建/稳健性 | batch_invariant_ops 安装失败退出非零 / A5 缺 ops-tensor 头时跳过 gmm_swiglu_oai_mx_quant |
| [#28844](https://github.com/vllm-project/vllm-ascend/pull/28844) / [#28847](https://github.com/vllm-project/vllm-ascend/pull/28847) / [#28848](https://github.com/vllm-project/vllm-ascend/pull/28848) | 修复 | batch job 十个样本后保持 decode 估计更新 / MiniMax A3 TP4 解除 BF16 MMRS prefill 上限 / RFork 布局传输后重建派生张量 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
