---
title: "sglang & vllm-ascend PR 日报 2026-12-16"
date: 2026-12-16 08:00:00 +0800
categories: [仓库跟踪]
tags: [sglang, vllm-ascend, DeepSeek, 每日追踪]
---

> **统计窗口：2026-12-15 08:00 → 2026-12-16 08:00（UTC+8）**
> 图例：🆕 新提出 ｜ ✅ 已合入 ｜ 🚧 草稿（draft）　·　数据来自 GitHub API，按 DeepSeek 相关 / 公共模块 / 其他重要三级分类

## 本期速览

| 仓库 | 新提出 | 已合入 | 其中 DeepSeek 相关 |
| --- | :-: | :-: | :-: |
| [sgl-project/sglang](https://github.com/sgl-project/sglang) | 347 | 83 | 51 |
| [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend) | 193 | 94 | 35 |

- **sglang 侧**：NPU DCP 大改合入——**MLA/DSA 从页 ownership 切换到 token sharding**（含 P/D 传输）；DeepSeek-V4.1 侧 LoRA 全组件适配、多模态 PP PD prefill、910B 分组 INT8 KV cache 齐发；系统性修复潮：**@NingLee int64 偏移加宽 ~20 连** + **@Chosen-David kernel 加固 reland ~20 连**（上轮回退的 #57728-#57741 批量重新落地）。
- **vllm-ascend 侧**：🆕 **DeepGEMM MegaMoE 支持原生 W4A4 MXFP4**；🆕 POD W4A4 decode 后端合入；环境动荡日：triton-ascend 升级、CANN bump、MemCache 异步 lookup 三者**当日合入当日回退**；版本线启动 v0.35.0rc1 准备。

## sgl-project/sglang

### A1 · DeepSeek 相关 · 已合入（6）

**[#49271](https://github.com/sgl-project/sglang/pull/49271) [NPU] dcp：MLA 与 DSA 切换到 token sharding**　`✅`　`@qybnb`

NPU 上 MLA/DSA target attention KV 从页 ownership 改为 token ownership（DCP2 下 rank0 持 0/2/4…、rank1 持 1/3/5…），覆盖 P/D 传输；普通 DSA index-K/scale 与 draft KV 保持复制。token 切分产生大量短段，传输前先 gather 到各目标 rank 的连续 NPU buffer。

**[#53273](https://github.com/sgl-project/sglang/pull/53273) [NPU] deepseek-v4.1：非 arch35 NPU 启用 CANN MhcPost**　`✅`　`@AndyLi429`

mHC 残差更新由多条 PyTorch 算子融合为单个 CANN `MhcPost` 调用（保留空批快路径与不支持形状的 PyTorch 回退）。

**[#57049](https://github.com/sgl-project/sglang/pull/57049) [NPU] disaggregation：DeepSeek-V4.1 启用 decode radix cache**　`✅`　`@xiedeyantu`

此前 Ascend DSv4.1 KV 布局在启动即被拒，多轮对话被迫重发前缀页；现对压缩比全为 1/2 的池放行 `--disaggregation-decode-enable-radix-cache`（C1/C2 KV 与 index 行共享全页 ID）。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#56517](https://github.com/sgl-project/sglang/pull/56517) | @weireweire | dspark：draft 采样参数按 slot 单 Triton launch 解析（昨日新提今日合入） |
| [#56495](https://github.com/sgl-project/sglang/pull/56495) | @weireweire | dsv4：early-verify 与 draft-block attention metadata 刷新融合（昨日新提今日合入） |
| [#58544](https://github.com/sgl-project/sglang/pull/58544) | @mickqian | cookbook：DSv4.1 新增 Computer-Use Agents 章节（截图逐字节重发等三条客户端铁律与违约实测代价） |

### A2 · DeepSeek 相关 · 新提出（43）

**🆕 [#58436](https://github.com/sgl-project/sglang/pull/58436) [NVIDIA] DeepSeek-V4.1/decode：Hopper 上词表投影分片 + 专家交换融合**　`🆕`　`@syhya`

**🆕 [#58437](https://github.com/sgl-project/sglang/pull/58437) DeepSeek-V4.1/prefill：独立 prefill worker 上的请求批处理**　`🆕`　`@syhya`

**🆕 [#58356](https://github.com/sgl-project/sglang/pull/58356) lora：支持 DeepSeek-V4.1 attention / compressor / MoE adapters**　`🆕`　`@jybsuper`

**🆕 [#58322](https://github.com/sgl-project/sglang/pull/58322) DeepSeek-V4.1：启用多模态 pipeline-parallel PD prefill**　`🆕`　`@Ell1fun`

**🆕 [#58429](https://github.com/sgl-project/sglang/pull/58429) [NPU] dsv4：910B 上 DSv4.1 Flash 分组 INT8 KV 与 indexer caches**　`🆕`　`@INBreezefall`

**🚧 [#58522](https://github.com/sgl-project/sglang/pull/58522) [SM120] attention：FlashInfer 读 Qwen 稀疏 FP4 与 DSv4.1 混合 KV 页**　`🚧`　`@tiffany940107`

**🚧 [#58521](https://github.com/sgl-project/sglang/pull/58521) [AMD] dsv4：gfx950 上 DSv4.1 原生 MXFP4 KV cache**　`🚧`　`@long10024070`

**🚧 [#58398](https://github.com/sgl-project/sglang/pull/58398) [AMD] dsa：gfx950 原生 HIP 稀疏 MLA prefill/decode kernels（mxfp4_ds_mla）**　`🚧`　`@matthewygf`

**🚧 [#58337](https://github.com/sgl-project/sglang/pull/58337) [AMD] deepseek-v4.1：gfx942 token-parallel prefill**　`🚧`　`@JoursBleu`

**🚧 [#58311](https://github.com/sgl-project/sglang/pull/58311) [AMD] deepseek_v4：DSv4.1 decode query 的 RoPE+MXFP8 量化并入 wq_b GEMM epilogue（Hyperloom）**　`🚧`　`@radwivedula`

#### 修复与正确性

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58525](https://github.com/sgl-project/sglang/pull/58525) | @jybsuper | deepseek-v4：fused compressor slots 对齐 live prefill 行（highest-priority） |
| [#58445](https://github.com/sgl-project/sglang/pull/58445) | @nautaa | hf3fs：MLA KV 存储尊重 rank_replicated |
| [#58442](https://github.com/sgl-project/sglang/pull/58442) | @xiedeyantu | [Ascend] hicache：DSv4 页 slot indices 跨 H2D 层复用 |
| [#58405](https://github.com/sgl-project/sglang/pull/58405) | @05yuki | deepseek-v4：LoRA batch info 跨 SWA bounded replay tail 重准备 |
| [#58419](https://github.com/sgl-project/sglang/pull/58419) | @sam0532 | dsv4：修复多步 draft seq_lens、low_ratio_pos_i64 与 per-step out_cache_loc |
| [#58220](https://github.com/sgl-project/sglang/pull/58220) | @Ronnie-Rui | dsv4：decode 读活跃共享表时返回 POST_REPLAY WAR barrier |
| [#58320](https://github.com/sgl-project/sglang/pull/58320) | @booty-chw | disaggregation：DSA Index-K buffer 按模型层 ID 配对 |
| [#58541](https://github.com/sgl-project/sglang/pull/58541) | @torpedo-leaf | dsa：adaptive DCP top-k 单例按可达 tier 与 capture rows 限界 |
| [#58390](https://github.com/sgl-project/sglang/pull/58390) | @linkewy | sail：GLM-5.3-Flash 压缩 DSA index KPool 与 FlashMLA topk_length 链 |
| [#58269](https://github.com/sgl-project/sglang/pull/58269) | @phphlio1 | model-loader：Dots3 NextN 与 Hunyuan V4 Flash DFly 保留 RunAI 权重 |

#### @Chosen-David kernel 加固 reland 系列（上轮 #57728-#57741 回退后批量重新落地，DS 相关条目）

| PR | 要点 |
| --- | --- |
| [#58474](https://github.com/sgl-project/sglang/pull/58474) | DSV4 Triton MLA decode：OOB 读、topk_length=None、gridDim.y≥65536、int64、空批修复 |
| [#58476](https://github.com/sgl-project/sglang/pull/58476) | cache_move 与 MLA scale writer：int64 指针偏移 + 空/sentinel 防护 |
| [#58495](https://github.com/sgl-project/sglang/pull/58495) | dsa transform_index：OOB topk_indices 防护 + int64 + strided/空场景 |
| [#58490](https://github.com/sgl-project/sglang/pull/58490) / [#58492](https://github.com/sgl-project/sglang/pull/58492) / [#58497](https://github.com/sgl-project/sglang/pull/58497) / [#58491](https://github.com/sgl-project/sglang/pull/58491) | dsv4_main_kv_store（int32 >2GiB 溢出）/ dsv4_request_window_copy（别名拷贝 CTA 竞态）/ dsv4_unified_kv_store / shuffle_5d_cache 全面加固 |
| [#58488](https://github.com/sgl-project/sglang/pull/58488) | attention：NoPE MLA 零宽 q_rope + 禁 ragged prefill（FlashInferMLAAttnBackend） |
| [#58481](https://github.com/sgl-project/sglang/pull/58481) / [#58487](https://github.com/sgl-project/sglang/pull/58487) | mla_kv_pack_quantize_fp8 / MXFP8 KV·quant Triton kernels：FP8 cast 钳制、非 pow2 维度、负 slot、int64 |

#### 性能与其他

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58412](https://github.com/sgl-project/sglang/pull/58412) | @YaoleWu | [NVIDIA] dsv41：prefill indexer kernels 跨请求长度复用 |
| [#58342](https://github.com/sgl-project/sglang/pull/58342) | @ejhuang1 | deepseek_v4：flashmla_mega pack_query 的 bit-exact Triton kernel |
| [#58340](https://github.com/sgl-project/sglang/pull/58340) / [#58339](https://github.com/sgl-project/sglang/pull/58339) | @ejhuang1 | deepseek_v4：wo_b 为 BF16 时守护 deepgemm_mxfp8_input / EXTEND autotune dummy 按 request pool 限界 |
| [#58347](https://github.com/sgl-project/sglang/pull/58347) | @Ronnie-Rui | moe/deepgemm：强制 OAI-SwiGLU、swiglu_limit 与 0-token parity |
| [#58287](https://github.com/sgl-project/sglang/pull/58287) | @kpham-sgl | deep_gemm：在调用方权重上预热分组 FP8 GEMM，调整 scale recipes 与布局对齐 |
| 🚧 [#58384](https://github.com/sgl-project/sglang/pull/58384) | @ejhuang1 | deepseek_v4：O(1) expert_params_mapping 查找 + load_weights 非 local EP 预过滤 |
| 🚧 [#58382](https://github.com/sgl-project/sglang/pull/58382) | @ejhuang1 | deepseek_v4：静态 1-to-1 EPLB 排列折入 MoEGate 权重 |
| 🚧 [#58383](https://github.com/sgl-project/sglang/pull/58383) | @ejhuang1 | function_call：DSML tool names 在参数闭合前流式输出 |
| 🚧 [#58559](https://github.com/sgl-project/sglang/pull/58559) | @mickqian | multimodal/cache：重发的 DSv4.1 截图直接走预处理缓存（computer-use 场景） |
| 🚧 [#58520](https://github.com/sgl-project/sglang/pull/58520) | @mickqian | deepseek：对齐 DSv4.1 参考编码器的 tool calls 与 turn reasoning |
| [#58561](https://github.com/sgl-project/sglang/pull/58561) | @mickqian | server-args：为 DSv4.1 vision tower 预留 VLM 内存 |
| 🚧 [#58355](https://github.com/sgl-project/sglang/pull/58355) | @askiad | mem_cache：SCALA 流式活跃 KV cache 与 recurrent state |
| 🚧 [#58470](https://github.com/sgl-project/sglang/pull/58470) | @AveZorgen | [NPU] dsa：经 BF16 反量化的 INT8 KV cache + DCP 支持 |
| [#58391](https://github.com/sgl-project/sglang/pull/58391) | @wuxinyue-selene | [Doc][Ascend] deepseek：新增 Engram host offload 指南 |

### B1 · 公共模块 · 已合入（精选）

**路由 / KV 共享 / KV cache**

**[#56963](https://github.com/sgl-project/sglang/pull/56963) super_node_sharing 5/N：SupernodeLinker peer L1/L3 KV sharing 后端**　`✅`　`@hzh0425`

**[#56952](https://github.com/sgl-project/sglang/pull/56952) router：adaptive TTFT-aware load_based 调度 + L3 遥测**　`✅`　`@hzh0425`（昨日新提今日合入）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#55684](https://github.com/sgl-project/sglang/pull/55684) | @Qiaolin-Yu | kv-cache：Qwen4 QSA 新增 fp4_e4m3_block16 KV cache |
| [#56417](https://github.com/sgl-project/sglang/pull/56417) | @neilkg | sampling：sampled 投机验证支持 watermark（12-11 新提今日合入） |
| [#51742](https://github.com/sgl-project/sglang/pull/51742) | @guapisolo | disaggregation：拒绝 metadata buffer 布局不一致的 PD 对端 |
| [#51203](https://github.com/sgl-project/sglang/pull/51203) | @wutaosang | [NPU] dsv4：prefill graph 支持上下文长度上限 |
| [#43603](https://github.com/sgl-project/sglang/pull/43603) | @akatsukiwork0320 | offloader：公共权重卸载工厂与 post-load hook |
| [#58260](https://github.com/sgl-project/sglang/pull/58260) | @hzh0425 | simulator：L2 load-back 串行化、2-phase draft steps、支持 DFLASH |

**服务端 / 采样 / 多模态**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#58257](https://github.com/sgl-project/sglang/pull/58257) | @alphabetc1 | engine：启动时尊重 CUDA_DEVICE_MAX_CONNECTIONS |
| [#58265](https://github.com/sgl-project/sglang/pull/58265) | @hnyls2002 | distributed：防止自定义 process group 分裂出绑定设备的默认组 |
| [#58545](https://github.com/sgl-project/sglang/pull/58545) | @mickqian | http_server：默认 HTTP keep-alive 从 5s 提到 75s |
| [#58184](https://github.com/sgl-project/sglang/pull/58184) / [#58159](https://github.com/sgl-project/sglang/pull/58159) | @ShangmingCai | sglang-server / tokenizer_manager：拒绝带健康检查前缀的客户端 rid（双端同修） |
| [#56684](https://github.com/sgl-project/sglang/pull/56684) | @torpedo-leaf | encoder：修复并发请求下 EmbeddingPool slot 提前复用 |
| [#54445](https://github.com/sgl-project/sglang/pull/54445) | @enternal111 | multimodal：Qwen-VL 视频 GPU OOM 后回退 CPU 解码/缩放 |
| [#50631](https://github.com/sgl-project/sglang/pull/50631) | @alphabetc1 | mamba：清理 rematch 失败后遗留的 COW 源状态槽 |

### B2 · 公共模块 · 新提出（精选）

**系统性修复潮（两大连发系列）**

**@NingLee int64 偏移加宽系列（约 20 连）**：[#58201](https://github.com/sgl-project/sglang/pull/58201) MLA concat_and_cast_mha_k、[#58206](https://github.com/sgl-project/sglang/pull/58206) GDN 融合投影、[#58207](https://github.com/sgl-project/sglang/pull/58207) silu_mul_add_delta、[#58208](https://github.com/sgl-project/sglang/pull/58208) mean_kernel、[#58209](https://github.com/sgl-project/sglang/pull/58209) qk_norm、[#58210](https://github.com/sgl-project/sglang/pull/58210) Gemma RMSNorm、[#58211](https://github.com/sgl-project/sglang/pull/58211) silu_and_mul_clamp、[#58213](https://github.com/sgl-project/sglang/pull/58213) scale-shift、[#58202](https://github.com/sgl-project/sglang/pull/58202) MiniMax SwiGLU、[#58203](https://github.com/sgl-project/sglang/pull/58203) Gemma4、[#58197](https://github.com/sgl-project/sglang/pull/58197)/[#58198](https://github.com/sgl-project/sglang/pull/58198) rmsnorm_scale_shift、[#58199](https://github.com/sgl-project/sglang/pull/58199) muse_spark norm-gate、[#58200](https://github.com/sgl-project/sglang/pull/58200) vision RoPE、[#58204](https://github.com/sgl-project/sglang/pull/58204) diffusion rotary——全仓 Triton kernel 行偏移统一 int64 化。

**@Chosen-David kernel 加固 reland 系列（约 20 连，#57728-#57741 重新落地）**：[#58479](https://github.com/sgl-project/sglang/pull/58479) fused_moe_router、[#58478](https://github.com/sgl-project/sglang/pull/58478) ALiBi slopes 支持、[#58480](https://github.com/sgl-project/sglang/pull/58480) DCP 下 MLA KV 走 store_mla、[#58482](https://github.com/sgl-project/sglang/pull/58482) mamba no_buffer donate、[#58483](https://github.com/sgl-project/sglang/pull/58483) DeepEP waterfill EP≥32 溢出、[#58484](https://github.com/sgl-project/sglang/pull/58484) draft-extend DP logprob 对齐、[#58485](https://github.com/sgl-project/sglang/pull/58485) cache_locs int32 溢出、[#58486](https://github.com/sgl-project/sglang/pull/58486) OPT FP8 ViewBackward0 崩溃、[#58489](https://github.com/sgl-project/sglang/pull/58489) nvfp4_kv_cache、[#58496](https://github.com/sgl-project/sglang/pull/58496)/[#58501](https://github.com/sgl-project/sglang/pull/58501) embedding LoRA、[#58498](https://github.com/sgl-project/sglang/pull/58498) grammar bitmask、[#58499](https://github.com/sgl-project/sglang/pull/58499) AWQ Triton、[#58500](https://github.com/sgl-project/sglang/pull/58500) dflash_candidates、[#58505](https://github.com/sgl-project/sglang/pull/58505) small_field_copy。

**调度修复（@selfanti 四连）**

| PR | 要点 |
| --- | --- |
| [#58295](https://github.com/sgl-project/sglang/pull/58295) | 剩余 chunk 预算不足一页时防 mixed-chunk prefill 饥饿 |
| [#58296](https://github.com/sgl-project/sglang/pull/58296) | 优先级抢占释放 slot 后重算 batch_is_full |
| [#58297](https://github.com/sgl-project/sglang/pull/58297) | DecodeProjection 计入页舍入与 state-slot 成本 |
| [#58298](https://github.com/sgl-project/sglang/pull/58298) | chunked prefill 续段强制 truncation_align_size |

**HiCache / 内存 / 权重**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58420](https://github.com/sgl-project/sglang/pull/58420) | @nainiu258 | hicache：buffer_only host memory 模式支持 DCP |
| 🆕 [#58290](https://github.com/sgl-project/sglang/pull/58290) / [#58284](https://github.com/sgl-project/sglang/pull/58284) | @shyeh25 | hicache：GPU 命中前缀刷新 storage lease / 移除路径的旧 SWA windows |
| [#58294](https://github.com/sgl-project/sglang/pull/58294) | @shyeh25 | hicache：单次 L3 prefetch 的 storage batches 并行读 |
| [#58259](https://github.com/sgl-project/sglang/pull/58259) | @kpham-sgl | hicache：--hicache-size 按 hybrid Mamba host pool 实际字节拆分 |
| 🆕 [#58280](https://github.com/sgl-project/sglang/pull/58280) | @alphabetc1 | mamba：prefill/decode checkpoint 默认保留到 level 2 |
| [#58458](https://github.com/sgl-project/sglang/pull/58458) | @LightRadiance | mem_cache：释放 host 资源前等待 fenced write-back ack |
| [#58373](https://github.com/sgl-project/sglang/pull/58373) | @metamergebot | mem-cache：完成请求的 forwarded 末 token 留给下一 turn prefill |

**PD / Mooncake / EPD**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58352](https://github.com/sgl-project/sglang/pull/58352) | @nufukim | disaggregation：stateless EPD pull-cache + 三级 embedding cache |
| 🆕 [#58313](https://github.com/sgl-project/sglang/pull/58313) | @Ceceliachenen | encoder：opt-in 自适应 Top-K encoder 亲和 + 双 header 背压 |
| [#58299](https://github.com/sgl-project/sglang/pull/58299) / [#58300](https://github.com/sgl-project/sglang/pull/58300) | @shyeh25 | mooncake：TP-up 的 SWA/draft-ring head slices GPU 聚合 / TP-up KV head slices 直写 decode pool |
| [#58276](https://github.com/sgl-project/sglang/pull/58276) 🚧 | @Sh-Gao | disaggregation：融合 CUDA KV transfer + SHM 异构 TP 支持 |
| [#58279](https://github.com/sgl-project/sglang/pull/58279) | @ejhuang1 | disaggregation：publish_pending_destinations 批处理 SWA page-index D2H |
| [#58401](https://github.com/sgl-project/sglang/pull/58401) | @Syan-Lin | 已清 room 的迟到 TransferInfo 丢弃，防孤儿泄漏 |
| [#58319](https://github.com/sgl-project/sglang/pull/58319) | @C-H-jie | 快速 prefill 重启时主动驱逐陈旧连接池 |

**启动 / 服务 / 采样 / 平台**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#58549](https://github.com/sgl-project/sglang/pull/58549) | @metamergebot | metrics：--metrics-server-port 独立端口服务 Prometheus /metrics |
| 🆕 [#58394](https://github.com/sgl-project/sglang/pull/58394) | @kwohting | generate：/generate opt-in OpenAI 风格 finish_reason |
| 🆕 [#58526](https://github.com/sgl-project/sglang/pull/58526) / 🚧 [#58529](https://github.com/sgl-project/sglang/pull/58529) | @Johnsonms | fa4：vendored FA4 CuTe 目录冻结副本 / 同步上游 fa4-v4.0.0.beta43 |
| [#58441](https://github.com/sgl-project/sglang/pull/58441) / [#58507](https://github.com/sgl-project/sglang/pull/58507) / [#58406](https://github.com/sgl-project/sglang/pull/58406) | @adenzhou1350 等 | sampling/scoring：min-p 免全词表排序 / 共享 TP labels 免全词表 gather / decode 等宽 token id gather 批处理 |
| 🚧 [#58418](https://github.com/sgl-project/sglang/pull/58418) | @MartinKarp | platforms：平台可提供 DP-padded batch inputs（平台化系列续） |
| [#58366](https://github.com/sgl-project/sglang/pull/58366) | @shyeh25 | scheduler：长上下文 prefill chunk 上限 + 长 prefill CUDA graph launch 节奏控制 |
| [#58395](https://github.com/sgl-project/sglang/pull/58395) | @kwohting | prefill：透出 capture 激活预留估计，capture OOM 附带提示 |
| 🆕 [#58416](https://github.com/sgl-project/sglang/pull/58416) | @yhyang201 | router：聊天图片在 router 侧预取 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#58385](https://github.com/sgl-project/sglang/pull/58385) | muse-spark | 重新落地更快 dense GEMM 与更低每层开销（#52816 被 revert 后的 reland） |
| [#58553](https://github.com/sgl-project/sglang/pull/58553) – [#58550](https://github.com/sgl-project/sglang/pull/58550) | GB300/SM107 | @brandonfzhang 三连：GLM-5.3 mhc_pre 走 FlashInfer SM103 kernel / 小 M dense MXFP8 GEMM 专用 kernel / QSA·minimax prefill indexer top-k 走 FlashInfer 融合 kernel |
| [#58321](https://github.com/sgl-project/sglang/pull/58321) / [#58261](https://github.com/sgl-project/sglang/pull/58261) / [#58238](https://github.com/sgl-project/sglang/pull/58238) | muse-spark/通信 | GB300 TP16 GEMM+all-gather 与融合 finalize all-reduce / SM103 all-gather 行加宽 / SM103 16-rank 表 + Lamport two-shot bf16 all-reduce |
| [#58459](https://github.com/sgl-project/sglang/pull/58459) 🚧 | kimi-k2 | gfx1250 DCP 下 RoPE+quant+KV 写融合与 DP gather/scatter 行搬移 |
| [#58189](https://github.com/sgl-project/sglang/pull/58189) / [#55171](https://github.com/sgl-project/sglang/pull/55171) ✅ | Kimi LoRA | K3/K3.1 LoRA 上 MoeLoraRunner / K3.1 indexer replay + LoRA rollouts |
| [#58359](https://github.com/sgl-project/sglang/pull/58359) | Qwen4 | [NPU] A3 支持 Qwen4-35B-A3B-W4A8 |
| [#58426](https://github.com/sgl-project/sglang/pull/58426) / [#58425](https://github.com/sgl-project/sglang/pull/58425) / [#58424](https://github.com/sgl-project/sglang/pull/58424) | minimax (AMD) | DSpark 上 PP4×TP1→TP4 PD prefill / 异构 decode attention TP 的 PD（Mooncake）/ gfx950 Gluon 稀疏 prefill 多 KV head |
| [#55177](https://github.com/sgl-project/sglang/pull/55177) / [#58283](https://github.com/sgl-project/sglang/pull/58283) | 新能力 ✅ | HunyuanVideo-1.5 原生 T2V/I2V / nemotron_shortcut 视频输入与 EVS |
| [#58410](https://github.com/sgl-project/sglang/pull/58410) | rust-server | 多模态队列 opt-in 家族一致准入 |
| [#58467](https://github.com/sgl-project/sglang/pull/58467) | lora | adapter 簿记从前端移入 scheduler（重构） |
| [#35441](https://github.com/sgl-project/sglang/pull/35441) | XPU 量化 ✅ | AutoRound MXFP 导出与 XPU 加载 |

## vllm-project/vllm-ascend

### A1 · DeepSeek 相关 · 已合入（9）

**[#25709](https://github.com/vllm-project/vllm-ascend/pull/25709) MoE：POD W4A4 DeepGEMM decode 开放 opt-in**　`✅`　`@GDzhu01`

950 上 DeepGEMM MegaMoE 路径新增 POD W4A4 后端（`--kernel-config '{"moe_backend":"deep_gemm_mega_moe_opt"}'`），经 `NPUPlatform.get_moe_backends()` 以 out-of-tree MoE 后端注册，不加 additional_config 开关。

**[#25588](https://github.com/vllm-project/vllm-ascend/pull/25588) DeepSeek-V4.1：decode attention metadata 准备精简**　`✅`　`@wenshanchao`

FULL Decode 原先每步在 draft 与主图 replay 间重建约 125 个 host 侧张量视图并触发冗余 H2D；现跨 replay 缓存复用持久 buffer 的 host 视图，保留设备端生产者与 eager/graph capture 语义。

其余合入：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25746](https://github.com/vllm-project/vllm-ascend/pull/25746) | @lcfenglinwan | DSV4.1：DSpark draft 复用 packed QKV 与融合 KV 写 |
| [#26090](https://github.com/vllm-project/vllm-ascend/pull/26090) | @rikakuhi | FlashMLA：prefill index tiles 间复用 request offsets（昨日 draft 今日合入） |
| [#26152](https://github.com/vllm-project/vllm-ascend/pull/26152) | @linfeng-yuan | FlashMLA：prefill SWA 写使用 idle DP metadata（昨日新提今日合入） |
| [#26146](https://github.com/vllm-project/vllm-ascend/pull/26146) | @QwertyJack | [A5] 集成预构建 deep-gemm-pod wheel（昨日新提今日合入） |
| [#26025](https://github.com/vllm-project/vllm-ascend/pull/26025) | @dragondream-chen | Engram：A5 支持 DeepEP host storage（MXFP8 表，昨日新提今日合入） |
| [#26297](https://github.com/vllm-project/vllm-ascend/pull/26297) | @JRHan729 | SpecDecode：修 A3 MLA 返回值解包（flash-attn 0.6.0.post2 返回二元组）+ Kimi DFlash2 decode 优化 |
| [#25995](https://github.com/vllm-project/vllm-ascend/pull/25995) | @Dwight2458 | KV Cache：专用 prefill producer 上保持单组 MTP 前缀命中（v0.34.0，miss_on_main） |
| [#25839](https://github.com/vllm-project/vllm-ascend/pull/25839) | @sunny-rain-63 | SpecDecode：DFlash2 在 A3/A5 跳过 CPU length sync |

另有一批 DSv4.1 文档修正合入（API 端口术语统一 [#26339](https://github.com/vllm-project/vllm-ascend/pull/26339)/[#26340](https://github.com/vllm-project/vllm-ascend/pull/26340)、external DP launcher 参数契约 [#26050](https://github.com/vllm-project/vllm-ascend/pull/26050)/[#26051](https://github.com/vllm-project/vllm-ascend/pull/26051)、移除 enable_fused_mc2 强制覆盖 [#26037](https://github.com/vllm-project/vllm-ascend/pull/26037)/[#26045](https://github.com/vllm-project/vllm-ascend/pull/26045)、A3 部署说明 [#26035](https://github.com/vllm-project/vllm-ascend/pull/26035)、A3 Docker 挂载与 Memcache 80GB 配置 [#25633](https://github.com/vllm-project/vllm-ascend/pull/25633)/[#25634](https://github.com/vllm-project/vllm-ascend/pull/25634)）。

### A2 · DeepSeek 相关 · 新提出（16）

**🆕 [#26320](https://github.com/vllm-project/vllm-ascend/pull/26320) MoE：DeepGEMM MegaMoE 支持原生 W4A4 MXFP4**　`🆕`　`@TSY845`

**🚧 [#26202](https://github.com/vllm-project/vllm-ascend/pull/26202) [WIP] DSV4.1：融合 TP-MoE MLP 与 fused dispatch/combine kernels**　`🚧`　`@Neherio`

**🚧 [#26217](https://github.com/vllm-project/vllm-ascend/pull/26217) DSv4.1 Flash P/D：新增 encoder-only prefill**　`🚧`　`@hanxi-java`

**🆕 [#26235](https://github.com/vllm-project/vllm-ascend/pull/26235) DSv4.1：PCP rank 间启用 image-level encoder 数据并行**　`🆕`　`@Dunnn-Smith`（昨日 TP 版 #26059 已合入，此为 PCP 版）

**🚧 [#26349](https://github.com/vllm-project/vllm-ascend/pull/26349) DSv4.1：PCP C2 metadata H2D 传输批处理**　`🚧`　`@lcg1215`

**🚧 [#26344](https://github.com/vllm-project/vllm-ascend/pull/26344) DSv4.1：PCP RoPE cos/sin gathers 融合**　`🚧`　`@lcg1215`

**🚧 [#26387](https://github.com/vllm-project/vllm-ascend/pull/26387) DeepSeek V4.1：masked MC2 full graphs 跳过 MegaMHC**　`🚧`　`@linfeng-yuan`

其余新提出：

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26363](https://github.com/vllm-project/vllm-ascend/pull/26363) | @Lzih-ustc | attention：eager MLA decode 回退 BNSD 布局 |
| [#26300](https://github.com/vllm-project/vllm-ascend/pull/26300) | @linfeng-yuan | EPLB：DeepGEMM 扁平专家权重与 ND receive buffers 对齐 |
| [#26343](https://github.com/vllm-project/vllm-ascend/pull/26343) | @nevin001 | SpecDecode：Speculators DSpark 导出恢复 GLM-5 MLA config |
| [#26198](https://github.com/vllm-project/vllm-ascend/pull/26198) | @alex7092 | 报告 --speculative-config 缺失时闲置的 MTP draft layers |
| [#26205](https://github.com/vllm-project/vllm-ascend/pull/26205) | @ke-working | 修复 v0.30.0 上 DSv4 Flash Vision GRPO rollouts |
| 🚧 [#26372](https://github.com/vllm-project/vllm-ascend/pull/26372) / [#26373](https://github.com/vllm-project/vllm-ascend/pull/26373) | @rikakuhi | 950DT 1P1D 与 Memcache 设置更新（main + v0.34.0） |
| 🚧 [#26244](https://github.com/vllm-project/vllm-ascend/pull/26244) | @troubadourHUI | Flash-1214 recipe 支持扩展到 950DT/910C/910B |
| 🚧 [#26195](https://github.com/vllm-project/vllm-ascend/pull/26195) | @wang2001-hust | RLHF：Qwen3.8 / GLM-5.3 / DSv4.1 Flash 经 NPU IPC 的 MXFP8 权重更新覆盖 |

### B1 · 公共模块 · 已合入（精选）

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#25890](https://github.com/vllm-project/vllm-ascend/pull/25890) | @dianWang325 | attention：A5 CANN FlashAttn 投机解码支持 PCP |
| [#26049](https://github.com/vllm-project/vllm-ascend/pull/26049) / [#26123](https://github.com/vllm-project/vllm-ascend/pull/26123) | @LifeOfCoffee | HiSparse：Mooncake Push/Pull 异步恢复 imported KV 页（昨日 draft 今日合入，main + v0.34.0） |
| [#25918](https://github.com/vllm-project/vllm-ascend/pull/25918) ⚠️ | @Q1uqh | MemCache layerwise lookup 异步化（v0.34.0）——**同日被 [#26293](https://github.com/vllm-project/vllm-ascend/pull/26293)/[#26294](https://github.com/vllm-project/vllm-ascend/pull/26294) 回退**，随后 [#26307](https://github.com/vllm-project/vllm-ascend/pull/26307) 改为仅 SSD-backed 池启用 |
| [#25816](https://github.com/vllm-project/vllm-ascend/pull/25816) / [#25815](https://github.com/vllm-project/vllm-ascend/pull/25815) | @WZN-JJB | FT：A3 非 UCE bypass 下恢复 MC2 与 decoder/DSpark graphs（main + v0.34.0） |
| [#25747](https://github.com/vllm-project/vllm-ascend/pull/25747) | @wenshanchao | 从上游同步 int64 kernel offsets（reland #23344） |
| [#25804](https://github.com/vllm-project/vllm-ascend/pull/25804) | @Ronald1995 | Worker：继承 GPUWorker/WorkerBase 方法并移除过时覆盖（RFC #18920 Stage 1，重构） |
| [#26211](https://github.com/vllm-project/vllm-ascend/pull/26211) | @zhiyu-wa | capture_sizes 改为从 _capture_descs 聚合（重构） |
| [#26166](https://github.com/vllm-project/vllm-ascend/pull/26166) | @Jingluo-nan | 量化：W4A8 激活 scale 跨 EP-off DP shards 对齐 |
| [#26036](https://github.com/vllm-project/vllm-ascend/pull/26036) | @365614318 | 唤醒前释放 target 与 speculator ACL graphs |
| [#25938](https://github.com/vllm-project/vllm-ascend/pull/25938) | @436and251 | Ascend 进程组透传 CPU group 超时 |
| ⚠️ 环境回退 | — | [#25849](https://github.com/vllm-project/vllm-ascend/pull/25849) triton-ascend 3.6.0 升级与 [#26335](https://github.com/vllm-project/vllm-ascend/pull/26335) CANN ops-transformer 安装**当日即被回退**（[#26374](https://github.com/vllm-project/vllm-ascend/pull/26374)/[#26375](https://github.com/vllm-project/vllm-ascend/pull/26375)/[#26383](https://github.com/vllm-project/vllm-ascend/pull/26383)/[#26384](https://github.com/vllm-project/vllm-ascend/pull/26384)），torch 暂 pin 2.13.0+cpu（[#26336](https://github.com/vllm-project/vllm-ascend/pull/26336)/[#26337](https://github.com/vllm-project/vllm-ascend/pull/26337)） |

### B2 · 公共模块 · 新提出（精选）

**MoE / 采样 / 算子**

| PR | 作者 | 要点 |
| --- | --- | --- |
| 🆕 [#26255](https://github.com/vllm-project/vllm-ascend/pull/26255) | @lenghuixing0330 | Sampling：950 上使用 TileLang top-k/top-p filter |
| 🆕 [#26184](https://github.com/vllm-project/vllm-ascend/pull/26184) | @Annarine | LoRA：BGMV/SGMV Shrink·Expand 在 A3/A5 走 Triton |
| [#26280](https://github.com/vllm-project/vllm-ascend/pull/26280) | @zzy-6666 | MoE：不均衡 DP 负载削减冗余通信与专家计算 |
| [#26254](https://github.com/vllm-project/vllm-ascend/pull/26254) | @Liamup777 | EPLB：950 降低 AllGather load counting 开销 |
| [#26209](https://github.com/vllm-project/vllm-ascend/pull/26209) / [#26229](https://github.com/vllm-project/vllm-ascend/pull/26229) | @freyfwt | EPLB/HIXL：950 自动派生 link priority 修跨设备连接超时 / 换新端点重试引擎初始化 |
| [#26259](https://github.com/vllm-project/vllm-ascend/pull/26259) | @zhaoyueqiang | MoE 加载先释放 w13 转置再分配 w2，避免 OOM |
| [#26181](https://github.com/vllm-project/vllm-ascend/pull/26181) | @X0Ken | MoE：连续专家分区下 AllGather 路由改 range 比较 |
| [#26379](https://github.com/vllm-project/vllm-ascend/pull/26379) 🚧 | @diaochengxi | Ops：dense AscendSiluAndMul 的分块 Triton SwiGLU kernel |
| [#26313](https://github.com/vllm-project/vllm-ascend/pull/26313) / [#26241](https://github.com/vllm-project/vllm-ascend/pull/26241) | @wangshan21 | grammar bitmask logits_idx / MRV2 sampler program_id 加宽 int64 |

**KV Pool / Mooncake / 传输**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26173](https://github.com/vllm-project/vllm-ascend/pull/26173) | @wyu0-0 | HiSparse：A2/A3 每步都使用 batched invalidation kernel |
| [#26307](https://github.com/vllm-project/vllm-ascend/pull/26307) | @Q1uqh | KV Pool（v0.34.0）：异步 MemCache layerwise lookup 限定 SSD-backed 池（回退后的收敛方案） |
| [#26329](https://github.com/vllm-project/vllm-ascend/pull/26329) | @Q1uqh | KV Pool：layerwise lookup 并发度可配 |
| 🆕 [#26371](https://github.com/vllm-project/vllm-ascend/pull/26371) | @Soap630 | KV Pool：MemCache placement 改 opt-in 并保留 proxy session IDs |
| [#26350](https://github.com/vllm-project/vllm-ascend/pull/26350) | @pjh456 | KV Offload：修 PreemptOffload pinned host 内存泄漏 |
| 🆕 [#26227](https://github.com/vllm-project/vllm-ascend/pull/26227) | @tomleeai | Mooncake：layerwise GQA Push 支持 PCP 轴 DCP |
| [#26319](https://github.com/vllm-project/vllm-ascend/pull/26319) | @caozuoba | MooncakeV2：pull replica round-robin 跨批持久化 + 拓扑感知错峰 |
| [#26303](https://github.com/vllm-project/vllm-ascend/pull/26303) | @bowgneo | KV Pool：GVA 读取跨 PCP rank 错峰（v0.34.0 backport） |
| 🆕 [#26265](https://github.com/vllm-project/vllm-ascend/pull/26265) | @wangjian668766 | 支持 RDMA 协议 |
| 
**SpecDecode / GDN / Qwen4 / 新支持**

| PR | 作者 | 要点 |
| --- | --- | --- |
| [#26283](https://github.com/vllm-project/vllm-ascend/pull/26283) | @SOMEONEUNSEEN | SpecDecode：Entropy Verify 与 Block Verification 兼容 |
| 🚧 [#26358](https://github.com/vllm-project/vllm-ascend/pull/26358) | @dianWang325 | 对接上游融合 draft decode graphs（target-dependent AR） |
| 🚧 [#26359](https://github.com/vllm-project/vllm-ascend/pull/26359) | @hust17yixuan | SpecDecode：DSpark dense MLP 复用 O-projection local TP |
| 🚧 [#26180](https://github.com/vllm-project/vllm-ascend/pull/26180) | @Wangbei25 | A3 新增 FlashInfer Mega GDN prefill |
| [#26301](https://github.com/vllm-project/vllm-ascend/pull/26301) | @yiz-liu | 新模型：Inkling 2 Mini 初步支持 |
| [#26311](https://github.com/vllm-project/vllm-ascend/pull/26311) | @ZYY-ing | HY4 Flash：接入 sink-aware A5 CANN QSFA |
| [#26246](https://github.com/vllm-project/vllm-ascend/pull/26246) | @ziminMIAO | attention：Qwen2.5-VL / Qwen3-VL 的 ViT INT8 C8 QFA 路径 |
| [#26186](https://github.com/vllm-project/vllm-ascend/pull/26186) | @CaimYin3 | Qwen4Exp：BF16 MTP QSA 融合、S1/S2 metadata 重叠、Step 0 早切片 |
| 🚧 [#26267](https://github.com/vllm-project/vllm-ascend/pull/26267) – [#26272](https://github.com/vllm-project/vllm-ascend/pull/26272) | @zhangjinchi0013 | Qwen4 六连 draft：HC combine BF16 tile 复用 / QSA raw ring 共享 KV 页前缀 / metadata cache 检查 / 固定 GBSA decode buffers / 950 Triton 压缩 work indices / 持久 QSA draft graph 免重绑定 |
| 🚧 [#26378](https://github.com/vllm-project/vllm-ascend/pull/26378) / [#26376](https://github.com/vllm-project/vllm-ascend/pull/26376) / [#26377](https://github.com/vllm-project/vllm-ascend/pull/26377) | @Lethobenthos20 | 性能三连 draft：decode request indices 先于 DP 协调 staging / spec CPU count gathers 复用 / 持久 Qwen GDN decode views 缓存 |
| [#26201](https://github.com/vllm-project/vllm-ascend/pull/26201) | @zhiyu-wa | 移除 breakable graph 禁用逻辑，新增架构白名单 |
| 🚧 [#26351](https://github.com/vllm-project/vllm-ascend/pull/26351) | @lcfenglinwan | 开始准备 v0.35.0rc1 发布 |

### C · 其他重要（简要）

| PR | 主题 | 要点 |
| --- | --- | --- |
| [#25900](https://github.com/vllm-project/vllm-ascend/pull/25900) / [#25899](https://github.com/vllm-project/vllm-ascend/pull/25899) | Kimi ✅ | KDA QKV/beta AllToAll 与 G 投影在 AIV 上重叠（main + v0.34.0） |
| [#26126](https://github.com/vllm-project/vllm-ascend/pull/26126) / [#26125](https://github.com/vllm-project/vllm-ascend/pull/26125) | Kimi ✅ | TileLang KDA Verify kernels 跨 decode 批大小共享（main + v0.34.0） |
| [#25790](https://github.com/vllm-project/vllm-ascend/pull/25790) | MiniMax | A2 获得 MiniMax-M3 GBSA metadata 复用能力 |
| [#26179](https://github.com/vllm-project/vllm-ascend/pull/26179) | Qwen | FA3 覆盖指定 Qwen 独立与投机配置 |
| [#26321](https://github.com/vllm-project/vllm-ascend/pull/26321) | Qwen3.5 | A5 融合序列并行 attention 投影 |
| [#26204](https://github.com/vllm-project/vllm-ascend/pull/26204) | Qwen4Exp | Union GBSA 调度 metadata 跨 QSA 层复用 |
| [#26085](https://github.com/vllm-project/vllm-ascend/pull/26085) | KV Transfer | MooncakeConnectorV2 decode 基准请求统一走 do_virtual |
| [#26295](https://github.com/vllm-project/vllm-ascend/pull/26295) | Proxy | PD 负载均衡代理暴露 Prometheus 指标 |

---

*本文由自动化流程基于 GitHub API 抓取生成：窗口内两仓库全部新建/合入 PR → 按标题与描述分类（A：DeepSeek 相关；B：公共模块重构/特性；C：其他重要）。纯 CI / 文档 / 单测类 PR 仅在涉及 DeepSeek 时收录。重点条目以卡片呈现，成系列与次要条目收入表格；合入状态以窗口截止时点为准。*
