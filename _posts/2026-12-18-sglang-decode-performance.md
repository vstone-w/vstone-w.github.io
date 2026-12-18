---
title: "SGLang Decode 调优实战 · 接受长度、验证步时与真实吞吐"
date: 2026-12-18 11:20:00 +0800
categories: [sglang]
tags: [sglang, Ascend, Decode, 投机解码, 性能调优]
description: "从 64K 单前缀三轮随机测试出发，解释为什么 ITL 最短的一轮吞吐最低。用交互式步时预算、稳态窗口检查和算子重叠微测定位瓶颈。"
---

三轮 64K 单前缀测试，平均 ITL 最短的一轮只有 **13,492 token/s**，最长的一轮却有 **17,266 token/s**。如果只盯着流式返回的间隔，调优方向就会颠倒。

这篇讨论长输出服务，重点是每秒实际提交多少新 token。输入很长、只返回一个 token 的压测见 [Prefill 篇](/posts/sglang-prefill-performance/)。

## Decode 把接受长度和步时放在一起看

设备为单机 16 个 Ascend A3 逻辑设备，模型为 DeepSeek V4.1 Flash W4A8。服务已经预热，使用动态专家负载均衡。AISBench 用 GSM8K 生成 100% 单共享前缀，每轮随机抽题，304 条请求各生成 1,024 个 token，统计整个窗口。共享前缀能压低重复输入的计算成本，填充、补批和排空仍计入全程。

![A、B、C 三轮平均接受长度 4.6938、4.8004、4.2314。B 的 ITL 最长却吞吐最高，C 的 ITL 最短却未达标。](/assets/img/sglang-pp-decode/decode.svg){: width="600" height="411" }

一次流式返回可以带多个 token，客户端 ITL 还受分包影响。**仅按 ITL 会选 C，仅看整机吞吐则选 B。** 要解释差距，得看同一窗口的真实批次、提交量、生成步时和空档。

### 一笔可以复算的账

**窗口提交速率 = 1,000 × B × A × U ÷ T**。切换下面的两种负载，或拖动滑块，看同样的 74 ms 步时何时能达标。竖线表示目标速率，结果为算例。

{% include sglang-decode-budget.html %}

B 是每步真实活跃序列数的均值。A 是提交 token 总数除以活跃序列步数总和。U 是生成步占整个窗口的时间比例，T 是平均生成步时（毫秒）。

满批连续生成时，B 为 304、A 为 4，步时预算约 **82.52 ms**。若 B 只有 270、U 只有 90%，预算缩到 **65.97 ms**。即使把步时从 78 ms 优化到 74 ms 也不够。下一步应查补批、排空和等待。

<details>
<summary>展开查看计数规则与两版速率比</summary>
<p>按同一墙钟窗口统计，每个全局生成步只算一次。去掉图填充和 TP 副本，Prefill 产生的首 token 另列。草稿、验证和通信重叠时按时间并集划分。没有可对齐的步级记录，就直接用实际提交总数除以墙钟秒数。</p>
<p>候选与基线的速率比 = (B₁/B₀) × (A₁/A₀) × (U₁/U₀) × (T₀/T₁)。保持 B、U 不变，若 A 涨 8%，T 涨 12%，速率反降约 3.6%。接受长度用于解释性能，精度另做逐 token 或任务质量验证。</p>
</details>

### 接受长度变化时，先算净收益

B 轮平均接受长度 4.8004，C 轮 4.2314。只把接受长度从 C 换成 B，其余量不变，提交速率约升 13.4%。整机实测却相差约 28%。两种接受长度的统计权重还要核对，剩余差距不能直接记在某个内核上。

我会固定题目、前缀和采样条件，先对比相邻两档草稿块，记录实际执行了多少草稿行、验证行、有效序列和提交 token。拒绝的草稿不计入提交，bonus 只记一次。若步时、KV 占用或补批代价抵消了接受长度收益，就保留原档。再恢复随机抽题，检查实测吞吐和时延。

## 稳态最危险的数字往往是最高的那个

<link rel="stylesheet" href="{{ '/assets/css/sglang-perf-tables.css' | relative_url }}">

一份稳态摘要曾报 **74,363 token/s**。原生表显示它只覆盖了 33 条请求，计时约 0.454 秒，没覆盖预定区间。这份记录只用于排查统计窗口。

![异常稳态只计入 33/960 条。另一次稳态按预期计入 512/912 条。全程测试计入 12,000/12,000 条。](/assets/img/sglang-pp-decode/decode-window.svg){: width="600" height="346" }

另一组 16K 单前缀测试把并发固定为 400，速率固定为 36 请求/秒，分别跑三轮。发送总量按采样规则调整，结果逐轮从原生表复算。

| 16K | 发送 / 纳入 | 输出 token/s | 平均 TPOT |
|---|---:|---|---:|
| 稳态 | 912 / 512 | 19,426、18,516、19,043 | 17.1–18.2 ms |
| 全程 | 12,000 / 12,000 | 18,667、17,388、17,957 | 18.1–19.5 ms |

两组按不同的窗口统计，且随机题目不同，不能把均值相减就当成填充和排空的代价。先核对 `Stage`、成功数、输出长度和计时边界，再用生成总量除以原生时长。若日志先打印预热表，按阶段与实际命令明确选中正式表。

## 算子优化要让整步更短

### 先试重叠，再决定要不要写新算子

一次满批 Decode 采了 16 个 rank、8 步，平均每步 70.83 ms。前 39 层 MegaMoE 累计 23.98 ms，输出投影 10.68 ms，末层到下次前向约 10.77 ms。即使投影耗时减半，最多省 **5.34 ms**，还得扣掉已被其他流掩盖的部分。

动态路由中，Top-K 选逻辑专家，随机数用于选物理副本。形状已知时，两项可以同时做，映射时再合流。

![动态路由并行后从 77.90 降到 69.36 微秒。Engram 基线 811.90 微秒，仅提前查表为 720.79 微秒，连投影一起提前为 799.08 微秒。](/assets/img/sglang-pp-decode/overlap.svg){: width="600" height="454" }

- **动态路由**要保持逐层随机数形状、调用顺序、生成器状态和填充掩码，核对路由结果、下一次抽样与图回放。
- **Engram** 只提前查表省了 11.2%，连投影也移到侧流只省 1.6%。多移一步可能争用主流资源。这里用的是合成设备表，还需用真实映射主机表复核。

### 元数据入图先过回放检查

找出逐层重复的页表、索引整理和主机同步。用**同一捕获形状跑短、长、短**，轮换页号、尾页有效行和空闲 rank。每轮对照 eager 的页表、有效长度、掩码和分块参数。无法动态刷新时保留图断点。

速度和精度分开验收。一次 16,384 行 BF16 投影微测从 9.45 ms 降到 5.28 ms，却有 34,203 个元素与参考输出不同。当时要求逐项一致，因此回退。允许误差的任务应事先定义容差和任务质量指标。

## 下一个模型从哪里开始

| 先看哪个量 | 继续查什么 |
|---|---|
| B 偏低 | 实际运行批次、等待队列、图填充、KV 空页及回撤 |
| A 波动 | 同题同模板复测，核对思考模式、草稿块和 bonus 计数 |
| T 偏高 | 对齐最慢 rank 的算子、跨流事件、集合通信与主机发射 |
| U 偏低 | 定位补批、缓存换入、插入 Prefill 和排空的时间段 |
| 四项稳定，端到端仍变慢 | 对齐首 token、分包、取消重试和最后响应 |

命中率很高也可能受补批干扰。把每次 cached-extend 的开始和结束画到生成步时间线上，确认其他 rank 是否停下，再决定要不要调整补批间隔。当间隔变长时，别漏看新请求的 TTFT。

### 用自己的日志复算

64K 这三轮的请求参数如下。单前缀由工具生成，不指定 `--prefix_seed`。固定前缀、固定抽题、固定发压间隔和固定模型采样各自独立。

```bash
python3 aisbench_test.py --input_len 65536 --output_len 1024 --data_num 304 --concurrency 304 --request_rate 600 --dataset_type prefix_cache --repeat_rate 1.0 --prefix_num 1 --prefix_test --dp 16 --npu_num 16
```

从 [技能仓库](https://github.com/vstone-w/sglang-skills/tree/main/skills/decode-perf-tuning) 根目录运行。第一条检查上文 16K 稳态样本，第二条适用于已经确认首张全程表是预热的 64K 日志，第三条需要[同窗逐步 CSV](https://github.com/vstone-w/sglang-skills/blob/main/skills/decode-perf-tuning/references/critical-path.md)。

```bash
python3 skills/decode-perf-tuning/scripts/audit_decode.py window stable.log --stage stable --expected-requests 512 --output-len 1024
python3 skills/decode-perf-tuning/scripts/audit_decode.py window full.log --stage total --table 2 --expected-requests 304 --output-len 1024
python3 skills/decode-perf-tuning/scripts/audit_decode.py steps base.csv change.csv --target-tps 14735
```

相关实现见 [Ascend/sglang #1599](https://github.com/Ascend/sglang/pull/1599)。局部微测与端到端测试来自不同开发阶段。另一组并发扫描见 [纯 Decode 调优复盘](/posts/a3-dsv41-pure-decode-tuning/)。
