---
layout: page
title: "SGLang 推理调优实战"
permalink: /posts/sglang-prefill-decode-performance/
sitemap: false
---

这份实测记录已按推理阶段拆成两篇。按要改善的指标选择阅读。

## [Prefill · 16K 和 64K 首 token 时延与输入吞吐](/posts/sglang-prefill-performance/)

从第一轮摸测开始，看分块、动态专家重排、预热和发压节奏如何影响结果。附 109 轮脱敏数据、三组预热与正式命令。

## [Decode · 接受长度、验证步时与输出吞吐](/posts/sglang-decode-performance/)

从三轮随机抽题开始，核对稳态窗口，拆解真实活跃批次、算子重叠与验证成本。可用交互计算器试算步时预算。

[查看全部 SGLang 文章](/categories/sglang/)

<script>
function routePerformanceSection() {
  if (!location.hash) return;
  var id;
  try { id = decodeURIComponent(location.hash.slice(1)); } catch (e) { return; }
  var decode = ['算子优化要让整步更短','先试重叠再决定要不要写新算子','元数据入图先过回放检查','decode-把接受长度和步时放在一起看','一笔可以复算的账','稳态最危险的数字往往是最高的那个','下一个模型从哪里开始'];
  var prefill = ['先确定每秒到底处理了多少工作','同一条请求有三个长度','先算目标留了多少收尾时间','看到通信时间长先找最后到达的卡','在线重排省在哪一段','重排也要算成本','分块大小同时影响等候和启动次数','调度器看到的空闲可能已经过期','用自己的日志复算'];
  if (id === '调度优化从有效工作量入手') id = '分块大小同时影响等候和启动次数';
  var stage = decode.includes(id) ? 'decode' : prefill.includes(id) ? 'prefill' : '';
  if (stage) location.replace('/posts/sglang-' + stage + '-performance/#' + encodeURIComponent(id));
}
window.addEventListener('hashchange', routePerformanceSection);
routePerformanceSection();
</script>
