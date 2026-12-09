---
title: "Hello World：第一篇文章"
date: 2026-12-09 12:00:00 +0800
categories: [随笔]
tags: [meta]
pin: true
---

欢迎来到我的博客 🎉

这是站点搭建成功后的第一篇文章。以后我会在这里记录：

- LLM 推理框架（sglang 等）的源码阅读与性能优化笔记
- C / C++、系统编程的练习与踩坑
- 深度学习课程的学习记录

## 怎么写新文章

在 `_posts/` 目录下新建 `YYYY-MM-DD-文章标题.md`，例如 `2026-12-10-my-first-note.md`，
开头加上 front matter：

```yaml
---
title: 文章标题
date: 2026-12-10 12:00:00 +0800
categories: [分类]
tags: [标签]
---
```

后面直接写 Markdown 正文，push 到 GitHub 后 Actions 会自动构建发布。

## 这篇文章用到的几个小功能

- 文章右侧有 **目录**（TOC），下方有 **giscus 评论**（基于 GitHub Discussions）；
- 文章标题下方能看到 **阅读量** 和 **阅读时长**；
- `pin: true` 让本文置顶在首页。
