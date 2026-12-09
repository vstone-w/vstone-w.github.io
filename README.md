# vstone-w.github.io

我的个人主页 + 博客，基于 **Jekyll + [Chirpy 主题](https://github.com/cotes2020/jekyll-theme-chirpy)**，部署在 GitHub Pages（GitHub Actions 构建）。

线上地址：<https://vstone-w.github.io>

## 目录结构

```text
.
├── _config.yml                 # 站点配置（标题、侧边栏头像、giscus 评论等）
├── index.html                  # 首页（置顶文章 + 最近文章列表）
├── _tabs/                      # 侧边栏页面：归档/分类/标签/关于
│   ├── about.md
│   ├── archives.md
│   ├── categories.md
│   └── tags.md
├── _posts/                     # 所有博客文章（YYYY-MM-DD-标题.md）
├── _includes/read-time.html    # 覆盖主题组件：阅读时长 + 不蒜子阅读量
├── _data/contact.yml           # 侧边栏联系方式
├── assets/img/                 # 头像 avatar.svg 与 favicon 集
└── .github/workflows/          # Pages 构建部署工作流
```

## 写新文章

1. 在 `_posts/` 下新建 `YYYY-MM-DD-标题.md`（如 `2026-12-10-my-note.md`，URL 会是 `/posts/my-note/`）；
2. 文件开头加 front matter：

   ```yaml
   ---
   title: 文章标题
   date: 2026-12-10 12:00:00 +0800
   categories: [分类]
   tags: [标签]
   # pin: true          # 置顶到首页
   # toc: false         # 关闭目录
   # comments: false    # 关闭评论
   ---
   ```

3. 写 Markdown 正文，push 后 GitHub Actions 自动构建发布（约 2~4 分钟）。

也可以直接在 GitHub 网页端往 `_posts/` 里 Add file → Create new file。

## 本地预览（可选）

需要 Ruby 3.x（Windows 用 [RubyInstaller](https://rubyinstaller.org/) Ruby+Devkit）：

```bash
bundle install
bundle exec jekyll s   # http://127.0.0.1:4000
```

## 功能说明

- **评论**：giscus（GitHub Discussions）。评论组件依赖仓库安装
  [giscus App](https://github.com/apps/giscus)（首次需在浏览器点击授权一次）。
- **阅读量**：不蒜子（busuanzi），显示在每篇文章的元信息区。
- **主题模式**：固定浅色（`theme_mode: light`），侧边栏不显示明暗切换。
