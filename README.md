# vstone-w.github.io

我的个人主页 + 博客，基于 GitHub Pages + Jekyll（minima 主题）构建。

线上地址：<https://vstone-w.github.io>

## 目录结构

```text
vstone-w.github.io/
├── _config.yml          # 站点配置（标题、描述、导航、主题）
├── index.md             # 首页：自我介绍 + 文章列表
├── about.md             # “关于我”页面
├── _posts/              # 所有博客文章（文件名 YYYY-MM-DD-标题.md）
├── Gemfile              # 本地预览用（可选）
└── README.md
```

## 写新文章（最常用）

1. 在 `_posts/` 下新建 `YYYY-MM-DD-标题.md`（如 `2026-12-10-my-note.md`）；
2. 文件开头加 front matter：

   ```yaml
   ---
   layout: post
   title:  "文章标题"
   date:   2026-12-10 12:00:00 +0800
   categories: 分类
   ---
   ```

3. 写 Markdown 正文，提交并 push 即可，GitHub 会自动构建发布。

也可以不经过本地：直接在 GitHub 网页端进入本仓库的 `_posts/` 目录，
点 **Add file → Create new file**，文件名按上面的规则填，写完 Commit 即可。

## 本地修改与发布

```bash
cd E:/workspace/vstone-w.github.io
git add -A
git commit -m "post: 新文章 xxx"
git push
```

push 后到仓库的 **Actions** 标签页可以看到构建进度（pages build and deployment），
一般 1~2 分钟后刷新网站即可看到更新。

## 本地预览（可选，不装也能正常发布）

1. 安装 Ruby： <https://rubyinstaller.org/> （选 Ruby+Devkit 3.x）；
2. 本仓库目录内执行：

   ```bash
   bundle install
   bundle exec jekyll serve
   ```

3. 浏览器打开 <http://127.0.0.1:4000> 预览。

## 首次部署记录（已完成，可忽略）

1. GitHub 上创建公开仓库 `vstone-w.github.io`（名字决定访问域名，必须完全一致）；
2. 本地推送：

   ```bash
   git remote add origin https://github.com/vstone-w/vstone-w.github.io.git
   git push -u origin main
   ```

3. 仓库 Settings → Pages：Source 选 **Deploy from a branch**，Branch 选 **main / (root)**，Save。
   （`*.github.io` 仓库通常会自动配置好，第一次 push 后到 Actions 看构建即可。）
