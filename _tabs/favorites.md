---
layout: page
title: 收藏夹
icon: fas fa-star
order: 5
permalink: /favorites/
---

<div id="fav-toolbar" class="row" style="margin-bottom:1rem;">
  <button id="fav-clear" class="ghost">清空收藏</button>
  <span id="fav-count" style="font-size:0.85rem;color:#647d9b;"></span>
</div>
<div id="fav-list"></div>
<p id="fav-empty" style="display:none;color:#647d9b;">还没有收藏任何文章。浏览文章时点击标题旁的 ★ 即可收藏。</p>

<style>
  .fav-item { display: flex; align-items: baseline; gap: 0.6rem; padding: 0.65rem 0.9rem; border-bottom: 1px solid #e6eef6; border-radius: 6px; }
  .fav-item:hover { background: #f0f6fc; }
  .fav-item .fav-title { font-size: 1rem; font-weight: 600; }
  .fav-item .fav-date { font-size: 0.8rem; color: #8aa0b8; white-space: nowrap; }
  .fav-item .fav-del { margin-left: auto; background: none; border: none; color: #b54848; cursor: pointer; font-size: 0.8rem; padding: 0.15rem 0.4rem; }
  #fav-toolbar .ghost { background: #e8eef6; color: #3d5a7a; }
</style>

<script>
  (function () {
    var KEY = "blog_favorites";
    function get() {
      try { return JSON.parse(localStorage.getItem(KEY) || "[]"); } catch (e) { return []; }
    }
    function set(list) {
      try { localStorage.setItem(KEY, JSON.stringify(list)); } catch (e) {}
    }
    function esc(s) {
      return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }
    function render() {
      var list = get().sort(function (a, b) { return (b.d || "").localeCompare(a.d || ""); });
      var box = document.getElementById("fav-list");
      var empty = document.getElementById("fav-empty");
      document.getElementById("fav-count").textContent = "共 " + list.length + " 篇";
      if (!list.length) {
        box.innerHTML = "";
        empty.style.display = "block";
        document.getElementById("fav-clear").style.display = "none";
        return;
      }
      empty.style.display = "none";
      document.getElementById("fav-clear").style.display = "inline-block";
      var html = "";
      for (var i = 0; i < list.length; i++) {
        var it = list[i];
        html += '<div class="fav-item">' +
          '<span class="fav-title"><a href="' + esc(it.u) + '">' + esc(it.t) + '</a></span>' +
          '<span class="fav-date">' + esc(it.d || "") + '</span>' +
          '<button class="fav-del" data-u="' + esc(it.u) + '">删除</button>' +
          '</div>';
      }
      box.innerHTML = html;
    }
    document.getElementById("fav-list").addEventListener("click", function (ev) {
      var btn = ev.target.closest("button.fav-del");
      if (!btn) return;
      var u = btn.getAttribute("data-u");
      set(get().filter(function (x) { return x.u !== u; }));
      render();
    });
    document.getElementById("fav-clear").addEventListener("click", function () {
      if (!confirm("确定清空所有收藏？")) return;
      set([]);
      render();
    });
    render();
  })();
</script>
