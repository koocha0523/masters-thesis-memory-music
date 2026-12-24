// 画面の切り替え（待機・順番が来た・同意・準備・質問・お礼・終了）。課題と練習の画面は task.js と tutorial.js。
// 2026-11-17 Figma の UI案 v1（Material 3）に合わせて作り直した。
// サーバーが送るのは画面の中身だけ。メモリはここには来ない。
"use strict";

// 共通のURL（/）で開いたときは、まだIDがない。同意の画面だけを出し、同意したら割り振ってその人の画面へ移る
const ENTRY = location.pathname === "/";
const TOKEN = ENTRY ? "" : location.pathname.split("/").filter(Boolean).pop();
const API = (path) => `/api/${TOKEN}${path}`;
const $app = document.getElementById("app");
const TITLE = "カフェの選曲";
const App = { view: null, deadline: null, pollId: null, wait: { first: null, notify: false, lastAt: 0 } };
const hasTask = () => typeof Task !== "undefined";  // task.js の Task は const なので window.Task では見えない

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---- 絵柄（Material Symbols Rounded に似せて、線で描いたもの。外の書体を読み込まないため） ----
const ICONS = {
  play: '<path class="f" d="M8 5.5v13a1 1 0 0 0 1.5.86l10.2-6.5a1 1 0 0 0 0-1.72L9.5 4.64A1 1 0 0 0 8 5.5z"/>',
  pause: '<path class="f" d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/>',
  up: '<path d="M12 19V5M6 11l6-6 6 6"/>',
  down: '<path d="M12 5v14M6 13l6 6 6-6"/>',
  forward: '<path d="M5 12h14M13 6l6 6-6 6"/>',
  close: '<path d="M6 6l12 12M18 6L6 18"/>',
  grip: '<g class="f"><circle cx="9" cy="6" r="1.6"/><circle cx="15" cy="6" r="1.6"/><circle cx="9" cy="12" r="1.6"/><circle cx="15" cy="12" r="1.6"/><circle cx="9" cy="18" r="1.6"/><circle cx="15" cy="18" r="1.6"/></g>',
  expand: '<path d="M14 4h6v6M20 4l-6.5 6.5M10 20H4v-6M4 20l6.5-6.5"/>',
  shrink: '<path d="M20 4l-6 6M14 5v5h5M4 20l6-6M10 19v-5H5"/>',
  noteAdd: '<path d="M10 18V5h6"/><circle cx="7.5" cy="18" r="2.5"/><path d="M18 12v7M14.5 15.5h7"/>',
  timer: '<circle cx="12" cy="13.5" r="7.5"/><path d="M12 13.5V10M9.5 2.5h5"/>',
  timerOff: '<circle cx="12" cy="13.5" r="7.5"/><path d="M12 13.5V10M9.5 2.5h5M4 4l16 16"/>',
  logout: '<path d="M10 4H6a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h4M15 8l4 4-4 4M19 12H10"/>',
  hourglass: '<path d="M7 3h10M7 21h10M8 3c0 4.5 8 5 8 9s-8 4.5-8 9M16 3c0 4.5-8 5-8 9s8 4.5 8 9"/>',
  hourglassFill: '<path class="f" d="M6 2h12v2h-1v2.5a5 5 0 0 1-2.5 4.33V13.2A5 5 0 0 1 17 17.5V20h1v2H6v-2h1v-2.5a5 5 0 0 1 2.5-4.33v-2.37A5 5 0 0 1 7 6.5V4H6z"/>',
  clock: '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.5V12l3 2"/>',
  queue: '<path d="M4 6h11M4 10.5h11M4 15h7M17 18V8h3"/><circle cx="15.5" cy="18" r="1.8"/>',
  library: '<rect x="7" y="3" width="14" height="14" rx="2"/><path d="M3 7v12a2 2 0 0 0 2 2h12M15 6.5V12"/><circle cx="13.3" cy="12.3" r="1.7"/>',
  checkCircle: '<circle cx="12" cy="12" r="8.5"/><path d="M8.5 12.2l2.4 2.4 4.8-5"/>',
  check: '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
  copy: '<rect x="8.5" y="8.5" width="11" height="11" rx="2"/><path d="M15.5 8.5V6a1.5 1.5 0 0 0-1.5-1.5H6A1.5 1.5 0 0 0 4.5 6v8A1.5 1.5 0 0 0 6 15.5h2.5"/>',
  lock: '<rect x="5" y="10.5" width="14" height="10" rx="2"/><path d="M8.5 10.5V7.5a3.5 3.5 0 0 1 7 0v3"/><circle class="f" cx="12" cy="15.5" r="1.4"/>',
  notes: '<path d="M4 6.5h11M4 11h11M4 15.5h6M14 19.5v-2.2l5-5 2.2 2.2-5 5z"/>',
  door: '<path d="M6 21V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v17M3.5 21h17"/><circle class="f" cx="14.5" cy="12" r="1.1"/>',
  headphones: '<path d="M4 16v-4a8 8 0 0 1 16 0v4"/><rect x="3.5" y="14" width="4.5" height="6.5" rx="1.5"/><rect x="16" y="14" width="4.5" height="6.5" rx="1.5"/>',
  flag: '<path d="M5.5 21V4M5.5 4h11.5l-2.2 4 2.2 4H5.5"/>',
  image: '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><path d="M3.5 16.5l4.5-4.5 4 4 3-3 5.5 5.5"/><circle cx="15.5" cy="9" r="1.5"/>',
  coffee: '<path d="M4 9.5h12v4a5.5 5.5 0 0 1-5.5 5.5h-1A5.5 5.5 0 0 1 4 13.5zM16 10.5h1.5a2.5 2.5 0 0 1 0 5H16M8 3.5v3M12 3.5v3M3 21h14"/>',
  send: '<path d="M4.5 12L20 4.5l-3.5 15-4.5-5.5zM12 14l8-9.5"/>',
  flask: '<path d="M9 3h6M10 3v6.5l-5.3 8.6A2 2 0 0 0 6.4 21h11.2a2 2 0 0 0 1.7-2.9L14 9.5V3M7.5 15h9"/>',
  personSearch: '<circle cx="10" cy="7.5" r="3.5"/><path d="M3.5 20c0-3.6 2.9-6 6.5-6 .9 0 1.7.1 2.5.4"/><circle cx="17" cy="16.5" r="2.7"/><path d="M19 18.5l2.5 2.5"/>',
  campaign: '<path d="M3.5 10v4h3l6.5 4.5v-13L6.5 10zM16.5 9.2a4 4 0 0 1 0 5.6M19 6.5a8 8 0 0 1 0 11"/>',
  group: '<circle cx="9" cy="8" r="3.2"/><path d="M3 19.5c0-3.2 2.7-5.3 6-5.3s6 2.1 6 5.3"/><circle cx="17" cy="9" r="2.5"/><path d="M16.5 14.2c2.6 0 4.5 1.7 4.5 4.6"/>',
  update: '<path d="M20 12a8 8 0 1 1-2.4-5.7M20 4v4.5h-4.5M12 8v4l3 2"/>',
  info: '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5.5"/><circle class="f" cx="12" cy="7.8" r="1.2"/>',
  dropdown: '<path class="f" d="M7 10l5 5 5-5z"/>',
};
function icon(name, cls = "") {
  return `<svg class="ic ${cls}" viewBox="0 0 24 24" aria-hidden="true">${ICONS[name] || ""}</svg>`;
}

// 2026-11-28：通信が途中で止まったまま待ち続けないよう、45秒で打ち切る。
// つながらなかった・答えが読めなかったときは e.net = true（呼んだ側が、自動でやり直す）
async function api(path, opts = {}) {
  const { timeoutMs = 45000, ...rest } = opts;
  const init = { headers: { "Content-Type": "application/json" }, cache: "no-store", ...rest };
  if (init.body && typeof init.body !== "string") init.body = JSON.stringify(init.body);
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), timeoutMs);
  try {
    const r = await fetch(API(path), { ...init, signal: ctl.signal });
    if (r.status === 404) throw Object.assign(new Error("URLが正しくありません"), { net: false });
    return await r.json();
  } catch (e) {
    if (e.net === false) throw e;
    throw Object.assign(new Error("通信できませんでした"), { net: true });
  } finally {
    clearTimeout(timer);
  }
}

// 通信が途切れているあいだ、画面の上に知らせを出す（画面はそのまま残し、つながったら消える。2026-11-28）
function setOffline(on) {
  let b = document.querySelector(".net-banner");
  if (on && !b) {
    b = document.createElement("div");
    b.className = "net-banner body-medium";
    b.setAttribute("role", "status");
    b.textContent = "通信が途切れています。つながりしだい、自動で続きに戻ります（ここまでの答えは保存されています）";
    document.body.appendChild(b);
  }
  if (!on && b) b.remove();
}

function isMobile() {
  const ua = navigator.userAgent;
  const ipadAsMac = navigator.maxTouchPoints > 1 && /Macintosh/.test(ua);
  return /iPhone|iPad|Android|Mobile/i.test(ua) || ipadAsMac || Math.min(screen.width, screen.height) < 600;
}

// サーバーの文面（Markdown を HTML にしたもの）を、Figma の部品の並びに組み直すための読み取り
function parseHtml(html) {
  const d = document.createElement("div");
  d.innerHTML = html || "";
  return d;
}
function sections(root) {  // ## ごとに、見出しとその下の要素をまとめる
  const out = [];
  let cur = null;
  for (const el of Array.from(root.children)) {
    if (el.tagName === "H2") { cur = { title: el.textContent.trim(), els: [] }; out.push(cur); }
    else if (cur) cur.els.push(el);
  }
  return out;
}
const ITEM_ICONS = {
  "していただくこと": "checkCircle", "AIについて": "lock", "記録すること": "notes", "いつでもやめられます": "door",
  "お願い": "headphones", "この研究で調べていたこと": "flask", "あなたの条件": "personSearch",
};
function itemsHtml(secs) {
  return `<div class="items">${secs.map((s) => `<div class="item"><div class="bubble">${icon(ITEM_ICONS[s.title] || "info")}</div>
    <div><h3 class="title-small">${esc(s.title)}</h3><div class="body body-medium">${s.els.map((e) => e.outerHTML).join("")}</div></div></div>`).join("")}</div>`;
}

// 連絡先の行。メールアドレスの途中では折り返さない（ヒラギノで「chiba-」のあとで折れたため）
function contactHtml(p) {
  if (!p) return "";
  return esc(p.textContent.trim()).replace(/([\w.+-]+@[\w.-]+)/g, '<span style="white-space:nowrap">$1</span>');
}

// ---- ダイアログ（M3 basic dialog）。押したボタンの値を返す ----
function dialog({ title, body, actions }) {
  return new Promise((resolve) => {
    const s = document.createElement("div");
    s.className = "scrim";
    s.innerHTML = `<div class="dialog" role="dialog" aria-modal="true" aria-labelledby="dlg-t">
      <h2 class="headline-small" id="dlg-t">${esc(title)}</h2><p class="body-medium">${esc(body)}</p>
      <div class="acts">${actions.map((a, i) => `<button class="btn st ${a.kind || "text"}" data-i="${i}">${esc(a.label)}</button>`).join("")}</div></div>`;
    document.body.appendChild(s);
    const close = (v) => { s.classList.add("out"); setTimeout(() => s.remove(), 200); resolve(v); };
    s.querySelectorAll("[data-i]").forEach((b) => { b.onclick = () => close(actions[+b.dataset.i].value); });
    s.addEventListener("keydown", (e) => { if (e.key === "Escape") close(null); });
    s.querySelector(`[data-i="${actions.length - 1}"]`).focus();
  });
}

// ---- 時計（残り時間はサーバーの時計で数え、ここでは表示だけ） ----
function setDeadline(remaining) {
  App.deadline = remaining == null ? null : Date.now() + remaining * 1000;
}
function secondsLeft() {
  return App.deadline == null ? null : Math.max(0, Math.ceil((App.deadline - Date.now()) / 1000));
}
setInterval(() => {
  const left = secondsLeft();
  if (hasTask() && Task.active) Task.drawClock(left);
  if (left === 0 && App.view && ["task1", "task2", "practice"].includes(App.view.screen)) { App.deadline = null; refresh(); }
}, 500);

// ---- 状態の取得と描き分け ----
async function refresh() {
  let v;
  try {
    v = await api("/state");
  } catch (e) {
    if (!e.net) { $app.innerHTML = `<div class="center"><p class="err">${esc(e.message)}</p></div>`; return; }
    // 2026-11-28：前は、1回つながらないと画面を消して見回りも止めていた（直るまで何もできなかった）。
    // いまは画面を残したまま知らせを出し、間をあけながら（2秒→4秒→…→15秒）聞き直し続ける
    App.netFails = (App.netFails || 0) + 1;
    setOffline(true);
    schedule(Math.min(15000, 2000 * App.netFails));
    return;
  }
  if (App.netFails) { App.netFails = 0; setOffline(false); }
  const same = App.view && App.view.screen === v.screen && !App.forceRender;
  if (!same) {
    App.forceRender = false;
    if (hasTask()) Task.leave();
    render(v);
  } else if (v.screen === "waiting") {
    updateWaiting(v);
  } else if (hasTask() && Task.active) {
    Task.update(v);
  }
  App.view = v;
  setDeadline(v.remaining_s ?? null);
  schedule(v.screen === "waiting" ? 15000 : 10000);
}
function schedule(ms) {
  clearTimeout(App.pollId);
  App.pollId = setTimeout(refresh, ms);
}

function render(v) {
  setBusy(false);
  window.scrollTo(0, 0);
  document.body.classList.remove("task-mode");
  if (v.screen !== "waiting" && v.screen !== "ready") document.title = TITLE;
  if (v.screen === "waiting") return renderWaiting(v);
  if (v.screen === "ready") return renderReady(v);
  if (v.screen === "consent") return renderConsent(v);
  if (v.questions) return renderSurvey(v);
  if (["practice", "task1", "task2"].includes(v.screen)) { document.body.classList.add("task-mode"); return Task.render(v); }
  if (v.screen.endsWith("_intro")) return renderIntro(v);
  if (v.screen === "debrief") return renderDebrief(v);
  if (v.screen === "break") return renderIntro({ ...v, break_html: v.html, intro_html: "" });  // 前の形の人だけ
  renderPlain(v);  // 終了・参加しない
}

function renderPlain(v) {
  const root = parseHtml(v.html);
  const h = root.querySelector("h1, h2");
  const title = h ? h.textContent : "";
  if (h) h.remove();
  $app.innerHTML = `<div class="center"><div class="sheet narrow"><div class="badge">${icon("checkCircle")}</div>
    <h1 class="headline-small">${esc(title)}</h1><div class="lead body-large">${root.innerHTML}</div></div></div>`;
}

// ---- 待機（W-1）と順番が来た（W-2）。待機画面の設計.md ----
function renderWaiting(v) {
  const root = parseHtml(v.html);
  const h = root.querySelector("h1, h2");
  const title = h ? h.textContent : "ただいま混み合っています";
  if (h) h.remove();
  try { App.wait.first = Number(sessionStorage.getItem("wait_first")) || null; } catch (e) { /* 保存できなくても動く */ }
  if (!App.wait.first) { App.wait.first = Date.now(); try { sessionStorage.setItem("wait_first", String(App.wait.first)); } catch (e) {  } }
  $app.innerHTML = `<div class="center"><div class="sheet mid">
    <h1 class="wait-title headline-small">${icon("hourglassFill")}<span>${esc(title)}</span></h1>
    <div class="body-large muted">${root.innerHTML}</div>
    <div class="est"><div class="label-large muted">始められるまで、あと</div>
      <div class="big body-large">約 <b id="w-min">–</b> 分</div>
      <div class="body-medium muted" id="w-at"></div><div class="bar"><i id="w-bar" style="width:0"></i></div></div>
    <div class="facts body-medium"><div>${icon("group")}<span id="w-ahead"></span></div>
      <div>${icon("update")}<span id="w-upd">最終更新：0秒前</span></div>
      <div>${icon("info")}<span>待ち時間の見込みは、多少前後することがあります。</span></div></div>
    <hr class="divider"><div class="switch-row"><span class="body-large" id="sw-l">順番になったら通知する</span>
      <button class="switch" role="switch" aria-checked="false" aria-labelledby="sw-l" id="sw"><i></i></button></div></div></div>`;
  document.getElementById("sw").onclick = toggleNotify;
  updateWaiting(v);
  clearInterval(App.wait.tick);
  App.wait.tick = setInterval(() => {
    const el = document.getElementById("w-upd");
    if (el) el.textContent = `最終更新：${Math.round((Date.now() - App.wait.lastAt) / 1000)}秒前`;
  }, 1000);
}
function updateWaiting(v) {
  App.wait.lastAt = Date.now();
  const min = Math.max(1, Math.ceil((v.wait_s || 60) / 60));
  const at = new Date(Date.now() + (v.wait_s || 60) * 1000);
  const waited = Date.now() - App.wait.first;
  const set = (id, s) => { const el = document.getElementById(id); if (el) el.textContent = s; };
  set("w-min", String(min));
  set("w-at", `${at.getHours()}:${String(at.getMinutes()).padStart(2, "0")} ごろに始められる見込みです`);
  set("w-ahead", `あなたの前に待っている人：${v.ahead ?? Math.max(0, (v.position || 1) - 1)}人`);
  const bar = document.getElementById("w-bar");
  if (bar) bar.style.width = `${Math.min(100, Math.round(100 * waited / (waited + (v.wait_s || 60) * 1000)))}%`;
  document.title = `（あと約${min}分）${TITLE}`;
}
async function toggleNotify() {
  const sw = document.getElementById("sw");
  const on = sw.getAttribute("aria-checked") !== "true";
  sw.setAttribute("aria-checked", String(on));
  App.wait.notify = on;
  if (on && "Notification" in window && Notification.permission === "default") {
    try { await Notification.requestPermission(); } catch (e) { /* 許可されなくても、音で知らせる */ }
  }
  if (on) beep(0);  // 押したあとでないと音を出せないので、ここで一度だけ鳴らす準備をする（音量0）
}
function beep(volume = 0.2) {
  try {
    App.wait.ctx = App.wait.ctx || new (window.AudioContext || window.webkitAudioContext)();
    const c = App.wait.ctx, o = c.createOscillator(), g = c.createGain();
    o.frequency.value = 880; g.gain.value = volume; o.connect(g); g.connect(c.destination);
    o.start(); o.stop(c.currentTime + 0.35);
  } catch (e) { /* 音が出せない環境でも進む */ }
}
function renderReady(v) {
  clearInterval(App.wait.tick);
  document.title = `（順番です）${TITLE}`;
  if (App.wait.notify) {
    if ("Notification" in window && Notification.permission === "granted") {
      try { new Notification("順番が来ました", { body: "「始める」を押すと、実験に進みます。" }); } catch (e) { beep(); }
    } else beep();
  }
  // 「3分以内に押してください」と数える残り時間は、譲るまでの時間が決まっていないので出していない
  $app.innerHTML = `<div class="center"><div class="sheet narrow"><div class="badge" style="background:none;color:var(--md-sys-color-primary)">${icon("checkCircle")}</div>
    <h1 class="headline-small">お待たせしました。順番が来ました</h1>
    <p class="lead body-large">「始める」を押すと、実験に進みます。</p>
    <button class="btn filled st icon-left" id="go">${icon("forward")}始める</button></div></div>`;
  document.getElementById("go").onclick = () => { document.title = TITLE; advance({}); };
}

// ---- 説明と同意（C-1・C-2） ----
function renderConsent(v) {
  const root = parseHtml(v.html);
  const first = root.firstElementChild && root.firstElementChild.tagName === "P" ? root.firstElementChild : null;
  const overline = first ? first.textContent : "";
  const h1 = root.querySelector("h1");
  const agree = root.querySelector("blockquote");
  const contact = Array.from(root.querySelectorAll("p")).find((p) => p.textContent.trim().startsWith("連絡先"));
  if (contact) contact.remove();
  const secs = sections(root).map((s) => ({ ...s, els: s.els.filter((e) => e.tagName !== "BLOCKQUOTE") }));
  $app.innerHTML = `<div class="center"><div class="sheet">
    <p class="overline label-large">${esc(overline)}</p>
    <h1 class="headline-small">${esc(h1 ? h1.textContent : "")}</h1>
    ${itemsHtml(secs)}<hr class="divider">
    <label class="check body-large"><span class="box st"><input type="checkbox" id="agree"><span class="mark">${icon("check")}</span></span>
      <span>${esc(agree ? agree.textContent.trim() : "内容を理解し、参加に同意します")}</span></label>
    <div class="foot"><span class="contact body-small">${contactHtml(contact)}</span>
      <button class="btn text st" id="no">同意しない</button><button class="btn filled st" id="go" disabled>同意して始める</button></div></div></div>`;
  const box = document.getElementById("agree");
  const go = document.getElementById("go");
  box.onchange = () => { go.disabled = !box.checked; };
  const shownAt = Date.now();
  const answer = (agree) => (ENTRY ? entryStart(agree, (Date.now() - shownAt) / 1000) : advance({ agree }));
  go.onclick = () => answer(true);
  document.getElementById("no").onclick = async () => {
    const ok = await dialog({ title: "参加しませんか？", body: "参加しない場合は、ここで終わります。",
      actions: [{ label: "戻る", value: false }, { label: "参加しない", value: true }] });
    if (ok) answer(false);
  };
}

// ---- 課題の準備（P-1・P-2） ----
function renderIntro(v) {
  const main = parseHtml(v.intro_html);
  const brk = v.break_html ? parseHtml(v.break_html) : null;
  const head = brk || main;
  const h1 = head.querySelector("h1, h2");
  const lead = head.querySelector("p");
  const pts = Array.from(main.querySelectorAll("li"));
  const pIcons = ["image", "queue", "logout"];
  $app.innerHTML = `<div class="center"><div class="sheet narrow"><div class="badge">${icon(brk ? "coffee" : "flag")}</div>
    <h1 class="headline-small">${esc(h1 ? h1.textContent : "")}</h1>
    <p class="lead body-large">${lead ? lead.innerHTML : ""}</p>
    ${pts.length ? `<div class="points body-medium">${pts.map((li, i) => `<div>${icon(pIcons[i] || "info")}<span>${li.innerHTML}</span></div>`).join("")}</div>` : ""}
    <button class="btn filled st icon-left" id="go">${icon("play")}始める</button></div></div>`;
  document.getElementById("go").onclick = (e) => { e.target.disabled = true; advance({}); };
}

// ---- 質問（S-1〜S-4）。1問ずつ、前に戻れない ----
function radioHtml(name, value, label, cls = "") {
  return `<label class="radio ${cls}"><span class="box st"><input type="radio" name="${esc(name)}" value="${esc(value)}"><span class="dot"></span></span>${label}</label>`;
}
function questionHtml(q, single) {
  let body = "";
  if (q["形"] === "数") {
    body = ageDropdownHtml(q);
  } else if (q["形"] === "選ぶ") {
    body = `<div class="choices">${q["選択肢"].map((c) => radioHtml(q.id, c, `<span class="body-large">${esc(c)}</span>`)).join("")}</div>`;
  } else if (q["形"] === "7段階") {
    body = `<div class="scale7"><div class="dots7">${[1, 2, 3, 4, 5, 6, 7].map((n) => `<label class="pt"><span class="box st radio"><input type="radio" name="${esc(q.id)}" value="${n}"><span class="dot"></span></span>
      <span class="num body-medium">${n}</span></label>`).join("")}</div>
      <div class="ends7 body-medium"><span>${esc(q["左"])}</span><span>${esc(q["右"])}</span></div></div>`;
  } else {
    body = `<textarea name="${esc(q.id)}" rows="4" style="width:100%"></textarea>`;
  }
  const label = single ? "" : `<div class="q-label title-small">${esc(String(q["文"]).replace(/。$/, ""))}</div>`;
  return `<div class="q-block" data-id="${esc(q.id)}">${label}${body}<div class="err body-small" data-err="${esc(q.id)}"></div></div>`;
}
function ageDropdownHtml(q) {
  const lo = q["最小"] ?? 18, hi = q["最大"] ?? 99;
  const items = [];
  for (let n = lo; n <= hi; n++) items.push(`<li class="st body-large" role="option" id="opt-${q.id}-${n}" data-v="${n}" aria-selected="false">${n} 歳</li>`);
  return `<div class="dd" data-name="${esc(q.id)}"><button type="button" class="dd-field empty body-large" aria-haspopup="listbox" aria-expanded="false">
    <span class="v">選んでください</span>${icon("dropdown")}</button>
    <ul class="dd-menu" role="listbox" tabindex="-1" hidden>${items.join("")}</ul></div>`;
}
function bindDropdown(dd, onChange) {
  const field = dd.querySelector(".dd-field"), menu = dd.querySelector(".dd-menu");
  const opts = Array.from(menu.children);
  let active = -1;
  dd.value = null;
  const setActive = (i) => {
    opts.forEach((o) => o.classList.remove("active"));
    active = Math.max(0, Math.min(opts.length - 1, i));
    opts[active].classList.add("active");
    opts[active].scrollIntoView({ block: "nearest" });
    field.setAttribute("aria-activedescendant", opts[active].id);
  };
  const open = (on) => {
    dd.classList.toggle("open", on);
    menu.hidden = !on;
    field.setAttribute("aria-expanded", String(on));
    if (on) setActive(dd.value != null ? opts.findIndex((o) => +o.dataset.v === dd.value) : 0);
  };
  const choose = (i) => {
    dd.value = +opts[i].dataset.v;
    opts.forEach((o, j) => o.setAttribute("aria-selected", String(j === i)));
    field.querySelector(".v").textContent = opts[i].textContent;
    field.classList.remove("empty");
    open(false);
    field.focus();
    onChange();
  };
  field.onclick = () => open(menu.hidden);
  opts.forEach((o, i) => { o.onclick = () => choose(i); o.onmouseenter = () => setActive(i); });
  field.onkeydown = (e) => {
    if (["ArrowDown", "ArrowUp", "Enter", " ", "Escape", "Home", "End"].includes(e.key)) e.preventDefault();
    if (menu.hidden) { if (["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) open(true); return; }
    if (e.key === "ArrowDown") setActive(active + 1);
    else if (e.key === "ArrowUp") setActive(active - 1);
    else if (e.key === "Home") setActive(0);
    else if (e.key === "End") setActive(opts.length - 1);
    else if (e.key === "Enter" || e.key === " ") choose(active);
    else if (e.key === "Escape") open(false);
    else if (/^[0-9]$/.test(e.key)) {  // 数字を打つと、その数で始まる年齢へ
      const i = opts.findIndex((o) => o.dataset.v.startsWith(e.key));
      if (i >= 0) setActive(i);
    }
  };
  document.addEventListener("click", (e) => { if (!dd.contains(e.target)) open(false); });
}
function renderSurvey(v) {
  const single = v.questions.length === 1;
  const title = single ? v.questions[0]["文"] : v.title;
  const last = v.screen === App.lastSurvey || v.q_no === v.q_total;
  $app.innerHTML = `<div class="center"><div class="sheet">
    <div class="q-head label-large">質問 ${v.q_no} / ${v.q_total}</div>
    <div class="q-bar">${Array.from({ length: v.q_total }, (_, i) => `<i class="${i < v.q_no ? "on" : ""}"></i>`).join("")}</div>
    <h1 class="q-title title-large">${esc(title)}</h1>
    <form id="survey">${v.questions.map((q) => questionHtml(q, single)).join("")}</form>
    <div class="foot"><span class="contact body-small">1問ずつ答えます。前の質問には戻れません。</span>
      <span class="err body-small" id="err"></span>
      <button class="btn filled st icon-left" id="go" disabled>${last ? icon("send") + "回答を送る" : icon("forward") + "次へ"}</button></div></div></div>`;
  const form = document.getElementById("survey");
  const go = document.getElementById("go");
  const collect = () => {
    const answers = {};
    for (const el of form.elements) {
      if (!el.name) continue;
      if (el.type === "radio") { if (el.checked) answers[el.name] = isNaN(+el.value) ? el.value : +el.value; }
      else answers[el.name] = el.value;
    }
    form.querySelectorAll(".dd").forEach((dd) => { answers[dd.dataset.name] = dd.value; });
    return answers;
  };
  const check = () => {
    const a = collect();
    go.disabled = !v.questions.every((q) => a[q.id] != null && a[q.id] !== "");
  };
  form.addEventListener("change", check);
  form.querySelectorAll(".dd").forEach((dd) => bindDropdown(dd, check));
  go.onclick = async () => { go.disabled = true; await advance({ answers: collect() }); if (document.body.contains(go)) check(); };
}

// ---- お礼と説明（E-1） ----
function renderDebrief(v) {
  const root = parseHtml(v.html);
  const h1 = root.querySelector("h1");
  const note = root.querySelector("blockquote");
  const contact = Array.from(root.querySelectorAll("p")).find((p) => p.textContent.trim().startsWith("連絡先"));
  if (contact) contact.remove();
  let noteHtml = "";
  if (note) {
    const ps = Array.from(note.querySelectorAll("p"));
    const t = ps.shift();
    noteHtml = `<div class="note-box">${icon("campaign")}<div><div class="title-small">${t ? t.textContent : ""}</div>
      <div class="body-medium">${ps.map((p) => p.innerHTML).join("")}</div></div></div>`;
  }
  const secs = sections(root).map((s) => ({ ...s, els: s.els.filter((e) => e.tagName !== "BLOCKQUOTE") }));
  $app.innerHTML = `<div class="center"><div class="sheet"><h1 class="headline-medium">${esc(h1 ? h1.textContent : "")}</h1>
    ${itemsHtml(secs)}${noteHtml}
    <div class="foot"><span class="contact body-small">${contactHtml(contact)}</span>
      <button class="btn text st" id="wd" ${v.withdrawn ? "disabled" : ""}>${v.withdrawn ? "申し出を受け付けました" : "データを使わないでほしい"}</button>
      <button class="btn tonal st" id="end">閉じる</button></div></div></div>`;
  document.getElementById("wd").onclick = async (e) => {
    const btn = e.currentTarget;
    const ok = await dialog({ title: "データを使わないよう申し出ますか？", body: "あなたのデータを研究に使わないよう、研究者に申し出ます。申し出ても、不利益はありません。",
      actions: [{ label: "戻る", value: false }, { label: "申し出る", value: true }] });
    if (!ok) return;
    await api("/withdraw", { method: "POST" });
    btn.disabled = true;
    btn.textContent = "申し出を受け付けました";
  };
  document.getElementById("end").onclick = () => advance({});
}

// 画面を進める。外からの入口が遅いので（2026-11-18）、押したらすぐ上に細い帯を出し、二度押しを防ぐ。
// 曲の選択の記録が送り終わってから進む（記録の順番を守るため）。
async function advance(extra) {
  if (App.advancing) return { ok: false, errors: {} };
  App.advancing = true;
  setBusy(true);
  let res;
  try {
    if (hasTask() && Task.pickChain) await Task.pickChain;
    // 2026-11-28：つながらなかったら、自動で2回までやり直す（1.5秒後・4秒後）。
    // サーバーは「いまの画面と違う画面からの送信」を無視するので、届いていたのに答えだけ失われた場合も、二重に進まない
    const body = { screen: App.view.screen, ...extra };
    for (let i = 0; ; i++) {
      try { res = await api("/advance", { method: "POST", body }); break; }
      catch (e) {
        if (!e.net || i >= 2) throw e;
        setOffline(true);
        await new Promise((ok) => setTimeout(ok, [1500, 4000][i]));
      }
    }
    if (!App.netFails) setOffline(false);
  } catch (e) {
    res = { ok: false, errors: { _: "通信がつながりません。インターネットにつながっているか確かめて、もう一度押してください。"
      + "直らないときは、このページを読み込み直してください（ここまでの答えは保存されています）" } };
  }
  App.advancing = false;
  document.querySelectorAll("[data-err]").forEach((el) => { el.textContent = ""; });
  if (!res.ok) {
    setBusy(false);
    const errs = res.errors || {};
    let shown = false;
    for (const [id, msg] of Object.entries(errs)) {
      const el = document.querySelector(`[data-err="${CSS.escape(id)}"]`);
      if (el) { el.textContent = msg; shown = true; }
    }
    const err = document.getElementById("err");
    if (err && !shown) err.textContent = errs._ || "答えていない質問があります";
    return res;
  }
  // 次の画面を必ず描き直す（前は App.view を空にしていたが、そのあと通信が途切れると、ボタンを押しても進めなくなった）
  App.forceRender = true;
  await refresh();
  return res;
}
// 共通のURLで同意の画面のボタンを押したとき。同意なら、サーバーが割り付け表の次の行を割り振り、その人の画面のURLを返す
async function entryStart(agree, shownS) {
  if (App.advancing) return;
  App.advancing = true;
  setBusy(true);
  let res;
  try {
    const r = await fetch("/start", { method: "POST", headers: { "Content-Type": "application/json" }, cache: "no-store",
      body: JSON.stringify({ agree, shown_s: shownS, c: new URLSearchParams(location.search).get("c") || "" }) });  // c：案内のURLの印（実験2、2026-12-01）
    res = await r.json();
  } catch (e) {
    res = null;
  }
  App.advancing = false;
  if (res && res.ok && res.url) { location.replace(res.url); return; }
  setBusy(false);
  if (!res) { const err = document.getElementById("err"); if (err) err.textContent = "通信が切れました。もう一度押してください"; else alert("通信が切れました。もう一度押してください"); return; }
  render({ screen: res.screen || "closed", html: res.html });
}
async function entryOpen() {
  try {
    const r = await fetch("/entry/consent", { cache: "no-store" });
    const v = await r.json();
    App.view = v;
    render(v);
  } catch (e) {
    $app.innerHTML = `<div class="center"><p class="err">読み込めませんでした。ページを開き直してください。</p></div>`;
  }
}

function setBusy(on) {
  let bar = document.querySelector(".busy-bar");
  if (!bar) { bar = document.createElement("div"); bar.className = "busy-bar"; bar.setAttribute("role", "progressbar"); document.body.appendChild(bar); }
  document.body.classList.toggle("busy", on);
}

// インターネットが戻ったとき・別のタブやスリープから戻ったときは、待たずにすぐ聞き直す（2026-11-28）
if (!ENTRY) {
  window.addEventListener("online", () => refresh());
  document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") refresh(); });
}

if (isMobile() && !location.search.includes("mobile=1")) location.replace(location.pathname + "?mobile=1");
else if (ENTRY) entryOpen();
else refresh();
