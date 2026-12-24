// 使い方の練習（2026-11-17 Figma の TU-0〜TU-8）。幕で暗くし、押してほしい所だけを光らせて穴をあける。
// 光った所を参加者が自分で押す（5歩目はドラッグ）と次へ進む。説明に「次へ」は置かない。
// 文は 文面/練習の台本.toml。練習では本物のAIを呼ばない（送ると、台本の返事と5曲が少し待ってから出る）。
"use strict";

// 歩ごとに、光らせる所と、その歩を終える操作
const TARGETS = {
  input: { el: () => document.getElementById("composer"), done: "input" },
  send: { el: () => document.getElementById("send"), done: "send" },
  play: { el: () => document.querySelector("#log .song.proposal .play"), done: "play" },
  add: { el: () => document.querySelector("#log .song.proposal .chip.add"), done: "add" },
  copy: { el: () => document.querySelector("#log .song.proposal .copy"), done: "copy" },
  remove: { el: () => document.querySelector("#slots .song .chip.del"), done: "remove" },
  finish: { el: () => document.getElementById("finish"), done: "finish" },
};

const Tutorial = {
  task: null, conf: null, i: -1, waiting: false, nodes: null,

  key() { return `tutorial:${TOKEN}`; },
  save() { try { localStorage.setItem(this.key(), String(this.i)); } catch (e) { /* 保存できなくても進む */ } },
  load() { try { const v = localStorage.getItem(this.key()); return v == null ? null : +v; } catch (e) { return null; } },

  start(task, conf) {
    this.task = task;
    this.conf = conf;
    task.hooks = (name) => this.on(name);
    const msg = document.getElementById("msg");
    msg.readOnly = true;  // 練習では、決まった文を送る（Figma の TU-2b）
    let saved = this.load();
    const hasReply = task.v.chat.some((m) => m.cards && m.cards.length);
    const idx = (t) => conf.steps.findIndex((s) => s.target === t);
    if (saved != null && hasReply && saved < idx("play")) saved = idx("play");
    if (saved != null && !hasReply && saved >= idx("send")) saved = idx("input");
    if (saved != null && saved >= 0) { this.go(saved); return; }
    this.i = -1;
    dialog({ title: conf.start.title, body: conf.start.body, actions: [{ label: conf.start.button, value: true, kind: "filled" }] })
      .then(() => this.go(0));
  },
  stop() {
    this.clear();
    window.removeEventListener("resize", this.onResize);
    if (this.task) this.task.hooks = null;
    this.task = null;
  },
  step() { return this.conf && this.i >= 0 ? this.conf.steps[this.i] : null; },
  finishOn() { const s = this.step(); return !!s && s.target === "finish"; },

  // いまの歩で求めていない操作は止める（幕の外を押すことは幕が防ぐ。キーで押した場合のため）
  blocks(name) {
    if (this.waiting || this.i >= this.conf.steps.length) return true;
    const s = this.step();
    if (!s) return true;
    const t = TARGETS[s.target];
    if (s.target === "input" && name === "send") return true;
    return !(t.done === name || (t.also || []).includes(name) || (s.target === "send" && name === "input"));
  },

  on(name) {
    const s = this.step();
    if (!s) return;
    if (name === "input" && s.target === "input") {
      const msg = document.getElementById("msg");
      msg.value = this.conf.message;
      msg.dispatchEvent(new Event("input"));
      this.go(this.i + 1);
      return;
    }
    if (name === "send" && s.target === "send") {  // 返事を待つあいだは幕を消す（Figma の TU-2c）
      this.waiting = true;
      this.clear();
      return;
    }
    if (name === "reply" && this.waiting) {
      this.waiting = false;
      setTimeout(() => this.go(this.i + 1), 450);
      return;
    }
    if (name === TARGETS[s.target].done) {
      if (s.target === "finish") { this.end(); return; }
      setTimeout(() => this.go(this.i + 1), name === "add" || name === "drag" || name === "remove" ? 560 : 0);
    }
  },

  go(i) {
    this.i = i;
    this.save();
    this.task.applyFinish();
    if (i >= this.conf.steps.length) { this.end(); return; }
    this.show();
  },

  async end() {
    this.clear();
    this.i = this.conf.steps.length;
    this.save();
    await dialog({ title: this.conf.end.title, body: this.conf.end.body, actions: [{ label: this.conf.end.button, value: true, kind: "filled" }] });
    try { localStorage.removeItem(this.key()); } catch (e) {  }
    advance({});
  },

  clear() {
    if (this.nodes) for (const n of Object.values(this.nodes)) n.remove();
    this.nodes = null;
  },

  show() {
    const s = this.step();
    const target = TARGETS[s.target].el();
    if (!target) { this.clear(); return; }
    if (!this.nodes) {
      this.nodes = { scrim: document.createElement("div"), ring: document.createElement("div"), coach: document.createElement("div") };
      this.nodes.scrim.className = "coach-scrim";
      this.nodes.ring.className = "coach-ring";
      this.nodes.coach.className = "coach";
      this.nodes.coach.setAttribute("role", "dialog");
      this.nodes.coach.setAttribute("aria-live", "polite");
      document.body.append(this.nodes.scrim, this.nodes.ring, this.nodes.coach);
      this.onResize = () => this.place();
      window.addEventListener("resize", this.onResize);
    }
    this.nodes.coach.innerHTML = `<div class="step label-medium">${esc(s.step)}</div><h3 class="title-small">${esc(s.title)}</h3>
      <p class="body-medium">${esc(s.body)}</p>`;
    this.nodes.coach.style.animation = "none";
    this.nodes.coach.getBoundingClientRect();
    this.nodes.coach.style.animation = "";
    target.scrollIntoView({ block: "nearest" });
    this.place();
  },

  place() {
    const s = this.step();
    if (!s || !this.nodes) return;
    const target = TARGETS[s.target].el();
    if (!target) return;
    const b = target.getBoundingClientRect();
    const pad = 8;
    const r = { x: b.left - pad, y: b.top - pad, w: b.width + 2 * pad, h: b.height + 2 * pad };
    const W = innerWidth, H = innerHeight;
    // 幕に穴をあける（穴の中は、下の部品をそのまま押せる）
    this.nodes.scrim.style.clipPath = `path(evenodd, "M0 0H${W}V${H}H0Z M${r.x} ${r.y}h${r.w}v${r.h}h-${r.w}Z")`;
    Object.assign(this.nodes.ring.style, { left: `${r.x}px`, top: `${r.y}px`, width: `${r.w}px`, height: `${r.h}px` });
    // 説明の置き場所：右 → 上 → 左 → 下（Figma の builder.js の coach と同じ順）
    const c = this.nodes.coach.getBoundingClientRect();
    const cw = c.width, ch = c.height, m = 24, g = 16;
    let x, y;
    if (r.x + r.w + g + cw <= W - m) { x = r.x + r.w + g; y = Math.min(Math.max(m, r.y), H - m - ch); }
    else if (r.y - g - ch >= m) { y = r.y - g - ch; x = Math.min(Math.max(m, r.x), W - m - cw); }
    else if (r.x - g - cw >= m) { x = r.x - g - cw; y = Math.min(Math.max(m, r.y), H - m - ch); }
    else { y = Math.min(r.y + r.h + g, H - m - ch); x = Math.min(Math.max(m, r.x), W - m - cw); }
    Object.assign(this.nodes.coach.style, { left: `${x}px`, top: `${y}px` });
  },
};
