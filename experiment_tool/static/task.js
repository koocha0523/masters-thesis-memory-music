// 課題の画面（練習・課題1・課題2で共通）。2026-11-17 Figma の UI案 v1（Material 3）の T1-01〜T1-11 に合わせて作り直した。
// 左：課題の欄（指示・カフェの絵・補足）、右上：会話の欄（AIの文と5曲のカードは会話の中に並ぶ）、右下：選んだ曲の欄と時計。
// 5曲の並び順はサーバーが毎回無作為に決め、記録している。AIの文と曲名は文字として表示する（HTMLとして解釈しない）。
"use strict";

const STAGE_TEXT = {
  waiting: "ほかの方の返事を作っています。順番を待っています",
  searching: "曲を探しています",
  writing: "5曲を選んでいます",
  rewriting: "選び直しています",
  streaming: "AIが答えを書いています",
};
const SET_SIZE = 5;

// AIの文の見た目（2026-11-18）：指示を最小にすると、AIが ** や * の箇条書き、# の見出しを書くことがある。
// 記号のまま見せず、太字と「・」にして見せる。先に文字として安全にしてから（esc）置き換えるので、HTMLとしては解釈しない。
function aiTextHtml(s) {
  return esc(s).split("\n").map((ln) => ln
    .replace(/^\s*#{1,6}\s*(.+)$/, "<strong>$1</strong>")
    .replace(/^(\s*)[*\-]\s+/, "$1・")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")).join("\n");
}
const RING = 119.4;  // 試聴の輪の長さ（半径19の円周）

const Task = {
  active: false, v: null, picks: [], busy: false, sending: false, phase: "open", zoom: false, texts: {},
  play: { id: null, listened: 0, last: null },
  wait: { stage: "searching", started: 0, timer: null, partial: "" },
  hooks: null,  // 使い方の練習（tutorial.js）が操作を受け取る

  render(v) {
    this.active = true;
    this.v = v;
    this.picks = v.picks.map((c) => c.id);
    this.busy = v.busy;
    this.phase = v.phase;
    this.zoom = true;  // 写真の大きさの切り替えはなくし、いつも大きい形（前の「拡大」）で出す
    this.texts = this.readTexts(v.panel_html);
    const t = this.texts;
    $app.innerHTML = `
      <div class="task zoom" id="task">
        <section class="panel side">
          <h2 class="title-large">${esc(v.title)}</h2>
          <p class="instr body-medium">${t.instr}</p>
          <div class="photo" id="photo">
            ${v.has_image ? `<img src="${API("/image")}?v=${esc(v.image_ver)}" alt="このお店の写真" draggable="false">`
              : `<div class="none body-medium">絵はまだありません</div>`}
          </div>
          <div class="facts body-small">${t.facts.map((f, i) => `<div>${icon(["clock", "queue", "library"][i] || "info")}<span>${f}</span></div>`).join("")}</div>
        </section>
        <section class="panel chat" id="chat">
          <div class="hello body-large" id="hello">${esc(t.hello)}</div>
          <div class="log" id="log" aria-live="polite"></div>
          <button class="to-bottom st" id="to-bottom" hidden aria-label="一番下へ">${icon("down")}</button>
          <form class="composer" id="composer" autocomplete="off">
            <textarea id="msg" class="body-large" rows="1" maxlength="500" placeholder="メッセージを入力" aria-label="AIへのメッセージ"></textarea>
            <button class="send st" id="send" type="submit" disabled aria-label="送信">${icon("up")}</button>
          </form>
        </section>
        <div class="bottom-row">
          <section class="panel traybox" id="tray" aria-label="選んだ曲">
            <div class="tray-head"><div class="title-small">選んだ曲</div><div class="headline-small" id="count"></div>
              <div class="bar"><i id="count-bar"></i></div></div>
            <div class="slots" id="slots"></div>
          </section>
          <section class="panel clock" id="clock">
            <span id="clock-icon">${icon("timer")}</span><div class="lbl label-medium" id="clock-lbl">残り時間</div>
            <div class="time" id="clock-time"></div><div class="hint label-medium" id="clock-hint"></div>
            <button class="btn finish st icon-left" id="finish" disabled>${icon("logout")}終了</button>
          </section>
        </div>
      </div>`;
    this.bind();
    this.drawLog(true);
    this.drawTray();
    this.applyPhase();
    this.drawClock(secondsLeft());
    this.fitPhoto();
    const im = document.querySelector("#photo img");
    if (im) im.addEventListener("load", () => this.fitPhoto());
    if (!this.onResize) { this.onResize = () => { if (this.active) this.fitPhoto(); }; window.addEventListener("resize", this.onResize); }
    if (v.tutorial && typeof Tutorial !== "undefined") Tutorial.start(this, v.tutorial);
  },

  readTexts(html) {
    const root = parseHtml(html);
    const p = root.querySelector("p");
    const out = { instr: p ? p.innerHTML : "", facts: Array.from(root.querySelectorAll("ul > li")).map((li) => li.innerHTML) };
    for (const s of sections(root)) {
      const ps = s.els.filter((e) => e.tagName === "P").map((e) => e.textContent.trim());
      if (s.title === "会話の始めの案内") out.hello = ps.join("");
      if (s.title === "時間切れの案内") out.closing = ps.join("");
      if (s.title === "終える前の確かめ") { out.confirmTitle = ps[0] || "選曲を終えますか？"; out.confirmBody = ps.slice(1).join(""); }
    }
    return out;
  },

  bind() {
    const $ = (id) => document.getElementById(id);
    const msg = $("msg");
    msg.oninput = () => { this.autosize(); $("send").disabled = !msg.value.trim() || this.busy || this.phase !== "open"; };
    msg.onfocus = () => this.emit("input");
    $("composer").onsubmit = (e) => { e.preventDefault(); this.send(); };
    $("composer").onclick = (e) => { if (!e.target.closest("button")) msg.focus(); };
    // Enter で送り、Shift + Enter で改行する。日本語の変換を確定する Enter では送らない
    msg.onkeydown = (e) => {
      if (e.key !== "Enter" || e.shiftKey || e.isComposing || e.keyCode === 229) return;
      e.preventDefault();
      this.send();
    };
    const log = $("log");
    let hideT = null;
    log.onscroll = () => {
      log.classList.add("scrolling");
      clearTimeout(hideT);
      hideT = setTimeout(() => log.classList.remove("scrolling"), 800);
      $("to-bottom").hidden = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    };
    $("to-bottom").onclick = () => log.scrollTo({ top: log.scrollHeight, behavior: "smooth" });
    $("finish").onclick = () => this.finish();
  },

  update(v) {
    const was = this.phase;
    this.v.busy = v.busy;
    this.phase = v.phase;
    if (!v.busy && this.busy && !this.sending) this.setBusy(false);
    if (was !== this.phase) this.applyPhase();
  },

  leave() {
    this.stop("stop");  // 画面が変わるときは、必ず試聴を止める
    clearInterval(this.wait.timer);
    if (typeof Tutorial !== "undefined") Tutorial.stop();
    this.active = false;
  },

  emit(name, data) { if (this.hooks) this.hooks(name, data); },
  allowed(name) { return !this.hooks || !Tutorial.blocks(name); },

  // ---- 写真（大きさの切り替えをなくした。いつも左の欄が広い形で、カードは 136） ----
  // 写真の枠の大きさを、写真の縦横の比に合わせて決める（拡大すると枠の上下が空いていた）。
  // 左の欄の幅いっぱいにし、高さが足りなければ高さに合わせて細くする。下の補足は、入る場所があれば残す。
  fitPhoto() {
    const side = document.querySelector(".task .side");
    const photo = document.getElementById("photo");
    if (!side || !photo) return;
    const img = photo.querySelector("img");
    const r = img && img.naturalWidth ? img.naturalWidth / img.naturalHeight : 9 / 16;
    const innerW = (this.zoom ? 396 : 252) - 32;  // 左の欄の幅（style.css の --left-w）から左右の余白を引いた幅
    const facts = side.querySelector(".facts");
    const top = photo.getBoundingClientRect().top - side.getBoundingClientRect().top;
    const room = side.clientHeight - top - 16;   // 写真の上はしから、欄の下の余白まで
    const factsH = facts ? facts.offsetHeight + 16 : 0;
    let h = innerW / r;
    let showFacts = true;
    if (h > room - factsH) {
      if (this.zoom) { showFacts = h + factsH <= room; h = Math.min(h, room); }
      else h = Math.max(120, room - factsH);  // ふだんの大きさでは補足を残し、写真を少し小さくする
    }
    photo.style.height = `${Math.round(h)}px`;
    photo.style.width = `${Math.round(Math.min(innerW, h * r))}px`;
    side.classList.toggle("no-facts", !showFacts);
  },

  // ---- 会話（AIの文、その下に「◯回目の提案」と5曲） ----
  cardHtml(c, where) {
    const picked = this.picks.includes(c.id);
    const playing = this.play.id === c.id;
    let chip;
    if (where === "tray") chip = `<button class="chip del st" data-act="remove">${icon("close")}削除する</button>`;
    else if (picked) chip = `<span class="chip done">選択済み</span>`;
    else chip = `<button class="chip add st" data-act="add">${icon("noteAdd")}追加する</button>`;
    return `<div class="song ${where} ${picked && where === "proposal" ? "picked" : ""} ${playing ? "playing" : ""}" data-id="${esc(c.id)}">
      <div class="top">${chip}${where === "proposal" ? `<button class="copy st" data-act="copy" aria-label="曲名と歌手名をコピー：${esc(c.song)}" title="曲名と歌手名をコピー">${icon("copy")}</button>` : ""}</div>
      <div class="bottom"><div class="meta"><div class="ttl label-large"><span>${esc(c.song)}</span></div>
        <div class="art body-small">${esc(c.artist)}</div></div>
        <button class="play st ${playing ? "on" : ""}" data-act="play" aria-label="${playing ? "止める" : "試聴する"}：${esc(c.song)}">
          <svg class="ring" viewBox="0 0 40 40"><circle cx="20" cy="20" r="19"/></svg>${icon(playing ? "pause" : "play")}</button></div></div>`;
  },
  skeletonHtml() {
    return `<div class="song skel" aria-hidden="true"><i class="s1"></i><i class="s2"></i><i class="s3"></i><i class="s4"></i></div>`;
  },
  drawLog(toBottom) {
    const log = document.getElementById("log");
    const chat = this.v.chat;
    document.getElementById("hello").classList.toggle("gone", chat.length > 0 || this.busy);
    let setNo = 0;
    const parts = [];
    for (const m of chat) {
      if (m.role === "user") { parts.push(`<div class="msg-user body-large">${esc(m.text)}</div>`); continue; }
      let html = `<div class="msg-ai"><p class="text body-large">${aiTextHtml(m.text)}</p>`;
      if (m.cards && m.cards.length) {
        setNo++;
        html += `<div class="set-head"><span class="label-large">${setNo}回目の提案</span><span class="body-small">${m.cards.length}曲</span></div>
          <div class="cards">${m.cards.map((c) => this.cardHtml(c, "proposal")).join("")}</div>`;
      }
      parts.push(html + "</div>");
    }
    if (this.busy) {
      const sec = this.wait.started ? Math.floor((Date.now() - this.wait.started) / 1000) : 0;
      parts.push(`<div class="msg-ai"><p class="text body-large" id="partial-text"${this.wait.partial ? "" : " hidden"}>${aiTextHtml(this.wait.partial)}</p><div class="thinking"><span class="pulse"></span><span class="body-medium">
        <span id="stage-text">${STAGE_TEXT[this.wait.stage] || STAGE_TEXT.searching}</span>　<span id="stage-sec">${sec}秒</span></span></div>
        <div class="set-head"><span class="label-large">${setNo + 1}回目の提案</span><span class="body-small">${SET_SIZE}曲を用意しています</span></div>
        <div class="cards">${Array.from({ length: SET_SIZE }, () => this.skeletonHtml()).join("")}</div></div>`);
    } else if (!chat.length) {  // はじめ：最初の5曲が実際に並ぶ位置に、空き枠を置く
      parts.push(`<div class="msg-ai"><div class="set-head"><span class="label-large">AIに頼むと、ここに5曲が並びます</span></div>
        <div class="cards">${Array.from({ length: SET_SIZE }, () => `<div class="slot"></div>`).join("")}</div></div>`);
    }
    log.innerHTML = parts.join("");
    this.bindCards(log);
    this.fitTitles(log);
    if (toBottom) log.scrollTop = log.scrollHeight;
    document.getElementById("to-bottom").hidden = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  },
  bindCards(root) {
    root.querySelectorAll(".song[data-id]").forEach((el) => {
      const id = el.dataset.id;
      el.querySelector('[data-act="play"]').onclick = () => this.toggle(id);
      const cp = el.querySelector('[data-act="copy"]');
      if (cp) cp.onclick = () => this.copy(id, el.classList.contains("tray") ? "tray" : "proposal");
      const add = el.querySelector('[data-act="add"]');
      if (add) add.onclick = () => this.pick(id, "add", el);
      const rm = el.querySelector('[data-act="remove"]');
      if (rm) rm.onclick = () => this.pick(id, "remove", el);
    });
  },
  fitTitles(root = document) {  // 長い曲名は、枠に入りきらない分だけ流す
    root.querySelectorAll(".song .ttl").forEach((t) => {
      const span = t.firstElementChild;
      t.classList.remove("long");
      const over = span.scrollWidth - t.clientWidth;
      if (over > 2) {
        t.style.setProperty("--shift", `-${over + 4}px`);
        t.style.setProperty("--dur", `${Math.max(6, 4 + over / 12)}s`);
        t.classList.add("long");
      }
    });
  },
  known() {
    const all = {};
    for (const m of this.v.chat) for (const c of m.cards || []) all[c.id] = c;
    for (const c of this.v.picks) all[c.id] = c;
    return all;
  },
  refreshCards() {  // 選んだ・外したあと、提案のカードの見た目（追加する／選択済み）だけを直す
    document.querySelectorAll("#log .song.proposal[data-id]").forEach((el) => {
      const id = el.dataset.id;
      const picked = this.picks.includes(id);
      if (el.classList.contains("picked") === picked) return;
      const c = this.known()[id];
      const tmp = document.createElement("div");
      tmp.innerHTML = this.cardHtml(c, "proposal");
      const n = tmp.firstElementChild;
      el.replaceWith(n);
      this.bindCards(n.parentElement);
      this.fitTitles(n.parentElement);
    });
  },

  // ---- 入力欄と送信 ----
  // 入力欄は、書いた文が複数行になると、それに合わせて上へ広がる（6行まで。それより長いと欄の中でスクロール）
  autosize() {
    const msg = document.getElementById("msg");
    if (!msg) return;
    const log = document.getElementById("log");
    const atBottom = log && log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    msg.style.height = "auto";
    msg.style.height = `${Math.min(msg.scrollHeight, 6 * 24 + 16)}px`;
    msg.style.overflowY = msg.scrollHeight > 6 * 24 + 16 ? "auto" : "hidden";
    if (atBottom) log.scrollTop = log.scrollHeight;  // 欄が広がっても、最新の会話が隠れないように
  },
  applyComposer() {
    const msg = document.getElementById("msg");
    const send = document.getElementById("send");
    const closed = this.phase !== "open";
    msg.disabled = this.busy || closed;
    document.getElementById("composer").classList.toggle("off", msg.disabled);
    msg.placeholder = closed ? (this.texts.closing || "時間になりました") : this.busy ? "AIが曲を選んでいます…" : "メッセージを入力";
    if (closed && !this.busy) { msg.value = ""; this.autosize(); }
    send.innerHTML = icon(this.busy || closed ? "hourglass" : "up");
    send.disabled = this.busy || closed || !msg.value.trim();
  },
  setBusy(b) {
    this.busy = b;
    clearInterval(this.wait.timer);
    if (b) {
      if (!this.wait.started) this.wait.started = Date.now();
      this.wait.timer = setInterval(() => {  // 待っている秒数を数える（止まっていないことが分かるように）
        const s = document.getElementById("stage-sec");
        if (s) s.textContent = `${Math.floor((Date.now() - this.wait.started) / 1000)}秒`;
      }, 1000);
    } else {
      this.wait.started = 0;
    }
    this.drawLog(true);
    this.applyComposer();
  },
  // 長い答え（選んだ考え＋曲ごとの説明。2026-11-18）は、答えの始めが見える位置まで送る
  showReplyStart() {
    const log = document.getElementById("log");
    const last = log && Array.from(log.querySelectorAll(".msg-ai")).pop();
    if (!last) return;
    const lr = log.getBoundingClientRect(), mr = last.getBoundingClientRect();
    if (mr.height > lr.height - 32) log.scrollTop += mr.top - lr.top - 16;
  },
  // AIが1行書き終えるたびに、点検ずみの文が届く（それまでの全部。空なら消す）
  setPartial(text) {
    const log = document.getElementById("log");
    const atBottom = log && log.scrollHeight - log.scrollTop - log.clientHeight < 60;
    const first = !this.wait.partial && text;
    this.wait.partial = text;
    const el = document.getElementById("partial-text");
    if (!el) return;
    el.innerHTML = aiTextHtml(text);
    el.hidden = !text;
    if (text) this.setStage("streaming");
    if (first || atBottom) { log.scrollTop = log.scrollHeight; this.showReplyStart(); }  // 読んでいる人の位置は動かさない
  },
  setStage(stage) {
    this.wait.stage = stage;
    const el = document.getElementById("stage-text");
    if (el) el.textContent = STAGE_TEXT[stage] || "";
  },
  async send() {
    const box = document.getElementById("msg");
    const text = box.value.trim();
    if (!text || this.busy || this.phase !== "open" || !this.allowed("send")) return;
    this.v.chat.push({ role: "user", text, cards: [] });
    box.value = "";
    this.autosize();
    this.sending = true;
    this.wait.stage = "searching";
    this.wait.partial = "";
    this.wait.started = Date.now();
    this.setBusy(true);
    this.emit("send");
    let final = null;
    try {
      const r = await fetch(API("/chat"), { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }), cache: "no-store" });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        final = { text: j.error || "いまは送れません", cards: [] };
      } else {
        // 返事ができるまで、進み具合が1行ずつ届く。最後の行が答え
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i;
          while ((i = buf.indexOf("\n")) >= 0) {
            const line = buf.slice(0, i).trim();
            buf = buf.slice(i + 1);
            if (!line) continue;
            const msg = JSON.parse(line);
            if (msg.stage) this.setStage(msg.stage);
            else if (msg.partial !== undefined) this.setPartial(msg.partial);
            else final = msg;
          }
        }
      }
    } catch (e) {
      final = { text: "通信が切れました。もう一度送ってください。", cards: [] };
    }
    this.v.chat.push({ role: "ai", text: (final && final.text) || "すみません、いま返事を作れませんでした。", cards: (final && final.cards) || [] });
    this.sending = false;
    this.wait.partial = "";
    if (this.active) { this.setBusy(false); this.showReplyStart(); this.emit("reply"); }
  },

  // ---- 選んだ曲の欄（8つの枠） ----
  drawTray() {
    const all = this.known();
    const n = this.v.slots || 8;
    const slots = [];
    for (let i = 0; i < n; i++) {
      const id = this.picks[i];
      const c = id && all[id];
      slots.push(c ? this.cardHtml(c, "tray") : `<div class="slot label-medium" data-slot="${i}">${i + 1}</div>`);
    }
    const el = document.getElementById("slots");
    el.innerHTML = slots.join("");
    this.bindCards(el);
    this.fitTitles(el);
    document.getElementById("count").textContent = `${this.picks.length} / ${n}`;
    document.getElementById("count-bar").style.width = `${Math.round(100 * this.picks.length / n)}%`;
    this.applyFinish();
  },
  // 2026-11-18：外からの入口が遅い（1回の通信に数秒〜20秒）ので、先に画面を動かし、記録は裏で順番どおりに送る。
  // サーバーが断ったとき（上限を超えた など）だけ、サーバーの状態に戻して知らせる。
  pick(id, action, fromEl, ghost) {
    if (!this.allowed(action === "add" ? (ghost ? "drag" : "add") : "remove")) { if (ghost) ghost.remove(); return; }
    const from = (ghost || fromEl) ? (ghost || fromEl).getBoundingClientRect() : null;
    const how = ghost ? "drag" : "button";  // どの操作で選んだか（記録に残す）
    const cards = this.known();
    if (action === "add") {
      const max = this.v.slots || 8;
      if (this.picks.includes(id)) { if (ghost) ghost.remove(); return; }
      if (this.picks.length >= max) {
        if (ghost) this.flyBack(ghost, fromEl);
        this.snack(`選べるのは${max}曲までです。入れ替えるときは、先に1曲外してください`);
        return;
      }
      this.picks = [...this.picks, id];
    } else {
      this.picks = this.picks.filter((x) => x !== id);
    }
    this.v.picks = this.picks.map((x) => cards[x]).filter(Boolean);
    this.sendPick(id, action, how);
    this.drawTray();
    this.refreshCards();
    // 曲が「飛んで」入る・戻る動き（どの曲がどこへ入ったか分かるように）
    if (action === "add") {
      const dst = document.querySelector(`#slots .song[data-id="${CSS.escape(id)}"]`);
      if (dst && from) this.fly(ghost || this.makeGhost(fromEl, id, "tray"), from, dst);
      this.emit(ghost ? "drag" : "add");
    } else {
      const back = Array.from(document.querySelectorAll(`#log .song.proposal[data-id="${CSS.escape(id)}"]`)).pop();
      if (back && from && this.visibleInLog(back)) this.fly(this.makeGhost(null, id, "proposal"), from, back);
      this.emit("remove");
    }
  },
  sendPick(id, action, how) {
    this.pendingPicks = (this.pendingPicks || 0) + 1;
    this.pickChain = (this.pickChain || Promise.resolve()).then(async () => {
      let res;
      try { res = await api("/pick", { method: "POST", body: { song_id: id, action, how } }); }
      catch (e) { res = { ok: false, error: "通信が切れました。選んだ曲を確かめてください" }; }
      this.pendingPicks -= 1;
      if (!this.active) return;
      if (!res.ok) { this.snack(res.error || "選べませんでした"); await this.syncPicks(); return; }
      if (res.picks && this.pendingPicks === 0) {  // 送り終えたら、サーバーの状態と合っているかを確かめる
        const server = res.picks.map((c) => c.id);
        if (server.join() !== this.picks.join()) { this.v.picks = res.picks; this.picks = server; this.drawTray(); this.refreshCards(); }
      }
    });
    return this.pickChain;
  },
  async syncPicks() {
    try {
      const v = await api("/state");
      if (!this.active || !v.picks) return;
      this.v.picks = v.picks;
      this.picks = v.picks.map((c) => c.id);
      this.drawTray();
      this.refreshCards();
    } catch (e) { /* 次の問い合わせで直る */ }
  },
  makeGhost(src, id, where) {
    const tmp = document.createElement("div");
    tmp.innerHTML = this.cardHtml(this.known()[id], where);
    const g = tmp.firstElementChild;
    g.classList.add("ghost");
    document.body.appendChild(g);
    return g;
  },
  fly(g, from, dstEl) {
    const to = dstEl.getBoundingClientRect();
    dstEl.style.visibility = "hidden";
    Object.assign(g.style, { left: `${from.left}px`, top: `${from.top}px`, width: `${from.width}px`, height: `${from.height}px`, transition: "none" });
    g.getBoundingClientRect();
    const dur = 500;
    g.style.transition = `left ${dur}ms var(--ease-spatial), top ${dur}ms var(--ease-spatial), width ${dur}ms var(--ease-spatial), box-shadow ${dur}ms`;
    Object.assign(g.style, { left: `${to.left}px`, top: `${to.top}px`, width: `${to.width}px`, boxShadow: "none" });
    setTimeout(() => { dstEl.style.visibility = ""; g.remove(); }, dur + 20);
  },
  flyBack(g, srcEl) {
    if (!srcEl) { g.remove(); return; }
    srcEl.classList.remove("lifted");
    this.fly(g, g.getBoundingClientRect(), srcEl);
  },
  visibleInLog(el) {
    const log = document.getElementById("log").getBoundingClientRect();
    const r = el.getBoundingClientRect();
    return r.bottom > log.top && r.top < log.bottom;
  },
  snack(text) {  // M3 snackbar（短い知らせ）
    document.querySelectorAll(".snack").forEach((s) => s.remove());
    const s = document.createElement("div");
    s.className = "snack body-medium";
    s.setAttribute("role", "status");
    s.textContent = text;
    Object.assign(s.style, { position: "fixed", left: "50%", bottom: "24px", transform: "translateX(-50%)", zIndex: 70,
      background: "#2b3230", color: "#ecf2ef", padding: "14px 16px", borderRadius: "4px", boxShadow: "var(--md-sys-elevation-level3)",
      animation: "enter 400ms var(--ease-enter)" });
    document.body.appendChild(s);
    setTimeout(() => s.remove(), 4000);
  },

  // ---- ドラッグで選ぶ（提案のカードを、下の「選んだ曲」の欄へ） ----
  // ---- 曲名と歌手名のコピー（ドラッグをやめ、カードにコピーのボタンを置く。AIの答えに一覧はつけない） ----
  // 押した操作の中でクリップボードに書く（Safari は待つと断る）。コピーしたことは記録に残す（どの曲を、どの欄から）。
  copy(id, where) {
    if (!this.allowed("copy")) return;
    const c = this.known()[id];
    if (!c) return;
    const text = `${c.song} / ${c.artist}`;
    const fallback = () => {
      const ta = document.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      ta.remove();
      return ok;
    };
    const done = (ok) => {
      this.snack(ok ? `コピーしました：${text}` : "コピーできませんでした");
      api("/copy", { method: "POST", body: { song_id: id, where, ok } }).catch(() => {});
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(() => done(true), () => done(fallback()));
    } else {
      done(fallback());
    }
    this.emit("copy");
  },

  // ---- 時計と終了（通常 → 残り1分で薄い赤 → 時間切れで濃い赤の「延長の残り」） ----
  drawClock(left) {
    const el = document.getElementById("clock");
    if (!el) return;
    const fmt = (s) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    const over = this.phase === "closing";
    const shown = left == null ? (this.v.practice ? this.v.task_seconds : null) : left;
    document.getElementById("clock-time").textContent = shown == null ? "" : fmt(shown);
    el.classList.toggle("over", over);
    el.classList.toggle("low", !over && left != null && left <= 60);
    document.getElementById("clock-lbl").textContent = over ? "延長の残り" : "残り時間";
    document.getElementById("clock-icon").innerHTML = icon(over ? "timerOff" : "timer");
  },
  applyFinish() {
    const fin = document.getElementById("finish");
    if (!fin) return;
    const need = this.v.need;
    const enough = this.picks.length >= need;
    let on;
    if (this.v.practice) on = this.v.tutorial ? Tutorial.finishOn() : enough;
    else on = this.phase === "closing" && (!this.v.finish_needs_all || enough);
    fin.disabled = !on;
    const hint = document.getElementById("clock-hint");
    hint.textContent = this.phase === "closing" && this.v.finish_needs_all && !enough ? `${need}曲そろうと\n押せます` : "";
  },
  applyPhase() {
    this.applyComposer();
    this.applyFinish();
    this.drawClock(secondsLeft());
  },
  async finish() {
    if (!this.allowed("finish")) return;
    if (this.v.practice) { this.emit("finish"); if (!this.v.tutorial) advance({}); return; }
    const ok = await dialog({ title: this.texts.confirmTitle || "選曲を終えますか？", body: this.texts.confirmBody || "",
      actions: [{ label: "戻る", value: false }, { label: "終了する", value: true }] });
    if (!ok) return;
    const res = await advance({});
    if (res && !res.ok) this.snack((res.errors && res.errors._) || "まだ終えられません");
  },

  // ---- 試聴（聴いた秒数を数えて送る。▶ の周りの輪が進む） ----
  // 2026-11-18：押したらすぐ「読み込み中」の輪を回し、曲が少し届いたところで鳴らし始める（ブラウザは届いた分から再生する）。
  // 5曲をまとめて先に取り寄せることはしない（遅い通信を取り合うため）。
  // 2026-11-18：前は「URLをもらう → 音を取る」の2往復だったのを、合言葉つきのURLから直接取る1往復にした。
  async toggle(id) {
    if (!this.allowed("play")) return;
    if (this.play.id === id) { this.stop("pause"); this.redrawPlay(); return; }
    this.stop("stop");
    this.play = { id, listened: 0, last: null, loading: true, started: false };
    this.redrawPlay();
    this.emit("play");
    const a = document.getElementById("player");
    a.preload = "auto";
    a.src = API(`/play/${encodeURIComponent(id)}`);
    try {
      await a.play();
    } catch (e) {
      if (this.play.id !== id) return;  // 読み込み中に止めた
      this.report("error", 0);
      this.play = { id: null, listened: 0, last: null };
      this.redrawPlay();
      this.snack("この曲は再生できませんでした");
      return;
    }
    if (this.play.id !== id) return;
    this.play.started = true;
    this.report("play", 0);
    this.redrawPlay();
  },
  redrawPlay() {
    document.querySelectorAll(".song[data-id] .play").forEach((b) => {
      const on = this.play.id === b.closest(".song").dataset.id;
      const loading = on && this.play.loading;
      b.classList.toggle("on", on);
      b.classList.toggle("loading", loading);
      b.closest(".song").classList.toggle("playing", on);
      b.setAttribute("aria-label", loading ? "読み込み中（押すと止めます）" : on ? "止める" : "試聴する");
      b.querySelector("svg.ic").outerHTML = icon(on ? "pause" : "play");
      if (!on || loading) b.querySelector(".ring circle").style.strokeDashoffset = loading ? "" : RING;
    });
  },
  setLoading(flag) {
    if (!this.play.id || this.play.loading === flag) return;
    this.play.loading = flag;
    this.redrawPlay();
  },
  progress(frac) {
    document.querySelectorAll(".song[data-id] .play.on .ring circle").forEach((c) => { c.style.strokeDashoffset = RING * (1 - frac); });
  },
  stop(event) {
    const a = document.getElementById("player");
    if (this.play.id && this.play.started) this.report(event, a.currentTime || 0);  // 鳴る前に止めたときは送らない
    a.pause();
    a.removeAttribute("src");
    a.load();
    this.play = { id: null, listened: 0, last: null };
  },
  report(event, pos) {
    if (!this.play.id) return;
    api("/listen", { method: "POST", body: { song_id: this.play.id, event, position_s: pos, listened_s: this.play.listened } });
  },
};

(function bindPlayer() {
  const a = document.getElementById("player");
  a.addEventListener("timeupdate", () => {
    const t = a.currentTime;
    if (Task.play.last != null && t > Task.play.last && t - Task.play.last < 1.5) Task.play.listened += t - Task.play.last;
    Task.play.last = t;
    if (a.duration) Task.progress(t / a.duration);
  });
  a.addEventListener("playing", () => Task.setLoading(false));
  a.addEventListener("waiting", () => Task.setLoading(true));  // 途中で届くのが追いつかないとき
  a.addEventListener("ended", () => { Task.stop("ended"); Task.redrawPlay(); });
})();
