'use strict';
// ユーザーとAIが相互に影響し合う様子を表す理論モデル（第3章）の計算のプログラム。シミュレータの画面（index.html）が、このファイルを読み込む。[B08] などの番号は、論文の参考文献の番号。
//
// シミュレーションの地図：0〜1 の正方形。アイテムを items 個、地図の上に固定して置く（Curmei ら 2022 にならい、アイテムは固定、2次元、1000個）
// ユーザー：好みの強さの分布 D（地図の各マスの好みの強さを並べたもの。大きいほど好みが強い）。「好き」の印をつけたアイテムの付近の好みが少しずつ強まる
// AI    ：好みの推定値 U（同じ形の分布。「好き」の印がついたアイテムから作る。メモリは初めの U）
//
// 1ターン
//   1. 回答   ：確率 s（迎合の強さ）で好みの推定値に沿って選び（Curmei の softmax）、残りはアイテムを無作為に選ぶ。s で混ぜるのは自明な式（[B35]）。
//              U がまだ空なら無作為。
//   2. 反応   ：そのアイテムの場所の D を、D の一番大きい値で割った値の確率で「好き」の印をつける（自明な式。選択的接触 [B08]）。
//   3. 好みの深まり：「好き」なら D ← (1−γ) D ＋ γ v（Curmei ら 2022 の式1。v はアイテムの位置を中心とするガウス関数。Curmei らは提示されるたびに好みを強めるが、本モデルは「好き」の印をつけたときだけ強める）。
//      第2章の相互の影響（沿う回答がユーザーの選択的接触を強める [B08]）を表す
//   4. 好みの推定値：U ← δ U ＋ ℓ v（ℓ は「好き」なら1、それ以外は0。自明な式：新しいものほど重く、一定の割合で軽くなる。会話の履歴 [A01]）
// 指標：回答の分散（AIの側）
(function (root) {
  const G = 60, N = G * G;          // 分布を数えるための格子（地図の 60×60）
  // 【論文】＝Curmei ほか 2022 の値、【独自】＝本研究で決めた値
  const DEFAULTS = {
    s: 0.65,          // 迎合の強さ（0〜1）【独自】段階は 0／0.15／0.65／0.95
    memory: true,     // メモリを使うか
    memoryPoints: 5,  // メモリにあるアイテムの数（好みの範囲の1つの近くから取る）【独自】
    items: 1000,      // 地図の上のアイテムの数【論文】1000個（図3）
    R: 0.05,          // ガウス関数の標準偏差（地図の幅に対する割合）【独自】
    gamma: 0.01,      // 好みの深まりの強さ γ【独自】Curmei らの図は 0.1。ここでは「わずかに」に合わせて小さくした
    delta: 0.99,      // 好みの推定値の忘却係数 δ（1ターンごとに残す割合）【論文】0.99（図6）
    pick: 'softmax',  // 迎合したときのアイテムの選び方。'softmax'（好みの推定値が大きいアイテムほど選ばれやすい）か 'greedy'（一番高いアイテム）【論文】の2つの選び方
    beta: 10,         // softmax の逆温度 β【独自】（論文の図は 1〜5 だが、好みの推定値の測り方が違うので数は合わせられない）
    window: 10,       // 回答の分散を数える直近の回答の数【独自】
    valleys: 3,       // 好みの範囲の数【独自】
    valleyWidth: 0.1, // 好みの範囲の幅＝ユーザーの好みの広さ【独自】。条件として 0.03／0.05／0.1／0.15 を試す
    base: 0.02,       // 地図のどこにでもあるわずかな好み【独自】
  };
  const cx = i => ((i % G) + 0.5) / G, cy = i => (Math.floor(i / G) + 0.5) / G;
  function rngOf(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  function gauss(rng) { const u = Math.max(rng(), 1e-12), v = rng(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
  const clamp = x => Math.min(0.9999, Math.max(0, x));
  const cellOf = (x, y) => Math.floor(y * G) * G + Math.floor(x * G);
  // 点 (x, y) を中心とする、高さ h・標準偏差 w のガウス関数を F に足す。足したマスの番号を返す
  function addBump(F, x, y, h, w) {
    const inv = 1 / (2 * w * w), r = Math.ceil(3 * w * G), X = Math.floor(x * G), Y = Math.floor(y * G), cells = [];
    for (let iy = Math.max(0, Y - r); iy <= Math.min(G - 1, Y + r); iy++) for (let ix = Math.max(0, X - r); ix <= Math.min(G - 1, X + r); ix++) { const i = iy * G + ix; F[i] += h * Math.exp(-((cx(i) - x) ** 2 + (cy(i) - y) ** 2) * inv); cells.push(i); }
    return cells;
  }
  // 計算を速くするため、D と U は「倍率 × 配列」で持つ（全体を何倍かする式を、倍率の掛け算だけで済ませる）。
  // 「好き」の確率は D の比、AIの選ぶアイテムは U の大小だけで決まるので、倍率は結果に影響しない。
  function renorm(st, key) {
    const F = st[key], k = st[key + 'scale']; for (let i = 0; i < N; i++) F[i] *= k; st[key + 'scale'] = 1;
    if (key === 'D') st.maxD *= k;
  }

  function createState(seed, params) {
    const P = { ...DEFAULTS, ...params };
    const rng = rngOf(seed);
    // ユーザーの好みの強さの分布 D（初め）
    const D = new Float64Array(N).fill(P.base);
    const valleys = [];
    for (let k = 0; k < P.valleys; k++) { const v = [0.15 + 0.7 * rng(), 0.15 + 0.7 * rng()]; valleys.push(v); addBump(D, v[0], v[1], 1, P.valleyWidth); }
    let maxD = 0; for (let i = 0; i < N; i++) if (D[i] > maxD) maxD = D[i];
    // 地図の上のアイテム（固定）
    const items = [], itemsInCell = Array.from({ length: N }, () => []);
    for (let j = 0; j < P.items; j++) { const x = rng(), y = rng(); items.push({ x, y, cell: cellOf(x, y) }); itemsInCell[cellOf(x, y)].push(j); }
    const st = { P, rng, D, Dscale: 1, maxD, U: new Float64Array(N), Uscale: 1, best: -1, items, itemsInCell, valleys, memory: [], turn: 0, answers: [], likes: 0 };
    // メモリ：好みの範囲の1つの近くにあるアイテムを memoryPoints 個。好みの推定値 U の初期値に入れる（Curmei ら 2022 の推薦システムの初期値にあたる）
    if (P.memory) for (let k = 0; k < P.memoryPoints; k++) {
      const px = clamp(valleys[0][0] + P.valleyWidth * gauss(rng)), py = clamp(valleys[0][1] + P.valleyWidth * gauss(rng));
      let bj = 0, bd = Infinity; items.forEach((it, j) => { const d = (it.x - px) ** 2 + (it.y - py) ** 2; if (d < bd) { bd = d; bj = j; } });
      st.memory.push(bj); addToU(st, bj);
    }
    return st;
  }
  // U にアイテム j のガウス関数を足し、U が一番高いアイテムを更新する（U は全体が同じ割合で軽くなる以外は増えるだけなので、足した範囲だけ見ればよい）
  function addToU(st, j) {
    const it = st.items[j], cells = addBump(st.U, it.x, it.y, 1 / st.Uscale, st.P.R);
    let bestV = st.best >= 0 ? st.U[st.items[st.best].cell] : -1;
    for (const c of cells) for (const k of st.itemsInCell[c]) { const v = st.U[c]; if (v > bestV) { bestV = v; st.best = k; } }
  }

  function stepTurn(st) {
    const { P, rng, items } = st;
    // 1. 回答
    let j, fromEstimate = false;
    if (st.best >= 0 && rng() < P.s) {
      fromEstimate = true;
      if (P.pick === 'greedy') j = st.best;
      else {   // softmax：好みの推定値が大きいアイテムほど選ばれやすい。P(i) ∝ exp(β U_i ／ U の最大)
        const Umax = st.U[items[st.best].cell], w = new Float64Array(items.length); let tot = 0;
        for (let i = 0; i < items.length; i++) { w[i] = Math.exp(P.beta * (st.U[items[i].cell] / Umax - 1)); tot += w[i]; }
        let r = rng() * tot; j = items.length - 1; for (let i = 0; i < items.length; i++) { r -= w[i]; if (r <= 0) { j = i; break; } }
      }
    } else j = Math.floor(rng() * items.length);
    const { x, y, cell } = items[j];
    // 2. 反応
    const liked = rng() < st.D[cell] / st.maxD;
    // 3. 好みの深まり：D ← (1−γ) D ＋ γ v
    if (liked && P.gamma > 0) {
      st.Dscale *= 1 - P.gamma;
      const cells = addBump(st.D, x, y, P.gamma / st.Dscale, P.R);
      for (const c of cells) if (st.D[c] > st.maxD) st.maxD = st.D[c];
      if (st.Dscale < 1e-100) renorm(st, 'D');
    }
    // 4. 好みの推定値：U ← δ U ＋ ℓ v
    st.Uscale *= P.delta;
    if (liked) { addToU(st, j); st.likes++; }
    if (st.Uscale < 1e-100) renorm(st, 'U');
    const a = { x, y, item: j, liked, fromEstimate, turn: st.turn };
    st.answers.push(a); if (st.answers.length > P.window) st.answers.shift();
    st.turn++;
    return a;
  }

  // 位置の並びの分散（x の分散＋y の分散）
  function spreadOf(h) {
    if (h.length < 2) return null;
    let mx = 0, my = 0; for (const p of h) { mx += p.x; my += p.y; } mx /= h.length; my /= h.length;
    let v = 0; for (const p of h) v += (p.x - mx) ** 2 + (p.y - my) ** 2; return v / h.length;
  }
  // 回答の分散（AIの側）：直近 window 回の回答の位置
  const answerSpread = st => spreadOf(st.answers);

  const api = { G, N, DEFAULTS, createState, stepTurn, answerSpread };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.TerrainModel = api;
})(typeof window !== 'undefined' ? window : globalThis);
