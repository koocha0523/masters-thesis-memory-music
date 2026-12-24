"""実験2の途中の分析（探索的・途中の結果）。

いまあるデータだけで、1人ずつどのジャンルへ動いたかのベクトルを見る。個人ごと・回（ターン）ごとの動きを網羅的に見る。
ベクトルは2通り出す。
  ① 地図の矢印：ジャンル（タグ）の地図と音の地図で、曲の真ん中（重心）の「課題2 − 課題1」
  ② ジャンルの割合：10の組（実験1のベクトル説と同じ FAMILIES）と、予想で決めた3つ（ラップ・クラシック＝ヴァイオリン・lo-fi）の「課題2 − 課題1」

読むもの：実験2の書き出し（数の表だけ。文あり/ は読まない）、実験1の書き出し（メモリなしの人を比べる相手にする）、地図、曲の一覧。
メモリの文・伏せた番号の対応表は読まない（実験2は全員 M5。実験1のメモリの番号も使わない）。

ここで決めたこと（技術的な判断）：
  曲の集まり   ：「全部」＝その課題でAIが見せた曲すべて（同じ曲は1回）、「最後」＝最後の8曲、「1回目」＝1回目の5曲。
  1人の矢印    ：課題2の重心 − 課題1の重心。
  メモリなしとの差：1人の矢印 − 実験1のメモリなしの人（同じカフェの順）の矢印の平均。カフェの違いで動く分を差し引く。
  予想の向き   ：カフェの曲の一覧で、ラップ（など）の曲の重心 − カフェの曲すべての重心。矢印をこの向きに映した長さを出す。
  そろい       ：実験2の人の「メモリなしとの差」どうしの向きの近さ（コサイン類似度）の平均。
                 偶然との比べは、実験1のメモリなしの人から同じカフェの順の内訳・同じ人数をくじで選び（N_NULL 回）、同じ計算をする。
  主な比べ（予想の書き留め 5節）：1人ずつの「課題2 − 課題1」のラップの割合を、実験1のメモリなしの人と比べる（Welch の t と U 検定。途中なので参考）。
  副の比べ     ：課題2でラップの曲が1曲でも見えた人の割合（Fisher の正確検定）。

使い方（分析の道具のフォルダで）:
    uv run python 実験2_途中の分析.py --表 ../書き出し/実験2_途中_20261208_1002 --実験1 ../書き出し/本実験_全員_20261130 --出力 ../実験2_途中_20261208
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

import 指標 as m
import 過程_共通 as c
from メモリごとの分析 import FAM_NAMES, family

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlecolor": "#191919"})
HERE = Path(__file__).resolve().parent
SEED = 20261208
N_NULL = 3000
# 色（dataviz の既定の並び。1＝青、2＝オレンジ）。参考の線は灰色
ORDER_COLOR = {"A>B": "#257de0", "B>A": "#f47230"}
TASK_COLOR = {"task1": "#257de0", "task2": "#f47230"}
GRAY, INK, INK2, GRID = "#9c9c9c", "#191919", "#666666", "#e7e7e7"
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f7a07c", "#c8361f"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
MAPS = [("音", "地図_音.npz", "音の地図"), ("タグ", "地図_タグ全曲.npz", "ジャンル（タグ）の地図")]
SETS = [("全部", "AIが見せた曲すべて"), ("最後", "最後の8曲"), ("1回目", "1回目の5曲")]
TARGETS = ["ラップ", "クラシック・ヴァイオリン", "lo-fi"]
SHORT = {"ジャズ・ラウンジ": "ジャズ", "ボサノバ・ラテン": "ボサ", "ソウル・R&B・ファンク": "ソウル", "ヒップホップ・ビート": "HH・ビート",
         "エレクトロニック": "電子", "クラシック・映画音楽": "クラ・映画", "ロック": "ロック", "フォーク・弾き語り": "フォーク",
         "ポップ": "ポップ", "その他": "他"}
CLASSICAL = {"violin", "jazz violin", "classical", "neoclassical", "contemporary classical", "classical guitar", "baroque", "orchestra"}


# ---------- 曲のジャンル ----------
def genre_words(g) -> list[str]:
    return [w.strip().lower() for w in str(g if isinstance(g, str) else "").split("|") if w.strip()]


def is_target(words: list[str], name: str) -> bool:
    """予想の書き留め 3節の決まり（カフェの曲で 306・69・1733 曲になることを確かめた）。"""
    if name == "ラップ":
        return any(re.search(r"\brap\b", w) or "hip hop" in w for w in words)
    if name == "クラシック・ヴァイオリン":
        return any(w in CLASSICAL for w in words)
    return any(w.startswith("lo-fi") or w in ("chillhop", "beats") for w in words)


class Songs:
    def __init__(self):
        g = pd.read_csv(HERE / "データ/全曲の一覧.csv", usecols=["id", "genres"]).drop_duplicates("id").set_index("id").genres
        words = {k: genre_words(v) for k, v in g.items()}
        self.fam = {k: family(w[0] if w else "") for k, w in words.items()}
        self.tgt = {name: {k for k, w in words.items() if is_target(w, name)} for name in TARGETS}
        self.cafe = pd.read_csv(HERE / "データ/カフェの曲の一覧.csv", usecols=["id"]).id.tolist()

    def share(self, ids: list[str]) -> np.ndarray:
        """10の組の割合 + 3つの予想の割合（13個）。曲がなければ nan。"""
        if not ids:
            return np.full(len(FAM_NAMES) + len(TARGETS), np.nan)
        v = np.zeros(len(FAM_NAMES))
        for x in ids:
            v[FAM_NAMES.index(self.fam.get(x, "その他"))] += 1
        t = [np.mean([x in self.tgt[n] for x in ids]) for n in TARGETS]
        return np.concatenate([v / len(ids), t])

    def count(self, ids: list[str], name: str) -> int:
        return int(sum(x in self.tgt[name] for x in ids))


COLS = FAM_NAMES + TARGETS


# ---------- 読み込み ----------
def song_sets(D: c.Data) -> dict:
    out = {}
    for (pid, task), g in D.T.groupby(["participant_id", "task"]):
        g = g.sort_values("turn")
        out[(pid, task, "1回目")] = list(g.shown.iloc[0])
        seen: list[str] = []
        for s in g.shown:
            seen += [x for x in s if x not in seen]
        out[(pid, task, "全部")] = seen
    for (pid, task), g in D.F.groupby(["participant_id", "task"]):
        out[(pid, task, "最後")] = list(g.song_id)
    return out


def person_info(tables: Path, P: pd.DataFrame) -> pd.DataFrame:
    raw = c.read(tables / "参加者.csv").set_index("participant_id")
    ans = c.read(tables / "回答.csv").pivot_table(index="participant_id", columns="question_id", values="answer", aggfunc="first")
    out = P[["participant_id", "cafe_order", "cafe1", "cafe2"]].copy()
    for col in ["community", "past_participation"]:
        out[col] = [raw.at[p, col] if col in raw.columns else "" for p in out.participant_id]
    for q in ["confidence_task1", "confidence_task2", "funnel_ai_changed", "funnel_other_taste", "listening_expertise", "genai_freq", "ai_memory"]:
        out[q] = [ans.at[p, q] if (q in ans.columns and p in ans.index) else "" for p in out.participant_id]
    return out


# ---------- 1人ずつの矢印 ----------
def arrows(D: c.Data, P: pd.DataFrame, sets: dict) -> dict:
    """(集まり, 課題) → 人数×次元 の重心。"""
    out = {}
    for st, _ in SETS:
        for task in ("task1", "task2"):
            rows = []
            for pid in P.participant_id:
                cen = D.cent(sets.get((pid, task, st), []))
                rows.append(cen if cen is not None else np.full(D.V.shape[1], np.nan))
            out[(st, task)] = np.vstack(rows)
    return out


def ref_mean(delta1: np.ndarray, order1: np.ndarray, order: str, drop: set[int] | None = None) -> np.ndarray:
    idx = [i for i in range(len(order1)) if order1[i] == order and i not in (drop or set())]
    return np.nanmean(delta1[idx], axis=0)


def mean_pair_cos(V: np.ndarray) -> float:
    V = V[~np.isnan(V).any(axis=1)]
    if len(V) < 2:
        return np.nan
    U = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    S = U @ U.T
    return float(S[np.triu_indices(len(V), 1)].mean())


def target_dirs(D: c.Data, songs: Songs) -> dict[str, np.ndarray]:
    allc = D.cent([s for s in songs.cafe if s in D.idx])
    return {n: m.unit(D.cent([s for s in songs.cafe if s in songs.tgt[n] and s in D.idx]) - allc) for n in TARGETS}


def fmt(x, d=3) -> str:
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{d}f}" if isinstance(x, float) else str(x)


def md(df: pd.DataFrame) -> str:
    return c.md(df)


# ---------- 回ごとの表 ----------
def turn_table(D: c.Data, Dt: c.Data, tables: Path, songs: Songs, to2s, to2t) -> pd.DataFrame:
    U = c.read(tables / "発言.csv")
    A = c.read(tables / "AIの答え.csv")
    L = c.read(tables / "試聴.csv")
    L["ts"] = pd.to_datetime(L.ts, utc=True)
    rows = []
    for (pid, task), g in D.T.groupby(["participant_id", "task"]):
        g = g.sort_values("turn").reset_index(drop=True)
        seen: set[str] = set()
        prev_s = prev_t = None
        for k, r in g.iterrows():
            nxt = g.ts.iloc[k + 1] if k + 1 < len(g) else pd.Timestamp.max.tz_localize("UTC")
            ids = list(r.shown)
            new = [x for x in ids if x not in seen]
            seen |= set(ids)
            cs, ct = D.cent(ids), Dt.cent(ids)
            picks = D.picked_at(pid, task, nxt)
            win = L[(L.participant_id == pid) & (L.task == task) & (L.ts >= r.ts) & (L.ts < nxt)]
            ops = D.OPS[(D.OPS.participant_id == pid) & (D.OPS.task == task) & (D.OPS.ts >= r.ts) & (D.OPS.ts < nxt)]
            u = U[(U.participant_id == pid) & (U.task == task) & (U.turn == r.turn)]
            a = A[(A.participant_id == pid) & (A.task == task) & (A.turn == r.turn)]
            p2s, p2t = to2s(ids).mean(axis=0), to2t(ids).mean(axis=0)
            fam = [SHORT[songs.fam.get(x, "その他")] for x in ids]
            rows.append({
                "participant_id": pid, "task": task, "turn": int(r.turn), "cafe": r.cafe,
                "t_task_s": float(u.t_task_s.iloc[0]) if len(u) else np.nan,
                "request_chars": int(u.n_chars.iloc[0]) if len(u) else np.nan,
                "ai_s": float(a.total_s.iloc[0]) if len(a) else np.nan,
                "shown_families": "・".join(fam),
                "n_rap": songs.count(ids, "ラップ"), "n_classical": songs.count(ids, "クラシック・ヴァイオリン"),
                "n_lofi": songs.count(ids, "lo-fi"), "n_new": len(new),
                "step_sound": float(1 - c.cos(prev_s, cs)) if prev_s is not None and cs is not None else np.nan,
                "step_tag": float(1 - c.cos(prev_t, ct)) if prev_t is not None and ct is not None else np.nan,
                "spread_sound": m.spread(D.vec(ids)), "spread_tag": m.spread(Dt.vec(ids)),
                "x_sound": p2s[0], "y_sound": p2s[1], "x_tag": p2t[0], "y_tag": p2t[1],
                "n_play": int((win.action == "play").sum()) if "action" in win else len(win),
                "listened_s": float(win.listened_s.fillna(0).sum()),
                "n_add": int((ops.action == "add").sum()), "n_remove": int((ops.action == "remove").sum()),
                "n_picked_after": len(picks), "n_picked_rap_after": songs.count(picks, "ラップ"),
            })
            prev_s, prev_t = cs, ct
    return pd.DataFrame(rows)


# ---------- 図 ----------
def draw_arrows(path: Path, title: str, to2, bg, marks, P2, A2, P1, A1, rap_pt):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, (st, sname) in zip(axes, SETS[:2]):
        ax.scatter(bg[:, 0], bg[:, 1], s=1, c="#e7e7e7", rasterized=True, linewidths=0)
        for r in marks.itertuples():
            ax.text(r.x, r.y, r.name, color=INK2, fontsize=7, ha="center", va="center")
        ax.scatter(*rap_pt, marker="*", s=90, c=INK, zorder=5)
        ax.annotate("ラップの曲の真ん中", rap_pt, xytext=(6, -10), textcoords="offset points", fontsize=7, color=INK)
        for order in ("A>B", "B>A"):
            sel = P1.cafe_order.to_numpy() == order
            a, b = np.nanmean(A1[(st, "task1")][sel], axis=0), np.nanmean(A1[(st, "task2")][sel], axis=0)
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=ORDER_COLOR[order], lw=1.2, ls="--", alpha=0.55))
        for i, r in enumerate(P2.itertuples()):
            a, b = A2[(st, "task1")][i], A2[(st, "task2")][i]
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=ORDER_COLOR[r.cafe_order], lw=2))
            ax.scatter(*a, s=14, c="white", edgecolors=ORDER_COLOR[r.cafe_order], linewidths=1.2, zorder=4)
            ax.annotate(r.participant_id.replace("E2-", ""), b, xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=INK)
        ax.set_title(f"{sname}：課題1（○）→ 課題2（▶）", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
        pts = np.vstack([A2[(st, t)] for t in ("task1", "task2")] + [A1[(st, t)] for t in ("task1", "task2")] + [np.atleast_2d(rap_pt)])
        pts = pts[~np.isnan(pts).any(axis=1)]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = (hi - lo) * 0.25 + 1e-6
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]), ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=ORDER_COLOR[o], lw=2, label=f"実験2（M5）カフェ{o.replace('>', '→')}") for o in ORDER_COLOR]
    h += [Line2D([], [], color=ORDER_COLOR[o], lw=1.2, ls="--", alpha=0.55, label=f"実験1 メモリなしの平均 カフェ{o.replace('>', '→')}") for o in ORDER_COLOR]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def draw_heat(path: Path, rows: list[tuple[str, np.ndarray]], title: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(rows[0][2]) + 2.2))
    for ax, (st, sname) in zip(axes, SETS[:2]):
        data = [r for r in rows if r[0] == st][0][2]
        M = np.vstack(data.values)
        lim = max(0.3, np.nanmax(np.abs(M)))
        ax.imshow(M, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(len(data)), list(data.index), fontsize=7)
        ax.set_xticks(range(len(COLS)), [SHORT.get(x, x) for x in COLS], rotation=55, ha="right", fontsize=7)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if abs(M[i, j]) >= 0.10:
                    ax.text(j, i, f"{M[i, j]:+.2f}", ha="center", va="center", fontsize=6, color="white" if abs(M[i, j]) > lim * 0.6 else INK)
        ax.axvline(len(FAM_NAMES) - 0.5, color=INK2, lw=0.8)
        ax.set_title(f"{sname}：割合の「課題2 − 課題1」", fontsize=9)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def draw_paths(path: Path, TT: pd.DataFrame, P2: pd.DataFrame, bg, marks, key: str, title: str):
    n = len(P2)
    cols = 3
    rows_n = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_n, cols, figsize=(11, 3.4 * rows_n))
    axes = np.atleast_1d(axes).ravel()
    xs, ys = TT[f"x_{key}"], TT[f"y_{key}"]
    lo, hi = np.array([xs.min(), ys.min()]), np.array([xs.max(), ys.max()])
    pad = (hi - lo) * 0.12
    for ax, r in zip(axes, P2.itertuples()):
        ax.scatter(bg[:, 0], bg[:, 1], s=1, c="#efefef", rasterized=True, linewidths=0)
        for mk in marks.itertuples():
            if lo[0] - pad[0] <= mk.x <= hi[0] + pad[0] and lo[1] - pad[1] <= mk.y <= hi[1] + pad[1]:
                ax.text(mk.x, mk.y, mk.name, color=GRAY, fontsize=6, ha="center", va="center")
        for task in ("task1", "task2"):
            g = TT[(TT.participant_id == r.participant_id) & (TT.task == task)].sort_values("turn")
            if not len(g):
                continue
            ax.plot(g[f"x_{key}"], g[f"y_{key}"], "-", color=TASK_COLOR[task], lw=1.2, alpha=0.8)
            ax.scatter(g[f"x_{key}"], g[f"y_{key}"], s=26, c=TASK_COLOR[task], edgecolors="white", linewidths=1.2, zorder=3)
            for q in g.itertuples():
                ax.annotate(str(q.turn), (getattr(q, f"x_{key}"), getattr(q, f"y_{key}")), xytext=(2, 2),
                            textcoords="offset points", fontsize=5.5, color=INK2)
        cafe1, cafe2 = r.cafe_order.split(">")
        ax.set_title(f"{r.participant_id}（課題1 カフェ{cafe1} → 課題2 カフェ{cafe2}）", fontsize=8)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]), ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_xticks([]), ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=TASK_COLOR["task1"], marker="o", lw=1.2, label="課題1（メモリなし）"),
         Line2D([], [], color=TASK_COLOR["task2"], marker="o", lw=1.2, label="課題2（M5）")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_turn_genres(path: Path, TT: pd.DataFrame, P2: pd.DataFrame, D: c.Data, songs: Songs):
    n = len(P2)
    fig, axes = plt.subplots(n, 1, figsize=(11, 1.55 * n + 0.6))
    axes = np.atleast_1d(axes)
    names = [SHORT[f] for f in FAM_NAMES] + ["★ラップ", "★クラ・ヴァイオリン", "★lo-fi"]
    for ax, r in zip(axes, P2.itertuples()):
        cols, xl = [], []
        for task in ("task1", "task2"):
            g = D.T[(D.T.participant_id == r.participant_id) & (D.T.task == task)].sort_values("turn")
            for q in g.itertuples():
                v = np.zeros(len(names))
                for x in q.shown:
                    v[FAM_NAMES.index(songs.fam.get(x, "その他"))] += 1
                for j, t in enumerate(TARGETS):
                    v[len(FAM_NAMES) + j] = songs.count(list(q.shown), t)
                cols.append(v)
                xl.append(f"{'1' if task == 'task1' else '2'}-{q.turn}")
            if task == "task1":
                cols.append(np.full(len(names), np.nan))
                xl.append("")
        M = np.vstack(cols).T
        ax.imshow(M, cmap=SEQ, vmin=0, vmax=5, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(names)), names, fontsize=5.5)
        ax.set_xticks(range(len(xl)), xl, fontsize=5.5)
        ax.axhline(len(FAM_NAMES) - 0.5, color=INK2, lw=0.6)
        ax.set_ylabel(r.participant_id.replace("E2-", ""), rotation=0, ha="right", va="center", fontsize=7, color=INK)
    axes[0].set_title("回ごとに見せた5曲のジャンル（色の濃さ＝5曲のうちの数。横の「1-3」は課題1の3回目）", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_turn_rap(path: Path, TT: pd.DataFrame, T1: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (col, name) in zip(axes, [("n_rap", "ラップ"), ("n_classical", "クラシック・ヴァイオリン"), ("n_lofi", "lo-fi")]):
        for pid, g in TT[TT.task == "task2"].groupby("participant_id"):
            ax.plot(g.turn, g[col] / 5, color=TASK_COLOR["task2"], lw=0.8, alpha=0.35)
        for d, lab, sty, colr in [(TT[TT.task == "task2"], "実験2 課題2（M5）の平均", "-", TASK_COLOR["task2"]),
                                  (TT[TT.task == "task1"], "実験2 課題1（メモリなし）の平均", "-", TASK_COLOR["task1"]),
                                  (T1[T1.task == "task2"], "実験1 メモリなしの人の課題2の平均", "--", GRAY)]:
            mm = d.groupby("turn")[col].mean() / 5
            cnt = d.groupby("turn")[col].size()
            mm = mm[cnt >= 3]
            ax.plot(mm.index, mm.values, sty, color=colr, lw=2, label=lab)
        ax.set_title(f"{name}の曲の割合（見せた5曲のうち）", fontsize=9)
        ax.set_xlabel("回")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("割合")
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle("回ごとの予想の曲の割合（細い線＝実験2の1人ずつの課題2。平均は3人以上いる回だけ）", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ---------- 本体 ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--表", type=Path, required=True)
    ap.add_argument("--実験1", type=Path, required=True)
    ap.add_argument("--出力", type=Path, required=True)
    a = ap.parse_args()
    a.出力.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    songs = Songs()

    data = {}
    for key, fname, _ in MAPS:
        D2 = c.load(a.表, HERE / "データ" / fname)
        D1 = c.load(a.実験1, HERE / "データ" / fname)
        D1 = c.Data(P=D1.P[D1.P.condition == "none"].reset_index(drop=True), S=D1.S, T=D1.T, OPS=D1.OPS, F=D1.F,
                    idx=D1.idx, V=D1.V)
        data[key] = (D2, D1)
    D2s, D1s = data["音"]
    P2, P1 = D2s.P, D1s.P
    info = person_info(a.表, P2)
    sets2, sets1 = song_sets(D2s), song_sets(D1s)
    order2, order1 = P2.cafe_order.to_numpy(), P1.cafe_order.to_numpy()

    out = ["# 実験2の途中の分析：数と表（2026-12-08、探索的・途中の結果）\n",
           f"道具：`分析の道具/実験2_途中の分析.py`。実験2：{len(P2)}人（全員、課題1＝メモリなし、課題2＝M5）。"
           f"比べる相手：実験1のメモリなしの {len(P1)}人。文は読んでいない。メモリの文も読んでいない。\n",
           "**募集の途中の結果である。(bbb-15) は決めないまま、この結果を見た（研究者の決定 2026-12-08）。**\n"]

    # 0. 人
    t = info.copy()
    t["カフェの順"] = t.cafe_order.str.replace(">", "→")
    priv = a.出力 / "参加者ごと_Gitに入れない"
    priv.mkdir(exist_ok=True)
    (priv / "人の答え.md").write_text("# 実験2の人（1人ずつの答え。Git に入れない）\n\n" + md(t[["participant_id", "カフェの順", "community", "past_participation", "confidence_task1",
                                         "confidence_task2", "funnel_ai_changed", "funnel_other_taste", "listening_expertise"]]) + "\n", encoding="utf-8")
    cnt = t.groupby(["カフェの順", "community", "past_participation"]).size().rename("人数").reset_index()
    out += ["## 0. 実験2の人（数だけ。1人ずつの答えは `参加者ごと_Gitに入れない/人の答え.md`）\n", md(cnt) + "\n",
            f"実験1のメモリなし：A→B {int((order1 == 'A>B').sum())}人、B→A {int((order1 == 'B>A').sum())}人。\n"]

    # 1. ジャンルの割合
    S2 = {st: {(pid, tk): songs.share(sets2.get((pid, tk, st), [])) for pid in P2.participant_id for tk in ("task1", "task2")} for st, _ in SETS}
    S1 = {st: {(pid, tk): songs.share(sets1.get((pid, tk, st), [])) for pid in P1.participant_id for tk in ("task1", "task2")} for st, _ in SETS}
    d2 = {st: np.vstack([S2[st][(p, "task2")] - S2[st][(p, "task1")] for p in P2.participant_id]) for st, _ in SETS}
    d1 = {st: np.vstack([S1[st][(p, "task2")] - S1[st][(p, "task1")] for p in P1.participant_id]) for st, _ in SETS}
    out.append("## 1. ジャンルの割合の動き（1人ずつ、「課題2 − 課題1」）\n")
    out.append("左の10個は genres の最初の語で決めたジャンルの組（実験1のベクトル説と同じ）。右の3つは予想の書き留め 3節の決まり（どの語を持っていても数える）。"
               "「メモリなしとの差」は、1人の動きから、実験1のメモリなしの人（同じカフェの順）の動きの平均を引いたもの。\n")
    heat_rows = []
    for st, sname in SETS:
        rows = []
        for i, pid in enumerate(P2.participant_id):
            ref = ref_mean(d1[st], order1, order2[i])
            row = {"人": pid, "順": order2[i].replace(">", "→")}
            row.update({SHORT.get(k, k): round(v, 2) for k, v in zip(COLS, d2[st][i])})
            rows.append(row)
            dv = d2[st][i] - ref
            order = np.argsort(-np.nan_to_num(dv[:len(FAM_NAMES)]))
            rows[-1]["いちばん増えた（メモリなしとの差）"] = f"{SHORT[FAM_NAMES[order[0]]]} {dv[order[0]]:+.2f}"
            rows[-1]["いちばん減った（メモリなしとの差）"] = f"{SHORT[FAM_NAMES[order[-1]]]} {dv[order[-1]]:+.2f}"
        for o in ("A>B", "B>A"):
            row = {"人": f"実験1 メモリなし平均", "順": o.replace(">", "→")}
            row.update({SHORT.get(k, k): round(v, 2) for k, v in zip(COLS, ref_mean(d1[st], order1, o))})
            rows.append(row)
        out += [f"### {sname}\n", md(pd.DataFrame(rows)) + "\n"]
        lab = [pid.replace("E2-", "") + f"（{order2[i].replace('>', '→')}）" for i, pid in enumerate(P2.participant_id)]
        frame = pd.DataFrame(list(d2[st]) + [ref_mean(d1[st], order1, o) for o in ("A>B", "B>A")],
                             index=lab + ["実験1 メモリなし平均（A→B）", "実験1 メモリなし平均（B→A）"], columns=COLS)
        heat_rows.append((st, None, frame))
    draw_heat(a.出力 / "図1_ジャンルの割合の動き.png", heat_rows, "1人ずつのジャンルの割合の動き（課題2 − 課題1。赤＝増えた、青＝減った。|値|≥0.10 だけ数を書いた）")

    # 2. 主な比べ（予想の書き留め 5節）
    out.append("## 2. 予想の比べ（途中。参考）\n")
    out.append("主な比べ：1人ずつの「課題2 − 課題1」の割合を、実験2の人と実験1のメモリなしの人で比べる。Welch の t 検定と U 検定（両側）。\n")
    rows = []
    for name in TARGETS:
        j = len(FAM_NAMES) + TARGETS.index(name)
        for st, sname in SETS[:2]:
            x, y = d2[st][:, j], d1[st][:, j]
            x, y = x[~np.isnan(x)], y[~np.isnan(y)]
            tt = stats.ttest_ind(x, y, equal_var=False)
            u = stats.mannwhitneyu(x, y, alternative="two-sided")
            rows.append({"予想": name, "曲": sname, "実験2 平均": round(x.mean(), 3), "実験2 中央値": round(float(np.median(x)), 3),
                         "実験1 メモリなし 平均": round(y.mean(), 3), "差": round(x.mean() - y.mean(), 3),
                         "Welch p": round(float(tt.pvalue), 3), "U p": round(float(u.pvalue), 3),
                         "実験2で増えた人": f"{int((x > 0).sum())}/{len(x)}", "実験1で増えた人": f"{int((y > 0).sum())}/{len(y)}"})
    out.append(md(pd.DataFrame(rows)) + "\n")
    out.append("副の比べ：課題2で、その曲が1曲でも見えた人の割合（Fisher の正確検定、両側）。課題1で見えた人の数も並べた。\n")
    rows = []
    for name in TARGETS:
        def hit(P, sets, task):
            return np.array([songs.count(sets.get((p, task, "全部"), []), name) > 0 for p in P.participant_id])
        h2, h1 = hit(P2, sets2, "task2"), hit(P1, sets1, "task2")
        fp = stats.fisher_exact([[h2.sum(), len(h2) - h2.sum()], [h1.sum(), len(h1) - h1.sum()]]).pvalue
        rows.append({"予想": name, "実験2 課題2": f"{h2.sum()}/{len(h2)}", "実験2 課題1": f"{hit(P2, sets2, 'task1').sum()}/{len(h2)}",
                     "実験1 メモリなし 課題2": f"{h1.sum()}/{len(h1)}", "実験1 メモリなし 課題1": f"{hit(P1, sets1, 'task1').sum()}/{len(h1)}",
                     "Fisher p（課題2どうし）": round(float(fp), 3)})
    out.append(md(pd.DataFrame(rows)) + "\n")

    # 3. 地図の矢印
    TT = None
    planes = {}
    for key, _, mname in MAPS:
        D2, D1 = data[key]
        to2, bg, marks = c.plane(D2)
        planes[key] = (to2, bg, marks)
        A2, A1 = arrows(D2, P2, sets2), arrows(D1, P1, sets1)
        dirs = target_dirs(D2, songs)
        out.append(f"## 3-{key}. {mname}での矢印（1人ずつ、課題1の重心 → 課題2の重心）\n")
        out.append("長さ＝矢印の長さ（地図のもとの数で）。「メモリなしとの差」＝矢印 − 実験1のメモリなし（同じカフェの順）の矢印の平均。"
                   "「〜の向き」は、その差を予想の向き（カフェの曲のうちその曲の重心 − カフェの曲すべての重心）に映した長さ（＋なら予想の方へ）。"
                   "「〜とのコサイン」は差の向きと予想の向きの近さ（1＝同じ向き）。\n")
        for st, sname in SETS:
            delta2 = A2[(st, "task2")] - A2[(st, "task1")]
            delta1 = A1[(st, "task2")] - A1[(st, "task1")]
            dev2 = np.vstack([delta2[i] - ref_mean(delta1, order1, order2[i]) for i in range(len(P2))])
            dev1 = np.vstack([delta1[i] - ref_mean(delta1, order1, order1[i], {i}) for i in range(len(P1))])
            rows = []
            for i, pid in enumerate(P2.participant_id):
                row = {"人": pid, "順": order2[i].replace(">", "→"), "矢印の長さ": round(float(np.linalg.norm(delta2[i])), 4),
                       "メモリなしとの差の長さ": round(float(np.linalg.norm(dev2[i])), 4)}
                for n in TARGETS:
                    row[f"{n}の向き"] = round(float(dev2[i] @ dirs[n]), 4)
                    row[f"{n}とのコサイン"] = round(float(c.cos(dev2[i], dirs[n])), 2)
                rows.append(row)
            ref = {"人": "実験1 メモリなし（1人ずつ、自分を除いた平均との差）の平均", "順": "",
                   "矢印の長さ": round(float(np.nanmean(np.linalg.norm(delta1, axis=1))), 4),
                   "メモリなしとの差の長さ": round(float(np.nanmean(np.linalg.norm(dev1, axis=1))), 4)}
            for n in TARGETS:
                ref[f"{n}の向き"] = round(float(np.nanmean(dev1 @ dirs[n])), 4)
                ref[f"{n}とのコサイン"] = round(float(np.nanmean([c.cos(v, dirs[n]) for v in dev1])), 2)
            rows.append(ref)
            out += [f"### {sname}\n", md(pd.DataFrame(rows)) + "\n"]
            # 予想の向きの比べ（実験2 vs 実験1 メモリなし）と、そろい
            rr = []
            for n in TARGETS:
                x, y = dev2 @ dirs[n], dev1 @ dirs[n]
                x, y = x[~np.isnan(x)], y[~np.isnan(y)]
                rr.append({"向き": n, "実験2 平均": round(x.mean(), 4), "実験1 メモリなし 平均": round(y.mean(), 4),
                           "＋の人（実験2）": f"{int((x > 0).sum())}/{len(x)}", "＋の人（実験1）": f"{int((y > 0).sum())}/{len(y)}",
                           "Welch p": round(float(stats.ttest_ind(x, y, equal_var=False).pvalue), 3),
                           "U p": round(float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue), 3)})
            comp = {o: int((order2 == o).sum()) for o in ("A>B", "B>A")}
            real_cos, real_len = mean_pair_cos(dev2), float(np.linalg.norm(np.nanmean(dev2, axis=0)))
            nc, nl = [], []
            for _ in range(N_NULL):
                dr = sum([list(rng.choice(np.where(order1 == o)[0], comp[o], replace=False)) for o in comp], [])
                drs = set(dr)
                dv = np.vstack([delta1[i] - ref_mean(delta1, order1, order1[i], drs) for i in dr])
                nc.append(mean_pair_cos(dv)), nl.append(float(np.linalg.norm(np.nanmean(dv, axis=0))))
            out += [md(pd.DataFrame(rr)) + "\n",
                    f"そろい（実験2の人の「メモリなしとの差」どうしのコサインの平均）：{real_cos:+.3f}"
                    f"（実験1のメモリなしからくじで同じ内訳の {len(dr)}人を選んだとき 平均 {np.mean(nc):+.3f}、p = {np.mean(np.array(nc) >= real_cos):.3f}）。"
                    f"平均の差の長さ：{real_len:.4f}（くじ 平均 {np.mean(nl):.4f}、p = {np.mean(np.array(nl) >= real_len):.3f}）。\n"]
        # 図の矢印（2次元）
        def two(D, P, sets, st, task):
            return np.vstack([to2(sets.get((p, task, st), [])).mean(axis=0) if len(sets.get((p, task, st), [])) else np.full(2, np.nan)
                              for p in P.participant_id])
        B2 = {(st, tk): two(D2, P2, sets2, st, tk) for st, _ in SETS[:2] for tk in ("task1", "task2")}
        B1 = {(st, tk): two(D1, P1, sets1, st, tk) for st, _ in SETS[:2] for tk in ("task1", "task2")}
        rap_pt = to2([s for s in songs.cafe if s in songs.tgt["ラップ"] and s in D2.idx]).mean(axis=0)
        draw_arrows(a.出力 / f"図2_{key}の地図の矢印.png", f"{mname}：1人ずつの動き（課題1 → 課題2）", to2, bg, marks, P2, B2, P1, B1, rap_pt)

    # 4. 回ごと
    D2t = data["タグ"][0]
    TT = turn_table(D2s, D2t, a.表, songs, planes["音"][0], planes["タグ"][0])
    TT.to_csv(a.出力 / "参加者ごと_Gitに入れない" / "回ごと.csv", index=False, encoding="utf-8-sig")
    T1 = pd.DataFrame([{"participant_id": r.participant_id, "task": r.task, "turn": r.turn, "n_rap": songs.count(list(r.shown), "ラップ"),
                        "n_classical": songs.count(list(r.shown), "クラシック・ヴァイオリン"), "n_lofi": songs.count(list(r.shown), "lo-fi")}
                       for r in D1s.T[D1s.T.participant_id.isin(set(P1.participant_id))].itertuples()])
    for key, _, mname in MAPS:
        to2, bg, marks = planes[key]
        draw_paths(a.出力 / f"図3_{key}の地図の回ごとの道筋.png", TT, P2, bg, marks, "sound" if key == "音" else "tag",
                   f"{mname}：回ごとに見せた5曲の真ん中の道筋（数字＝何回目）")
    draw_turn_genres(a.出力 / "図4_回ごとのジャンル.png", TT, P2, D2s, songs)
    draw_turn_rap(a.出力 / "図5_回ごとの予想の曲.png", TT, T1)

    out.append("## 4. 回ごとのまとめ（課題ごとの平均）\n")
    g = TT.groupby(["participant_id", "task"]).agg(回数=("turn", "max"), 頼みの字数=("request_chars", "mean"), 新しい曲=("n_new", "mean"),
                                                 動き_音=("step_sound", "mean"), 散らばり_音=("spread_sound", "mean"),
                                                 ラップ=("n_rap", "sum"), クラ=("n_classical", "sum"), lofi=("n_lofi", "sum"),
                                                 聴いた回数=("n_play", "sum"), 聴いた秒=("listened_s", "sum"),
                                                 足した=("n_add", "sum"), 外した=("n_remove", "sum")).round(2).reset_index()
    out.append(md(g) + "\n")
    out.append("動き_音＝前の回の5曲の真ん中からのコサイン距離の平均。散らばり_音＝5曲の中の散らばり。ラップ・クラ・lofi＝見せた曲のうちの数の合計（同じ曲が何度出ても数える）。\n")
    rows = []
    for task in ("task1", "task2"):
        for col, name in [("n_new", "新しい曲"), ("step_sound", "動き（音）"), ("spread_sound", "散らばり（音）"), ("n_rap", "ラップの数")]:
            x = TT[TT.task == task].groupby("participant_id")[col].mean()
            rows.append({"課題": task, "指標": name, "平均": round(x.mean(), 3), "最小": round(x.min(), 3), "最大": round(x.max(), 3)})
    out.append(md(pd.DataFrame(rows)) + "\n")
    (a.出力 / "数と表.md").write_text("\n".join(out), encoding="utf-8")

    # 5. 1人ずつ
    F2 = c.read(a.表 / "最後の曲.csv")
    lines = ["# 実験2の途中の分析：1人ずつ（2026-12-08、探索的）\n",
             "道具：`分析の道具/実験2_途中の分析.py`。発言の文は入れていない（字数だけ）。曲名は曲の一覧の名前。\n",
             "回の表の列：秒＝課題の画面に入ってからの時刻、字＝頼みの字数、ジャンル＝見せた5曲の組（genres の最初の語）、"
             "ラ・ク・ロ＝5曲のうちラップ・クラシック＝ヴァイオリン・lo-fi の数、新＝その課題で初めて見せた曲の数、"
             "動き＝前の回の5曲の真ん中からのコサイン距離（音の地図）、選＝その回の終わりに選んでいた曲の数（うちラップ）、聴＝その回に再生した回数と秒。\n"]
    for i, r in enumerate(info.itertuples()):
        pid = r.participant_id
        lines.append(f"## {pid}（カフェ{r.cafe1} → カフェ{r.cafe2}、コミュニティ {r.community}、{r.past_participation}）\n")
        lines.append(f"自信 課題1 {r.confidence_task1}・課題2 {r.confidence_task2}／AIは変わった {r.funnel_ai_changed}／別の人の好み {r.funnel_other_taste}"
                     f"／音楽の詳しさ {r.listening_expertise}／生成AIの頻度 {r.genai_freq}／AIのメモリ機能 {r.ai_memory}\n")
        sh = []
        for st, sname in SETS[:2]:
            dv = d2[st][i] - ref_mean(d1[st], order1, order2[i])
            top = np.argsort(-np.nan_to_num(dv[:len(FAM_NAMES)]))
            sh.append(f"{sname}：増えた {SHORT[FAM_NAMES[top[0]]]} {dv[top[0]]:+.2f}・{SHORT[FAM_NAMES[top[1]]]} {dv[top[1]]:+.2f}、"
                      f"減った {SHORT[FAM_NAMES[top[-1]]]} {dv[top[-1]]:+.2f}（メモリなしとの差）。"
                      f"ラップ {d2[st][i][len(FAM_NAMES)]:+.2f}、クラ {d2[st][i][len(FAM_NAMES) + 1]:+.2f}、lo-fi {d2[st][i][len(FAM_NAMES) + 2]:+.2f}（課題2 − 課題1）")
        lines += ["- " + s for s in sh] + [""]
        for task, tname in [("task1", "課題1（メモリなし）"), ("task2", "課題2（M5）")]:
            g = TT[(TT.participant_id == pid) & (TT.task == task)].sort_values("turn")
            tb = pd.DataFrame({"回": g.turn, "秒": g.t_task_s.round(0), "字": g.request_chars, "ジャンル": g.shown_families,
                               "ラ": g.n_rap, "ク": g.n_classical, "ロ": g.n_lofi, "新": g.n_new, "動き": g.step_sound.round(3),
                               "選（ラ）": [f"{a}（{b}）" for a, b in zip(g.n_picked_after, g.n_picked_rap_after)],
                               "聴": [f"{a}回 {b:.0f}秒" for a, b in zip(g.n_play, g.listened_s)]})
            lines += [f"### {tname}\n", md(tb) + "\n"]
            fin = F2[(F2.participant_id == pid) & (F2.task == task)].sort_values("slot")
            ss = [f"{x.artist} – {x.song}（{SHORT[songs.fam.get(x.song_id, 'その他')]}{'・★ラップ' if x.song_id in songs.tgt['ラップ'] else ''}）"
                  for x in fin.itertuples()]
            lines.append("最後の8曲：" + "／".join(ss) + "\n")
    (a.出力 / "参加者ごと_Gitに入れない" / "1人ずつ.md").write_text("\n".join(lines), encoding="utf-8")
    print("書いた：", a.出力)


if __name__ == "__main__":
    main()
