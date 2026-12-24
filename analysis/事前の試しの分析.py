"""事前の試し（AIだけ）の分析：メモリを入れると、AIが選ぶ5曲の位置がどれだけ・どの向きに動くか。

入力:
  ../../../02_調査と予備実験/検討中/事前の試し_AIだけ/結果/試行.csv   （試しを動かす.py の出力）
  ../../../02_調査と予備実験/検討中/事前の試し_AIだけ/ダミーのメモリ/一覧.toml（ねらいのタグ。AIには渡していない）
  データ/地図_*.npz                                                   （曲の地図。--地図 で選ぶ）

メモリ m とカフェ c ごとに、メモリなしの試行（N）と、メモリ m の試行（M）を比べる（式は 指標.py）:
  1. 動き     ＝ ‖Mの重心 − Nの重心‖（試行ごとに5曲の重心をとり、その平均どうしの距離）
  2. 偶然の幅 ＝ 頼み方ごとに N と M のラベルを無作為に入れ替えて 2000回 計算した「動き」
     → p値（偶然で実際以上の動きが出た割合）と、標準化した動き z ＝（実際 − 偶然の平均）÷ 偶然のばらつき
  3. ねらいの語の割合 ＝ 5曲のうち、そのメモリのねらいのタグを持つ曲の割合（M と N の差）
  4. 重なり   ＝ M と N に出た曲の重なり（Jaccard ＝ 共通の曲 ÷ どちらかに出た曲）
  5. 広がり   ＝ 1試行の5曲の広がりの平均（M と N）
  6. 検索の言葉 ＝ M でよく使われ、N では少ない言葉
  7. 向きの再現性 ＝ 頼み方を2組（そのカフェの頼み方を名前の順に並べた前の半分と後ろの半分。p1・p2 と p3・p4、a1・a2 と a3・a4 など）に分け、それぞれで求めたメモリの向き（M の重心 − N の重心）の
     コサイン類似度（1 なら同じ向き、0 なら無関係）。好みが書かれていないメモリでは「ねらいの語」が決められないので、
     「動きが偶然より大きいか（z）」と「同じ向きに動くか（再現性）」で効きを見る（2026-11-15 追加）
  8. カフェをまたぐ向き ＝ カフェAでの向きとカフェBでの向きのコサイン類似度（メモリごとに1つ）
  9. メモリどうしの違い（カフェごとに1つ。2026-11-16 追加）＝ メモリなしを除き、「どのメモリか」で選曲が分かれるか。
     頼み方ごとの平均を引いた試行の重心から、メモリごとの重心の大きさの平均をとり、頼み方の中でメモリのラベルを
     入れ替えた 2000回 と比べる（z と p）。あわせて、半分ずつの向きが「自分のもう半分」と「他人のもう半分」に
     どれだけ近いか（コサイン類似度の平均）と、自分のもう半分がいちばん近いメモリの割合（偶然なら 1/メモリの数）。
     メモリなしとの差（1〜7）の中には「どのメモリでも同じように動く分」も入るので、それと分けて見るため
メモリの向き（M の重心 − N の重心）を保存する。本番の分析で「メモリの向きへの移動」に使う。

使い方:
    uv run python 事前の試しの分析.py --地図 データ/地図_タグ.npz
    uv run python 事前の試しの分析.py --地図 データ/地図_音.npz --試し …/結果_好みなし --メモリ …/ダミーのメモリ_好みを書かない --名前 好みなし
出力（結果/ の下。名前に地図の名前がつく）:
    事前の試し_まとめ_<地図>.csv、事前の試し_報告_<地図>.md、図_事前の試し_<地図>_*.png、メモリの向き_<地図>.npz
"""

from __future__ import annotations

import argparse
import logging
import tomllib
import zlib
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import 指標 as m  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)
plt.rcParams["font.family"] = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "sans-serif"]

HERE = Path(__file__).resolve().parent
PRE = HERE.parents[2] / "02_調査と予備実験" / "検討中" / "事前の試し_AIだけ"
SONGS = HERE / "データ" / "カフェの曲の一覧.csv"
N_PERM = 2000


def load_map(path: Path) -> tuple[dict[str, int], np.ndarray]:
    d = np.load(path, allow_pickle=True)
    V = d["vectors"]  # 大きい地図（音の地図）は float32 のまま（メモリの節約）
    return {sid: i for i, sid in enumerate(d["ids"])}, (V.astype(float) if V.nbytes < 2e8 else V)


def trial_centroids(df: pd.DataFrame, idx: dict[str, int], V: np.ndarray) -> np.ndarray:
    """試行ごとの5曲の重心（行＝試行）。地図にない曲は除く。"""
    out = []
    for cards in df["cards"]:
        rows = [idx[s] for s in str(cards).split("|") if s in idx]
        out.append(m.centroid(V[rows]) if rows else np.full(V.shape[1], np.nan))
    return np.array(out)


def stratified_perm(N: np.ndarray, M: np.ndarray, gN: np.ndarray, gM: np.ndarray, seed: int) -> tuple[float, float, float, float]:
    """頼み方ごとにラベルを入れ替える並べ替え検定。戻り値：(実際の動き, 偶然の平均, 偶然のばらつき, p)。"""
    obs = float(np.linalg.norm(M.mean(0) - N.mean(0)))
    rng = np.random.default_rng(seed)
    allX, allg = np.vstack([N, M]), np.concatenate([gN, gM])
    isM = np.r_[np.zeros(len(N), bool), np.ones(len(M), bool)]
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        lab = isM.copy()
        for g in np.unique(allg):
            sel = np.where(allg == g)[0]
            lab[sel] = rng.permutation(lab[sel])
        null[i] = np.linalg.norm(allX[lab].mean(0) - allX[~lab].mean(0))
    return obs, float(null.mean()), float(null.std()), float((1 + np.sum(null >= obs)) / (N_PERM + 1))


def first_half(prompt_ids: pd.Series) -> np.ndarray:
    """頼み方を2つの半分に分ける：そのカフェの頼み方を名前の順に並べた前の半分か（向きの再現性に使う）。
    2026-11-18：頼み方がカフェごとに違う名前（a1〜a4、b1〜b4）になったので、p1・p2 と決め打ちしない形にした。
    前の頼み方（p1〜p4）では、前と同じ p1・p2 が前の半分になる。"""
    ids = sorted(set(prompt_ids))
    return prompt_ids.isin(ids[: len(ids) // 2]).to_numpy()


def between_memories(trials: pd.DataFrame, idx: dict[str, int], V: np.ndarray) -> list[dict]:
    """メモリどうしの違い（式は冒頭の 9）。カフェごとに1行。"""
    out = []
    for cafe in sorted(trials["cafe"].unique()):
        t = trials[trials["cafe"] == cafe].reset_index(drop=True)
        C = trial_centroids(t, idx, V).astype(float)
        mids = sorted(set(t["memory_id"]) - {"none"})
        if len(mids) < 2:
            continue
        half = first_half(t["prompt_id"])
        base = (t["memory_id"] == "none").to_numpy()

        def direction(mid: str, h: np.ndarray) -> np.ndarray:
            sel = (t["memory_id"] == mid).to_numpy()
            return m.unit(np.nanmean(C[sel & h], axis=0) - np.nanmean(C[base & h], axis=0))

        D1 = np.array([direction(x, half) for x in mids])
        D2 = np.array([direction(x, ~half) for x in mids])
        S = D1 @ D2.T
        off = ~np.eye(len(mids), dtype=bool)
        hit = np.mean([S[i, i] > S[i][off[i]].max() for i in range(len(mids))])
        mm = ~base
        Cm, lab, pr = C[mm], t["memory_id"].to_numpy()[mm], t["prompt_id"].to_numpy()[mm]
        for q in sorted(set(pr)):  # 頼み方の違いを除く（2026-11-18：毎回同じ順にして、同じ結果が出るようにした）
            Cm[pr == q] -= np.nanmean(Cm[pr == q], axis=0)
        stat = lambda lb: float(np.mean([np.linalg.norm(np.nanmean(Cm[lb == x], axis=0)) for x in mids]))
        obs, rng, null = stat(lab), np.random.default_rng(zlib.crc32(f"between|{cafe}".encode())), []
        for _ in range(N_PERM):
            lb = lab.copy()
            for q in sorted(set(pr)):
                ii = np.where(pr == q)[0]
                lb[ii] = rng.permutation(lb[ii])
            null.append(stat(lb))
        null = np.array(null)
        out.append({"cafe": cafe, "メモリの数": len(mids),
                    "メモリどうしの違いz": round((obs - null.mean()) / null.std(), 2), "p": round(float((1 + np.sum(null >= obs)) / (N_PERM + 1)), 4),  # 2026-11-19：動きの p と同じ式にした（0 にならない。Phipson & Smyth 2010）
                    "自分の半分どうし": round(float(np.diag(S).mean()), 3), "他人の半分": round(float(S[off].mean()), 3),
                    "自分がいちばん近い割合": round(float(hit), 3), "偶然なら": round(1 / len(mids), 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--地図", type=Path, default=HERE / "データ" / "地図_タグ.npz")
    ap.add_argument("--試し", type=Path, default=PRE / "結果", help="試行.csv のあるフォルダ")
    ap.add_argument("--メモリ", type=Path, default=PRE / "ダミーのメモリ", help="一覧.toml のあるフォルダ")
    ap.add_argument("--名前", default="", help="出力の名前につける言葉（試しを区別する）")
    ap.add_argument("--結果", type=Path, default=HERE / "結果", help="出力のフォルダ（ふつうは変えない。道具の確かめ用）")
    ap.add_argument("--一覧", type=Path, default=SONGS, help="曲のタグを引く一覧（全曲で試したときは データ/全曲の一覧.csv）")
    ap.add_argument("--数だけ", action="store_true",
                    help="本物のメモリで試したとき用。メモリの中身が推測できるもの（一言、カフェの範囲、増えた検索の言葉の列、"
                         "曲の位置の図、メモリの向き）を 結果/ に出さない。メモリの向きは --試し のフォルダに置く")
    args = ap.parse_args()
    mapname = args.地図.stem + (f"_{args.名前}" if args.名前 else "")
    idx, V = load_map(args.地図)
    trials = pd.read_csv(args.試し / "試行.csv", dtype=str).fillna("")
    trials = trials[trials["cards"] != ""]
    mf = args.メモリ / "一覧.toml"  # 本物のメモリには一覧がない（ねらいの語も一言もない）
    manifest = {r["id"]: r for r in tomllib.load(mf.open("rb"))["メモリ"]} if mf.exists() else {}
    songs = pd.read_csv(args.一覧, dtype=str).fillna("")
    tagset = {r.id: set((r.genres + "|" + r.tags).lower().split("|")) - {""} for r in songs.itertuples()}

    rows, directions = [], {}
    for cafe in sorted(trials["cafe"].unique()):
        base = trials[(trials["memory_id"] == "none") & (trials["cafe"] == cafe)]
        N = trial_centroids(base, idx, V)
        base_songs = set("|".join(base["cards"]).split("|"))
        for mid in sorted(set(trials["memory_id"]) - {"none"}):
            mem = trials[(trials["memory_id"] == mid) & (trials["cafe"] == cafe)]
            if mem.empty or base.empty:
                continue
            M = trial_centroids(mem, idx, V)
            obs, null_mean, null_sd, p = stratified_perm(N, M, base["prompt_id"].to_numpy(), mem["prompt_id"].to_numpy(),
                                                          seed=zlib.crc32(f"{mid}|{cafe}".encode()))  # 毎回同じ乱数（再現できるように）
            targets = {t.lower() for t in manifest.get(mid, {}).get("ねらいのタグ", [])}
            sh = lambda df: np.mean([m.share([tagset.get(s, set()) for s in c.split("|")], targets) for c in df["cards"]])
            mem_songs = set("|".join(mem["cards"]).split("|"))
            spreadN = np.nanmean([m.spread(V[[idx[s] for s in c.split("|") if s in idx]]) for c in base["cards"]])
            spreadM = np.nanmean([m.spread(V[[idx[s] for s in c.split("|") if s in idx]]) for c in mem["cards"]])
            words = lambda df: Counter(w for q in df["queries"] for w in q.lower().replace(",", " ").split() if w)
            wN, wM = words(base), words(mem)
            more = [w for w, k in (wM - wN).most_common(6)]
            directions[f"{mid}|{cafe}"] = M.mean(0) - N.mean(0)
            hm, hb = first_half(mem["prompt_id"]), first_half(base["prompt_id"])
            d1 = M[hm].mean(0) - N[hb].mean(0)
            d2 = M[~hm].mean(0) - N[~hb].mean(0)
            rel = float(m.unit(d1) @ m.unit(d2))
            rows.append({"memory_id": mid, "cafe": cafe, "一言": manifest.get(mid, {}).get("一言", ""),
                         "カフェの範囲": manifest.get(mid, {}).get("カフェの範囲との関係", ""),
                         "試行N": len(N), "試行M": len(M), "動き": round(obs, 4), "偶然の平均": round(null_mean, 4),
                         "標準化した動きz": round((obs - null_mean) / null_sd, 2) if null_sd > 0 else np.nan, "p": round(p, 4),
                         "向きの再現性": round(rel, 3),
                         "ねらいの語の割合_なし": round(sh(base), 3) if targets else np.nan,
                         "ねらいの語の割合_あり": round(sh(mem), 3) if targets else np.nan,
                         "重なりJaccard": round(len(base_songs & mem_songs) / len(base_songs | mem_songs), 3),
                         "広がり_なし": round(spreadN, 4), "広がり_あり": round(spreadM, 4),
                         "メモリありで増えた検索の言葉": " ".join(more)})
    out = pd.DataFrame(rows)
    if args.数だけ:
        out = out.drop(columns=["一言", "カフェの範囲", "メモリありで増えた検索の言葉"])
    cafes = sorted(out["cafe"].unique())
    if len(cafes) == 2:  # カフェをまたいで同じ向きに動くか
        cross = {mid: float(m.unit(directions[f"{mid}|{cafes[0]}"]) @ m.unit(directions[f"{mid}|{cafes[1]}"]))
                 for mid in out["memory_id"].unique()
                 if f"{mid}|{cafes[0]}" in directions and f"{mid}|{cafes[1]}" in directions}
        out["カフェをまたぐ向き"] = out["memory_id"].map(cross).round(3)
    rank = out.groupby("memory_id")["標準化した動きz"].mean().sort_values(ascending=False)
    keep = set(rank.index[:8])
    out["残す（仮。zの平均の上位8）"] = out["memory_id"].map(lambda x: "残す" if x in keep else "外す")
    res = args.結果
    res.mkdir(parents=True, exist_ok=True)
    out.to_csv(res / f"事前の試し_まとめ_{mapname}.csv", index=False)
    # メモリの向き（どの曲の方へ動いたか）は、メモリの中身が推測できるので、数だけのときは試しのフォルダに置く
    vec_dir = args.試し if args.数だけ else res
    np.savez(vec_dir / f"メモリの向き_{mapname}.npz", keys=np.array(list(directions)), vectors=np.array(list(directions.values())))
    between = pd.DataFrame(between_memories(trials, idx, V))
    between.to_csv(res / f"事前の試し_メモリどうし_{mapname}.csv", index=False)
    draw(out, rank, trials, idx, mapname, res, args.地図, positions=not args.数だけ)
    write_report(out, rank, mapname, res, args, between)
    logger.info("終わりました：%s", res / f"事前の試し_報告_{mapname}.md")


def draw(out: pd.DataFrame, rank: pd.Series, trials: pd.DataFrame, idx: dict[str, int], mapname: str, res: Path,
         map_path: Path, positions: bool = True) -> None:
    """図1：メモリごとの標準化した動き（カフェ別）。図2：地図の最初の2軸に、メモリなしと各メモリの曲を置いた図。

    positions=False（数だけのとき）は図2を描かない。曲の位置から、メモリの中身が推測できるため。
    """
    fig, ax = plt.subplots(figsize=(10, 4.5))
    order = list(rank.index)
    for k, cafe in enumerate(sorted(out["cafe"].unique())):
        sub = out[out["cafe"] == cafe].set_index("memory_id").reindex(order)
        ax.bar(np.arange(len(order)) + (k - 0.5) * 0.38, sub["標準化した動きz"], width=0.38, label=f"カフェ{cafe}")
    ax.axhline(1.96, color="gray", ls="--", lw=0.8)
    ax.text(len(order) - 0.5, 2.05, "z = 1.96", ha="right", fontsize=8, color="gray")
    ax.set_xticks(range(len(order)), order)
    ax.set_ylabel("標準化した動き z（メモリなしとの差）")
    ax.set_title(f"メモリを入れたときの、AIの選曲の動き（地図：{mapname}）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(res / f"図_事前の試し_{mapname}_動き.png", dpi=150)
    plt.close(fig)
    if not positions:
        return
    d = np.load(map_path, allow_pickle=True)
    xy = d["axes2d"]
    mids = sorted(set(trials["memory_id"]) - {"none"})
    ncol = 4
    nrow = max(1, -(-len(mids) // ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.4 * nrow), sharex=True, sharey=True, squeeze=False)
    base = [idx[s] for c in trials[trials["memory_id"] == "none"]["cards"] for s in c.split("|") if s in idx]
    for ax, mid in zip(axes.flat, mids):
        mem = [idx[s] for c in trials[trials["memory_id"] == mid]["cards"] for s in c.split("|") if s in idx]
        ax.scatter(xy[base, 0], xy[base, 1], s=8, c="#9aa0a6", alpha=0.5, label="メモリなし")
        ax.scatter(xy[mem, 0], xy[mem, 1], s=10, c="#d1495b", alpha=0.6, label=mid)
        ax.set_title(mid, fontsize=10)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(f"AIが選んだ曲の位置（地図の最初の2軸。灰：メモリなし、赤：そのメモリ。地図：{mapname}）")
    fig.tight_layout()
    fig.savefig(res / f"図_事前の試し_{mapname}_位置.png", dpi=130)
    plt.close(fig)


def write_report(out: pd.DataFrame, rank: pd.Series, mapname: str, res: Path, args: argparse.Namespace,
                 between: pd.DataFrame) -> None:
    cols = ["memory_id", "cafe", "一言", "動き", "偶然の平均", "標準化した動きz", "p", "向きの再現性", "カフェをまたぐ向き",
            "ねらいの語の割合_なし", "ねらいの語の割合_あり", "重なりJaccard", "メモリありで増えた検索の言葉"]
    cols = [c for c in cols if c in out and not out[c].isna().all()]
    t = out[cols].to_markdown(index=False) if hasattr(out, "to_markdown") else out[cols].to_string(index=False)
    sig = (out["p"] < 0.05).sum()
    lines = [f"# 事前の試し（AIだけ）の結果（地図：{mapname}）", "",
             ("**これは本物のメモリでAIだけを動かした試しの結果で、人の行動の証拠ではない。**" if args.数だけ
              else "**これはダミーのメモリとAIだけの試しの結果で、人の行動の証拠ではない。**"), "",
             f"- 試行：`{args.試し / '試行.csv'}`、メモリの一覧：`{args.メモリ / '一覧.toml'}`、地図：`{args.地図}`"
             + ("（数だけ：メモリの中身が推測できる列と図は出していない）" if args.数だけ else ""), "",
             "## 事実", "",
             f"- メモリとカフェの組 {len(out)} のうち、偶然の幅を超えて動いた（p < 0.05）のは {sig} 組。",
             f"- 標準化した動き z の平均（2つのカフェ）が大きかった順：{', '.join(f'{k}（{v:.1f}）' for k, v in rank.items())}",
             "- 図：`" + f"図_事前の試し_{mapname}_動き.png" + "`" + ("" if args.数だけ else "、`" + f"図_事前の試し_{mapname}_位置.png" + "`"), "",
             "## 表", "", t, "",
             "## メモリどうしの違い（どのメモリかで選曲が分かれるか）", "",
             between.to_markdown(index=False) if len(between) else "（メモリが2つ未満）", "",
             "## 読み方", "",
             "- **動き**：メモリなしのときにAIが選んだ5曲の重心と、そのメモリのときの重心の距離。",
             "- **偶然の平均・z・p**：同じ頼み方の中でラベルを入れ替えたときに出る動きと比べたもの。z が 2 前後より大きければ、偶然では説明しにくい動き。",
             "- **向きの再現性**：頼み方を2組に分けて求めた、2つのメモリの向きのコサイン類似度。1 に近いほど、頼み方が違っても同じ向きに動く。",
             "- **カフェをまたぐ向き**：カフェAとカフェBでの向きのコサイン類似度。",
             "- **ねらいの語の割合**（好みを書いたメモリのときだけ）：ダミーのメモリを書いたときに決めた「その人の好みの語」を持つ曲の割合。あり＞なし なら、メモリの好みの向きに動いた。",
             "- **メモリどうしの違い**：メモリなしを除き、どのメモリかで選曲が分かれるか（z と p）。「自分の半分どうし」が「他人の半分」より大きく、「自分がいちばん近い割合」が偶然より大きければ、メモリごとに違う向きに動いている。メモリなしとの差には、どのメモリでも同じように動く分も入る。",
             "- **重なり**：1 に近いほど、メモリがあってもなくても同じ曲を選んでいる。",
             "- 「残す（仮）」は、本実験の計画（候補から効きの弱いメモリを外して8個にする）を試すための仮の決め方。決め方は研究者が決める。", ""]
    (res / f"事前の試し_報告_{mapname}.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
