"""Music4All の30秒の音から、曲ごとの「音の埋め込み」（Discogs-EffNet、1280個の数）を作る。

曲の地図（音）の材料。文字（曲名・タグ・ジャンル）は一切使わない。
Music4All のフォルダは読むだけで、書き換えない。

手順（1曲ごと。結果を見る前に決めた計算のしかた。2026-11-15）:
  1. MP3 を 16kHz・1チャンネルで読む（Essentia の MonoLoader、resampleQuality=4）
  2. 512点ずつ（256点ずらし）切ってメルスペクトログラム（96帯域）にし、128フレームの区切り（62フレームずらし）に分ける
  3. Discogs-EffNet（discogs-effnet-bs64-1.pb）に通し、区切りごとに 1280個の数（埋め込み）と400のスタイルの当てはまり具合を得る
  4. 区切りの平均をとって、1曲につき1280個（と400個）の数にする
2〜3は Essentia の TensorflowPredictEffnetDiscogs と同じ計算を、速くするために分けて書いたもの
（この模型は64区切りずつしか通せず、1曲は約29区切りなので、何曲か分を詰めて通す）。
同じ値になることを --確かめ で確かめられる（2026-11-15、20曲で差 0.0）。

使い方（このフォルダで）:
    uv run python 音の埋め込みを作る.py --確かめ 20        # Essentia の公式の計算と同じ値になるか（20曲）
    uv run python 音の埋め込みを作る.py --試し 50          # 50曲だけ（速さを測る）
    uv run python 音の埋め込みを作る.py                    # 全曲（途中で止まっても、もう一度動かせば続きから）
    uv run python 音の埋め込みを作る.py --再現 50          # 保存した値と、計算し直した値が同じか（50曲）
    追試（2026-11-24）：別の機械や別の場所で作り直すときは、--音のフォルダ と --出力 を付ける（元の部品を上書きしない）
    uv run python 音の埋め込みを作る.py --音のフォルダ "<Music4All のフォルダ>" --出力 ../データ/音_部品_追試
出力（../データ/音_部品/ の下。Git に入れない）:
    部品_00000.npz …   1000曲ずつ（ids、emb、styles、n_frames）
    失敗.tsv           読めなかった曲と理由
    設定.json          版・モデルの指紋・日時
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import essentia
import essentia.standard as es

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
essentia.log.warningActive = False

HERE = Path(__file__).resolve().parent
M4A = Path("/path/to/music4all")
MODEL = HERE / "モデル" / "discogs-effnet-bs64-1.pb"
OUT = HERE.parent / "データ" / "音_部品"
CHUNK = 1000
SR = 16000


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def all_ids() -> list[str]:
    """音のファイルがある曲のID（名前の順）。"""
    return sorted(p.stem for p in (M4A / "audios").glob("*.mp3"))


class Embedder:
    """曲の音 → 区切り → 模型（64区切りずつ、何曲か分を詰めて通す）→ 1曲ごとの平均。"""

    def __init__(self) -> None:
        self.fc = es.FrameCutter(frameSize=512, hopSize=256, startFromZero=False, validFrameThresholdRatio=0)
        self.mel = es.TensorflowInputMusiCNN()
        self.tp = es.TensorflowPredict(graphFilename=str(MODEL), inputs=["serving_default_melspectrogram"],
                                       outputs=["PartitionedCall:0", "PartitionedCall:1"], squeeze=True)

    def load(self, sid: str) -> np.ndarray:
        return es.MonoLoader(filename=str(M4A / "audios" / f"{sid}.mp3"), sampleRate=SR, resampleQuality=4)()

    def patches(self, audio: np.ndarray) -> np.ndarray:
        self.fc.reset()
        frames = []
        while len(f := self.fc(audio)):
            frames.append(self.mel(f))
        X = np.asarray(frames, np.float32)
        P = [X[i:i + 128] for i in range(0, len(X) - 128 + 1, 62)]  # 足りない最後の区切りは捨てる（公式と同じ）
        return np.asarray(P, np.float32).reshape(-1, 128, 96)

    def _run(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(P)
        B = np.zeros((64, 1, 128, 96), np.float32)
        B[:n, 0] = P
        pool = essentia.Pool()
        pool.set("serving_default_melspectrogram", B)
        o = self.tp(pool)
        return (np.asarray(o["PartitionedCall:1"]).reshape(64, -1)[:n],
                np.asarray(o["PartitionedCall:0"]).reshape(64, -1)[:n])

    def frames(self, plist: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """何曲か分の区切りを詰めて通し、区切りごとの埋め込みとスタイルを返す。"""
        flat = np.concatenate(plist)
        outs = [self._run(flat[i:i + 64]) for i in range(0, len(flat), 64)]
        return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])

    def songs(self, sids: list[str], fail_log: Path | None = None) -> tuple[list[str], np.ndarray, np.ndarray, list[int]]:
        got, plist = [], []
        for sid in sids:
            try:
                P = self.patches(self.load(sid))
                if not len(P):
                    raise ValueError("音が短く、区切りが1つもない")
            except Exception as e:  # 読めない曲は記録して飛ばす（Music4All は書き換えない）
                if fail_log:
                    with fail_log.open("a", encoding="utf-8") as f:
                        f.write(f"{sid}\t{type(e).__name__}: {e}\n")
                continue
            got.append(sid); plist.append(P)
        if not got:
            return [], np.zeros((0, 1280), np.float32), np.zeros((0, 400), np.float32), []
        E, S = self.frames(plist)
        counts = [len(P) for P in plist]
        cuts = np.cumsum([0] + counts)
        emb = np.stack([E[a:b].mean(axis=0) for a, b in zip(cuts[:-1], cuts[1:])]).astype(np.float32)
        sty = np.stack([S[a:b].mean(axis=0) for a, b in zip(cuts[:-1], cuts[1:])]).astype(np.float32)
        return got, emb, sty, counts


def sample(ids: list[str], n: int) -> list[str]:
    rng = np.random.default_rng(20261115)
    return [ids[i] for i in rng.choice(len(ids), n, replace=False)]


def main() -> None:
    global M4A, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--試し", type=int, default=0, help="この数の曲だけ動かし、1曲あたりの秒数を出す（保存しない）")
    ap.add_argument("--確かめ", type=int, default=0, help="この数の曲で、Essentia の公式の計算と同じ値になるかを見る")
    ap.add_argument("--再現", type=int, default=0, help="この数の曲を計算し直し、保存した部品の値と同じかを見る")
    ap.add_argument("--音のフォルダ", type=Path, default=M4A, help="Music4All のフォルダ（中に audios/ がある）。読むだけ")
    ap.add_argument("--出力", type=Path, default=OUT, help="部品を書くフォルダ（追試では元と別の場所にする）")
    args = ap.parse_args()
    M4A, OUT = args.音のフォルダ, args.出力
    if not (M4A / "audios").is_dir():
        raise SystemExit(f"音のフォルダが見つかりません: {M4A / 'audios'}")
    ids = all_ids()
    em = Embedder()

    if args.再現:
        pick = sample(ids, args.再現)
        got, emb, sty, _ = em.songs(pick)
        saved = {}
        for part in sorted(OUT.glob("部品_*.npz")):
            z = np.load(part)
            for k, sid in enumerate(z["ids"]):
                if sid in got:
                    saved[str(sid)] = (z["emb"][k], z["styles"][k])
        de = max(float(np.abs(saved[s][0] - emb[k]).max()) for k, s in enumerate(got))
        ds = max(float(np.abs(saved[s][1] - sty[k]).max()) for k, s in enumerate(got))
        logger.info("%d曲：保存した値との差の最大 埋め込み %.2e、スタイル %.2e", len(got), de, ds)
        return

    if args.確かめ:
        ref_e = es.TensorflowPredictEffnetDiscogs(graphFilename=str(MODEL), output="PartitionedCall:1")
        ref_s = es.TensorflowPredictEffnetDiscogs(graphFilename=str(MODEL), output="PartitionedCall:0")
        pick = sample(ids, args.確かめ)
        got, emb, sty, _ = em.songs(pick)
        de = ds = 0.0
        for k, sid in enumerate(got):
            a = em.load(sid)
            de = max(de, float(np.abs(np.asarray(ref_e(a)).mean(axis=0) - emb[k]).max()))
            ds = max(ds, float(np.abs(np.asarray(ref_s(a)).mean(axis=0) - sty[k]).max()))
        logger.info("%d曲：埋め込みの差の最大 %.2e、スタイルの差の最大 %.2e（0に近ければ同じ計算）", len(got), de, ds)
        return

    if args.試し:
        pick = sample(ids, args.試し)
        t = time.monotonic()
        em.songs(pick)
        dt = (time.monotonic() - t) / len(pick)
        logger.info("1曲あたり %.3f 秒。全 %d 曲で約 %.1f 時間", dt, len(ids), dt * len(ids) / 3600)
        return

    OUT.mkdir(parents=True, exist_ok=True)
    meta = OUT / "設定.json"
    if not meta.exists():
        meta.write_text(json.dumps({
            "started": datetime.now().isoformat(timespec="seconds"), "essentia": essentia.__version__,
            "model": MODEL.name, "model_sha256": sha256(MODEL), "sample_rate": SR, "resample_quality": 4,
            "frames": "512点・256点ずらし・startFromZero=False", "patch": "128フレーム・62ずらし・最後の端は捨てる",
            "pooling": "区切りの平均", "n_songs": len(ids), "ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
            "chunk": CHUNK,
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    fail = OUT / "失敗.tsv"
    for c in range(0, len(ids), CHUNK):
        part = OUT / f"部品_{c // CHUNK:05d}.npz"
        if part.exists():
            continue
        t = time.monotonic()
        got, emb, sty, nfr = [], [], [], []
        for b in range(c, min(c + CHUNK, len(ids)), 50):  # 50曲ずつ詰めて通す
            g, e, s, n = em.songs(ids[b:min(b + 50, c + CHUNK)], fail)
            got += g; emb.append(e); sty.append(s); nfr += n
        np.savez(part, ids=np.array(got), emb=np.concatenate(emb), styles=np.concatenate(sty), n_frames=np.array(nfr))
        logger.info("%d / %d 曲（この1000曲に %.0f 秒）", min(c + CHUNK, len(ids)), len(ids), time.monotonic() - t)
    logger.info("終わりました：%s", OUT)


if __name__ == "__main__":
    main()
