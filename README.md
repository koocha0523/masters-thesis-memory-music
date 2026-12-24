# 修士論文「生成AIとの対話が利用者の探索行動に及ぼす影響に関する研究」のソースコード

千葉大学大学院 修士論文（2026年度）で用いたプログラムと、文を含まない表です。論文の補遺G（ソースコード）から参照しています。

> **公開していないもの**：メモリの文、被験者が書いたプロンプト、AIの回答の文、AIが生成した検索クエリ、実験の記録（生データ）、
> Music4All の楽曲データ（曲の一覧と音）。メモリの提供者・被験者との約束と、データの使用許諾によります。
> そのため、このリポジトリだけでは、論文の数値のすべてを計算し直すことはできません。手順と計算の中身を確かめるためのものです。

## フォルダ

| フォルダ | 中身 | 論文 |
|---|---|---|
| `sim/` | ユーザーとAIが相互に影響し合う様子を表す理論モデルのシミュレーション（JavaScript。`index.html` をブラウザで開く） | 第3章 |
| `experiment_tool/` | 実験1・2で被験者が使った道具。手元の PC で動く生成AIと対話してカフェの BGM を選ぶ Web アプリ（FastAPI＋HTML/JS） | 第4・5章 |
| `experiment_tool/文面/` | 被験者に見せた説明・同意の文と質問、システムプロンプトと決まった文、カフェの画像 | 第4章、補遺A・B・C |
| `analysis/` | 実験1〜3の分析。`実験3_流す.py` は、実験3でプロンプトを入れてAIに回答させたプログラム | 第4〜6章、補遺D・E・F |
| `figures/` | 論文のグラフと地図を描くプログラム | 第3〜6章 |
| `data/` | 分析に用いた表のうち、文を含まないもの（列の意味は `data/README.md`） | 第5・6章 |

### `analysis/` の主なプログラム

| すること | プログラム |
|---|---|
| 記録から表を書き出す | `書き出す.py` |
| 曲の地図（主成分分析）を作る、検算する | `手法_PCA.py`、`主成分分析の検算.py` |
| 地図の候補として調べた、ほかの手法 | `手法_SOM_作り直し.py`、`手法_UMAP.py`、`手法_コレスポンデンス分析.py`（数量化理論III類）、`R/supersom.R` |
| ジャンル名の割合を数える | `ジャンル名で置き換える数*.py`、`数え直し_同じ曲は1回と観察5の起点_2026-12-22.py` |
| 実験1・2の分析 | `実験1_*.py`、`実験2_*.py` |
| 補遺Fの検定（t検定・U検定・共分散分析）を計算する | `補遺F_検定.py` |
| 実験3の実行と分析 | `実験3_流す.py`（プロンプトは `実験3_プロンプトの文例.toml`）、`実験3_主の比べ.py`、`実験3_地図の上の誘導ベクトル.py` |
| メモリの選び方（事前の試し） | `事前の試し/`、`事前の試しの分析.py`、`メモリ8人を選ぶ.py`、`地図_音.py`、`地図_音/` |

`Uマトリクス_*.py`、`手法_SOM_ESOM.py`、`実験2_UMATに全曲を置く.py`、`実験3_UMATに曲を置く.py` は、分析の途中で用いたものです。論文の図と結果には用いていません。

### `figures/` のプログラム

| 論文の図 | プログラム |
|---|---|
| 第3章（図5〜8） | `図_第3章_画面の切り抜き.py` |
| 第4章（図16、図18、図19〜22） | `図_第4章_課題の画面.py`、`図_第4章_全曲の地図.py`、`図_第4章_観点の表し方.py` |
| 第5章（図23〜32） | `図_見直し_第5〜7章.py` |
| 第6章（図33〜37） | `図_第6章_第5章にそろえる案.py` |

`図_見直し_第5〜7章.py` は、`図_過程_流し込み用.py` と `図_第5〜7章_流し込み用.py` の部品を読み込んで使います。
`図_データの図_落ち着いた8色.py` は、メモリごとに色を分けた図を、論文と同じ8色で描きます（`SVGを整える.py` を読み込みます）。
論文の図は、このプログラムで描いたあとに、画像の編集ソフトで字の大きさ・線・余白をそろえました。そのため、描かれる図の見た目は、論文と少し違います。
プログラムの中の図の番号は、書いたときのもので、論文の番号と違うことがあります。
説明のための図（図3・4や、図38〜40など）は、画像の編集ソフトで描いたので、プログラムはありません。
図32（検索クエリの語の出どころ）に書いた、被験者のプロンプトと検索クエリは、公開していないので、仮の文字に置き換えています。

### 名前の読み替え

- プログラムの中の **M05（M5）** は、実験を行ったときの伏せた番号で、論文の **M08** にあたります。`data/実験2/参加者.csv` の `memory_blind` の M5 も同じです。
  `data/実験3/` の表と、`data/実験1/` の `memory_id` は、論文と同じ番号です。
- プログラムの中の「参加者」「協力者」「往復・回」「頼み」「区画」は、論文の「被験者」「メモリの提供者」「ターン」「プロンプト」「クラスタ」です。

## 動かし方（目安）

シミュレータは、`sim/index.html` をブラウザで開けば動きます。

ほかのプログラムには Python 3.11 以上と [uv](https://docs.astral.sh/uv/) を使います。

```bash
cd experiment_tool && uv sync
```

```bash
cd analysis && uv sync
```

- 実験の道具は、`設定.toml` の `[paths]` に、各自のメモリ・記録・Music4All の場所を書いてから起動します。
- 分析と図のプログラムは、研究を行ったときのフォルダの並びのまま載せています。動かすには、プログラムの中の入力の場所を書き換え、[Music4All](https://sites.google.com/view/contact4music4all) を提供元の許諾のもとで入手する必要があります。
- 注釈にある `05_分析と結果/…`、`04_実験/…` などは、研究を行ったときのフォルダの場所で、このリポジトリにはありません。

## English summary

Source code for a master's thesis (Chiba University, 2026) on how the memory feature of a generative AI
shapes music recommendation. It contains the simulation (`sim/`, ch. 3), the web-based experiment tool used
with participants (`experiment_tool/`, ch. 4–5), the analysis scripts for Experiments 1–3 (`analysis/`, ch. 4–6),
the plotting scripts (`figures/`), and text-free tables (`data/`, ch. 5–6).
Memory texts, participants' prompts, AI responses, search queries, raw logs and the Music4All audio/metadata are **not**
included, for privacy and licensing reasons, so not every number in the thesis can be regenerated from this repository alone.
Most identifiers and comments are in Japanese.
