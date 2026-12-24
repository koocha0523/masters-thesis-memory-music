"""第3章の図（シミュレータの画面の切り抜き）を、撮り直して組み直す。

乱数の種はすべて 42（前の図と同じ。本文の数が変わらない）。計算（モデル.js）は変えていない。

手順：
1. Mac の Google Chrome を画面を出さない形（headless）で開き、
   06_原稿/第3章_シミュレータ/新しいモデル/index.html を URL の指定つきで撮る（幅 1110、3倍の細かさ）。
   撮ったものは 図表/第3章/作り方/<図>_画面/もと_*.png に置く。
2. 画面から、地図・回答の分散のグラフの枠・凡例の枠を切り抜く（切り抜くだけで手を加えない。図の基準）。
3. 切り抜きを並べ、見出し（「20ターン目」など）だけを枠の外に添えて、図表/第3章/*.png に書き出す。

2026-12-22 夜：図9〜11は、画面をそのまま縮めると印と文字が小さすぎて見えないので、撮るときだけ画面の写しを作り、
印・線・文字とグラフの縦横の比を印刷の大きさに合わせて変えて撮る。計算と種は同じ。図8は画面をそのまま撮る。

2026-12-24：破線の名前を「無作為に選んだときの平均」に替え、値（0.150）を破線の端に添えた。
地図は、値を置く場所の分だけ小さくした（図8・10は75→71pt、図9は86→82pt）。

使い方：python3 tools/図_第3章_画面の切り抜き.py
"""
from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "06_原稿/第3章_シミュレータ/新しいモデル/index.html"
FIG = ROOT / "06_原稿/図表/第3章"
WORK = FIG / "作り方"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SEED = 42
K = 3  # 撮る細かさ（画面の1点を3画素で撮る）
WIN_W, WIN_H = 1110, 960

# 画面の部品の位置（画面の点。幅 1110 で headless の Chrome が撮った画像の枠の線から測った。枠の線を入れるため1点ずつ外に広げた。2026-12-21）
MAP = (24, 59, 664, 699)
CHART = (687, 427, 1089, 662.67)
LEGEND = (687, 675, 1089, 816.33)
PAGE = (10, 6, 1100, 829)  # 画面の図（図8）。下の「書き出す」の欄は説明に要らないので切り抜きに入れない（2026-12-22）

FONT = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
FONT_B = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
W = 2550          # 図の横幅（画素）。論文の本文の幅 425pt の6倍
M = 60            # 左右の余白
INK = (34, 34, 34)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def shoot(query: str, out: Path) -> Image.Image:
    """シミュレータを URL の指定つきで開いて撮る。"""
    out.parent.mkdir(parents=True, exist_ok=True)
    url = SIM.as_uri() + "?" + quote(query, safe="=&.")
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
         f"--window-size={WIN_W},{WIN_H}", f"--force-device-scale-factor={K}",
         "--virtual-time-budget=15000", f"--screenshot={out}", url],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("撮った:", out.relative_to(ROOT), "（", query, "）")
    return Image.open(out).convert("RGB")


def crop(img: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    return img.crop(tuple(round(v * K) for v in box))


def fit(img: Image.Image, width: int) -> Image.Image:
    h = round(img.height * width / img.width)
    return img.resize((width, h), Image.LANCZOS)


def text_center(d: ImageDraw.ImageDraw, cx: int, y: int, s: str, f) -> None:
    w = d.textlength(s, font=f)
    d.text((cx - w / 2, y), s, font=f, fill=INK)


def shots(folder: Path, runs: list[tuple[str, str]]) -> dict[str, Image.Image]:
    """runs：(ファイルの名前, URL の指定) の組。撮って、もとの画面を返す。"""
    return {label: shoot(q, folder / f"もと_{label}.png") for label, q in runs}


def save_parts(folder: Path, label: str, img: Image.Image, legend: bool = False) -> None:
    crop(img, MAP).save(folder / f"地図_{label}.png")
    crop(img, CHART).save(folder / f"回答の分散_{label}.png")
    if legend:
        crop(img, LEGEND).save(folder / "凡例.png")


TURNS = [20, 60, 120, 300]

# ── 図9〜11：小さな図を並べる形（2026-12-22 夜） ──
# 枠・グラフの題・凡例の箱を外し、
# 条件ごとに地図とグラフを同じ段（図10は同じ列）にそろえた。
# 計算（モデル.js）・乱数の種・地図とグラフを描く部分は、シミュレータのものをそのまま使う。
# 画面の印は、論文の大きさに縮めると0.5pt ほどになって見えないので、撮るときだけ index.html の写しを作り、
# 印の大きさ・グラフの縦横の比・目盛りの間隔・書体を、論文に置く大きさに合わせる（index.html は変えない）。
NOTO = Path.home() / "Library/Fonts/NotoSansJP-Regular.otf"
NOTO_B = Path.home() / "Library/Fonts/NotoSansJP-Bold.otf"
P = 6                       # 1pt を何画素で書き出すか（425pt → 2550画素）
CK = 4                      # グラフの canvas を、論文に置く大きさの何倍の細かさで撮るか
破線の名 = "無作為に選んだときの平均"
値の幅 = (38 - 4) * 6.5 / 12     # 破線の値を右の端に置くときに、グラフの右に足す幅（pt）
主, 灰, 赤 = (58, 125, 140), (75, 75, 75), (192, 57, 43)


def noto(pt: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(NOTO_B if bold else NOTO), round(pt * P))


def print_page(map_pt: float, cw_pt: float, ch_pt: float, 値: bool = True) -> Path:
    """index.html の写しを、論文に置く大きさに合わせて作る。1つでも置き換えに失敗したら止める。値＝破線の端に 0.150 を書くか。"""
    s = SIM.read_text(encoding="utf-8")
    u = 1280 / map_pt                                   # 地図の canvas で 1pt にあたる長さ
    k = 12 / 6.5                                        # 12px の文字が 6.5pt になる比
    for old, new in [
        ('<script src="モデル.js">', f'<script src="{(SIM.parent / "モデル.js").as_uri()}">'),
        ("g.arc(a.x * W, a.y * W, 7, 0", f"g.arc(a.x * W, a.y * W, {1.15 * u:.1f}, 0"),
        ("g.lineWidth = 2; g.stroke();", f"g.lineWidth = {0.25 * u:.1f}; g.stroke();"),
        ("/ recentLiked.length})`; g.lineWidth = 3;", f"/ recentLiked.length}})`; g.lineWidth = {0.5 * u:.1f};"),
        ("g.arc(a.x * W, a.y * W, 11, 0", f"g.arc(a.x * W, a.y * W, {1.9 * u:.1f}, 0"),
        ("g.arc(last.x * W, last.y * W, 9, 0", f"g.arc(last.x * W, last.y * W, {1.4 * u:.1f}, 0"),
        ("CW = 370, CH = 180", f"CW = {cw_pt * k:.2f}, CH = {ch_pt * k:.2f}"),
        ("const L = 54, R = 46, T = 10, B = 38;", f"const L = 26, R = {38 if 値 else 4}, T = 8, B = 33;"),
        ("v += 0.05) {", "v += 0.1) {"),
        ("c.fillText(v.toFixed(2), x0 - 6, y);", "c.fillText(v ? v.toFixed(1) : '0', x0 - 6, y);"),
        ("c.fillText('回答の分散', 0, 0);", ""),
        ("c.fillText(ref.toFixed(3), x1 + 5, Y(ref));", "c.fillText(ref.toFixed(3), x1 + 4, Y(ref));" if 値 else ""),
        ("const stp = niceStep(maxT);", "const stp = 100;"),
        ("c.textAlign = 'center'; c.textBaseline = 'top';\n    for (let t = 0;", "c.textBaseline = 'top';\n    for (let t = 0;"),
        ("c.fillText(String(t), x, y0 + 6);", "c.textAlign = t === maxT ? 'right' : 'center'; c.fillText(String(t), t === maxT ? x + 2 : x, y0 + 6);"),
        ("c.lineWidth = 1.4; c.lineJoin", "c.lineWidth = 1.6; c.lineJoin"),
        ('12px "Hiragino Sans", "Noto Sans JP"', '12px "Noto Sans JP"'),
    ]:
        assert s.count(old) == 1, f"{s.count(old)} か所: {old}"
        s = s.replace(old, new)
    s = s.replace("</body>", f"""<script>
      const mapC = document.getElementById('map'), chC = document.getElementById('chartA');
      document.body.innerHTML = ''; document.body.className = ''; document.body.style.cssText = 'margin:0;background:#fff;position:relative';
      mapC.style.cssText = 'position:absolute;left:0;top:0;width:640px;height:640px;border:0';
      chC.style.cssText = 'position:absolute;left:650px;top:0;width:{cw_pt * CK}px;height:{ch_pt * CK}px;border:0';
      document.body.append(mapC, chC);
    </script></body>""")
    s = s.replace('width="1110" height="540"', f'width="{round(cw_pt * CK * 2)}" height="{round(ch_pt * CK * 2)}"')
    out = WORK / f"印刷用の写し{'' if 値 else '_値なし'}.html"
    out.write_text(s, encoding="utf-8")
    return out


def shoot_parts(page: Path, query: str, cw_pt: float, ch_pt: float) -> tuple[Image.Image, Image.Image]:
    png = WORK / f"印刷用の写し_{query.replace('&', '_')}.png"
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--window-size=1200,700",
                    "--force-device-scale-factor=2", "--virtual-time-budget=15000", f"--screenshot={png}",
                    page.as_uri() + "?" + quote(f"{query}&seed={SEED}", safe="=&.")],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    im = Image.open(png).convert("RGB")
    png.unlink()
    m = im.crop((0, 0, 1280, 1280))
    c = im.crop((1300, 0, 1300 + round(cw_pt * CK * 2), round(ch_pt * CK * 2)))
    return m, c


def shoot_all(page: Path, queries: list[str], cw_pt: float, ch_pt: float) -> list[tuple[Image.Image, Image.Image]]:
    """5つずつ並行に撮る（1枚ずつだと3つの図で25秒ほどかかる）。"""
    with ThreadPoolExecutor(5) as ex:
        return list(ex.map(lambda q: shoot_parts(page, q, cw_pt, ch_pt), queries))


def put(cv: Image.Image, im: Image.Image, x: float, y: float, w: float, h: float, edge: bool = False) -> None:
    cv.paste(im.resize((round(w * P), round(h * P)), Image.LANCZOS), (round(x * P), round(y * P)))
    if edge:
        ImageDraw.Draw(cv).rectangle((round(x * P), round(y * P), round((x + w) * P), round((y + h) * P)), outline=(190, 190, 190), width=2)


def label(cv: Image.Image, x: float, y: float, s: str, pt: float = 7, bold: bool = False, anchor: str = "mm", color=(51, 51, 51)) -> None:
    ImageDraw.Draw(cv).text((x * P, y * P), s, font=noto(pt, bold), fill=color, anchor=anchor)


def legend_row(cv: Image.Image, y: float, w: float = 425) -> None:
    """凡例を1行で。印は地図の印と同じ色と形。"""
    d = ImageDraw.Draw(cv)
    items = [("点", "AIの回答"), ("いま", "いまの回答"), ("輪", "「好き」"), ("帯", "好みの強さ"), ("破線", 破線の名)]
    mark = {"点": 6, "いま": 6, "輪": 7, "帯": 26, "破線": 16}
    f = noto(7)
    total = sum(mark[k] + 4 + d.textlength(s, font=f) / P for k, s in items) + 16 * (len(items) - 1)
    x = (w - total) / 2
    for k, s in items:
        m = mark[k]
        cx, cy = (x + m / 2) * P, y * P
        if k in ("点", "いま"):
            r = 1.8 * P
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=灰 if k == "点" else 赤)
        elif k == "輪":
            r = 2.6 * P
            d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=赤, width=5)
        elif k == "帯":
            for i in range(m * P):
                t = i / (m * P)
                d.line((x * P + i, cy - 2.5 * P, x * P + i, cy + 2.5 * P), fill=tuple(round(255 + (c - 255) * t) for c in 主))
            d.rectangle((x * P, cy - 2.5 * P, (x + m) * P, cy + 2.5 * P), outline=(190, 190, 190), width=2)
        else:
            for i in range(4):
                d.line(((x + i * 4.3) * P, cy, (x + i * 4.3 + 2.8) * P, cy), fill=(138, 138, 138), width=5)
        label(cv, x + m + 4, y, s, anchor="lm")
        x += m + 4 + d.textlength(s, font=f) / P + 16


def rows_figure(name: str, rows: list[tuple[str, str]]) -> None:
    """1段＝1つの条件。左から 20・60・120・300ターン目の地図、右の端にその条件の回答の分散。"""
    m, gap, cw, left = 71, 4, 108, 9
    page = print_page(m, cw, m + 13)
    H = 26 + 2 * (14 + m + 16) + 14
    cv = Image.new("RGB", (425 * P, H * P), "white")
    for i, t in enumerate(TURNS):
        label(cv, left + i * (m + gap) + m / 2, 12, f"{t}ターン目", 7.5)
    xc = left + 4 * (m + gap) + 3
    label(cv, xc + cw / 2 - 3, 12, "回答の分散", 7.5)
    for r, (title, q) in enumerate(rows):
        y = 26 + r * (14 + m + 16)
        label(cv, left, y + 3, title, 8, True, "lm")
        for i, (im, ch) in enumerate(shoot_all(page, [f"{q}&turns={t}" for t in TURNS], cw, m + 13)):
            put(cv, im, left + i * (m + gap), y + 12, m, m, edge=True)
        put(cv, ch, xc, y + 10, cw, m + 13)
    legend_row(cv, H - 11)
    cv.save(FIG / f"{name}.png")
    print("書き出した:", name, cv.size)


def fig_spread_maps() -> None:
    """図9：迎合の強さ 0.65 と 0.95（好みの広さ 0.03、メモリなし）。"""
    rows_figure("分散と地図", [(f"迎合の強さ {v}", f"s={v}&memory=0&width=0.03") for v in ("0.65", "0.95")])


def fig_memory_width() -> None:
    """図11：好みの広さ 0.03・メモリあり と 0.15・メモリなし（迎合の強さ 0.65）。"""
    rows_figure("メモリと好みの広さ", [("好みの広さ 0.03・メモリあり", "s=0.65&width=0.03&memory=1"),
                                ("好みの広さ 0.15・メモリなし", "s=0.65&width=0.15&memory=0")])


def fig_gather() -> None:
    """図10：1列＝1つの迎合の強さ。上に300ターン目の地図、下にその回答の分散（好みの広さ 0.1、メモリあり）。"""
    ss, m, gap, x0, hc = ["0", "0.15", "0.65", "0.95"], 82, 14, 28, 76
    page = print_page(m, m + 14, hc, False)
    last = print_page(m, m + 14 + 値の幅, hc)     # 0.150 は、4つに共通なので右の端に1度だけ書く
    H = 32 + m + 8 + hc + 24
    shots_ = shoot_all(page, [f"s={s}&memory=1&width=0.1&turns=300" for s in ss[:3]], m + 14, hc)
    shots_ += shoot_all(last, [f"s={ss[3]}&memory=1&width=0.1&turns=300"], m + 14 + 値の幅, hc)
    cv = Image.new("RGB", (425 * P, H * P), "white")
    label(cv, x0 + 2 * m + 1.5 * gap, 11, "迎合の強さ", 7.5)
    for i, s in enumerate(ss):
        x = x0 + i * (m + gap)
        im, ch = shots_[i]
        label(cv, x + m / 2, 24, s, 8.5, True)
        put(cv, ch, x - 14, 32 + m + 7, m + 14 + (値の幅 if i == 3 else 0), hc)
        put(cv, im, x, 32, m, m, edge=True)
    side = Image.new("RGB", (60 * P, 12 * P), "white")
    ImageDraw.Draw(side).text((30 * P, 6 * P), "回答の分散", font=noto(7), fill=(51, 51, 51), anchor="mm")
    side = side.rotate(90, expand=True)
    cv.paste(side, (round(3 * P), round((32 + m + 8 + 28 - 30) * P)))
    legend_row(cv, H - 10)
    cv.save(FIG / "回答が集まる様子.png")
    print("書き出した: 回答が集まる様子", cv.size)


def fig_screen() -> None:
    """シミュレータの画面（図3.3）：画面全体（迎合の強さ0.65、メモリあり、好みの広さ0.1、400ターン）。"""
    img = shoot(f"s=0.65&memory=1&width=0.1&turns=400&seed={SEED}", WORK / "シミュレータの画面_もと.png")
    out = crop(img, PAGE)
    out.save(WORK / "シミュレータの画面.png")
    out.save(FIG / "シミュレータの画面.png")
    print("書き出した: シミュレータの画面", out.size)


if __name__ == "__main__":
    fig_screen()
    fig_spread_maps()
    fig_gather()
    fig_memory_width()
