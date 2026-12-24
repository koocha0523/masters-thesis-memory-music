#!/bin/bash
# 実験2（課題2のメモリを M5 に固定した追加実験）を動かす（2026-12-01）。

#   ./実験2/実験2.sh 始める        実験2を起動し、外からの入口（ngrok）を開く。参加者に配るURLを出す
#   ./実験2/実験2.sh ローカル      入口なしで起動する（このPCの中だけで試すとき）
#   ./実験2/実験2.sh 止める        実験2のサーバー・入口・眠らない設定を止める（AI は止めない）
#   ./実験2/実験2.sh ようす        動いているか、配るURL、集まった人数を見る
#   ./実験2/実験2.sh M5を確かめる  課題2に入るメモリが選んだものか、筆者が確かめるファイルを作る（中身は画面に出さない）

# 実験1との違い（設定_実験2.toml の先頭に全部書いてある）：記録・状態・割り付け表の場所、ポート 8767、
# 課題2は全員 M5、最後の質問が1問多い、コミュニティごとの案内のURL（?c=1 / ?c=2）。AIの設定・曲・時間・画面は実験1と同じ。
# 注意：実験1の ./init.sh を直接動かさない（実験1の設定で動いてしまう）。デモ版とは同時に動かせない（止めるとき両方止まる）。
set -u
D="$(cd "$(dirname "$0")" && pwd)"
APP="$(cd "$D/.." && pwd)"
export PILOT_CONFIG="$APP/設定_実験2.toml"
export MEMSWAP_RUN="実行中_実験2"
PORT=8767
say() { printf '%s\n' "$*"; }

urls() {
  local u; u="$(cat "$APP/$MEMSWAP_RUN/トンネルのURL.txt" 2>/dev/null)"
  [ -n "$u" ] || { say "外からの入口は開いていません"; return; }
  say "参加者に配るURL（コミュニティごとに違う。末尾まで写す）："
  say "  ① 新しいコミュニティ                 $u/?c=1"
  say "  ② 実験1から流入の可能性があるコミュニティ $u/?c=2"
}

cd "$APP" || exit 1
case "${1:-}" in
  始める|start)
    "$APP/init.sh" || exit 1
    grep -q "伏せた番号 M5：対応表とメモリの文章を確かめた" "$APP/$MEMSWAP_RUN/server.log" \
      && say "課題2のメモリ：伏せた番号 M5 を対応表で確かめた（ID と中身は出さない）" \
      || say "【注意】M5 の確かめの行が server.log にありません"
    say ""; urls
    ;;
  ローカル|local)
    "$APP/init.sh" ローカル || exit 1
    say "このPCの中だけ: http://127.0.0.1:$PORT/?c=1"
    ;;
  止める|stop)
    "$APP/init.sh" 停止
    ;;
  ようす|status)
    curl -fs "127.0.0.1:$PORT/" >/dev/null && say "実験2: 動いている" || say "実験2: 止まっている"
    urls
    uv run --quiet python tools/人数を数える.py
    ;;
  M5を確かめる)
    uv run --quiet python "$D/M5を確かめる.py"
    ;;
  *) sed -n 2,13p "$0" ;;
esac
