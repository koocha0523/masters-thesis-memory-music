#!/bin/bash
# パイロット版を起動する（Ollama → llama-server（Vega 64）→ 実験のサーバー → 眠らない設定 → 外からの入口（ngrok と Tailscale Funnel。設定.toml の [tunnel] kind））。最後に壊れていないかを確かめる。

#   ./init.sh          起動して確かめる（トンネルあり。外から入れるURLが出る）
#   ./init.sh ローカル  トンネルなしで起動する（このPCの中だけで試すとき）。英字で ./init.sh local でもよい
#   ./init.sh 停止      サーバー・トンネル・眠らない設定を止める（Ollama と llama-server は止めない。読んだ結果の保存を残すため）。英字で ./init.sh stop でもよい
#   llama-server も止めるとき: kill "$(cat 実行中/llama.pid)"

# 新しい会話は、まずこれを動かして、壊れていないかを確かめる。
set -u
cd "$(dirname "$0")"
RUN="${MEMSWAP_RUN:-実行中}"   # 2026-11-30：デモ版（デモ/デモ.sh）は別の置き場所を使う。ふつうは 実行中
mkdir -p "$RUN"

say() { printf '%s\n' "$*"; }
fail() { say "【止まりました】$*"; exit 1; }

stop_all() {
  for f in server tunnel caffeinate ngrok; do
    if [ -f "$RUN/$f.pid" ]; then kill "$(cat "$RUN/$f.pid")" 2>/dev/null && say "止めた: $f"; rm -f "$RUN/$f.pid"; fi
  done
  pkill -f "python3 -m app.main" 2>/dev/null  # uv の下で動くサーバー本体も止める
  # 実験をしていないときは、外から入れないようにする（Tailscale 自体は動かしたまま）
  if [ -n "${TS_SOCK:-}" ] && [ -S "$TS_SOCK" ]; then
    tailscale --socket="$TS_SOCK" funnel reset >/dev/null 2>&1 && say "止めた: 外からの入口（Funnel）"
  fi
  rm -f "$RUN/トンネルのURL.txt"
}

# ---- 設定ファイルから値を読む ----
read -r PORT NUM_PAR NUM_CTX MODEL TS_DIR KIND NGROK_BIN < <(uv run --quiet python -c '
import os
from app.config import load_config
c = load_config(); t = c.raw["tunnel"]
print(c.port, c.num_parallel, c.num_ctx, c.model, os.path.expanduser(t["tailscale_state_dir"]), t.get("kind", "tailscale"), t.get("ngrok_binary", "-"))') || fail "設定.toml を読めません"
TS_SOCK="$TS_DIR/tailscaled.sock"

if [ "${1:-}" = "停止" ] || [ "${1:-}" = "stop" ]; then stop_all; exit 0; fi
say "設定: モデル $MODEL / 同時処理 $NUM_PAR / 文脈の長さ $NUM_CTX / ポート $PORT"

# ---- 1. Ollama（外部のクラウドを使わない設定で） ----
OLLAMA_ENV=(OLLAMA_NO_CLOUD=1 OLLAMA_CONTEXT_LENGTH="$NUM_CTX" OLLAMA_NUM_PARALLEL="$NUM_PAR" OLLAMA_HOST=127.0.0.1:11434)
PID=$(pgrep -f "ollama serve" | head -1)
if [ -n "$PID" ] && ! ps eww -p "$PID" | grep -q "OLLAMA_NO_CLOUD=1"; then
  say "動いている Ollama が OLLAMA_NO_CLOUD=1 なしで起動されているので、起動し直します"
  kill "$PID"; sleep 2; PID=""
fi
if [ -z "$PID" ]; then
  if pgrep -xq "Ollama"; then fail "Ollama のアプリが動いています。メニューバーの Ollama を終了してから、もう一度動かしてください"; fi
  env "${OLLAMA_ENV[@]}" nohup ollama serve > "$RUN/ollama.log" 2>&1 &
  for _ in $(seq 1 20); do curl -fs 127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
fi
VER=$(curl -fs 127.0.0.1:11434/api/version) || fail "Ollama が応答しません（$RUN/ollama.log を見る）"
PID=$(pgrep -f "ollama serve" | head -1)
ps eww -p "$PID" | grep -q "OLLAMA_NO_CLOUD=1" || fail "Ollama に OLLAMA_NO_CLOUD=1 が入っていません"
say "1. Ollama: ${VER}（OLLAMA_NO_CLOUD=1 を確認）"
ollama list | awk '{print $1}' | grep -qx "$MODEL" || fail "モデル $MODEL がありません。ollama pull $MODEL で取ってください"
say "   モデル: $MODEL あり"
# 控えの Ollama には、モデルを先に読ませない（2026-11-18：本番の llama-server と両方をメモリに置くと足りなくなり、AIが大きく遅くなったため）。
# 読み込まれていれば下ろす。llama-server が失敗したときだけ、その場で読み込んで使う
curl -fs 127.0.0.1:11434/api/generate -d "{\"model\":\"$MODEL\",\"keep_alive\":0}" >/dev/null \
  && say "   控えはメモリに置かない（llama-server が失敗したときだけ読み込む）"

# ---- 1-2. llama-server（本番のAI。研究室のPCのグラフィックス Vega 64 で動かす。設定.toml の [llama_server]） ----
LLAMA=$(uv run --quiet python -c '
from app.config import load_config
c = load_config(); l = c.llama
if l:
    port = l.url.rsplit(":", 1)[1]
    print(l.url, l.device, l.binary, " ".join([
        "--model", str(l.model_file), "--port", port, "--host", "127.0.0.1", "--no-webui", "--jinja",
        "-c", str(c.num_ctx), "-np", str(c.num_parallel), "-t", str(l.threads), "-lm", "none", "-ngl", "99",
        "--n-cpu-moe", str(l.n_cpu_moe), "--swa-full", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
        "--spec-draft-model", str(l.mtp_file), "--cache-ram", str(l.cache_ram_mib)]))') || fail "設定.toml の [llama_server] を読めません"
if [ -n "$LLAMA" ]; then
  read -r L_URL L_DEV L_BIN L_ARGS <<< "$LLAMA"
  [ -x "$L_BIN" ] || fail "llama-server がありません: $L_BIN（速さの試し_Vega64/README.md の組み立て方）"
  if ! curl -fs "$L_URL/health" >/dev/null; then
    # 動いていなければ起動する（動いていれば、読んだ結果の保存を残すため、そのまま使う）。起動して最初の1回は Vega 64 用の部品を作るので20秒ほど余計にかかる
    # GGML_METAL_NO_ZEROCOPY=1：Vega 64 とメモリのあいだの写しを「仮置きの領域を通す」形にする（改良版への直しと組み合わせて使う）。
    # これがないと、連続運転で20〜50分ほどで止まる・落ちることが3回あった。あると2時間・752回で一度も止まらなかった（研究室のPCでAIを速くする検討.md 8-8）
    # shellcheck disable=SC2086
    GGML_METAL_NO_ZEROCOPY=1 GGML_METAL_DEVICE="$L_DEV" nohup "$L_BIN" $L_ARGS < /dev/null > "$RUN/llama.log" 2>&1 &
    echo $! > "$RUN/llama.pid"
    for _ in $(seq 1 150); do curl -fs "$L_URL/health" >/dev/null && break; sleep 2; done
  fi
  curl -fs "$L_URL/health" >/dev/null || fail "llama-server が起動しません（$RUN/llama.log を見る）。設定.toml の [llama_server] の enabled = false にすると、Ollama だけで動かせます"
  say "1-2. llama-server: $L_URL で応答（グラフィックス: $L_DEV）。止まったときは1回ごとに Ollama へ自動で切り替える"
fi

# ---- 2. 実験のサーバー ----
stop_all >/dev/null
nohup uv run python -m app.main > "$RUN/server.log" 2>&1 &
echo $! > "$RUN/server.pid"
for _ in $(seq 1 40); do curl -fs "127.0.0.1:$PORT/" >/dev/null && break; sleep 1; done
curl -fs "127.0.0.1:$PORT/" >/dev/null || fail "サーバーが起動しません（$RUN/server.log を見る）"
say "2. サーバー: http://127.0.0.1:$PORT で応答（$(grep -o '曲 [0-9]* / メモリ [0-9]*件' "$RUN/server.log" | tail -1)）"

# ---- 3. PCを眠らせない（サーバーが動いているあいだ） ----
caffeinate -dimsu -w "$(cat "$RUN/server.pid")" >/dev/null 2>&1 &
echo $! > "$RUN/caffeinate.pid"
say "3. 眠らない設定: caffeinate を起動"

# ---- 4. トンネル（Tailscale Funnel。外から入るためのURL） ----
if [ "${1:-}" = "ローカル" ] || [ "${1:-}" = "local" ]; then
  say "4. トンネル: 起動しない（ローカル）"
else
 if [ "$KIND" = "tailscale" ] || [ "$KIND" = "both" ]; then
  command -v tailscale >/dev/null || fail "Tailscale がありません。brew install tailscale で入れてください（移植の手順.md）"
  if ! tailscale --socket="$TS_SOCK" status >/dev/null 2>&1; then
    mkdir -p "$TS_DIR"
    nohup tailscaled --tun=userspace-networking --statedir="$TS_DIR" --socket="$TS_SOCK" --port=0 > "$RUN/tailscaled.log" 2>&1 &
    for _ in $(seq 1 20); do tailscale --socket="$TS_SOCK" status >/dev/null 2>&1 && break; sleep 1; done
  fi
  tailscale --socket="$TS_SOCK" status >/dev/null 2>&1 || fail "Tailscale にログインしていません。tailscale --socket=$TS_SOCK up を動かし、出たURLでログインしてください"
  tailscale --socket="$TS_SOCK" funnel --bg "http://127.0.0.1:$PORT" > "$RUN/funnel.log" 2>&1 \
    || fail "Funnel を始められません（$RUN/funnel.log を見る。初めてなら、出たURLで Funnel を有効にする）"
  HOST=$(tailscale --socket="$TS_SOCK" status --json | python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))')
  URL="https://$HOST"
  echo "$URL" > "$RUN/トンネルのURL.txt"
  # このPCのルーターが新しい名前を引けないことがあるので、名前の引き方を DNS over HTTPS で確かめてから直接つなぐ
  IP=$(curl -s -m 15 -H "accept: application/dns-json" "https://cloudflare-dns.com/dns-query?name=$HOST&type=A" \
       | python3 -c 'import json,sys; a=[x["data"] for x in json.load(sys.stdin).get("Answer",[]) if x.get("type")==1]; print(a[0] if a else "")')
  OK=""
  for _ in $(seq 1 30); do
    if [ -n "$IP" ]; then R=$(curl -s -m 20 --resolve "$HOST:443:$IP" "$URL/"); else R=$(curl -s -m 20 "$URL/"); fi
    case "$R" in *カフェの選曲*|*専用のURL*) OK=1; break;; esac  # 2026-11-18 トップは開いたら割り振る形（curl には割り振らず、短いページを返す）
    sleep 5
  done
  [ -n "$OK" ] || fail "外からサーバーへ届きません（${URL}）。新しいURLは、使えるまで10分ほどかかることがあります"
  say "4. トンネル（Tailscale Funnel）: ${URL}（インターネット側から応答を確認）"
 fi
 if [ "$KIND" = "ngrok" ] || [ "$KIND" = "both" ]; then
  # ngrok：暗号は ngrok の機械でほどかれる。通信の中身を残す設定（full capture）は入れない（外からの入口が遅い件.md）。
  # --inspect=false：このPCの中にも、通信の中身の控えを作らない
  [ -x "$NGROK_BIN" ] || fail "ngrok がありません: $NGROK_BIN"
  "$NGROK_BIN" config check >/dev/null 2>&1 || fail "ngrok の設定がありません（研究者が ngrok config add-authtoken … を動かす）"
  : > "$RUN/ngrok.log"
  nohup "$NGROK_BIN" http "127.0.0.1:$PORT" --inspect=false --log "$RUN/ngrok.log" --log-format json < /dev/null > /dev/null 2>&1 &
  echo $! > "$RUN/ngrok.pid"
  NURL=""
  for _ in $(seq 1 30); do
    NURL=$(grep -o '"url":"https://[^"]*"' "$RUN/ngrok.log" | head -1 | cut -d'"' -f4)
    [ -n "$NURL" ] && break; sleep 1
  done
  [ -n "$NURL" ] || fail "ngrok の入口が開きません（$RUN/ngrok.log を見る）"
  case "$(curl -s -m 20 "$NURL/")" in *カフェの選曲*) ;; *) fail "ngrok を通してサーバーへ届きません（${NURL}）";; esac
  echo "$NURL" > "$RUN/トンネルのURL.txt"   # 参加者に渡すのは ngrok のURL
  say "4. 外からの入口（ngrok）: ${NURL}（インターネット側から応答を確認）← 参加者に渡すURL"
 fi
fi

say ""
say "起動しました。参加者のURLは次で出します:"
say "  uv run python tools/URLを発行する.py --テスト --条件 other --メモリ 研究者本人 --順番 AB"
say "止めるとき: ./init.sh stop（外からの入口も閉じる）"
