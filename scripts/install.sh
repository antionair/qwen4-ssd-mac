#!/usr/bin/env bash
# qwen4-ssd-mac 一键部署：构建 llama.cpp master → 下载模型 → 安装 mlx 命令 → 注册 → 启动验证
# 用法: scripts/install.sh [--skip-build] [--skip-download] [--with-mtp]
set -euo pipefail

SKIP_BUILD=0; SKIP_DOWNLOAD=0; WITH_MTP=0
for a in "$@"; do case "$a" in
  --skip-build) SKIP_BUILD=1;;
  --skip-download) SKIP_DOWNLOAD=1;;
  --with-mtp) WITH_MTP=1;;
  -h|--help) sed -n '2,3p' "$0"; exit 0;;
  *) echo "未知参数 $a"; exit 1;;
esac; done

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MLXENV="$HOME/.mlxenv"
MODEL_DIR="$HOME/models/qwen4-35b-a3b-gguf"
SHARD1="$MODEL_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
ALIAS_NAME="qwen4-local"   # 对外统一模型名，客户端配置里填这个

echo "== [0/5] 依赖检查 =="
need() { command -v "$1" >/dev/null || { echo "缺 $1：$2"; exit 1; }; }
need git "xcode-select --install"
need cmake "brew install cmake"
need python3 "xcode-select --install"
HF_BIN="$(command -v hf || true)"
if [ -z "$HF_BIN" ]; then
  echo "装 huggingface_hub CLI: python3 -m venv $MLXENV && $MLXENV/bin/pip install -U huggingface_hub"
  python3 -m venv "$MLXENV" 2>/dev/null || true
  "$MLXENV/bin/pip" install -q -U huggingface_hub
  HF_BIN="$MLXENV/bin/hf"
fi

if [ "$SKIP_BUILD" = 0 ]; then
  echo "== [1/5] 构建 llama.cpp master =="
  "$REPO_ROOT/scripts/build-llama-master.sh"
else
  echo "== [1/5] 跳过构建 =="
fi

if [ "$SKIP_DOWNLOAD" = 0 ]; then
  echo "== [2/5] 下载模型（~30GiB，HF_HUB_DISABLE_XET=1 走普通 HTTPS 断点续传）=="
  mkdir -p "$MODEL_DIR"
  HF_HUB_DISABLE_XET=1 "$HF_BIN" download unsloth/Qwen4-35B-A3B-GGUF \
    --include "UD-IQ4_XS/*" --local-dir "$MODEL_DIR"
  if [ "$WITH_MTP" = 1 ]; then
    HF_HUB_DISABLE_XET=1 "$HF_BIN" download unsloth/Qwen4-35B-A3B-GGUF \
      --include "MTP/*" --local-dir "$MODEL_DIR"
  fi
else
  echo "== [2/5] 跳过下载 =="
fi
[ -f "$SHARD1" ] || { echo "模型分片不存在: $SHARD1"; exit 1; }

echo "== [3/5] 安装 mlx 命令与补丁 =="
mkdir -p "$HOME/.local/bin" "$MLXENV"/{models,patches,run,logs}
cp "$REPO_ROOT/bin/mlx" "$HOME/.local/bin/mlx" && chmod +x "$HOME/.local/bin/mlx"
cp "$REPO_ROOT/patches/qwen4_chat_template.jinja" "$MLXENV/patches/"
case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *)
  echo "注意: ~/.local/bin 不在 PATH，往 shell 配置里加: export PATH=\"\$HOME/.local/bin:\$PATH\"";; esac

echo "== [4/5] 写注册表 =="
touch "$MLXENV/registry.conf"
if ! grep -q '^qwen4|' "$MLXENV/registry.conf"; then
  cat >> "$MLXENV/registry.conf" <<EOF
qwen4|8080|$SHARD1|-c 524288 -ctk q8_0 -ctv q8_0 -fa on --jinja --reasoning-effort xhigh --chat-template-file $MLXENV/patches/qwen4_chat_template.jinja --alias $ALIAS_NAME|llamacpp
EOF
fi
grep '^qwen4|' "$MLXENV/registry.conf"

echo "== [5/5] 启动并验证 =="
"$HOME/.local/bin/mlx" stop qwen4 2>/dev/null || true
"$HOME/.local/bin/mlx" start qwen4
curl -s --max-time 120 http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$ALIAS_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"用一句话介绍澳门\"}],\"max_tokens\":200,\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}" \
| python3 -c "import json,sys; d=json.load(sys.stdin); m=d['choices'][0]['message']; print('生成:', (m.get('content') or '')[:80]); print('decode tok/s:', round(d.get('timings',{}).get('predicted_per_second',0),1))"
echo
echo "完成。客户端: base_url=http://127.0.0.1:8080/v1  model=$ALIAS_NAME"
echo "上下文默认 512K(q8 KV)；改注册表 ~/.mlxenv/registry.conf 里 -c 即可。"
