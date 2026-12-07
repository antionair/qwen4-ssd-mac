#!/usr/bin/env bash
# 从源码构建 llama.cpp master 并安装到 ~/.local（不碰 brew 版本）
# 为什么必须 master：v1.1.1 之后才有 qwen4exp 的 Metal FA kv_rows 修复、bf16 K/V、
# MTP eh_proj 单 matmul 化等，decode 从 ~30 → ~58 tok/s（M5 Pro 实测）。
set -euo pipefail

SRC="${LLAMA_SRC:-$HOME/build/llama.cpp}"
PREFIX="$HOME/.local"

if [ ! -d "$SRC/.git" ]; then
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$SRC"
else
  git -C "$SRC" pull --ff-only
fi

cmake -S "$SRC" -B "$SRC/build" -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build "$SRC/build" --config Release -j "$(sysctl -n hw.ncpu)"
cmake --install "$SRC/build"

# cmake install 不写 rpath，二进制找不到 ~/.local/lib 里的 dylib，手动补上
for b in llama-server llama-cli; do
  [ -f "$PREFIX/bin/$b" ] && install_name_tool -add_rpath "$PREFIX/lib" "$PREFIX/bin/$b" 2>/dev/null || true
done

"$PREFIX/bin/llama-server" --version | head -2
echo "OK: $PREFIX/bin/llama-server"
