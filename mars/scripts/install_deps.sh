#!/usr/bin/env bash
# install_deps.sh — FlagTree mars 移植依赖安装（离线感知）
#
# 用法：
#   bash mars/scripts/install_deps.sh [wheelhouse_dir]
#
# - 离线真卡机（air-gapped）：pip 全离线 --no-index --find-links <wheelhouse>
# - 有网环境（对照/CI 不适用，仅开发机）：回退在线安装 mars/requirements.txt
# - 构建本仓 wheel 的前置（cmake/ninja/pybind11）另行说明，见 QUICK_START.md
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"

PY="${PYTHON:-python3}"
WHEELHOUSE="${1:-${WHEELHOUSE:-}}"

if [ ! -f "$REQ" ]; then
    echo "install_deps.sh: requirements not found at $REQ" >&2
    exit 1
fi

if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
    echo "== offline install from wheelhouse: $WHEELHOUSE =="
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
    echo "== no wheelhouse given (or missing); trying online install =="
    echo "   (air-gapped machines must pass a wheelhouse dir as \$1 or \$WHEELHOUSE)"
    "$PY" -m pip install -r "$REQ"
fi

echo "== done =="
