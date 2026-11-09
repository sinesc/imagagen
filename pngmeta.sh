#!/bin/sh
# Print an image file's generation metadata as imagagen-format JSON
# (A1111/Forge metadata is converted to our format). See
# src/imagagen/pngmeta.py for options (--help).
#
# Resolves this script's real location (PATH lookup + symlink resolution)
# so it works from any folder and through a symlink in e.g. ~/.local/bin,
# and keeps the caller's working directory so relative image paths work.
target=$0
case $target in
  */*) ;;
  *) target=$(command -v "$0" 2>/dev/null || printf '%s' "$0") ;;
esac
if command -v readlink >/dev/null 2>&1; then
  target=$(readlink -f "$target" 2>/dev/null || printf '%s' "$target")
fi
PROJECT=$(dirname "$target")

if [ ! -x "$PROJECT/.venv/bin/python" ]; then
  echo "pngmeta: venv not found in $PROJECT (run launch.sh once?)" >&2
  exit 1
fi

# Same relocatable-venv repair as launch.sh (no-op when not needed), done
# in a subshell so the caller's cwd is preserved.
[ -d "$PROJECT/.venv" ] && (
  cd "$PROJECT" || exit
  for pybin in .python313/cpython-*/bin; do
    if [ -x "$pybin/python3.13" ]; then
      ln -sfn "../../$pybin/python3.13" .venv/bin/python
      sed -i "s|^home = .*|home = ../../$pybin|" .venv/pyvenv.cfg
      break
    fi
  done
  for pkg in .venv/lib/python*/site-packages; do
    if [ -f "$pkg/_editable_impl_imagagen.pth" ]; then
      printf '../../../../src\n' > "$pkg/_editable_impl_imagagen.pth"
    fi
  done
)

exec "$PROJECT/.venv/bin/python" -m imagagen.pngmeta "$@"
