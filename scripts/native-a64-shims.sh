#!/bin/sh
# Create PATH shims on native aarch64 hosts so the cross-oriented AArch64 test
# suite runs directly with native binutils/gcc and native execution (no QEMU).
set -eu

dir="${1:?usage: $0 <dir>}"
mkdir -p "$dir"

for tool in addr2line ar as g++ gcc ld nm objcopy objdump readelf; do
    if ! command -v "aarch64-linux-gnu-$tool" >/dev/null 2>&1; then
        target="$(command -v "$tool" 2>/dev/null || true)"
        if [ -n "$target" ]; then
            ln -sf "$target" "$dir/aarch64-linux-gnu-$tool"
        fi
    fi
done

# Always run AArch64 binaries directly on native aarch64 hosts instead of QEMU.
cat >"$dir/qemu-aarch64-static" <<'EOF'
#!/bin/sh
while [ $# -gt 0 ]; do
    case "$1" in
        -cpu|-L|-E) shift 2 ;;
        --) shift; break ;;
        *) break ;;
    esac
done
exec "$@"
EOF
chmod +x "$dir/qemu-aarch64-static"
