#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${CXX:-c++}" -std=c++17 -Isrc tests/aarch64/input-defines.cpp -o "$tmp/check"
"$tmp/check"
if [[ ${1:-} == --host-only ]]; then exit 0; fi

cc=("${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 --elf-layout=llvm -c)
cat >"$tmp/first.h" <<'SRC'
#ifndef EXTRA
#define EXTRA 0
#endif
#if TAG == 3
#define SELECTED "left.h"
#else
#define SELECTED "right.h"
#endif
SRC
cat >"$tmp/second.h" <<'SRC'
#include SELECTED
int chosen = TAG + OFFSET + EXTRA + LAST;
SRC
# Force the >256-miss expansion path even in one-input waves. Every
# header chunk depends on the input's private definition.
for ((i=0; i<300; i++)); do
    printf '#define VALUE_%d TAG\nint item_%d = VALUE_%d;\n' "$i" "$i" "$i"
done >>"$tmp/second.h"
echo '#define OFFSET 100' >"$tmp/left.h"
echo '#define OFFSET 200' >"$tmp/right.h"
for unit in a b c; do
    echo 'int value(void) { return TAG + __LINE__; }' >"$tmp/$unit.c"
done
includes=(-I"$tmp" -include "$tmp/first.h" -include "$tmp/second.h")
"${cc[@]}" "${includes[@]}" -DTAG=3 -DEXTRA -DLAST=1 "$tmp/a.c" -o "$tmp/one-a.o"
"${cc[@]}" "${includes[@]}" -DTAG=7 -DLAST=1 "$tmp/b.c" -o "$tmp/one-b.o"
"${cc[@]}" "${includes[@]}" -DTAG=11 -DLAST=1 "$tmp/c.c" -o "$tmp/one-c.o"
for batch in 3 2 1; do
    dir="$tmp/out-$batch"
    GPUCC_TRACE=1 "${cc[@]}" -MD "${includes[@]}" -DTAG=11 --input-define=0:TAG=3 \
        --input-define=1:TAG=8 --input-define=0:EXTRA --input-define=1:TAG=7 \
        --input-define=0:LAST=2 -DLAST=1 --batch-size "$batch" --outdir "$dir" "$tmp"/{a,b,c}.c \
        2>&1 | tee "$dir.trace"
    if grep -Fq '[CUDA ERROR]' "$dir.trace"; then exit 1; fi
    # The miss classifier must see work in every wave without sharing any
    # header expansion across private definitions.
    waves=$(((3 + batch - 1) / batch))
    test "$(grep -Ec 'TRACE-PP-SPLIT.* U=[1-9][0-9]* D=0 R=0.* hit=0 fill=0 ' "$dir.trace")" -eq "$waves"
    for unit in a b c; do
        cmp "$tmp/one-$unit.o" "$dir/$unit.o"
        grep -Fq "$tmp/first.h" "$dir/$unit.d"
        grep -Fq "$tmp/second.h" "$dir/$unit.d"
        if grep -Fq 'input-define' "$dir/$unit.d"; then exit 1; fi
    done
    grep -Fq "$tmp/left.h" "$dir/a.d"
    grep -Fq "$tmp/right.h" "$dir/b.d"
    grep -Fq "$tmp/right.h" "$dir/c.d"
    if grep -Fq "$tmp/right.h" "$dir/a.d"; then exit 1; fi
done
reject() {
    if "${cc[@]}" "$@" -o "$tmp/bad.o" 2>"$tmp/err"; then exit 1; fi
    cat "$tmp/err" >&2
    if grep -Fq '[CUDA ERROR]' "$tmp/err"; then exit 1; fi
    grep -Fq -- '--input-define' "$tmp/err"
    test ! -e "$tmp/bad.o"
}
reject --input-define=1:X "$tmp/a.c"
reject --input-define=0:3X "$tmp/a.c"
reject --input-define=0:X "$tmp/a.c" "$tmp/./a.c"

# Verify late --input-define + shared-define auto-hoisting + Multi-PCH:
# 20 TUs share identical SHARED_FLAG=7 (repeated twice per TU, as in Kbuild)
# while differing only in MOD_ID, which headers reference only inside #define.
mkdir -p "$tmp/late"
cat >"$tmp/late/forced.h" <<'SRC'
#if SHARED_FLAG != 7
#error shared define must be hoisted before forced includes
#endif
SRC
cat >"$tmp/late/big.h" <<'SRC'
#ifndef LATE_BIG_H
#define LATE_BIG_H
#define WRAP_MOD MOD_ID
#define swap(a, b) do { typeof(a) __tmp = (a); (a) = (b); (b) = __tmp; } while (0)
static inline int big_helper(int x) { return x + SHARED_FLAG; }
static inline long pch_local_union_read(const long *p) {
    union { long __val; char __c[1]; } __u;
    __u.__val = *p;
    return __u.__val;
}
static inline unsigned long pch_reg_asm_id(unsigned long x) {
    register unsigned long r asm("x0") = x;
    asm volatile("" : "+r"(r));
    return r;
}
SRC
for ((i=0; i<2600; i++)); do
    printf 'static inline int late_pad_%d(int x) { return x + %d; }\n' "$i" "$i"
done >>"$tmp/late/big.h"
echo '#endif' >>"$tmp/late/big.h"
cat >"$tmp/late/cond_asm.h" <<'SRC'
#ifndef LATE_COND_ASM_H
#define LATE_COND_ASM_H
#ifdef __ASSEMBLER__
#include "big.h"
#endif
struct wrap_ops { void (*swap)(void *, void *, int); };
#endif
SRC
cat >"$tmp/late/leak.h" <<'SRC'
#ifndef LATE_LEAK_H
#define LATE_LEAK_H
#include "big.h"
static inline int leak_mod_id(void) { return WRAP_MOD; }
#endif
SRC
late_args=()
late_files=()
for ((i=0; i<20; i++)); do
    cat >"$tmp/late/u$i.c" <<'SRC'
#include "big.h"
#include "leak.h"
long unit_val(int x, const long *p) {
    return (long)big_helper(x) + (long)leak_mod_id() + MOD_ID +
           pch_local_union_read(p) + (long)pch_reg_asm_id((unsigned long)x);
}
SRC
    late_files+=("$tmp/late/u$i.c")
    late_args+=(--input-define="$i:SHARED_FLAG=7" --input-define="$i:SHARED_FLAG=7" --input-define="$i:MOD_ID=$((100 + i))")
done
cat >"$tmp/late/u20.c" <<'SRC'
#include "cond_asm.h"
void call_swap(const struct wrap_ops *w, void *a, void *b, int n) {
    w->swap(a, b, n);
}
#include "big.h"
int after_code_helper(int x) { return big_helper(x); }
SRC
late_files+=("$tmp/late/u20.c")
late_args+=(--input-define="20:SHARED_FLAG=7" --input-define="20:SHARED_FLAG=7" --input-define="20:MOD_ID=120")
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/late" -include "$tmp/late/forced.h" -DSHARED_FLAG=7 -DMOD_ID=100 "$tmp/late/u0.c" -o "$tmp/late/ref0.o"
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/late" -include "$tmp/late/forced.h" -DSHARED_FLAG=7 -DMOD_ID=119 "$tmp/late/u19.c" -o "$tmp/late/ref19.o"
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/late" -include "$tmp/late/forced.h" -DSHARED_FLAG=7 -DMOD_ID=120 "$tmp/late/u20.c" -o "$tmp/late/ref20.o"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/late" -include "$tmp/late/forced.h" \
    "${late_args[@]}" --outdir "$tmp/late/out" "${late_files[@]}" 2>"$tmp/late/trace.log"
grep -Fq 'input_defs_late=1' "$tmp/late/trace.log"
grep -Fq 'bad_pchs=0' "$tmp/late/trace.log"
grep -Fq 'primary_assigned=20/21' "$tmp/late/trace.log"
objdump_bin=$(command -v aarch64-linux-gnu-objdump || command -v objdump)
cmp <("$objdump_bin" -d "$tmp/late/ref0.o" | tail -n +4) <("$objdump_bin" -d "$tmp/late/out/u0.o" | tail -n +4)
cmp <("$objdump_bin" -d "$tmp/late/ref19.o" | tail -n +4) <("$objdump_bin" -d "$tmp/late/out/u19.o" | tail -n +4)
cmp <("$objdump_bin" -d "$tmp/late/ref20.o" | tail -n +4) <("$objdump_bin" -d "$tmp/late/out/u20.o" | tail -n +4)
if cmp -s "$tmp/late/out/u0.o" "$tmp/late/out/u19.o"; then exit 1; fi

# Blocker 2 regressions: header redefining a private CLI define, CLI -D referencing a private define,
# & 2-hop paste wrapper must disable input_defs_late.
mkdir -p "$tmp/redef" "$tmp/redef/out"
printf '#define PRIV 0\n' > "$tmp/redef/redef.h"
printf '#include "redef.h"\nint f(void) { return PRIV; }\n' > "$tmp/redef/a.c"
printf '#include "redef.h"\nint g(void) { return PRIV; }\n' > "$tmp/redef/b.c"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/redef" \
    --input-define='0:PRIV=11' --input-define='1:PRIV=22' --outdir "$tmp/redef/out" \
    "$tmp/redef/a.c" "$tmp/redef/b.c" 2>"$tmp/redef/trace.log"
grep -Fq 'input_defs_late=0' "$tmp/redef/trace.log"

mkdir -p "$tmp/predef_wrap" "$tmp/predef_wrap/out"
printf '#if WRAP > 15\nint gt15(void) { return 1; }\n#else\nint lt15(void) { return 0; }\n#endif\n' > "$tmp/predef_wrap/w.h"
printf '#include "w.h"\n' > "$tmp/predef_wrap/a.c"
printf '#include "w.h"\n' > "$tmp/predef_wrap/b.c"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/predef_wrap" -DWRAP=PRIV \
    --input-define='0:PRIV=10' --input-define='1:PRIV=20' --outdir "$tmp/predef_wrap/out" \
    "$tmp/predef_wrap/a.c" "$tmp/predef_wrap/b.c" 2>"$tmp/predef_wrap/trace.log"
grep -Fq 'input_defs_late=0' "$tmp/predef_wrap/trace.log"
"$objdump_bin" -t "$tmp/predef_wrap/out/a.o" | grep -Fq 'lt15'
"$objdump_bin" -t "$tmp/predef_wrap/out/b.o" | grep -Fq 'gt15'

# Blocker 2c: non-forced header using 2-hop paste with PRIV (including via computed #include
# from a PCH-eligible header) keeps input_defs_late=1 while dynamically rejecting the PCH via
# pch_deps; forced header using 2-hop paste disables input_defs_late=0.
mkdir -p "$tmp/paste2" "$tmp/paste2/out" "$tmp/paste2/out_forced"
cat > "$tmp/paste2/p.h" <<'EOF'
#define P_A(x, y) x##y
#define P_B(x, y) P_A(x, y)
#define W1 PRIV
#define W2(x) P_B(x, W1)
int W2(fn_)(void);
EOF
cat > "$tmp/paste2/comp.h" <<'EOF'
#ifndef PASTE2_COMP_H
#define PASTE2_COMP_H
#define PASTE_HDR "p.h"
#include PASTE_HDR
EOF
for ((i=0; i<2600; i++)); do
    printf 'static inline int paste_pad_%d(int x) { return x + %d; }\n' "$i" "$i"
done >> "$tmp/paste2/comp.h"
echo '#endif' >> "$tmp/paste2/comp.h"
paste_files=()
paste_args=()
for ((i=0; i<20; i++)); do
    sym=$([ "$i" -eq 0 ] && echo alpha || echo "beta$i")
    printf '#include "comp.h"\nint W2(fn_)(void) { return %d; }\n' "$i" > "$tmp/paste2/u$i.c"
    paste_files+=("$tmp/paste2/u$i.c")
    paste_args+=(--input-define="$i:PRIV=$sym")
done
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/paste2" \
    "${paste_args[@]}" --outdir "$tmp/paste2/out" "${paste_files[@]}" 2>"$tmp/paste2/trace.log"
grep -Fq 'input_defs_late=1' "$tmp/paste2/trace.log"
grep -Fq 'bad_pchs=1' "$tmp/paste2/trace.log"
"$objdump_bin" -t "$tmp/paste2/out/u0.o" | grep -Fq 'fn_alpha'
"$objdump_bin" -t "$tmp/paste2/out/u1.o" | grep -Fq 'fn_beta1'
if "$objdump_bin" -t "$tmp/paste2/out/u0.o" | grep -Fq 'fn_PRIV'; then exit 1; fi
printf 'int W2(fn_)(void) { return 1; }\n' > "$tmp/paste2/fa.c"
printf 'int W2(fn_)(void) { return 2; }\n' > "$tmp/paste2/fb.c"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/paste2" \
    -include "$tmp/paste2/p.h" --input-define='0:PRIV=alpha' --input-define='1:PRIV=beta' \
    --outdir "$tmp/paste2/out_forced" "$tmp/paste2/fa.c" "$tmp/paste2/fb.c" 2>"$tmp/paste2/trace_forced.log"
grep -Fq 'input_defs_late=0' "$tmp/paste2/trace_forced.log"
"$objdump_bin" -t "$tmp/paste2/out_forced/fa.o" | grep -Fq 'fn_alpha'
"$objdump_bin" -t "$tmp/paste2/out_forced/fb.o" | grep -Fq 'fn_beta'

# Forced header with computed #include (P1-forced-compinc) and transitive -DWRAP=W1 (Pass 2 predef taint)
mkdir -p "$tmp/paste2/out_fcomp" "$tmp/paste2/out_predef_taint"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/paste2" \
    -include "$tmp/paste2/comp.h" --input-define='0:PRIV=alpha' --input-define='1:PRIV=beta' \
    --outdir "$tmp/paste2/out_fcomp" "$tmp/paste2/fa.c" "$tmp/paste2/fb.c" 2>"$tmp/paste2/trace_fcomp.log"
grep -Fq 'input_defs_late=0' "$tmp/paste2/trace_fcomp.log"
"$objdump_bin" -t "$tmp/paste2/out_fcomp/fa.o" | grep -Fq 'fn_alpha'
"$objdump_bin" -t "$tmp/paste2/out_fcomp/fb.o" | grep -Fq 'fn_beta'

printf '#define /* comment */ W1 PRIV\n#if WRAP > 15\nint pt_gt(void) { return 1; }\n#else\nint pt_lt(void) { return 0; }\n#endif\n' > "$tmp/paste2/pt.h"
printf '#include "pt.h"\n' > "$tmp/paste2/pta.c"
printf '#include "pt.h"\n' > "$tmp/paste2/ptb.c"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/paste2" -DWRAP=W1 \
    --input-define='0:PRIV=10' --input-define='1:PRIV=20' --outdir "$tmp/paste2/out_predef_taint" \
    "$tmp/paste2/pta.c" "$tmp/paste2/ptb.c" 2>"$tmp/paste2/trace_pt.log"
grep -Fq 'input_defs_late=1' "$tmp/paste2/trace_pt.log"
"$objdump_bin" -t "$tmp/paste2/out_predef_taint/pta.o" | grep -Fq 'pt_lt'
"$objdump_bin" -t "$tmp/paste2/out_predef_taint/ptb.o" | grep -Fq 'pt_gt'
# 20-TU PCH-eligible version of pt.h: verifies watch_priv catches WRAP->W1->PRIV inside #if!
mkdir -p "$tmp/paste2/out_pt_pch"
cat > "$tmp/paste2/pt_pch.h" <<'EOF'
#ifndef PASTE2_PT_PCH_H
#define PASTE2_PT_PCH_H
#define /* comment */ W1 PRIV
#if WRAP > 15
int pt_pch_gt(void) { return 1; }
#else
int pt_pch_lt(void) { return 0; }
#endif
EOF
for ((i=0; i<2600; i++)); do
    printf 'static inline int pt_pch_pad_%d(int x) { return x + %d; }\n' "$i" "$i"
done >> "$tmp/paste2/pt_pch.h"
echo '#endif' >> "$tmp/paste2/pt_pch.h"
pt_pch_files=()
pt_pch_args=()
for ((i=0; i<20; i++)); do
    val=$(( (i % 2) == 0 ? 10 : 20 ))
    printf '#include "pt_pch.h"\nint pt_use_%d(void) { return %d; }\n' "$i" "$i" > "$tmp/paste2/ptp$i.c"
    pt_pch_files+=("$tmp/paste2/ptp$i.c")
    pt_pch_args+=(--input-define="$i:PRIV=$val")
done
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/paste2" -DWRAP=W1 \
    "${pt_pch_args[@]}" --outdir "$tmp/paste2/out_pt_pch" "${pt_pch_files[@]}" 2>"$tmp/paste2/trace_pt_pch.log"
grep -Fq 'input_defs_late=1' "$tmp/paste2/trace_pt_pch.log"
grep -Fq 'bad_pchs=1' "$tmp/paste2/trace_pt_pch.log"
"$objdump_bin" -t "$tmp/paste2/out_pt_pch/ptp0.o" | grep -Fq 'pt_pch_lt'
"$objdump_bin" -t "$tmp/paste2/out_pt_pch/ptp1.o" | grep -Fq 'pt_pch_gt'
mkdir -p "$tmp/paste2/out_predef_taint_forced"
printf 'int dummy_pt(void) { return 0; }\n' > "$tmp/paste2/ptfa.c"
printf 'int dummy_pt(void) { return 0; }\n' > "$tmp/paste2/ptfb.c"
GPUCC_TRACE=1 "${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -c -I"$tmp/paste2" -DWRAP=W1 \
    -include "$tmp/paste2/pt.h" --input-define='0:PRIV=10' --input-define='1:PRIV=20' \
    --outdir "$tmp/paste2/out_predef_taint_forced" "$tmp/paste2/ptfa.c" "$tmp/paste2/ptfb.c" 2>"$tmp/paste2/trace_ptf.log"
grep -Fq 'input_defs_late=0' "$tmp/paste2/trace_ptf.log"
"$objdump_bin" -t "$tmp/paste2/out_predef_taint_forced/ptfa.o" | grep -Fq 'pt_lt'
"$objdump_bin" -t "$tmp/paste2/out_predef_taint_forced/ptfb.o" | grep -Fq 'pt_gt'

# Blocker 3 & 4 regressions: non-kernel PCH ICF with differing local/extern definitions
# and multi-function -fstack-protector-strong must remain byte-identical without duplicate UND symbols.
mkdir -p "$tmp/icf_got" "$tmp/icf_got/out1" "$tmp/icf_got/out2"
cat > "$tmp/icf_got/shared.h" <<'EOF'
#ifndef ICF_GOT_SHARED_H
#define ICF_GOT_SHARED_H
extern int shared_g;
static inline int read_shared_g(void) { return shared_g + 1; }
EOF
for ((i=0; i<2600; i++)); do
    printf 'static inline int icf_pad_%d(int x) { return x + %d; }\n' "$i" "$i"
done >> "$tmp/icf_got/shared.h"
echo '#endif' >> "$tmp/icf_got/shared.h"
for i in $(seq 0 19); do
    if [ "$i" -eq 0 ]; then
        cat > "$tmp/icf_got/f${i}.c" <<'EOF'
#include "shared.h"
int shared_g = 42;
int use0(void) { char buf[32]; buf[0] = (char)read_shared_g(); return buf[0]; }
int use0b(void) { char buf[32]; buf[0] = (char)read_shared_g(); return buf[0] + 1; }
EOF
    else
        cat > "$tmp/icf_got/f${i}.c" <<EOF
#include "shared.h"
int use${i}(void) { char buf[32]; buf[0] = (char)read_shared_g(); return buf[0]; }
int use${i}b(void) { char buf[32]; buf[0] = (char)read_shared_g(); return buf[0] + 1; }
EOF
    fi
done
icf_files=()
for i in $(seq 0 19); do icf_files+=("$tmp/icf_got/f${i}.c"); done
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -fstack-protector-strong -c -I"$tmp/icf_got" --outdir "$tmp/icf_got/out1" "${icf_files[@]}"
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -fstack-protector-strong -c -I"$tmp/icf_got" --outdir "$tmp/icf_got/out2" "${icf_files[@]}"
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -fstack-protector-strong -c -I"$tmp/icf_got" "$tmp/icf_got/f0.c" -o "$tmp/icf_got/ref0.o"
"${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -fstack-protector-strong -c -I"$tmp/icf_got" "$tmp/icf_got/f1.c" -o "$tmp/icf_got/ref1.o"
cmp "$tmp/icf_got/out1/f0.o" "$tmp/icf_got/out2/f0.o"
cmp "$tmp/icf_got/out1/f1.o" "$tmp/icf_got/out2/f1.o"
cmp <("$objdump_bin" -dr "$tmp/icf_got/ref0.o" | tail -n +4) <("$objdump_bin" -dr "$tmp/icf_got/out1/f0.o" | tail -n +4)
cmp <("$objdump_bin" -dr "$tmp/icf_got/ref1.o" | tail -n +4) <("$objdump_bin" -dr "$tmp/icf_got/out1/f1.o" | tail -n +4)
test "$("$objdump_bin" -t "$tmp/icf_got/out1/f0.o" | grep -c '__stack_chk_fail')" -eq 1
test "$("$objdump_bin" -t "$tmp/icf_got/out1/f1.o" | grep -c '__stack_chk_fail')" -eq 1
