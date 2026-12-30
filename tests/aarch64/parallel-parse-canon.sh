#!/usr/bin/env bash
set -euo pipefail

# Regression test for AArch64 parallel Phase 1 + par_split canonicalization:
# - Strings, __func__, BUG() (__bug_table), and local statics (.data/.bss/.rodata/
#   custom sections, self-ref, cross-ref, compound literals, unreferenced used section)
# - __compiletime_assert_* (BUILD_BUG_ON) local-extern canonicalization (folded & live)
# - -fstack-protector-strong in-place k_par_stitch patching when only a chunk needs guard
# - 100% byte-identical output across repeated compilations + runtime execution check

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat >"$tmp/gen.py" <<'PY'
import pathlib, sys
out = pathlib.Path(sys.argv[1])

# Generate a >2500-token PAR_SWITCH function with:
# - NO stack array/struct in skeleton (!skel_needs_guard), ONLY inside switch cases
# - Strings, __func__, BUG() (__bug_table), BUILD_BUG_ON, and local statics
cases = []
for i in range(64):
    extra = ""
    if i == 3:
        extra = """
        static int local_a = 17;
        static int *local_b = &local_a;
        static const char *local_msg = "case3_msg";
        static int *local_cl = (int[]){10, 20, 30};
        static const char __attribute__((section(".rodata.my" "_tag"))) tag3[] = "tag3";
        static const int __attribute__((section(".my_used_sec"), used)) unused_keep = 0x1234;
        static const int __attribute__((section(".rodata"))) ro_init_val = 42;
        static struct canon_node self_node = { &self_node, 99 };
        (void)tag3; (void)unused_keep;
        acc += *local_b + local_msg[0] + local_cl[1] + self_node.self->val + ro_init_val;
        """
    elif i == 17:
        extra = """
        int guard_buf[8] = { x, x + 1, x + 2, x + 3, 4, 5, 6, 7 };
        acc += guard_buf[x & 7] + (int)__func__[0];
        """
    elif i == 31:
        extra = """
        do {
            __attribute__((__noreturn__)) extern void __compiletime_assert_9001(void);
            if (!(sizeof(long) == 8))
                __compiletime_assert_9001();
        } while (0);
        acc += (int)"literal_case31"[0];
        """
    cases.append(f"""
    case {i}: {{
        int t0 = x + {i};
        int t1 = (t0 * 3) ^ (t0 >> 1);
        int t2 = (t1 + {i * 7 + 1}) & 0xfff;
        int t3 = (t2 ^ {i * 13 + 5}) + (t1 & 0x7f);
        acc += t3 + (int)"s{i}"[0];{extra}
        break;
    }}""")

src = f"""
struct pair {{ int a, b; }};
struct canon_node {{ struct canon_node *self; int val; }};

int big_switch_canon(int sel, int x) {{
    int acc = 0;
    switch (sel) {{
{''.join(cases)}
    default:
        acc = -1;
        break;
    }}
    return acc;
}}

int bug_and_bss_canon(int cond) {{
    static int bss_counter;
    static const char *fn_name = 0;
    if (!fn_name) fn_name = __func__;
    if (cond == 999) {{
        asm volatile(
            ".pushsection __bug_table,\\"aw\\"; .align 2; 14470: .long 14471f - .; "
            ".pushsection .rodata.str,\\"aMS\\",@progbits,1; 14472: .string \\"canon_test.c\\"; .popsection; "
            ".long 14472b - .; .short 42; .short (1 << 0); .align 2; .popsection; 14471: brk 0x800"
        );
    }}
    bss_counter += (int)fn_name[0] + cond;
    return bss_counter;
}}

int live_compiletime_assert_ref(int trigger) {{
    struct local_phase3_tag {{ int v; }} lt = {{ trigger }};
    do {{
        __attribute__((__noreturn__)) extern void __compiletime_assert_9002(void);
        if (trigger == 123456)
            __compiletime_assert_9002();
    }} while (0);
    return lt.v + 7;
}}

int live_compiletime_assert_dup(int trigger) {{
    do {{
        __attribute__((__noreturn__)) extern void __compiletime_assert_9002(void);
        if (trigger == 654321)
            __compiletime_assert_9002();
    }} while (0);
    return trigger + 3;
}}
"""
out.write_text(src)
PY

python3 "$tmp/gen.py" "$tmp/canon.c"

cat >"$tmp/driver.c" <<'SRC'
#include <stdio.h>
#include <stdlib.h>

extern int big_switch_canon(int sel, int x);
extern int bug_and_bss_canon(int cond);
extern int live_compiletime_assert_ref(int trigger);
extern int live_compiletime_assert_dup(int trigger);

void __compiletime_assert_9002(void) { abort(); }

int main(void) {
    int r3 = big_switch_canon(3, 5);
    int r17 = big_switch_canon(17, 2);
    int r31 = big_switch_canon(31, 4);
    int rdef = big_switch_canon(999, 1);
    if (rdef != -1) return 1;
    /* case 3: x=5 -> t0=8, t1=24^4=28, t2=(28+22)&0xfff=50, t3=(50^44)+28=58,
       "s3"[0]='s'(115), local_a=17, local_msg[0]='c'(99), local_cl[1]=20,
       self_node.val=99, ro_init_val=42 */
    int exp3 = 58 + 's' + 17 + 'c' + 20 + 99 + 42;
    if (r3 != exp3) { printf("r3=%d exp=%d\n", r3, exp3); return 2; }
    /* case 17: x=2 -> t0=19, t1=57^9=48, t2=(48+120)&0xfff=168, t3=(168^226)+48=122,
       "s17"[0]='s'(115), guard_buf[2]=4, __func__[0]='b'(98) */
    int exp17 = 122 + 's' + 4 + 'b';
    if (r17 != exp17) { printf("r17=%d exp=%d\n", r17, exp17); return 3; }
    /* case 31: x=4 -> t0=35, t1=105^17=120, t2=(120+218)&0xfff=338, t3=(338^408)+120=322,
       "s31"[0]='s'(115), "literal_case31"[0]='l'(108) */
    int exp31 = 322 + 's' + 'l';
    if (r31 != exp31) { printf("r31=%d exp=%d\n", r31, exp31); return 4; }
    int b1 = bug_and_bss_canon(1);
    int b2 = bug_and_bss_canon(2);
    if (b1 != 'b' + 1 || b2 != ('b' + 1) + ('b' + 2)) return 5;
    if (live_compiletime_assert_ref(10) != 17) return 6;
    if (live_compiletime_assert_dup(10) != 13) return 7;
    return 0;
}
SRC

# Compile twice with -fstack-protector-strong and verify 100% byte-identical .o output.
gpucc="${GPUCC:-./build/gpucc}"
flags=(--target=aarch64-linux-gnu -O2 -mcmodel=kernel -mgeneral-regs-only
       -ffreestanding -fno-PIE -fstack-protector-strong -mstack-protector-guard=global -c)

GPUCC_TRACE=1 "$gpucc" "${flags[@]}" "$tmp/canon.c" -o "$tmp/canon1.o" 2>"$tmp/t1.log"
"$gpucc" "${flags[@]}" "$tmp/canon.c" -o "$tmp/canon2.o"

cmp "$tmp/canon1.o" "$tmp/canon2.o"

# Verify par_split actually split big_switch_canon with zero fallback (in-place stack guard patch!).
grep -q 'par=1(sw=1' "$tmp/t1.log"
grep -q 'fb=0' "$tmp/t1.log"

# Verify custom sections & __bug_table preserved, folded assert 9001 omitted, live assert 9002 kept,
# and __stack_chk_fail referenced from big_switch_canon!
aarch64-linux-gnu-readelf -WS "$tmp/canon1.o" >"$tmp/secs"
grep -q '\.rodata\.my_tag' "$tmp/secs"
grep -q '\.my_used_sec' "$tmp/secs"
grep -q '__bug_table' "$tmp/secs"

aarch64-linux-gnu-readelf -Ws "$tmp/canon1.o" >"$tmp/syms"
! grep -q '__compiletime_assert_9001' "$tmp/syms"
test "$(grep -c '__compiletime_assert_9002' "$tmp/syms")" -eq 1
grep -q '__stack_chk_fail' "$tmp/syms"

aarch64-linux-gnu-gcc -static -O2 "$tmp/driver.c" "$tmp/canon1.o" -o "$tmp/run"
timeout 10 qemu-aarch64-static "$tmp/run"

echo "parallel-parse-canon passed"
