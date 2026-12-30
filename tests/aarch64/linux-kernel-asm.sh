#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

cat >"$tmp/kern.c" <<'SRC'
#include <stdint.h>
#include <stddef.h>

extern void cleanup_hook(uint64_t *p);
register unsigned long current_sp asm("sp");

static int g_a = 11;
static int g_b = 22;
static int *const g_generic_ptr = _Generic((int)0, int: &g_a, default: &g_b);
static int *const g_tern_eq = ((&g_a) == NULL) ? &g_b : &g_a;
static int *const g_tern_bare = (&g_a) ? &g_b : &g_a;
static int *const g_tern_elvis = (&g_a) ? : &g_b;

int *get_generic_ptr(void) { return g_generic_ptr; }
int *get_tern_eq(void) { return g_tern_eq; }
int *get_tern_bare(void) { return g_tern_bare; }
int *get_tern_elvis(void) { return g_tern_elvis; }

unsigned long test_typeof_generic_const(void) {
    unsigned long x = 0;
    return sizeof(typeof(_Generic((x), unsigned long: (uint64_t)0, default: (uint32_t)0)));
}

int test_alt_cap(void) {
    asm goto(
        "661:\n"
        "\tnop\n"
        "662:\n"
        ".pushsection .altinstructions,\"a\"\n"
        " .word 661b - .\n"
        " .word 663f - .\n"
        " .hword %[cpucap]\n"
        " .byte 662b-661b\n"
        " .byte 664f-663f\n"
        ".popsection\n"
        ".subsection 1\n"
        "663:\n"
        "\tb %l[l_yes]\n"
        "664:\n"
        "\t.org\t. - (664b-663b) + (662b-661b)\n"
        "\t.org\t. - (662b-661b) + (664b-663b)\n"
        "\t.previous\n"
        : : [cpucap] "i" (7) : : l_yes);
    return 10;
l_yes:
    return 20;
}

void test_alt_inst_and_barriers(void) {
    asm volatile(
        "661:\n"
        "\tnop\n"
        "662:\n"
        ".pushsection .altinstructions,\"a\"\n"
        " .word 661b - .\n"
        " .word 663f - .\n"
        " .hword 12\n"
        " .byte 662b-661b\n"
        " .byte 664f-663f\n"
        ".popsection\n"
        ".subsection 1\n"
        "663:\n"
        "\t.inst (0xd500401f | (01 << 8) | (4 << 5))\n"
        "664:\n"
        "\t.org\t. - (664b-663b) + (662b-661b)\n"
        "\t.org\t. - (662b-661b) + (664b-663b)\n"
        "\t.previous\n"
        ::: "memory");
    asm volatile(
        "661:\n"
        "\tdsb nsh\n"
        "\tisb\n"
        "662:\n"
        ".pushsection .altinstructions,\"a\"\n"
        " .word 661b - .\n"
        " .word 663f - .\n"
        " .hword 13\n"
        " .byte 662b-661b\n"
        " .byte 664f-663f\n"
        ".popsection\n"
        ".subsection 1\n"
        "663:\n"
        "\t.inst 0xd50330ff\n"
        "\tnop\n"
        "664:\n"
        "\t.org\t. - (664b-663b) + (662b-661b)\n"
        "\t.org\t. - (662b-661b) + (664b-663b)\n"
        "\t.previous\n"
        ::: "memory");
}

uint64_t test_lse_and_cleanup(uint64_t *slot, uint64_t delta) {
    uint64_t prev __attribute__((cleanup(cleanup_hook))) = 0;
    asm volatile(
        ".arch_extension lse\n"
        "ldaddal %[i], %[old], %[v]\n"
        : [v] "+Q" (*slot), [old] "=r" (prev)
        : [i] "r" (delta)
        : "memory");
    return prev;
}

uint32_t test_xchg_alt(uint32_t *slot, uint32_t x) {
    uint32_t ret, tmp;
    asm volatile(
        "661:\n"
        "\tprfm\tpstl1strm, %2\n"
        "1:\tldxr\t%w0, %2\n"
        "\tstlxr\t%w1, %w3, %2\n"
        "\tcbnz\t%w1, 1b\n"
        "\tdmb\tish\n"
        "662:\n"
        ".pushsection .altinstructions,\"a\"\n"
        " .word 661b - .\n"
        " .word 663f - .\n"
        " .hword 15\n"
        " .byte 662b-661b\n"
        " .byte 664f-663f\n"
        ".popsection\n"
        ".subsection 1\n"
        "663:\n"
        "\t.arch_extension lse\n"
        "\tswpal\t%w3, %w0, %2\n"
        "\t.rept 3\n"
        "\tnop\n"
        "\t.endr\n"
        "\tnop\n"
        "664:\n"
        "\t.org\t. - (664b-663b) + (662b-661b)\n"
        "\t.org\t. - (662b-661b) + (664b-663b)\n"
        "\t.previous\n"
        : "=&r" (ret), "=&r" (tmp), "+Q" (*slot)
        : "r" (x)
        : "memory");
    return ret;
}

uint64_t test_extable_rw(uint64_t *dst, const uint64_t *src) {
    uint64_t val = 0;
    asm goto(
        "1: ldr %x0, [%1]\n"
        ".irp num,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30\n"
        ".equ .L__gpr_num_x\\num, \\num\n"
        ".equ .L__gpr_num_w\\num, \\num\n"
        ".endr\n"
        ".equ .L__gpr_num_xzr, 31\n"
        ".equ .L__gpr_num_wzr, 31\n"
        ".pushsection __ex_table, \"a\"\n"
        ".align 2\n"
        ".long ((1b) - .)\n"
        ".long ((%l2) - .)\n"
        ".short (2)\n"
        ".short ((((.L__gpr_num_wzr) << 0) | ((.L__gpr_num_wzr) << 5)))\n"
        ".popsection\n"
        : "=r" (val)
        : "r" (src)
        : : fault);
    asm goto(
        "1: str %x0, [%1]\n"
        "2:\n"
        ".irp num,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30\n"
        ".equ .L__gpr_num_x\\num, \\num\n"
        ".equ .L__gpr_num_w\\num, \\num\n"
        ".endr\n"
        ".equ .L__gpr_num_xzr, 31\n"
        ".equ .L__gpr_num_wzr, 31\n"
        ".pushsection __ex_table, \"a\"\n"
        ".align 2\n"
        ".long ((1b) - .)\n"
        ".long ((%l2) - .)\n"
        ".short (2)\n"
        ".short ((((.L__gpr_num_wzr) << 0) | ((.L__gpr_num_wzr) << 5)))\n"
        ".popsection\n"
        :
        : "rZ" (val + 5), "r" (dst)
        : "memory"
        : fault);
    return val;
fault:
    return ~0ULL;
}

unsigned long test_nospec_and_helpers(unsigned long idx, unsigned long sz,
                                      unsigned long a, unsigned long b) {
    unsigned long mask, sel, eq_sel, masked_ptr, pc;
    asm volatile(
        "cmp %1, %2\n"
        "sbc %0, xzr, xzr\n"
        : "=r" (mask)
        : "r" (idx), "Ir" (sz)
        : "cc");
    asm volatile(
        "cmp %1, #0\n"
        "csel %0, %x2, %x3, ne\n"
        : "=r" (sel)
        : "r" (mask), "rZ" (a), "rZ" (b)
        : "cc");
    asm volatile(
        "cmp %1, %2\n"
        "csel %0, %x3, %x4, eq\n"
        : "=r" (eq_sel)
        : "r" (idx), "Ir" (sz), "rZ" (a), "rZ" (b)
        : "cc");
    asm volatile("bic %0, %1, %2" : "=r" (masked_ptr) : "r" (0xff0fUL), "i" (0x0f00UL));
    asm volatile("adr %0, ." : "=r" (pc));
    return (sel * 3UL + eq_sel) + masked_ptr + (pc ? 1UL : 0UL);
}

unsigned long test_sp(void) {
    return current_sp;
}

void test_tlbi_and_ic(unsigned long addr) {
    asm volatile("tlbi vmalle1is" ::: "memory");
    asm volatile("tlbi vae1is, %0" :: "rZ" (addr) : "memory");
    asm volatile("ic ialluis" ::: "memory");
    asm volatile("ic ivau, %0" :: "r" (addr) : "memory");
}
SRC

cat >"$tmp/check.c" <<'SRC'
#include <stdint.h>
#include <stdio.h>

extern int *get_generic_ptr(void);
extern int *get_tern_eq(void);
extern int *get_tern_bare(void);
extern int *get_tern_elvis(void);
extern unsigned long test_typeof_generic_const(void);
extern int test_alt_cap(void);
extern uint64_t test_lse_and_cleanup(uint64_t *slot, uint64_t delta);
extern uint32_t test_xchg_alt(uint32_t *slot, uint32_t x);
extern uint64_t test_extable_rw(uint64_t *dst, const uint64_t *src);
extern unsigned long test_nospec_and_helpers(unsigned long idx, unsigned long sz,
                                             unsigned long a, unsigned long b);
extern unsigned long test_sp(void);

static uint64_t g_cleanup_seen = 0;
void cleanup_hook(uint64_t *p) { g_cleanup_seen = *p + 1000; }

int main(void) {
    if (*get_generic_ptr() != 11) return 1;
    if (*get_tern_eq() != 11) return 2;
    if (*get_tern_bare() != 22) return 3;
    if (*get_tern_elvis() != 11) return 4;
    if (test_typeof_generic_const() != 8) return 5;
    if (test_alt_cap() != 10) return 6;

    uint64_t slot = 40;
    if (test_lse_and_cleanup(&slot, 2) != 40 || slot != 42 || g_cleanup_seen != 1040) return 7;

    uint32_t x = 7;
    if (test_xchg_alt(&x, 99) != 7 || x != 99) return 8;

    uint64_t src = 123, dst = 0;
    if (test_extable_rw(&dst, &src) != 123 || dst != 128) return 9;

    unsigned long r1 = test_nospec_and_helpers(2, 5, 0x100, 0x200);
    unsigned long r2 = test_nospec_and_helpers(5, 5, 0x100, 0x200);
    if (r1 != ((0x100UL * 3UL + 0x200UL) + 0xf00fUL + 1UL)) return 10;
    if (r2 != ((0x200UL * 3UL + 0x100UL) + 0xf00fUL + 1UL)) return 11;

    if (!test_sp()) return 12;
    return 0;
}
SRC

target=("${GPUCC:-./build/gpucc}" --target=aarch64-linux-gnu -O2 -march=armv8.2-a -mgeneral-regs-only -fno-PIE -c)
"${target[@]}" "$tmp/kern.c" -o "$tmp/kern.o"

aarch64-linux-gnu-readelf -WS "$tmp/kern.o" | grep -q '\.altinstructions'
aarch64-linux-gnu-readelf -WS "$tmp/kern.o" | grep -q '__ex_table'
aarch64-linux-gnu-readelf -Wr "$tmp/kern.o" >"$tmp/relocs"
test "$(grep -c 'R_AARCH64_PREL32' "$tmp/relocs")" -ge 12

aarch64-linux-gnu-objdump -d --disassemble=test_tlbi_and_ic "$tmp/kern.o" >"$tmp/tlbi.s"
grep -qw 'tlbi' "$tmp/tlbi.s"
grep -qw 'ic' "$tmp/tlbi.s"

aarch64-linux-gnu-gcc -static -O2 "$tmp/check.c" "$tmp/kern.o" -o "$tmp/check"
timeout 10 qemu-aarch64-static "$tmp/check"

# Reject narrow 32-bit input in 64-bit nospec barrier.
cat >"$tmp/bad_nospec.c" <<'SRC'
unsigned long bad(unsigned int idx, unsigned long sz) {
    unsigned long mask;
    asm volatile("cmp %1, %2\nsbc %0, xzr, xzr\n"
                 : "=r" (mask) : "r" (idx), "Ir" (sz) : "cc");
    return mask;
}
SRC
if "${target[@]}" "$tmp/bad_nospec.c" -o "$tmp/bad.o" 2>"$tmp/err"; then exit 1; fi
grep -q 'unsupported assembly' "$tmp/err"
test ! -e "$tmp/bad.o"
echo "linux-kernel-asm passed"
