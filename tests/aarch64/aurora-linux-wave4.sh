#!/bin/sh
set -eu

GPUCC="${GPUCC_BIN:-./build/gpucc}"
CC="${AARCH64_CC:-aarch64-linux-gnu-gcc}"
READELF="${AARCH64_READELF:-aarch64-linux-gnu-readelf}"
OBJDUMP="${AARCH64_OBJDUMP:-aarch64-linux-gnu-objdump}"
QEMU="${AARCH64_QEMU:-qemu-aarch64-static}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Sub-header for computed `#include __TRACE_INCLUDE(TRACE_INCLUDE_FILE)` (define_trace.h:118)
cat > "$TMP/my_trace.h" <<'EOF'
#define TRACE_SUBHDR_MAGIC 0x4242u
EOF

# 67,000 macros header to exercise 20-bit PpMacroVer (>65,534 macros/TU) + hash_cap 8192
python3 - "$TMP/many_macros.h" <<'PY'
import sys
with open(sys.argv[1], "w") as f:
    for i in range(67000):
        f.write(f"#define BIG_M_{i} ({i}u)\n")
PY

# 1. Main kernel-style TU compiled with -mgeneral-regs-only
cat > "$TMP/wave4_kern.c" <<'EOF'
typedef unsigned long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

#define __stringify_1(x...) #x
#define __stringify(x...) __stringify_1(x)

/* A. Computed include matching include/trace/define_trace.h:118 */
#define __TRACE_INCLUDE(system) __stringify(TRACE_INCLUDE_PATH/system.h)
#define TRACE_INCLUDE_PATH .
#define TRACE_INCLUDE_FILE my_trace
#include __TRACE_INCLUDE(TRACE_INCLUDE_FILE)

/* B. 67,000+ macros (tests 20-bit PpMacroVer next_tag) */
#include "many_macros.h"

u32 test_pp_macros(void) {
	return TRACE_SUBHDR_MAGIC + BIG_M_0 + BIG_M_66999;
}

/* C. Deep nested macro expansion (>20 levels) */
#define NEST0(x)  ((x) + 1u)
#define NEST1(x)  NEST0(NEST0(x))
#define NEST2(x)  NEST1(x)
#define NEST3(x)  NEST2(x)
#define NEST4(x)  NEST3(x)
#define NEST5(x)  NEST4(x)
#define NEST6(x)  NEST5(x)
#define NEST7(x)  NEST6(x)
#define NEST8(x)  NEST7(x)
#define NEST9(x)  NEST8(x)
#define NEST10(x) NEST9(x)
#define NEST11(x) NEST10(x)
#define NEST12(x) NEST11(x)
#define NEST13(x) NEST12(x)
#define NEST14(x) NEST13(x)
#define NEST15(x) NEST14(x)
#define NEST16(x) NEST15(x)
#define NEST17(x) NEST16(x)
#define NEST18(x) NEST17(x)
#define NEST19(x) NEST18(x)
#define NEST20(x) NEST19(x)
#define NEST21(x) NEST20(x)
#define NEST22(x) NEST21(x)
#define NEST23(x) NEST22(x)
#define NEST24(x) NEST23(x)

u32 test_deep_macro(u32 x) {
	return NEST24(x);
}

/* D. tracepoint_enabled parenthesized base + 2-level static_key_false/true wrapper promotion */
struct static_key { int enabled; unsigned long type; };
struct static_key_false { struct static_key key; };
struct tracepoint { const char *name; struct static_key key; };
struct tp_false_wrap { const char *name; struct static_key_false key; };
struct tracepoint __tracepoint_demo = { "demo", { 0, 0 } };
struct tp_false_wrap __tracepoint_false_demo = { "demo_f", { { 0, 0 } } };

#define JUMP_TABLE_ENTRY(key, label) \
	".pushsection	__jump_table, \"aw\"\n\t" \
	".align		3\n\t" \
	".long		1b - ., " label " - .\n\t" \
	".quad		" key " - .\n\t" \
	".popsection\n\t"

static __inline__ __attribute__((__always_inline__))
int arch_static_branch(struct static_key * const key, const int branch) {
	char *k = &((char *)key)[branch];
	asm goto(
		"1:	nop\n\t"
		JUMP_TABLE_ENTRY("%c0", "%l[l_yes]")
		: : "i"(k) : : l_yes
	);
	return 0;
l_yes:
	return 1;
}

static __inline__ __attribute__((__always_inline__))
int arch_static_branch_jump(struct static_key * const key, const int branch) {
	char *k = &((char *)key)[branch];
	asm goto(
		"1:	b	%l[l_yes]\n\t"
		JUMP_TABLE_ENTRY("%c0", "%l[l_yes]")
		: : "i"(k) : : l_yes
	);
	return 0;
l_yes:
	return 1;
}

static __inline__ __attribute__((__always_inline__))
int static_key_false(struct static_key *key) {
	return arch_static_branch(key, 0);
}

static __inline__ __attribute__((__always_inline__))
int static_key_true(struct static_key *key) {
	return !arch_static_branch_jump(key, 1);
}

static __inline__ __attribute__((__always_inline__))
int tp_wrapper_2hop(struct static_key *k) {
	return static_key_false(k);
}

int test_tp_and_wrappers(int x) {
	int r = x;
	if (arch_static_branch(&(&(__tracepoint_false_demo).key)->key, 0))
		r += 100;
	if (static_key_false(&(__tracepoint_demo).key))
		r += 200;
	if (tp_wrapper_2hop(&(__tracepoint_demo).key))
		r += 400;
	if (!static_key_true(&(__tracepoint_demo).key))
		r += 10;
	return r;
}

/* E. File-scope module assembly: __TRACEPOINT_ENTRY, SYMBOL_CRC, PCI_FIXUP, exec .pushsection */
static void my_pci_hook(void) {}
asm("	.section \"__tracepoints_ptrs\", \"a\"\n"
    "	.balign 4\n"
    "	.long __tracepoint_demo - .\n"
    "	.previous\n");
asm("	.section \"___kcrctab+demo_sym\",\"a\"\n"
    "	.balign 4\n"
    "__crc_demo_sym:\n"
    "	.long 0x12345678\n"
    "	.previous\n");
asm(".section .pci_fixup_early, \"a\"\n"
    ".balign 16\n"
    ".short (~0), 0x106b\n"
    ".long (~0), 0\n"
    ".long my_pci_hook - .\n"
    ".previous\n");

/* Asm-before-proto in .cpuidle.text (drivers/cpuidle/cpuidle-apple.c) */
asm(
	".pushsection .cpuidle.text, \"ax\"\n"
	".type apple_cpu_deep_wfi, @function\n"
	"apple_cpu_deep_wfi:\n"
		"str x30, [sp, #-16]!\n"
		"stp x28, x29, [sp, #-16]!\n"
		"mrs x0, s3_5_c15_c5_0\n"
		"orr x0, x0, #(3L << 24)\n"
		"msr s3_5_c15_c5_0, x0\n"
	"1:\n"
		"dsb sy\n"
		"wfi\n"
		"mrs x0, ISR_EL1\n"
		"cbz x0, 1b\n"
		"mrs x0, s3_5_c15_c5_0\n"
		"bic x0, x0, #(1L << 24)\n"
		"msr s3_5_c15_c5_0, x0\n"
		"ldp x28, x29, [sp], #16\n"
		"ldr x30, [sp], #16\n"
		"ret\n"
	".popsection\n"
);
void apple_cpu_deep_wfi(void);

/* Proto-before-asm in .text (arch/arm64/net/bpf_jit_comp.c) */
void dummy_tramp(void);
asm(
	".pushsection .text, \"ax\", @progbits\n"
	".global dummy_tramp\n"
	".type dummy_tramp, %function\n"
	"dummy_tramp:\n"
	"bti j\n"
	"mov x10, x30\n"
	"mov x30, x9\n"
	"ret x10\n"
	".size dummy_tramp, .-dummy_tramp\n"
	".popsection\n"
);

void *get_asm_fn_ptrs(int which) {
	return which ? (void *)dummy_tramp : (void *)apple_cpu_deep_wfi;
}

/* F. ALTERNATIVE_CB referencing an extern callback not used anywhere else in the TU */
extern void my_alt_cb(void);
void test_alt_cb(void) {
	asm volatile(
		"661:\n\t"
		"nop\n"
		"662:\n"
		".pushsection .altinstructions,\"a\"\n"
		" .word 661b - .\n"
		" .word my_alt_cb - .\n"
		" .hword 32775\n"
		" .byte 662b-661b\n"
		" .byte 664f-663f\n"
		".popsection\n"
		"663:\n"
		"664:\n"
		::: "memory"
	);
}

/* G. Compile-time constant FP folded to int under -mgeneral-regs-only */
#define MOUSE_DIMENSION_X (float)9056
#define MOUSE_MIN_X -1100
#define MOUSE_MAX_X 1258
#define MOUSE_RES_X ((MOUSE_MAX_X - MOUSE_MIN_X) / (MOUSE_DIMENSION_X / 100))

static int sink_int(int a, int b) { return a + b; }
struct tuner_st { unsigned int radio_freq; };

unsigned int test_const_fp_int(struct tuner_st *t) {
	unsigned int freq = 100u;
	freq += (unsigned int)(10.7 * 16000);
	t->radio_freq = 87.5 * 16000;
	int res = sink_int(1, MOUSE_RES_X);
	int loc = 12.5 * 4;
	/* Exact integer division inside const FP expression: (1/2) == 0, (3/2) == 1 */
	int idiv_check = (int)(10.0 * (1 / 2)) + (int)((3 / 2) + 0.5); /* 0 + 1 = 1 */
	/* Narrow integer cast truncation inside const FP expression */
	int narrow_check = (int)((unsigned char)300 + 0.0); /* 44 */
	return freq + t->radio_freq + (unsigned int)res + (unsigned int)loc + (unsigned int)idiv_check + (unsigned int)narrow_check;
}

int test_const_fp_ret(void) {
	return 6.25 * 8;
}

/* H. Inline asm: nops(N), dc cvau, stp/ldp, DART stp+dsb+.inst+dsb, AMX, WKdm, PMGR .balign 64 */
void test_nops_and_dc(void *p) {
	asm volatile(".rept 4\nnop\n.endr\n");
	asm("dc cvau, %0" :: "r"(p));
}

void test_stp_ldp(u64 lo, u64 hi, u64 *buf, u64 *out_lo, u64 *out_hi) {
	u64 rlo = 0, rhi = 0;
	asm volatile("stp %0, %1, [%2]" :: "r"(lo), "r"(hi), "r"(buf) : "memory");
	asm volatile("ldp %0, %1, [%2]" : "=&r"(rlo), "=&r"(rhi) : "r"(buf) : "memory");
	*out_lo = rlo;
	*out_hi = rhi;
}

void test_dart_tlbi(u64 lo, u64 hi, void *reg) {
	asm volatile("stp %0, %1, [%2]\n"
		     "dsb ish\n"
		     ".inst 0xd50881bf\n"
		     "dsb osh\n"
		     :: "r"(lo), "r"(hi), "r"(reg) : "memory");
}

static __inline__ __attribute__((__always_inline__))
void amx_op(const u32 op, u64 operand) {
	register u64 x0 asm("x0") = operand;
	asm volatile(".inst (0x00201000 | (%1 << 5))" :: "r"(x0), "i"(op) : "memory");
}

void test_amx_and_wkdm(u64 a, u64 b) {
	asm volatile("nop\n\tnop\n\tnop\n\t.inst 0x00201220" ::: "memory");
	amx_op(2u, a);
	register unsigned long x0 asm("x0") = a;
	register unsigned long x1 asm("x1") = b;
	asm volatile(".inst 0x00200820 // wkdmc x0, x1"
		     : "+r"(x0), "+r"(x1) :: "memory", "cc");
}

__attribute__((noinline))
u32 test_pmgr_step(u32 *reg, u32 state) {
	u32 val;
	unsigned long cnt = 16UL;
	asm volatile(".balign 64\n\t"
		     "ldr	%w0, [%2]\n\t"
		     "bfi	%w0, %w3, #0, #4\n\t"
		     "dsb	sy\n\t"
		     "isb\n\t"
		     "str	%w0, [%2]\n\t"
		     "1:\n\t"
		     "ldr	%w0, [%2]\n\t"
		     "tbz	%w0, #31, 2f\n\t"
		     "subs	%1, %1, #1\n\t"
		     "b.ne	1b\n\t"
		     "2:\n\t"
		     "dsb	sy\n\t"
		     : "=&r"(val), "+r"(cnt)
		     : "r"(reg), "r"(state)
		     : "memory", "cc");
	return val;
}
EOF

# 2. Indirect >16B all-double struct (AMD DML Watermarks/Latencies, non-HFA)
cat > "$TMP/wave4_fp_struct.c" <<'EOF'
struct Watermarks {
	double a, b, c, d, e;
};

struct Watermarks scale_watermarks(struct Watermarks w, double f) {
	struct Watermarks out;
	out.a = w.a * f;
	out.b = w.b * f;
	out.c = w.c * f;
	out.d = w.d * f;
	out.e = w.e * f;
	return out;
}
EOF

cat > "$TMP/driver.c" <<'EOF'
#include <stdio.h>
typedef unsigned long u64;
typedef unsigned int u32;

struct tuner_st { unsigned int radio_freq; };
struct Watermarks { double a, b, c, d, e; };

void my_alt_cb(void) {}
extern u32 test_pp_macros(void);
extern u32 test_deep_macro(u32 x);
extern int test_tp_and_wrappers(int x);
extern void *get_asm_fn_ptrs(int which);
extern unsigned int test_const_fp_int(struct tuner_st *t);
extern int test_const_fp_ret(void);
extern void test_stp_ldp(u64 lo, u64 hi, u64 *buf, u64 *out_lo, u64 *out_hi);
extern u32 test_pmgr_step(u32 *reg, u32 state);
extern struct Watermarks scale_watermarks(struct Watermarks w, double f);

int main(void) {
	if (test_pp_macros() != 0x4242u + 66999u) {
		fprintf(stderr, "pp_macros=%u\n", test_pp_macros());
		return 1;
	}
	if (test_deep_macro(10u) != 12u) {
		fprintf(stderr, "deep_macro=%u\n", test_deep_macro(10u));
		return 1;
	}
	if (test_tp_and_wrappers(5) != 15) {
		fprintf(stderr, "tp_and_wrappers=%d\n", test_tp_and_wrappers(5));
		return 1;
	}
	if (!get_asm_fn_ptrs(0) || !get_asm_fn_ptrs(1)) {
		fprintf(stderr, "asm fn ptrs null\n");
		return 1;
	}
	struct tuner_st ts = { 0 };
	unsigned int fp_sum = test_const_fp_int(&ts);
	if (ts.radio_freq != 1400000u || fp_sum != 100u + 171200u + 1400000u + 27u + 50u + 1u + 44u) {
		fprintf(stderr, "const_fp_int: radio=%u sum=%u\n", ts.radio_freq, fp_sum);
		return 1;
	}
	if (test_const_fp_ret() != 50) {
		fprintf(stderr, "const_fp_ret=%d\n", test_const_fp_ret());
		return 1;
	}
	u64 buf[2] = { 0, 0 }, olo = 0, ohi = 0;
	test_stp_ldp(0x1122334455667788ULL, 0x99aabbccddeeff00ULL, buf, &olo, &ohi);
	if (olo != 0x1122334455667788ULL || ohi != 0x99aabbccddeeff00ULL) {
		fprintf(stderr, "stp_ldp mismatch: %lx %lx\n", olo, ohi);
		return 1;
	}
	u32 reg = 0x12345670u; /* bit 31 clear -> exits busy poll on first iteration */
	u32 got = test_pmgr_step(&reg, 0xbu);
	if (got != 0x1234567bu || reg != 0x1234567bu) {
		fprintf(stderr, "pmgr_step: got=0x%x reg=0x%x\n", got, reg);
		return 1;
	}
	struct Watermarks w = { 1.0, 2.0, 3.0, 4.0, 5.0 };
	struct Watermarks r = scale_watermarks(w, 2.5);
	if (r.a != 2.5 || r.b != 5.0 || r.c != 7.5 || r.d != 10.0 || r.e != 12.5) {
		fprintf(stderr, "watermarks mismatch: %f %f %f %f %f\n", r.a, r.b, r.c, r.d, r.e);
		return 1;
	}
	return 0;
}
EOF

# Compile twice and verify byte-identical output for both TUs!
"$GPUCC" --target=aarch64-linux-gnu -O2 -mgeneral-regs-only -falign-functions=4 -I"$TMP" -c "$TMP/wave4_kern.c" -o "$TMP/k1.o"
"$GPUCC" --target=aarch64-linux-gnu -O2 -mgeneral-regs-only -falign-functions=4 -I"$TMP" -c "$TMP/wave4_kern.c" -o "$TMP/k2.o"
cmp "$TMP/k1.o" "$TMP/k2.o"

"$GPUCC" --target=aarch64-linux-gnu -O2 -falign-functions=4 -c "$TMP/wave4_fp_struct.c" -o "$TMP/f1.o"
"$GPUCC" --target=aarch64-linux-gnu -O2 -falign-functions=4 -c "$TMP/wave4_fp_struct.c" -o "$TMP/f2.o"
cmp "$TMP/f1.o" "$TMP/f2.o"

# Verify sections, alignments, relocs, and disassembly
SECS="$("$READELF" -SW "$TMP/k1.o")"
echo "$SECS" | grep -q '__tracepoints_ptrs'
echo "$SECS" | grep -q '___kcrctab+demo_sym'
echo "$SECS" | grep -q '\.pci_fixup_early'
echo "$SECS" | grep -q '\.cpuidle\.text'
echo "$SECS" | grep -q '\.text\.asm'
echo "$SECS" | grep -q '\.altinstructions'
# Verify .text sh_addralign is 64 due to .balign 64 in test_pmgr_step
echo "$SECS" | awk '$2 == ".text" { if ($NF+0 < 64) exit 1 }'

# Verify ALTERNATIVE_CB reloc targets my_alt_cb (not sym 0!)
RELAS="$("$READELF" -rW "$TMP/k1.o")"
echo "$RELAS" | grep -q 'my_alt_cb'

# Verify disassembly of key instructions and 64-byte alignment of test_pmgr_step loop
DIS="$("$OBJDUMP" -d "$TMP/k1.o")"
echo "$DIS" | grep -q 'dc	cvau,'
echo "$DIS" | grep -q '00201220'
echo "$DIS" | grep -q '00201040'
echo "$DIS" | grep -q '00200820'
echo "$DIS" | grep -q 'bfxil'
# Verify first ldr w8, [x3] in test_pmgr_step is 64-byte aligned (address ends in 00, 40, 80, or c0)
PMGR_ADDR="$(echo "$DIS" | awk '/<test_pmgr_step>:/{f=1;next} f && /b9400068/{gsub(/:/,"",$1); print $1; exit}')"
[ -n "$PMGR_ADDR" ]
python3 -c "assert int('$PMGR_ADDR', 16) % 64 == 0, f'unaligned pmgr addr 0x$PMGR_ADDR'"

# Verify apple_cpu_deep_wfi and dummy_tramp symbols & encodings
SYMS="$("$READELF" -sW "$TMP/k1.o")"
echo "$SYMS" | grep 'apple_cpu_deep_wfi' | grep -q 'FUNC'
echo "$SYMS" | grep 'dummy_tramp' | grep -q 'FUNC.*GLOBAL'

# Link and execute under native ARM64 / QEMU
"$CC" -static "$TMP/driver.c" "$TMP/k1.o" "$TMP/f1.o" -o "$TMP/test_bin"
"$QEMU" "$TMP/test_bin"

echo "aurora-linux-wave4 passed"
