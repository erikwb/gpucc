#!/bin/sh
set -eu

GPUCC="${GPUCC_BIN:-./build/gpucc}"
CC="${AARCH64_CC:-aarch64-linux-gnu-gcc}"
READELF="${AARCH64_READELF:-aarch64-linux-gnu-readelf}"
OBJDUMP="${AARCH64_OBJDUMP:-aarch64-linux-gnu-objdump}"
QEMU="${AARCH64_QEMU:-qemu-aarch64-static}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Generate a 380 KiB single-macro expansion header (avd-av1.c push() pattern)
# and a >256-entry deferred global initializer with __alignof__(struct { char c; T x; })
python3 - "$TMP/wave5_gen.h" <<'PY'
import sys
with open(sys.argv[1], "w") as f:
    # ~400 KiB single macro expansion (avd-av1.c push() pattern: large dead-branch expansion)
    f.write("#define W5_LEAF(v) do { if (0) { volatile unsigned int w5_dead_pad_0123456789abcdef0123456789abcdef = (v); (void)w5_dead_pad_0123456789abcdef0123456789abcdef; } s += ((v) & 3u) + 1u; } while (0);\n")
    f.write("#define W5_X4(v)   W5_LEAF(v) W5_LEAF((v)+1u) W5_LEAF((v)+2u) W5_LEAF((v)+3u)\n")
    f.write("#define W5_X16(v)  W5_X4(v) W5_X4((v)+4u) W5_X4((v)+8u) W5_X4((v)+12u)\n")
    f.write("#define W5_X64(v)  W5_X16(v) W5_X16((v)+16u) W5_X16((v)+32u) W5_X16((v)+48u)\n")
    f.write("#define W5_X256(v) W5_X64(v) W5_X64((v)+64u) W5_X64((v)+128u) W5_X64((v)+192u)\n")
    f.write("#define W5_X1024(v) W5_X256(v) W5_X256((v)+256u) W5_X256((v)+512u) W5_X256((v)+768u)\n")
    f.write("#define W5_HUGE(v) do { W5_X1024(v) W5_X1024((v)+1024u) } while (0)\n")
    # 36-level nested parenthesized expression (ptrace.c depth > 32)
    expr = "42"
    for _ in range(36):
        expr = f"({expr} + 1)"
    f.write(f"#define W5_DEEP_PARENS {expr}\n")
    # Deferred global array >256 elements containing __alignof__(struct { char c; T x; })
    f.write("struct w5_field_desc { const char *name; unsigned int align; unsigned int size; };\n")
    f.write("struct w5_field_desc w5_trace_fields[] = {\n")
    types = ["unsigned char", "unsigned short", "unsigned int", "unsigned long"]
    for i in range(300):
        t = types[i % 4]
        f.write(f'    {{ "f{i}", __alignof__(struct {{ char c; {t} x; }}), sizeof({t}) }},\n')
    f.write("};\n")
PY

# 1. Kernel-style TU compiled with -mgeneral-regs-only, -fstack-protector-strong, -mbranch-protection=pac-ret
cat > "$TMP/wave5_kern.c" <<'EOF'
typedef unsigned long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef _Bool bool;
#define true 1
#define false 0

#include "wave5_gen.h"

/* A. Deep 36-level parens in global initializer + 380 KiB macro expansion */
unsigned long w5_deep_val = W5_DEEP_PARENS;

unsigned int test_huge_macro(unsigned int x) {
	unsigned int s = 0;
	W5_HUGE(x);
	return s;
}

unsigned int test_trace_fields_sum(void) {
	unsigned int s = 0;
	for (unsigned int i = 0; i < 300; i++)
		s += w5_trace_fields[i].align + w5_trace_fields[i].size;
	return s;
}

/* B. EXPORT_SYMBOL_FOR_MODULES multi-string .ascii */
int w5_exported_fn(int a) { return a + 7; }
asm(".section \".export_symbol\",\"a\"\n"
    "__export_symbol_w5_exported_fn:\n"
    "  .asciz \"GPL\"\n"
    "  .ascii \"module:\" \"cxl_core\" \"\\0\"\n"
    "  .balign 8\n"
    "  .quad w5_exported_fn\n"
    ".previous\n");

/* C. drivers/soc/apple/sleep.c stubs + eret */
extern void cpu_resume(void);
extern char t8142_el1_wfi_stub[], t8142_el1_wfi_stub_end[];
asm(".pushsection .text, \"ax\"\n"
    ".balign 64\n"
    ".global t8142_el1_wfi_stub\n"
    "t8142_el1_wfi_stub:\n"
    "1:\tdsb sy\n"
    "\tisb\n"
    "\twfi\n"
    "\tb 1b\n"
    ".global t8142_el1_wfi_stub_end\n"
    "t8142_el1_wfi_stub_end:\n"
    ".popsection\n");

asm("\t.pushsection .text, \"ax\"\n"
    "\t.type\tt8132_resume_stub, %function\n"
    "t8132_resume_stub:\n"
    "\tmovz\tx9, #0x882b, lsl #16\n"
    "\tmovk\tx9, #0x3, lsl #32\n"
    "\tstr\twzr, [x9, #0x2c]\n"
    "\tstr\twzr, [x9, #0x20]\n"
    "\tmovz\tw10, #0xa800\n"
    "\tmovk\tw10, #0x55d4, lsl #16\n"
    "\tstr\tw10, [x9, #0x28]\n"
    "\tmov\tw10, #1\n"
    "\tstr\tw10, [x9, #0x2c]\n"
    "\tb\tcpu_resume\n"
    "\t.size\tt8132_resume_stub, . - t8132_resume_stub\n"
    "\t.popsection\n");
void t8132_resume_stub(void);

asm("\t.pushsection .idmap.text, \"ax\"\n"
    "\t.balign 4\n"
    "\t.type ultra_engine_probe, %function\n"
    "ultra_engine_probe:\n"
    "\tmrs x1, mpidr_el1\n"
    "\tand x1, x1, #0xffffff\n"
    "\tcmp x1, #0x40, lsl #12\n"
    "\tb.ne 1f\n"
    "\tmrs x1, sctlr_el2\n"
    "\ttbnz x1, #0, 1f\n"
    "\tb cpu_resume\n"
    "1:\tret\n"
    "\t.size ultra_engine_probe, . - ultra_engine_probe\n"
    "ultra_resume_probe_end:\n"
    "\t.popsection\n");
extern char ultra_engine_probe[], ultra_resume_probe_end[];

u64 test_sleep_stub_sizes(void) {
	u64 a = (u64)(t8142_el1_wfi_stub_end - t8142_el1_wfi_stub);
	u64 b = (u64)(ultra_resume_probe_end - ultra_engine_probe);
	return a * 1000u + b + ((u64)t8132_resume_stub != 0u ? 1u : 0u);
}

void test_eret(void) {
	asm volatile("eret" ::: "memory");
}

/* D. Parameterized sys_reg(...), named/debug sysregs, wfet/wfit, sys/sysl, AT, .inst, gcssttr */
#define __DEFINE_ASM_GPR_NUMS \
	".irp num,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30\n" \
	".equ .L__gpr_num_x\\num, \\num\n" \
	".equ .L__gpr_num_w\\num, \\num\n" \
	".endr\n" \
	".equ .L__gpr_num_xzr, 31\n" \
	".equ .L__gpr_num_wzr, 31\n"

#define __stringify_1(x...) #x
#define __stringify(x...) __stringify_1(x)
#define sys_reg(op0, op1, crn, crm, op2) \
	(((op0) << 19) | ((op1) << 16) | ((crn) << 12) | ((crm) << 8) | ((op2) << 5))

#define __mrs_s(v, r) \
	__DEFINE_ASM_GPR_NUMS \
	".macro mrs_s, rt, sreg\n" \
	".inst (0xd5200000|(\\sreg)|(.L__gpr_num_\\rt))\n" \
	".endm\n" \
	"mrs_s " v ", " __stringify(r) "\n" \
	".purgem mrs_s"

#define __msr_s(r, v) \
	__DEFINE_ASM_GPR_NUMS \
	".macro msr_s, sreg, rt\n" \
	".inst (0xd5000000|(\\sreg)|(.L__gpr_num_\\rt))\n" \
	".endm\n" \
	"msr_s " __stringify(r) ", " v "\n" \
	".purgem msr_s"

#define SYS_ICC_AP0Rn_EL1(n) sys_reg(3, 0, 12, 8, 4 | n)
#define SYS_BRBSRC_EL1(n)    sys_reg(2, 1, 8, (n & 15), (((n & 16) >> 2) | 1))
#define SYS_RNDR_EL0         sys_reg(3, 3, 2, 4, 0)
#define SYS_RNDRRS_EL0       sys_reg(3, 3, 2, 4, 1)

u64 test_sysregs_and_gcs(u64 x) {
	u64 v = 0, t = 0;
	/* Parameterized sys_reg expressions */
	asm volatile(__mrs_s("%0", SYS_ICC_AP0Rn_EL1(0)) : "=r"(t)); v ^= t;
	asm volatile(__mrs_s("%0", SYS_BRBSRC_EL1(5)) : "=r"(t)); v ^= t;
	asm volatile(__mrs_s("%0", SYS_BRBSRC_EL1(21)) : "=r"(t)); v ^= t;
	/* Named 16-17 char sysregs + debug regs */
	asm volatile("mrs %0, id_aa64mmfr1_el1" : "=r"(t)); v ^= t;
	asm volatile("mrs %0, dbgauthstatus_el1" : "=r"(t)); v ^= t;
	asm volatile("mrs %0, dbgbvr3_el1" : "=r"(t)); v ^= t;
	asm volatile("mrs %0, vmpidr_el2" : "=r"(t)); v ^= t;
	asm volatile("mrs %0, spsr_irq" : "=r"(t)); v ^= t;
	/* WFET / WFIT */
	asm volatile("msr s0_3_c1_c0_0, %0" : : "r"(x));
	asm volatile("msr s0_3_c1_c0_1, %0" : : "r"(x));
	/* GCS sys / sysl / .inst 0-op / .inst rZ / BRB_IALL */
	asm volatile(".inst 0xd503227f" : : : "memory");
	asm volatile(".inst (0xd5000000 | ((1 << 19) | (1 << 16) | (7 << 12) | (2 << 8) | (4 << 5)) | 0x1f)");
	asm volatile("sys #3, C7, C7, #2, %0\n" : : "rZ"(x) : "memory");
	asm volatile("SYSL %0, #3, C7, C7, #3\n" : "=r"(t) : : "memory"); v ^= t;
	{
		register u64 *_addr __asm__("x0") = (u64 *)x;
		register u64 _val __asm__("x1") = x;
		asm volatile(".inst 0xd91f1c01\n" : : "rZ"(_val), "r"(_addr) : "memory");
	}
	/* AT address translation */
	asm volatile("at s1e1r, %0" : : "r"(x));
	asm volatile("at s1e0w, %0" : : "r"(x) : "memory");
	return v;
}

int test_gcssttr(u64 *addr, u64 val) {
	register u64 *_addr __asm__("x0") = addr;
	register u64 _val __asm__("x1") = val;
	int err = 0;
	asm volatile(
		"1: .inst 0xd91f1c01\n"
		"2: \n"
		__DEFINE_ASM_GPR_NUMS
		".pushsection __ex_table, \"a\"\n"
		".align 2\n"
		".long ((1b) - .)\n"
		".long ((2b) - .)\n"
		".short (2)\n"
		".short ((((.L__gpr_num_%w0) << 0) | ((.L__gpr_num_wzr) << 5)))\n"
		".popsection\n"
		: "+r"(err)
		: "rZ"(_val), "r"(_addr)
		: "memory");
	return err;
}

/* E. xpaclri(ptr) with x30 */
u64 test_xpaclri(u64 ptr) {
	register u64 __xpaclri_ptr asm("x30") = ptr;
	asm(".arch armv8.5-a\n"
	    "\thint\t#7\n"
	    : "+r"(__xpaclri_ptr));
	return __xpaclri_ptr;
}

/* F. __arm64_rndr / __arm64_rndrrs */
bool test_rndr(u64 *v, bool reseed) {
	bool ok;
	if (!reseed) {
		asm volatile(
			__mrs_s("%0", SYS_RNDR_EL0) "\n"
			"\tcset %w1, ne\n"
			: "=r"(*v), "=r"(ok)
			:
			: "cc");
	} else {
		asm volatile(
			__mrs_s("%0", SYS_RNDRRS_EL0) "\n"
			"\tcset %w1, ne\n"
			: "=r"(*v), "=r"(ok)
			:
			: "cc");
	}
	return ok;
}

/* G. arm_smccc_1_1 HVC / SMC / __fail_smccc_1_1 with r0..r7 & narrow arg */
struct smccc_res { u64 a0, a1, a2, a3; };
void test_smccc_hvc_smc(int mode, u32 fn, u8 small_arg, u64 big_arg, struct smccc_res *out) {
	register u64 r0 asm("r0");
	register u64 r1 asm("r1");
	register u64 r2 asm("r2");
	register u64 r3 asm("r3");
	register u64 arg0 asm("r0") = fn;
	register u8  arg1 asm("r1") = small_arg;
	register u64 arg2 asm("r2") = big_arg;
	if (mode == 1) {
		asm volatile("hvc\t#0\n"
			: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
			: "r"(arg0), "r"(arg1), "r"(arg2)
			: "memory");
		*out = (struct smccc_res){ r0, r1, r2, r3 };
	} else if (mode == 2) {
		asm volatile("smc\t#0\n"
			: "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
			: "r"(arg0), "r"(arg1), "r"(arg2)
			: "memory");
		*out = (struct smccc_res){ r0, r1, r2, r3 };
	} else {
		asm("" : : "r"(arg0), "r"(arg1), "r"(arg2) : "memory");
		out->a0 = (u64)-1LL;
	}
}

/* H. 14-deep promoted inline-asm wrapper chain (tests inline_depth=12 AND non-deleted fallback!)
 *    + stack-protector-strong buffer so IR_A64_GUARD_SAVE/CHECK are exercised. */
static inline u64 w5_inl_leaf(u64 x) {
	asm volatile("" ::: "memory");
	return x + 1u;
}
#define DEF_W5_WRAP(N, PREV) \
	static inline u64 w5_inl_##N(u64 x) { return w5_inl_##PREV(x) + 1u; }
DEF_W5_WRAP(1, leaf)
DEF_W5_WRAP(2, 1)
DEF_W5_WRAP(3, 2)
DEF_W5_WRAP(4, 3)
DEF_W5_WRAP(5, 4)
DEF_W5_WRAP(6, 5)
DEF_W5_WRAP(7, 6)
DEF_W5_WRAP(8, 7)
DEF_W5_WRAP(9, 8)
DEF_W5_WRAP(10, 9)
DEF_W5_WRAP(11, 10)
DEF_W5_WRAP(12, 11)
DEF_W5_WRAP(13, 12)

u64 test_deep_inline_and_guard(u64 x, u32 idx) {
	volatile u64 buf[4];
	buf[idx & 3u] = w5_inl_13(x);
	return buf[idx & 3u];
}

/* I. Apple T6000 deep WFI arming inline asm sequence (`drivers/soc/apple/sleep-t6000.h`) */
void test_t6000_deep_wfi_arm(u64 acc, u64 cyc) {
	asm volatile(
		"msr\tdaifset, #0xf\n\t"
		"mrs\tx3, sctlr_el1\n\t"
		"bic\tx3, x3, %[cbit]\n\t"
		"msr\tsctlr_el1, x3\n\t"
		"isb\n\t"
		"msr\tcsselr_el1, xzr\n\t"
		"isb\n\t"
		"mrs\tx3, ccsidr_el1\n\t"
		"and\tx4, x3, #7\n\t"
		"add\tx4, x4, #4\n\t"
		"ubfx\tx5, x3, #3, #10\n\t"
		"ubfx\tx6, x3, #13, #15\n\t"
		"clz\tw7, w5\n\t"
		"1:\n\t"
		"mov\tx8, x6\n\t"
		"2:\n\t"
		"lsl\tx9, x5, x7\n\t"
		"lsl\tx10, x8, x4\n\t"
		"orr\tx9, x9, x10\n\t"
		"dc\tcisw, x9\n\t"
		"subs\tx8, x8, #1\n\t"
		"b.ge\t2b\n\t"
		"subs\tx5, x5, #1\n\t"
		"b.ge\t1b\n\t"
		"dsb\tsy\n\t"
		"isb\n\t"
		"msr\tcntp_ctl_el0, xzr\n\t"
		"msr\tcntv_ctl_el0, xzr\n\t"
		"msr\ts3_1_c15_c0_0, xzr\n\t"
		"msr\ts3_5_c15_c6_0, %[acc]\n\t"
		"msr\ts3_5_c15_c5_0, %[cyc]\n\t"
		"isb\n\t"
		"mov\tx3, #1\n\t"
		"3:\n\t"
		"dsb\tsy\n\t"
		"isb\n\t"
		"wfi\n\t"
		"msr\ts3_5_c15_c1_1, x3\n\t"
		"b\t3b\n\t"
		:
		: [cbit] "i" (1UL << 2), [acc] "r" (acc), [cyc] "r" (cyc)
		: "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "memory"
	);
}

/* J. Multiple Clang `__attribute__((overloadable))` empty `static inline` stubs sharing one
 *    symbol name, called with a non-pure call argument (regression for `drivers/nvme/host/apple.c`). */
struct w5_lock_a { int v; };
struct w5_lock_b { struct w5_lock_a inner; };
static inline void w5_ctx_release(const struct w5_lock_a *p) __attribute__((overloadable)) { }
static inline void w5_ctx_release(const struct w5_lock_b *p) __attribute__((overloadable)) { }
static inline void w5_ctx_release(const int *p) __attribute__((overloadable)) { }
static inline struct w5_lock_a *w5_lock_check(struct w5_lock_b *b) {
	b->inner.v += 1;
	return &b->inner;
}
int test_overloadable_ctx_stub(int seed) {
	struct w5_lock_b lb = { { seed } };
	w5_ctx_release(w5_lock_check(&lb));
	return lb.inner.v;
}

/* K. Apple register-only set/way D-cache clean across all levels (`drivers/soc/apple/sleep-*.h`) */
void test_dcache_clean_all_levels(void) {
	u64 clidr, ccidx, lvl, ctype, ccsidr, lshift, way, mset, wshift, set, tmp;
	asm volatile(
		"dsb sy\n\t"
		"mrs %[clidr], clidr_el1\n\t"
		"mrs %[ccidx], id_aa64mmfr2_el1\n\t"
		"ubfx %[ccidx], %[ccidx], #20, #4\n\t"
		"mov %[lvl], #0\n\t"
		"1:\n\t"
		"cmp %[lvl], #7\n\t"
		"b.hs 5f\n\t"
		"add %[tmp], %[lvl], %[lvl], lsl #1\n\t"
		"lsr %[ctype], %[clidr], %[tmp]\n\t"
		"and %[ctype], %[ctype], #7\n\t"
		"cbz %[ctype], 5f\n\t"
		"cmp %[ctype], #2\n\t"
		"b.lo 4f\n\t"
		"cmp %[ctype], #4\n\t"
		"b.hi 4f\n\t"
		"lsl %[tmp], %[lvl], #1\n\t"
		"msr csselr_el1, %[tmp]\n\t"
		"isb\n\t"
		"mrs %[ccsidr], ccsidr_el1\n\t"
		"and %[lshift], %[ccsidr], #7\n\t"
		"add %[lshift], %[lshift], #4\n\t"
		"cbnz %[ccidx], 20f\n\t"
		"ubfx %[way], %[ccsidr], #3, #10\n\t"
		"ubfx %[mset], %[ccsidr], #13, #15\n\t"
		"b 21f\n\t"
		"20:\n\t"
		"ubfx %[way], %[ccsidr], #3, #21\n\t"
		"ubfx %[mset], %[ccsidr], #32, #24\n\t"
		"21:\n\t"
		"clz %w[wshift], %w[way]\n\t"
		"2:\n\t"
		"mov %[set], %[mset]\n\t"
		"lsl %[ctype], %[way], %[wshift]\n\t"
		"orr %[ctype], %[ctype], %[lvl], lsl #1\n\t"
		"3:\n\t"
		"lsl %[tmp], %[set], %[lshift]\n\t"
		"orr %[tmp], %[ctype], %[tmp]\n\t"
		"dc csw, %[tmp]\n\t"
		"subs %[set], %[set], #1\n\t"
		"b.ge 3b\n\t"
		"subs %[way], %[way], #1\n\t"
		"b.ge 2b\n\t"
		"dsb sy\n\t"
		"4:\n\t"
		"add %[lvl], %[lvl], #1\n\t"
		"b 1b\n\t"
		"5:\n\t"
		"msr csselr_el1, xzr\n\t"
		"dsb sy\n\t"
		"isb\n\t"
		: [clidr] "=&r"(clidr), [ccidx] "=&r"(ccidx), [lvl] "=&r"(lvl),
		  [ctype] "=&r"(ctype), [ccsidr] "=&r"(ccsidr), [lshift] "=&r"(lshift),
		  [way] "=&r"(way), [mset] "=&r"(mset), [wshift] "=&r"(wshift),
		  [set] "=&r"(set), [tmp] "=&r"(tmp)
		:
		: "cc", "memory");
}

/* Test L: Extended module-level exec asm (2-digit local labels, adrp/:lo12:,
 * ubfx, add/subs, lsl/lsr, orr shifted-reg, clz, msr daifset, dc cisw/csw) */
static __attribute__((used)) u64 w5_modasm_table[2] = {
	0x1234567800abcdefULL, 0x0000000000000055ULL
};
asm(
"\t.pushsection .text, \"ax\"\n"
"\t.global w5_modasm_eval\n"
"\t.type w5_modasm_eval, %function\n"
"w5_modasm_eval:\n"
"\tadrp x1, w5_modasm_table\n"
"\tadd x1, x1, :lo12:w5_modasm_table\n"
"\tldr x2, [x1]\n"
"\tldr x3, [x1, #8]\n"
"\tubfx x5, x2, #32, #16\n"
"\tcbnz x0, 20f\n"
"\tmov x4, #7\n"
"\tb 21f\n"
"20:\tadd x4, x0, x0, lsl #1\n"
"21:\tclz w6, w5\n"
"\tlsl x7, x3, #2\n"
"\tlsr x8, x5, #4\n"
"\torr x9, x7, x8, lsl #1\n"
"\tmov x10, #3\n"
"30:\tadd x9, x9, #1\n"
"\tsubs x10, x10, #1\n"
"\tb.ge 30b\n"
"\tmov x11, #1\n"
"\tlsl x12, x6, x11\n"
"\tlsr x12, x12, x11\n"
"\torr x13, x9, xzr\n"
"\tadd x13, x13, x4\n"
"\tadd x0, x13, x12\n"
"\tret\n"
"\t.size w5_modasm_eval, . - w5_modasm_eval\n"
"\t.popsection\n"
);
extern u64 w5_modasm_eval(u64 x);

asm(
"\t.pushsection .text, \"ax\"\n"
"\t.type w5_t8103_cpu_off_like, %function\n"
"w5_t8103_cpu_off_like:\n"
"\tmsr daifset, #0xf\n"
"\tmrs x3, CurrentEL\n"
"\tcmp x3, #(2 << 2)\n"
"\tb.ne 12f\n"
"\tmsr s3_5_c14_c2_1, xzr\n"
"12:\tdc cisw, x15\n"
"\tdc csw, x15\n"
"\tret\n"
"\t.size w5_t8103_cpu_off_like, . - w5_t8103_cpu_off_like\n"
"\t.popsection\n"
);
void w5_t8103_cpu_off_like(void);
EOF

# 2. NEON / SHA3 eor3 TU (compiled WITHOUT -mgeneral-regs-only)
cat > "$TMP/wave5_eor3.c" <<'EOF'
#include <arm_neon.h>

static inline uint64x2_t eor3(uint64x2_t p, uint64x2_t q, uint64x2_t r) {
	uint64x2_t res;
	asm(".arch armv8.5-a\n" ".arch_extension sha3\n"
	    "eor3 %0.16b, %1.16b, %2.16b, %3.16b"
	    : "=w"(res) : "w"(p), "w"(q), "w"(r));
	return res;
}

void test_xor_eor3(uint64_t *dst, const uint64_t *a, const uint64_t *b, const uint64_t *c) {
	uint64x2_t v = eor3(vld1q_u64(a), vld1q_u64(b), vld1q_u64(c));
	vst1q_u64(dst, v);
}
EOF

# 3. Host driver compiled by GCC to link & execute all safe runtime tests
cat > "$TMP/driver.c" <<'EOF'
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

extern unsigned long w5_deep_val;
extern unsigned int test_huge_macro(unsigned int x);
extern unsigned int test_trace_fields_sum(void);
extern int w5_exported_fn(int a);
extern uint64_t test_sleep_stub_sizes(void);
extern uint64_t test_xpaclri(uint64_t ptr);
struct smccc_res { uint64_t a0, a1, a2, a3; };
extern void test_smccc_hvc_smc(int mode, uint32_t fn, uint8_t small_arg, uint64_t big_arg, struct smccc_res *out);
extern uint64_t test_deep_inline_and_guard(uint64_t x, uint32_t idx);
extern int test_overloadable_ctx_stub(int seed);
extern uint64_t w5_modasm_eval(uint64_t x);

void cpu_resume(void) {}

int main(void) {
	if (w5_deep_val != 78ul) { fprintf(stderr, "deep_val=%lu\n", w5_deep_val); return 1; }
	/* W5_HUGE(0): 2048 leaves -> 512 * ((0+1)+(1+1)+(2+1)+(3+1)) = 512 * 10 = 5120 */
	unsigned int hm = test_huge_macro(0u);
	if (hm != 5120u) { fprintf(stderr, "huge_macro=%u\n", hm); return 2; }
	/* 75 * ((1+1) + (2+2) + (4+4) + (8+8)) = 75 * 30 = 2250 */
	unsigned int tf = test_trace_fields_sum();
	if (tf != 2250u) { fprintf(stderr, "trace_fields=%u\n", tf); return 3; }
	if (w5_exported_fn(5) != 12) { fprintf(stderr, "exported_fn\n"); return 4; }
	/* t8142_el1_wfi_stub = 16 bytes, ultra_engine_probe = 32 bytes, t8132_resume_stub non-null */
	uint64_t ss = test_sleep_stub_sizes();
	if (ss != 16033ull) { fprintf(stderr, "sleep_stub_sizes=%llu\n", (unsigned long long)ss); return 5; }
	/* xpaclri on an unauthenticated canonical address preserves it */
	uint64_t xp = test_xpaclri(0x0000123456789abcull);
	if (xp != 0x0000123456789abcull) { fprintf(stderr, "xpaclri=%llx\n", (unsigned long long)xp); return 6; }
	struct smccc_res res = { 0, 0, 0, 0 };
	test_smccc_hvc_smc(0, 0x80000000u, 7u, 99ull, &res);
	if (res.a0 != (uint64_t)-1ll) { fprintf(stderr, "fail_smccc=%llx\n", (unsigned long long)res.a0); return 7; }
	uint64_t di = test_deep_inline_and_guard(100ull, 2u);
	if (di != 114ull) { fprintf(stderr, "deep_inline=%llu\n", (unsigned long long)di); return 8; }
	if (test_overloadable_ctx_stub(41) != 42) { fprintf(stderr, "overloadable_ctx_stub\n"); return 9; }
	uint64_t ma1 = w5_modasm_eval(10ull);
	uint64_t ma0 = w5_modasm_eval(0ull);
	if (ma1 != 3089ull || ma0 != 3066ull) {
		fprintf(stderr, "modasm_eval=%llu,%llu\n", (unsigned long long)ma1, (unsigned long long)ma0);
		return 10;
	}
	return 0;
}
EOF

# Compile kernel TU twice and check byte-identical determinism
"$GPUCC" --target=aarch64-linux-gnu -O2 -mcmodel=kernel -mgeneral-regs-only \
    -ffreestanding -fno-PIE -fstack-protector-strong -mstack-protector-guard=global \
    -mbranch-protection=pac-ret -I "$TMP" \
    -c "$TMP/wave5_kern.c" -o "$TMP/wave5_kern.o"
"$GPUCC" --target=aarch64-linux-gnu -O2 -mcmodel=kernel -mgeneral-regs-only \
    -ffreestanding -fno-PIE -fstack-protector-strong -mstack-protector-guard=global \
    -mbranch-protection=pac-ret -I "$TMP" \
    -c "$TMP/wave5_kern.c" -o "$TMP/wave5_kern_bi.o"
cmp "$TMP/wave5_kern.o" "$TMP/wave5_kern_bi.o"

# Compile NEON/SHA3 eor3 TU
"$GPUCC" --target=aarch64-linux-gnu -O2 -c "$TMP/wave5_eor3.c" -o "$TMP/wave5_eor3.o"

# Verify ELF sections, symbols, relocations, and instruction encodings
"$OBJDUMP" -dr "$TMP/wave5_kern.o" > "$TMP/kern.dis"
"$OBJDUMP" -d  "$TMP/wave5_eor3.o" > "$TMP/eor3.dis"
"$READELF" -sW "$TMP/wave5_kern.o" > "$TMP/kern.syms"
"$READELF" -rW "$TMP/wave5_kern.o" > "$TMP/kern.rel"
"$READELF" -x .export_symbol "$TMP/wave5_kern.o" > "$TMP/kern.exp"

python3 - "$TMP" <<'PY'
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
dis = (tmp / "kern.dis").read_text()
eor = (tmp / "eor3.dis").read_text()
syms = (tmp / "kern.syms").read_text()
rel = (tmp / "kern.rel").read_text()
exp = (tmp / "kern.exp").read_text()

# Check EXPORT_SYMBOL_FOR_MODULES payload ("GPL\0module:cxl_core\0") across 16B dump lines
exp_hex = "".join(
    "".join(line.split()[1:5])
    for line in exp.splitlines()
    if line.strip().startswith("0x")
)
assert "47504c006d6f64756c653a63786c5f636f726500" in exp_hex, f"missing GPL\\0module:cxl_core\\0 in .export_symbol:\n{exp}"

# Check sleep.c stubs + R_AARCH64_JUMP26 + ADRP/LO12
assert "R_AARCH64_JUMP26" in rel and "cpu_resume" in rel, f"missing JUMP26 cpu_resume:\n{rel}"
assert "R_AARCH64_ADR_PREL_PG_HI21" in rel and "w5_modasm_table" in rel, f"missing ADRP reloc:\n{rel}"
assert "R_AARCH64_ADD_ABS_LO12_NC" in rel, f"missing LO12 reloc:\n{rel}"
assert "t8142_el1_wfi_stub_end" in syms, "missing t8142_el1_wfi_stub_end"
assert "ultra_resume_probe_end" in syms, "missing ultra_resume_probe_end"
for expected_hex in [
    "d69f03e0", # eret
    "d2b10569", # movz x9, #0x882b, lsl #16
    "f2c00069", # movk x9, #0x3, lsl #32
    "b9002d3f", # str wzr, [x9, #0x2c]
    "72aaba8a", # movk w10, #0x55d4, lsl #16
    "f141003f", # cmp x1, #0x40, lsl #12
    "d538c888", # mrs x8, SYS_ICC_AP0R0_EL1 (3,0,12,8,4)
    "d5318528", # mrs x8, SYS_BRBSRC_EL1(5) (2,1,8,5,1)
    "d53185a8", # mrs x8, SYS_BRBSRC_EL1(21) (2,1,8,5,5)
    "d5380728", # mrs x8, id_aa64mmfr1_el1
    "d5307ec8", # mrs x8, dbgauthstatus_el1
    "d5300388", # mrs x8, dbgbvr3_el1
    "d53c00a8", # mrs x8, vmpidr_el2
    "d53c4308", # mrs x8, spsr_irq
    "d5031008", # wfet x8
    "d5031028", # wfit x8
    "d503227f", # gcsb dsync
    "d509729f", # brb iall
    "d50b7748", # gcsss1 x8
    "d52b7768", # gcsss2 x8
    "d91f1c01", # gcssttr x1, [x0]
    "d5087808", # at s1e1r, x8
    "d5087868", # at s1e0w, x8
    "d503233f", # paciasp (xpaclri marks nonleaf)
    "d50320ff", # xpaclri
    "d53b2408", # mrs x8, rndr
    "d53b2428", # mrs x8, rndrrs
    "1a9f07ea", # cset w10, ne
    "d4000002", # hvc #0
    "d4000003", # smc #0
    "d5034fdf", # msr daifset, #0xf
    "927df863", # and x3, x3, #~4 (bic x3, x3, #4)
    "d5087e49", # dc cisw, x9
    "d51df600", # msr s3_5_c15_c6_0, x0
    "d51df501", # msr s3_5_c15_c5_0, x1
    "d503207f", # wfi
    "17fffffc", # b 3b
    "d5390020", # mrs x0, clidr_el1
    "d5380741", # mrs x1, id_aa64mmfr2_el1
    "d5087a4b", # dc csw, x11
    "17ffffdd", # b 1b (dcache_clean_all_levels)
    "d5087e4f", # dc cisw, x15 (module-asm)
    "d5087a4f", # dc csw, x15 (module-asm)
    "d5384243", # mrs x3, CurrentEL (module-asm)
    "d51de23f", # msr s3_5_c14_c2_1, xzr (module-asm)
]:
    assert expected_hex in dis, f"missing expected opcode {expected_hex} in kern.dis"

# Check paciasp inside test_xpaclri specifically (nonleaf PAC_RET)
xp_start = dis.find("<test_xpaclri>:")
assert xp_start != -1, "missing <test_xpaclri> in kern.dis"
xp_end = dis.find("\n\n", xp_start)
xp_blk = dis[xp_start:xp_end if xp_end != -1 else len(dis)]
assert "d503233f" in xp_blk and "d50320ff" in xp_blk, f"missing paciasp/xpaclri in test_xpaclri:\n{xp_blk}"

# Check __ex_table generated for gcssttr and __stack_chk_guard preserved
assert "__ex_table" in rel, f"missing __ex_table relocation for gcssttr:\n{rel}"
assert "__stack_chk_guard" in syms, f"missing __stack_chk_guard in syms:\n{syms}"

# Check eor3 opcode
assert "ce114a10" in eor, f"missing eor3 opcode ce114a10 in eor3.dis:\n{eor}"
PY

# Link & run driver under QEMU (or native aarch64)
"$CC" -static -fno-stack-protector "$TMP/driver.c" "$TMP/wave5_kern.o" -o "$TMP/wave5_check"
timeout 10 "$QEMU" "$TMP/wave5_check"
echo "aurora-linux-wave5: PASS"
