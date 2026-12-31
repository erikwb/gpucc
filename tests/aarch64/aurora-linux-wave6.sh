#!/bin/sh
set -eu

GPUCC="${GPUCC_BIN:-./build/gpucc}"
CC="${AARCH64_CC:-aarch64-linux-gnu-gcc}"
READELF="${AARCH64_READELF:-aarch64-linux-gnu-readelf}"
OBJDUMP="${AARCH64_OBJDUMP:-aarch64-linux-gnu-objdump}"
QEMU="${AARCH64_QEMU:-qemu-aarch64-static}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

# Generate:
#   1. >2048 CustomDataItems in a single TU (rust/exports.c pattern: 1150 custom sections * 2 items = 2300 > old 2048 cap)
#   2. 40-level nested macro expansion (> old 32-frame PP_ITER_MAX_STK cap)
#   3. Large >100-token pure `((void)(!(...)));` Linux 7.x BUILD_BUG_ON(HWEIGHT64(GENMASK(...)))
python3 - "$TMP/wave6_gen.h" <<'PY'
import sys
with open(sys.argv[1], "w") as f:
    # 1. >2048 CustomDataItems across 1150 custom sections
    for i in range(1150):
        f.write(
            f'static const unsigned long w6_exp_a_{i} __attribute__((used, section(".w6_exp_{i}"))) = {i + 1}UL;\n'
            f'static const unsigned long w6_exp_b_{i} __attribute__((used, section(".w6_exp_{i}"))) = {i + 10001}UL;\n'
        )
    # 2. 40-level nested function-like macro chain (tests PP_ITER_MAX_STK = 64)
    f.write("#define W6_NEST_0(x) ((x) + 1u)\n")
    for k in range(1, 40):
        f.write(f"#define W6_NEST_{k}(x) (W6_NEST_{k-1}((x) + 1u))\n")
    # 3. Linux 7.x BUILD_BUG_ON_ZERO + large pure ((void)(...)) HWEIGHT-like expression
    f.write('#define W6_BBOZ(e) ((int)sizeof(struct { _Static_assert(!(e), "bboz"); }))\n')
    terms = " + ".join(f"(!!(((u64)(1UL << 3)) & (1ULL << {b})))" for b in range(64))
    f.write(
        '#define W6_BIG_PURE_CHECK() ((void)(!((W6_BBOZ(0) + '
        f'(unsigned int)({terms}) + (unsigned int)(8 * sizeof(typeof(unsigned long)))) == 65u)))\n'
    )
PY

cat > "$TMP/wave6_kern.c" <<'EOF'
typedef unsigned long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef long s64;
typedef _Bool bool;
typedef unsigned __int128 u128;
#define true 1
#define false 0
#define __always_inline inline __attribute__((__always_inline__))

#include "wave6_gen.h"

/* A. Deep 40-level macro expansion + Linux 7.x BUILD_BUG_ON_ZERO in const & runtime contexts */
unsigned int w6_bboz_global = W6_BBOZ(0) + 77u;
enum { W6_BBOZ_ENUM = W6_BBOZ(0) + 13 };

unsigned int w6_test_nest_and_bboz(unsigned int x, unsigned int *side_effect_cnt) {
	unsigned int v = W6_NEST_39(x) + (unsigned int)W6_BBOZ(0) + (unsigned int)W6_BBOZ_ENUM;
	/* Large pure ((void)(...)); -> skipped in O(1) */
	W6_BIG_PURE_CHECK();
	/* Side-effecting ((void)(...)); -> MUST NOT be skipped! */
	((void)((*side_effect_cnt)++ + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0));
	switch (x) {
	case (W6_BBOZ(0) + 5):
		return v + 100u;
	default:
		return v;
	}
}

/* B. AAPCS64 >16B integer-only composites with empty struct and packed union (sched / userfaultfd) */
struct w6_pin_cookie {};
struct w6_rq_flags {
	u64 a;
	struct w6_pin_cookie cookie;
	u64 b;
	u64 c;
};
struct __attribute__((packed)) w6_uffd_msg {
	u8 event;
	u8 pad[7];
	union {
		struct { u64 x, y, z; } a;
		struct { u32 p, q; } b;
	} arg;
};

struct w6_rq_flags w6_make_rq_flags(u64 a, u64 b, u64 c) {
	struct w6_rq_flags rf = { .a = a, .b = b, .c = c };
	return rf;
}
u64 w6_sum_rq_flags(struct w6_rq_flags rf) {
	return rf.a * 3UL + rf.b * 5UL + rf.c * 7UL;
}
struct w6_uffd_msg w6_make_uffd_msg(u8 ev, u64 x, u64 y, u64 z) {
	struct w6_uffd_msg m;
	m.event = ev;
	for (int i = 0; i < 7; ++i) m.pad[i] = (u8)(i + 1);
	m.arg.a.x = x;
	m.arg.a.y = y;
	m.arg.a.z = z;
	return m;
}
u64 w6_sum_uffd_msg(struct w6_uffd_msg m) {
	return (u64)m.event + m.arg.a.x + m.arg.a.y * 2UL + m.arg.a.z * 3UL;
}

/* C. __auto_type + __attribute__((__cleanup__(...))) (scoped_user_* pattern) */
static u64 w6_cleanup_acc = 0;
static inline void w6_cleanup_add(u64 *const *pp) {
	if (*pp) w6_cleanup_acc += **pp;
}
u64 w6_test_auto_cleanup(u64 v) {
	w6_cleanup_acc = 10UL;
	{
		u64 tmp = v;
		const __auto_type ptr __attribute__((__cleanup__(w6_cleanup_add))) = &tmp;
		(void)ptr;
	}
	return w6_cleanup_acc;
}

/* D. sched_feat-style &(&(key)->key_true)->key jump label */
struct w6_static_key { int enabled; unsigned long type; };
struct w6_sk_true { struct w6_static_key key; };
struct w6_sk_false { struct w6_static_key key; };
union w6_feat_key {
	struct w6_sk_true key_true;
	struct w6_sk_false key_false;
};
union w6_feat_key w6_feat_keys[4];

static __always_inline bool w6_arch_static_branch(struct w6_static_key *const key, const bool branch) {
	asm goto(
		"1:	nop\n\t"
		"	.pushsection __jump_table, \"aw\"\n\t"
		"	.align 3\n\t"
		"	.long 1b - ., %l[l_yes] - .\n\t"
		"	.quad %c0 - .\n\t"
		"	.popsection\n\t"
		: : "i"(&((char *)key)[branch]) : : l_yes);
	return false;
l_yes:
	return true;
}
static __always_inline bool w6_feat_check(union w6_feat_key *key) {
	return w6_arch_static_branch(&(&(key)->key_true)->key, true);
}
int w6_test_sched_feat(void) {
	return w6_feat_check(&w6_feat_keys[2]) ? 1 : 42;
}

/* E. .weak / .globl + .set module-asm aliases (kernel/sys_ni.c) */
long w6_ni_target(void) { return -38L; }
asm(".weak w6_weak_alias\n\t.set  w6_weak_alias,w6_ni_target");
asm(".globl w6_glob_alias\n\t.set  w6_glob_alias,w6_ni_target");

/* F. runtime_const_{ptr,shift_right_32,mask_32} (fs/dcache.c, file_table.c, namei.c) */
u64 w6_rt_ptr_a(void) {
	u64 ret;
	asm("1:\tmovz %0, #0xcdef\n"
	    "\tmovk %0, #0x89ab, lsl #16\n"
	    "\tmovk %0, #0x4567, lsl #32\n"
	    "\tmovk %0, #0x0123, lsl #48\n"
	    "\t.pushsection runtime_ptr_w6_cache, \"a\"\n"
	    "\t.long 1b - .\n"
	    "\t.popsection\n"
	    : "=r"(ret));
	return ret;
}
u64 w6_rt_ptr_b(void) {
	u64 ret;
	asm("1:\tmovz %0, #0xcdef\n"
	    "\tmovk %0, #0x89ab, lsl #16\n"
	    "\tmovk %0, #0x4567, lsl #32\n"
	    "\tmovk %0, #0x0123, lsl #48\n"
	    "\t.pushsection runtime_ptr_w6_cache, \"a\"\n"
	    "\t.long 1b - .\n"
	    "\t.popsection\n"
	    : "=r"(ret));
	return ret;
}
u32 w6_rt_shift(u32 v) {
	u64 ret;
	asm("1:\tlsr %w0, %w1, #12\n"
	    "\t.pushsection runtime_shift_w6_shift, \"a\"\n"
	    "\t.long 1b - .\n"
	    "\t.popsection\n"
	    : "=r"(ret) : "r"(v));
	return (u32)ret;
}
u32 w6_rt_mask(u32 v) {
	u64 ret;
	asm("1:\tubfx %w0, %w1, #0, #32\n"
	    "\t.pushsection runtime_mask_w6_mask, \"a\"\n"
	    "\t.long 1b - .\n"
	    "\t.popsection\n"
	    : "=r"(ret) : "r"(v));
	return (u32)ret;
}

/* G. ALTERNATIVE_CB (1/2/4-insn movz/movk + 5-insn __kern_hyp_va) & hyp_spin_lock/unlock */
extern void w6_alt_cb_mov(void);
extern void w6_alt_cb_va(void);
u64 w6_test_alt_cb_mov(void) {
	u64 v;
	asm volatile(
		"661:\n"
		"\tmovz %0, #0\n"
		"\tmovk %0, #0, lsl #16\n"
		"662:\n"
		".pushsection .altinstructions,\"a\"\n"
		" .word 661b - .\n"
		" .word w6_alt_cb_mov - .\n"
		" .hword (0x8000 | 1)\n"
		" .byte 662b-661b\n"
		" .byte 664f-663f\n"
		".popsection\n"
		"663:\n"
		"664:\n"
		: "=r"(v));
	return v;
}
u64 w6_test_alt_cb_hyp_va(u64 v) {
	asm volatile(
		"661:\n"
		"\tand %0, %0, #1\n"
		"\tror %0, %0, #1\n"
		"\tadd %0, %0, #0\n"
		"\tadd %0, %0, #0, lsl #12\n"
		"\tror %0, %0, #63\n"
		"662:\n"
		".pushsection .altinstructions,\"a\"\n"
		" .word 661b - .\n"
		" .word w6_alt_cb_va - .\n"
		" .hword (0x8000 | 1)\n"
		" .byte 662b-661b\n"
		" .byte 664f-663f\n"
		".popsection\n"
		"663:\n"
		"664:\n"
		: "+r"(v));
	return v;
}

typedef union {
	u32 __val;
	struct { u16 owner; u16 next; };
} w6_hyp_spinlock_t;

void w6_hyp_spin_lock(w6_hyp_spinlock_t *lock) {
	u32 tmp;
	w6_hyp_spinlock_t lockval, newval;
	asm volatile(
		"661:\n"
		"\tprfm pstl1strm, %3\n"
		"1:\tldaxr %w0, %3\n"
		"\tadd %w1, %w0, #(1 << 16)\n"
		"\tstxr %w2, %w1, %3\n"
		"\tcbnz %w2, 1b\n"
		"662:\n"
		".pushsection .altinstructions,\"a\"\n"
		" .word 661b - .\n"
		" .word 663f - .\n"
		" .hword 32\n"
		" .byte 662b-661b\n"
		" .byte 664f-663f\n"
		".popsection\n"
		".subsection 1\n"
		"663:\n"
		"\t.arch_extension lse\n"
		"\tmov %w2, #(1 << 16)\n"
		"\tldadda %w2, %w0, %3\n"
		"\t.rept 3\n"
		"\tnop\n"
		"\t.endr\n"
		"664:\n"
		"\t.org . - (664b-663b) + (662b-661b)\n"
		"\t.org . - (662b-661b) + (664b-663b)\n"
		".previous\n"
		"\teor %w1, %w0, %w0, ror #16\n"
		"\tcbz %w1, 3f\n"
		"\tsevl\n"
		"2:\twfe\n"
		"\tldaxrh %w2, %4\n"
		"\teor %w1, %w2, %w0, lsr #16\n"
		"\tcbnz %w1, 2b\n"
		"3:"
		: "=&r"(lockval), "=&r"(newval), "=&r"(tmp), "+Q"(*lock)
		: "Q"(lock->owner)
		: "memory");
}
void w6_hyp_spin_unlock(w6_hyp_spinlock_t *lock) {
	u64 tmp;
	asm volatile(
		"661:\n"
		"\tldrh %w1, %0\n"
		"\tadd %w1, %w1, #1\n"
		"\tstlrh %w1, %0\n"
		"662:\n"
		".pushsection .altinstructions,\"a\"\n"
		" .word 661b - .\n"
		" .word 663f - .\n"
		" .hword 32\n"
		" .byte 662b-661b\n"
		" .byte 664f-663f\n"
		".popsection\n"
		".subsection 1\n"
		"663:\n"
		"\t.arch_extension lse\n"
		"\tmov %w1, #1\n"
		"\tstaddlh %w1, %0\n"
		"\t.rept 1\n"
		"\tnop\n"
		"\t.endr\n"
		"664:\n"
		"\t.org . - (664b-663b) + (662b-661b)\n"
		"\t.org . - (662b-661b) + (664b-663b)\n"
		".previous\n"
		: "=Q"(lock->owner), "=&r"(tmp)
		:
		: "memory");
}

/* H. GICv5 (op0=1, crn=12) + doubly-parenthesized encoded sysreg (sve_cond_update_zcr_vq) */
#define W6_GPR_NUMS \
	"\t.irp\tnum,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30\n" \
	"\t.equ\t.L__gpr_num_x\\num, \\num\n" \
	"\t.equ\t.L__gpr_num_w\\num, \\num\n" \
	"\t.endr\n" \
	"\t.equ\t.L__gpr_num_xzr, 31\n" \
	"\t.equ\t.L__gpr_num_wzr, 31\n"

u64 w6_test_sysregs(u64 v) {
	u64 r1;
	/* Doubly-parenthesized encoded sysreg: SYS_ZCR_EL2 = (3,4,1,2,0) */
	asm volatile(
		W6_GPR_NUMS
		"\t.macro\tmrs_s, rt, sreg\n"
		".inst (0xd5200000|(\\sreg)|(.L__gpr_num_\\rt))\n"
		"\t.endm\n"
		"\tmrs_s %0, ((((3) << 19) | ((4) << 16) | ((1) << 12) | ((2) << 8) | ((0) << 5)))\n"
		"\t.purgem\tmrs_s\n"
		: "=r"(r1));
	/* GICv5 op0=1, crn=12 encoded msr_s: s1_0_c12_c1_1 */
	asm volatile(
		W6_GPR_NUMS
		"\t.macro\tmsr_s, sreg, rt\n"
		".inst (0xd5000000|(\\sreg)|(.L__gpr_num_\\rt))\n"
		"\t.endm\n"
		"\tmsr_s (((1) << 19) | ((0) << 16) | ((12) << 12) | ((1) << 8) | ((1) << 5)), %x0\n"
		"\t.purgem\tmsr_s\n"
		: : "r"(v));
	/* Named s1_0_c12_c1_0 */
	asm volatile("msr s1_0_c12_c1_0, %x0" : : "r"(v));
	return r1;
}

/* I. Atomics: __ll_sc_atomic64_dec_if_positive, __ll_sc__cmpxchg128_mb, __lse__cmpxchg128[_mb] */
s64 w6_llsc_dec_if_pos(volatile s64 *counter) {
	s64 result;
	unsigned long tmp;
	asm volatile(
		"// atomic64_dec_if_positive\n"
		"\tprfm pstl1strm, %2\n"
		"1:\tldxr %0, %2\n"
		"\tsubs %0, %0, #1\n"
		"\tb.lt 2f\n"
		"\tstlxr %w1, %0, %2\n"
		"\tcbnz %w1, 1b\n"
		"\tdmb ish\n"
		"2:"
		: "=&r"(result), "=&r"(tmp), "+Q"(*counter)
		:
		: "cc", "memory");
	return result;
}

union w6_u128_halves {
	u128 full;
	struct { u64 low, high; };
};
u128 w6_llsc_cmpxchg128_mb(volatile u128 *ptr, u128 old, u128 nw) {
	union w6_u128_halves r, o = { .full = old }, n = { .full = nw };
	unsigned long tmp;
	asm volatile(
		"// __cmpxchg128_mb\n"
		"\tprfm pstl1strm, %[v]\n"
		"1:\tldxp %[rl], %[rh], %[v]\n"
		"\tcmp %[rl], %[ol]\n"
		"\tccmp %[rh], %[oh], 0, eq\n"
		"\tb.ne 2f\n"
		"\tstlxp %w[tmp], %[nl], %[nh], %[v]\n"
		"\tcbnz %w[tmp], 1b\n"
		"\tdmb ish\n"
		"2:"
		: [v] "+Q"(*(u128 *)ptr), [rl] "=&r"(r.low), [rh] "=&r"(r.high), [tmp] "=&r"(tmp)
		: [ol] "r"(o.low), [oh] "r"(o.high), [nl] "r"(n.low), [nh] "r"(n.high)
		: "cc", "memory");
	return r.full;
}
u128 w6_lse_cmpxchg128(volatile u128 *ptr, u128 old, u128 nw) {
	union w6_u128_halves r, o = { .full = old }, n = { .full = nw };
	register unsigned long x0 asm("x0") = o.low;
	register unsigned long x1 asm("x1") = o.high;
	register unsigned long x2 asm("x2") = n.low;
	register unsigned long x3 asm("x3") = n.high;
	asm volatile(
		".arch_extension lse\n"
		"\tcasp\t%[old1], %[old2], %[new1], %[new2], %[v]\n"
		: [old1] "+&r"(x0), [old2] "+&r"(x1), [v] "+Q"(*(u128 *)ptr)
		: [new1] "r"(x2), [new2] "r"(x3)
		: );
	r.low = x0; r.high = x1;
	return r.full;
}
u128 w6_lse_cmpxchg128_mb(volatile u128 *ptr, u128 old, u128 nw) {
	union w6_u128_halves r, o = { .full = old }, n = { .full = nw };
	register unsigned long x0 asm("x0") = o.low;
	register unsigned long x1 asm("x1") = o.high;
	register unsigned long x2 asm("x2") = n.low;
	register unsigned long x3 asm("x3") = n.high;
	asm volatile(
		".arch_extension lse\n"
		"\tcaspal\t%[old1], %[old2], %[new1], %[new2], %[v]\n"
		: [old1] "+&r"(x0), [old2] "+&r"(x1), [v] "+Q"(*(u128 *)ptr)
		: [new1] "r"(x2), [new2] "r"(x3)
		: "memory");
	r.low = x0; r.high = x1;
	return r.full;
}

/* J. Futex LSUI/LLSC + swap_desc (__lsui_swap_desc, __lse_swap_desc, __llsc_swap_desc) */
#define W6_EX_UACCESS_ERR(from, to, err) \
	W6_GPR_NUMS \
	"\t.pushsection __ex_table, \"a\"\n" \
	"\t.align 2\n" \
	"\t.long ((" #from ") - .)\n" \
	"\t.long ((" #to ") - .)\n" \
	"\t.short (2)\n" \
	"\t.short ((((.L__gpr_num_" err ") << 0) | ((.L__gpr_num_wzr) << 5)))\n" \
	"\t.popsection\n"

int w6_lsui_futex_add(u32 *uaddr, u32 oparg, u32 *out_old) {
	int ret = 0; u32 oldval = 0;
	asm volatile(
		"// __lsui_futex_atomic_add\n"
		".arch_extension lsui\n"
		"1:\tldtaddal %w[oparg], %w[oldval], %[uaddr]\n"
		"2:\n"
		W6_EX_UACCESS_ERR(1b, 2b, "%w[ret]")
		: [ret] "+r"(ret), [uaddr] "+Q"(*uaddr), [oldval] "=r"(oldval)
		: [oparg] "r"(oparg)
		: "memory");
	*out_old = oldval;
	return ret;
}
int w6_lsui_swap_desc(u64 *ptep, u64 old, u64 nw) {
	u64 tmp = old; int ret = 0;
	asm volatile(
		".arch_extension lsui\n"
		"1: cast %[old], %[new], %[addr]\n"
		"2:\n"
		W6_EX_UACCESS_ERR(1b, 2b, "%w[ret]")
		: [old] "+r"(old), [addr] "+Q"(*ptep), [ret] "+r"(ret)
		: [new] "r"(nw)
		: "memory");
	return ret ? ret : (tmp != old ? -11 : 0);
}
int w6_lse_swap_desc(u64 *ptep, u64 old, u64 nw) {
	u64 tmp = old; int ret = 0;
	asm volatile(
		".arch_extension lse\n"
		"1: cas %[old], %[new], %[addr]\n"
		"2:\n"
		W6_EX_UACCESS_ERR(1b, 2b, "%w[ret]")
		: [old] "+r"(old), [addr] "+Q"(*ptep), [ret] "+r"(ret)
		: [new] "r"(nw)
		: "memory");
	return ret ? ret : (tmp != old ? -11 : 0);
}
int w6_llsc_swap_desc(u64 *ptep, u64 old, u64 nw) {
	int ret = 1; u64 tmp;
	asm volatile(
		"prfm\tpstl1strm, %[addr]\n"
		"1: ldxr\t%[tmp], %[addr]\n"
		"sub\t%[tmp], %[tmp], %[old]\n"
		"cbnz\t%[tmp], 3f\n"
		"2: stlxr\t%w[ret], %[new], %[addr]\n"
		"3:\n"
		W6_EX_UACCESS_ERR(1b, 3b, "%w[ret]")
		W6_EX_UACCESS_ERR(2b, 3b, "%w[ret]")
		: [ret] "+r"(ret), [addr] "+Q"(*ptep), [tmp] "=&r"(tmp)
		: [old] "r"(old), [new] "r"(nw)
		: "memory");
	return ret == 1 ? -11 : ret;
}

/* K. __user_cache_maint, __kvm_at (__kvm_ex_table), PACGA, write_sysreg_hcr, qcom_link_stack */
int w6_user_cache_maint(u64 addr) {
	int ret;
	asm volatile(
		"1:\tdc civac, %1\n"
		"\tmov %w0, #0\n"
		"2:\n"
		W6_EX_UACCESS_ERR(1b, 2b, "%w0")
		: "=r"(ret) : "r"(addr) : "memory");
	return ret;
}
int w6_kvm_at(u64 vaddr) {
	int err = 0; u64 spsr, elr;
	asm volatile(
		"\tmrs\t%1, spsr_el2\n"
		"\tmrs\t%2, elr_el2\n"
		"1:\t"
		W6_GPR_NUMS
		"\t.macro\tmsr_s, sreg, rt\n"
		".inst (0xd5000000|(\\sreg)|(.L__gpr_num_\\rt))\n\t"
		"\t.endm\n"
		"\tmsr_s (((1) << 19) | ((0) << 16) | ((7) << 12) | ((9) << 8) | ((0) << 5)), %3\n"
		"\t.purgem\tmsr_s\n"
		"\n"
		"\tisb\n"
		"\tb\t9f\n"
		"2:\tmsr\tspsr_el2, %1\n"
		"\tmsr\telr_el2, %2\n"
		"\tmov\t%w0, %4\n"
		"9:\n"
		"\t.pushsection\t__kvm_ex_table, \"a\"\n"
		"\t.align\t\t3\n"
		"\t.long\t\t(1b - .), (2b - .)\n"
		"\t.popsection\n"
		: "+r"(err), "=&r"(spsr), "=&r"(elr)
		: "r"(vaddr), "i"(-14));
	return err;
}
u64 w6_pacga(u64 n, u64 m) {
	u64 d;
	asm volatile(
		W6_GPR_NUMS
		"\t.inst 0x9AC03000 | (.L__gpr_num_%[Rd] << 0) | (.L__gpr_num_%[Rn] << 5) | (.L__gpr_num_%[Rm] << 16)\n"
		: [Rd] "=r"(d) : [Rn] "r"(n), [Rm] "r"(m));
	return d;
}
void w6_write_hcr_and_qcom(u64 hcr) {
	u64 tmp;
	asm volatile("dsb nsh; msr hcr_el2, %x0; isb" : : "rZ"(hcr));
	asm volatile(
		"mov %0, x30\n"
		".rept 16\n"
		"bl . + 4\n"
		".endr\n"
		"mov x30, %0\n"
		: "=&r"(tmp));
}

/* L. FPSIMD / SVE / SME templates */
void w6_fpsimd_sve_sme(u8 *buf, u32 *out_vl, u32 *out_svl) {
	u32 vl, svl;
	asm volatile(
		".arch_extension fp\n.arch_extension simd\n"
		"\tstp q0, q1, [%[vregs], #16 * 0]\n"
		"\tstp q2, q3, [%[vregs], #16 * 2]\n"
		"\tstp q4, q5, [%[vregs], #16 * 4]\n"
		"\tstp q6, q7, [%[vregs], #16 * 6]\n"
		"\tstp q8, q9, [%[vregs], #16 * 8]\n"
		"\tstp q10, q11, [%[vregs], #16 * 10]\n"
		"\tstp q12, q13, [%[vregs], #16 * 12]\n"
		"\tstp q14, q15, [%[vregs], #16 * 14]\n"
		"\tstp q16, q17, [%[vregs], #16 * 16]\n"
		"\tstp q18, q19, [%[vregs], #16 * 18]\n"
		"\tstp q20, q21, [%[vregs], #16 * 20]\n"
		"\tstp q22, q23, [%[vregs], #16 * 22]\n"
		"\tstp q24, q25, [%[vregs], #16 * 24]\n"
		"\tstp q26, q27, [%[vregs], #16 * 26]\n"
		"\tstp q28, q29, [%[vregs], #16 * 28]\n"
		"\tstp q30, q31, [%[vregs], #16 * 30]\n"
		: "=Q"(*buf) : [vregs] "r"(buf));
	asm volatile(".arch_extension sve\n\trdvl %x[vl], #1\n" : [vl] "=r"(vl));
	asm volatile(".arch_extension sme\n\trdsvl %x[vl], #1\n" : [vl] "=r"(svl));
	asm volatile(
		".arch_extension sme\n"
		"\tstr za[%w[v], #0], [%[pav]]\n"
		: : [v] "r"(3u), [pav] "r"(buf) : "memory");
	asm volatile(
		".arch_extension sme\n"
		"\tldr za[%w[v], #0], [%[pav]]\n"
		: : [v] "r"(3u), [pav] "r"(buf) : "memory");
	asm volatile(
		W6_GPR_NUMS
		"\t.inst 0xe13f8000 | ((.L__gpr_num_%[pzt]) << 5)\n"
		: : [pzt] "r"(buf) : "memory");
	asm volatile(
		W6_GPR_NUMS
		"\t.inst 0xe11f8000 | ((.L__gpr_num_%[pzt]) << 5)\n"
		: : [pzt] "r"(buf) : "memory");
	*out_vl = vl;
	*out_svl = svl;
}

/* M. __const_memcpy_toio_aligned32 & aligned64 (arch/arm64/kernel/io.c) */
void w6_toio_aligned32_4(void *to, const u32 *from) {
	asm volatile(
		"str %w0, [%4, #4 * 0]\n"
		"str %w1, [%4, #4 * 1]\n"
		"str %w2, [%4, #4 * 2]\n"
		"str %w3, [%4, #4 * 3]\n"
		: : "rZ"(from[0]), "rZ"(from[1]), "rZ"(from[2]), "rZ"(from[3]), "r"(to));
}
void w6_toio_aligned64_2(void *to, const u64 *from) {
	asm volatile(
		"str %x0, [%2, #8 * 0]\n"
		"str %x1, [%2, #8 * 1]\n"
		: : "rZ"(from[0]), "rZ"(from[1]), "r"(to));
}

/* N. Linux 7.4 HWEIGHT(GENMASK) folding & __builtin_strcmp compile-time/runtime + Phase-1 safety */
#define W6_CONST_TRUE(x) __builtin_choose_expr(sizeof(int) == sizeof(*(8 ? ((void *)((long)(x) * 0l)) : (int *)8)), (x), 0)
#define W6_TYPE_MAX(T) ((typeof(T))((((typeof(T))1 << (8*sizeof(typeof(T)) - 1 - (((typeof(T))(-1)) < (typeof(T))1))) - 1) + \
	((typeof(T))1 << (8*sizeof(typeof(T)) - 1 - (((typeof(T))(-1)) < (typeof(T))1)))))
#define W6_GENMASK(h, l) ((unsigned long)(W6_BBOZ(W6_CONST_TRUE((l) > (h))) + \
	(W6_TYPE_MAX(unsigned long) << (l) & W6_TYPE_MAX(unsigned long) >> ((sizeof(unsigned long) * 8) - 1 - (h)))))
#define W6_HW8(w) ((unsigned int)((!!((w) & (1ULL << 0))) + (!!((w) & (1ULL << 1))) + \
	(!!((w) & (1ULL << 2))) + (!!((w) & (1ULL << 3))) + (!!((w) & (1ULL << 4))) + \
	(!!((w) & (1ULL << 5))) + (!!((w) & (1ULL << 6))) + (!!((w) & (1ULL << 7)))))
#define W6_HW16(w) (W6_HW8(w) + W6_HW8((w) >> 8))
#define W6_HW32(w) (W6_HW16(w) + W6_HW16((w) >> 16))
#define W6_HW64(w) (W6_HW32(w) + W6_HW32((w) >> 32))
#define W6_HWEIGHT(w) (W6_BBOZ(!__builtin_constant_p((u64)(w))) + W6_HW64((u64)(w)))

u64 w6_hweight_genmask(u64 x) {
	do {
		__attribute__((__noreturn__)) extern void __compiletime_assert_6001(void);
		if (!(!((W6_HWEIGHT(W6_GENMASK(3, 1))) != (W6_HWEIGHT((W6_GENMASK(2, 1)) | (W6_GENMASK(3, 1)))))))
			__compiletime_assert_6001();
	} while (0);
	do {
		__attribute__((__noreturn__)) extern void __compiletime_assert_6002(void);
		if (!(W6_HWEIGHT(W6_GENMASK(3, 1)) == 3))
			__compiletime_assert_6002();
	} while (0);
	return x & W6_GENMASK(3, 1);
}

extern void w6_dead_vruntime_bug(void);
enum { W6_STRCMP_LT = __builtin_strcmp("abc", "abd"), W6_STRCMP_EQ = __builtin_strcmp("a" "b", "ab") };
int w6_builtin_strcmp_const(u64 a, u64 b) {
	int r = 0;
	if (!__builtin_strcmp("<", "<")) r = ((s64)(a - b) < 0);
	else if (!__builtin_strcmp("<", "<=")) r = ((s64)(a - b) <= 0);
	else w6_dead_vruntime_bug();
	/* Also test direct expression folding, adjacent concat, embedded NUL, unsigned char */
	int d1 = __builtin_strcmp("a\0b", "a\0c");
	int d2 = __builtin_strcmp("\xff", "\x01");
	return r + (W6_STRCMP_LT < 0 ? 10 : 0) + (W6_STRCMP_EQ == 0 ? 20 : 0) + (d1 == 0 ? 40 : 0) + (d2 > 0 ? 80 : 0);
}
int w6_builtin_strcmp_runtime(const char *p) {
	return __builtin_strcmp(p, "hello");
}
EOF

cat > "$TMP/driver.c" <<'EOF'
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern unsigned int w6_bboz_global;
extern unsigned int w6_test_nest_and_bboz(unsigned int x, unsigned int *side_effect_cnt);

struct w6_pin_cookie {};
struct w6_rq_flags { uint64_t a; struct w6_pin_cookie cookie; uint64_t b; uint64_t c; };
struct __attribute__((packed)) w6_uffd_msg {
	uint8_t event;
	uint8_t pad[7];
	union {
		struct { uint64_t x, y, z; } a;
		struct { uint32_t p, q; } b;
	} arg;
};
extern struct w6_rq_flags w6_make_rq_flags(uint64_t a, uint64_t b, uint64_t c);
extern uint64_t w6_sum_rq_flags(struct w6_rq_flags rf);
extern struct w6_uffd_msg w6_make_uffd_msg(uint8_t ev, uint64_t x, uint64_t y, uint64_t z);
extern uint64_t w6_sum_uffd_msg(struct w6_uffd_msg m);
extern uint64_t w6_test_auto_cleanup(uint64_t v);
extern int w6_test_sched_feat(void);
extern long w6_weak_alias(void);
extern long w6_glob_alias(void);
extern int64_t w6_llsc_dec_if_pos(volatile int64_t *counter);
extern unsigned __int128 w6_llsc_cmpxchg128_mb(volatile unsigned __int128 *ptr, unsigned __int128 old, unsigned __int128 nw);
extern int w6_llsc_swap_desc(uint64_t *ptep, uint64_t old, uint64_t nw);
extern void w6_toio_aligned32_4(void *to, const uint32_t *from);
extern void w6_toio_aligned64_2(void *to, const uint64_t *from);
extern uint64_t w6_hweight_genmask(uint64_t x);
extern int w6_builtin_strcmp_const(uint64_t a, uint64_t b);
extern int w6_builtin_strcmp_runtime(const char *p);

/* Provide dummy callbacks referenced by .altinstructions */
void w6_alt_cb_mov(void) {}
void w6_alt_cb_va(void) {}

int main(void) {
	if (w6_bboz_global != 77u) { fprintf(stderr, "bboz_global=%u\n", w6_bboz_global); return 1; }
	unsigned int se = 0;
	unsigned int r1 = w6_test_nest_and_bboz(5u, &se);
	if (r1 != 5u + 40u + 13u + 100u || se != 1u) {
		fprintf(stderr, "nest/bboz/side_effect fail: r1=%u se=%u\n", r1, se);
		return 2;
	}
	struct w6_rq_flags rf = w6_make_rq_flags(11, 22, 33);
	if (rf.a != 11 || rf.b != 22 || rf.c != 33 || w6_sum_rq_flags(rf) != 11*3 + 22*5 + 33*7) {
		fprintf(stderr, "rq_flags ABI fail\n");
		return 3;
	}
	struct w6_uffd_msg m = w6_make_uffd_msg(9, 100, 200, 300);
	if (m.event != 9 || m.arg.a.x != 100 || m.arg.a.y != 200 || m.arg.a.z != 300 ||
	    w6_sum_uffd_msg(m) != 9 + 100 + 400 + 900) {
		fprintf(stderr, "uffd_msg ABI fail\n");
		return 4;
	}
	if (w6_test_auto_cleanup(32UL) != 42UL) {
		fprintf(stderr, "auto_cleanup fail\n");
		return 5;
	}
	if (w6_test_sched_feat() != 42) {
		fprintf(stderr, "sched_feat fail\n");
		return 6;
	}
	if (w6_weak_alias() != -38L || w6_glob_alias() != -38L) {
		fprintf(stderr, "weak/globl alias fail\n");
		return 7;
	}
	int64_t cnt = 2;
	if (w6_llsc_dec_if_pos(&cnt) != 1 || cnt != 1 ||
	    w6_llsc_dec_if_pos(&cnt) != 0 || cnt != 0 ||
	    w6_llsc_dec_if_pos(&cnt) != -1 || cnt != 0) {
		fprintf(stderr, "llsc_dec_if_pos fail: cnt=%ld\n", (long)cnt);
		return 8;
	}
	unsigned __int128 slot = (((unsigned __int128)0x1122334455667788ULL) << 64) | 0x99aabbccddeeff00ULL;
	unsigned __int128 nw   = (((unsigned __int128)0xdeadbeefcafebabeULL) << 64) | 0x0123456789abcdefULL;
	unsigned __int128 old  = w6_llsc_cmpxchg128_mb(&slot, slot, nw);
	if ((uint64_t)old != 0x99aabbccddeeff00ULL || (uint64_t)(old >> 64) != 0x1122334455667788ULL || slot != nw) {
		fprintf(stderr, "llsc_cmpxchg128_mb swap fail\n");
		return 9;
	}
	unsigned __int128 miss = w6_llsc_cmpxchg128_mb(&slot, old, 0);
	if (miss != nw || slot != nw) {
		fprintf(stderr, "llsc_cmpxchg128_mb mismatch fail\n");
		return 10;
	}
	uint64_t pte = 0x123456789abcdef0ULL;
	if (w6_llsc_swap_desc(&pte, 0x123456789abcdef0ULL, 0xfedcba9876543210ULL) != 0 ||
	    pte != 0xfedcba9876543210ULL ||
	    w6_llsc_swap_desc(&pte, 0x1111ULL, 0x2222ULL) != -11 ||
	    pte != 0xfedcba9876543210ULL) {
		fprintf(stderr, "llsc_swap_desc fail\n");
		return 11;
	}
	uint32_t s32[4] = { 0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u }, d32[4] = {0};
	w6_toio_aligned32_4(d32, s32);
	for (int i = 0; i < 4; ++i)
		if (d32[i] != s32[i]) { fprintf(stderr, "toio32 fail at %d\n", i); return 12; }
	uint64_t s64[2] = { 0x0123456789abcdefULL, 0xfedcba9876543210ULL }, d64[2] = {0};
	w6_toio_aligned64_2(d64, s64);
	if (d64[0] != s64[0] || d64[1] != s64[1]) {
		fprintf(stderr, "toio64 fail\n");
		return 13;
	}
	if (w6_hweight_genmask(0xffULL) != 0xeULL) {
		fprintf(stderr, "hweight_genmask fail\n");
		return 14;
	}
	if (w6_builtin_strcmp_const(5, 10) != 151 || w6_builtin_strcmp_const(10, 5) != 150) {
		fprintf(stderr, "builtin_strcmp_const fail\n");
		return 15;
	}
	if (w6_builtin_strcmp_runtime("hello") != 0 || w6_builtin_strcmp_runtime("hella") >= 0 ||
	    w6_builtin_strcmp_runtime("hellz") <= 0) {
		fprintf(stderr, "builtin_strcmp_runtime fail\n");
		return 16;
	}
	return 0;
}
EOF

FLAGS="--target=aarch64-linux-gnu -ffreestanding -fno-pic -mgeneral-regs-only -fstack-protector-strong -mbranch-protection=pac-ret -O2 -I$TMP"
"$GPUCC" $FLAGS -c "$TMP/wave6_kern.c" -o "$TMP/wave6_kern.o"
"$GPUCC" $FLAGS -c "$TMP/wave6_kern.c" -o "$TMP/wave6_kern_2.o"
cmp "$TMP/wave6_kern.o" "$TMP/wave6_kern_2.o"

"$OBJDUMP" -dr "$TMP/wave6_kern.o" > "$TMP/kern.dis"
"$READELF" -SW "$TMP/wave6_kern.o" > "$TMP/kern.secs"
"$READELF" -sW "$TMP/wave6_kern.o" > "$TMP/kern.syms"
"$READELF" -rW "$TMP/wave6_kern.o" > "$TMP/kern.rel"

python3 - "$TMP" <<'PY'
import sys
from pathlib import Path

tmp = Path(sys.argv[1])
dis = (tmp / "kern.dis").read_text()
secs = (tmp / "kern.secs").read_text()
syms = (tmp / "kern.syms").read_text()
rel = (tmp / "kern.rel").read_text()

# 1. >2048 CustomDataItems preserved
assert ".w6_exp_1149" in secs, "missing .w6_exp_1149 custom section"
assert "w6_exp_b_1149" in syms, "missing w6_exp_b_1149 symbol"

# 2. .weak / .globl + .set module-asm aliases
assert "WEAK" in syms and "w6_weak_alias" in syms, "missing WEAK w6_weak_alias"
assert "GLOBAL" in syms and "w6_glob_alias" in syms, "missing GLOBAL w6_glob_alias"

# 3. runtime_const sections & PREL32 relocs (zero corrupted section names!)
for sec_name, cnt_hex in [
    ("runtime_ptr_w6_cache", "000008"),
    ("runtime_shift_w6_shift", "000004"),
    ("runtime_mask_w6_mask", "000004"),
]:
    sec_lines = [l for l in secs.splitlines() if f" {sec_name} " in l]
    assert sec_lines, f"missing section {sec_name}:\n{secs}"
    assert f" {cnt_hex} " in sec_lines[0], f"wrong size for {sec_name} (want {cnt_hex}): {sec_lines[0]}"
    assert f" .rela{sec_name} " in secs, f"missing .rela{sec_name}:\n{secs}"
    assert f"Relocation section '.rela{sec_name}'" in rel, f"missing reloc section .rela{sec_name}"
assert "R_AARCH64_PREL32" in rel

# 4. __jump_table, .altinstructions, __ex_table, __kvm_ex_table
for req_sec in ("__jump_table", ".altinstructions", "__ex_table", "__kvm_ex_table"):
    assert req_sec in secs, f"missing {req_sec}"
    assert f".rela{req_sec}" in rel, f"missing .rela{req_sec}"
assert "w6_alt_cb_mov" in rel and "w6_alt_cb_va" in rel, "missing ALTERNATIVE_CB callback relocs"
assert "w6_feat_keys" in rel, "missing sched_feat jump_table reloc to w6_feat_keys"
assert "__compiletime_assert_6001" not in syms, "HWEIGHT(m) != HWEIGHT(f|m) failed to fold!"
assert "__compiletime_assert_6002" not in syms, "HWEIGHT(GENMASK) == 3 failed to fold!"
assert "w6_dead_vruntime_bug" not in syms, "__builtin_strcmp dead branch failed to eliminate!"
# Verify w6_hweight_genmask compiled concisely (not 42KB of unfolded HWEIGHT IR)
for line in syms.splitlines():
    parts = line.split()
    if len(parts) >= 8 and parts[7] == "w6_hweight_genmask":
        sz = int(parts[2], 0)
        assert sz <= 256, f"w6_hweight_genmask bloated to {sz} bytes!"
        break
else:
    raise AssertionError("missing w6_hweight_genmask symbol")

# 5. Exact AArch64 opcodes verified against GNU as
for op in [
    "d299bde8", # runtime_const_ptr movz x8, #0xcdef
    "f2b13568", # movk x8, #0x89ab, lsl #16
    "530c7d08", # runtime_const_shift lsr w8, w8, #12
    "53007d08", # runtime_const_mask ubfx w8, w8, #0, #32
    "92400108", # __kern_hyp_va and x8, x8, #1
    "93c80508", # __kern_hyp_va ror x8, x8, #1
    "93c8fd08", # __kern_hyp_va ror x8, x8, #63
    "d53c1208", # mrs x8, SYS_ZCR_EL2 (doubly parenthesized!)
    "d508c128", # msr s1_0_c12_c1_1, x8 (GICv5 encoded)
    "d508c108", # msr s1_0_c12_c1_0, x8 (GICv5 named)
    "48207d02", # casp x0, x1, x2, x3, [x8]
    "4860fd02", # caspal x0, x1, x2, x3, [x8]
    "19ea046b", # ldtaddal w10, w11, [x3]
    "c98a7c6b", # cast x10, x11, [x3] (__lsui_swap_desc)
    "c8aa7c6b", # cas x10, x11, [x3] (__lse_swap_desc)
    "c808fc62", # stlxr w8, x2, [x3] (__llsc_swap_desc)
    "d50b7e23", # dc civac, x3 (__user_cache_maint)
    "d508790b", # at s1e1rp, x11 (__kvm_at)
    "9aca3128", # pacga x8, x9, x10
    "d51c1108", # msr hcr_el2, x8
    "94000001", # bl .+4 (qcom_link_stack_sanitisation)
    "ad000460", # stp q0, q1, [x3]
    "ad010c62", # stp q2, q3, [x3, #32]
    "ad0f7c7e", # stp q30, q31, [x3, #480]
    "04bf5028", # rdvl x8, #1
    "04bf5828", # rdsvl x8, #1
    "e1200060", # str za[w12, #0], [x3]
    "e1000060", # ldr za[w12, #0], [x3]
    "e13f8060", # str zt0, [x3]
    "e11f8060", # ldr zt0, [x3]
]:
    assert op in dis, f"missing expected opcode {op} in kern.dis"
PY

"$CC" -static -fno-stack-protector "$TMP/driver.c" "$TMP/wave6_kern.o" -o "$TMP/wave6_check"
timeout 10 "$QEMU" "$TMP/wave6_check"
echo "aurora-linux-wave6: PASS"
