#!/bin/sh
set -eu

GPUCC="${GPUCC_BIN:-./build/gpucc}"
CC="${AARCH64_CC:-aarch64-linux-gnu-gcc}"
READELF="${AARCH64_READELF:-aarch64-linux-gnu-readelf}"
OBJDUMP="${AARCH64_OBJDUMP:-aarch64-linux-gnu-objdump}"
QEMU="${AARCH64_QEMU:-qemu-aarch64-static}"

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

cat > "$TMP/aurora_compat.c" <<'EOF'
typedef unsigned long u64;
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;

#define __stringify_1(x...) #x
#define __stringify(x...) __stringify_1(x)

#define __DEFINE_ASM_GPR_NUMS \
"	.irp	num,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30\n" \
"	.equ	.L__gpr_num_x\\num, \\num\n" \
"	.equ	.L__gpr_num_w\\num, \\num\n" \
"	.endr\n" \
"	.equ	.L__gpr_num_xzr, 31\n" \
"	.equ	.L__gpr_num_wzr, 31\n"

#define __emit_inst(x) ".inst " __stringify((x)) "\n\t"
#define DEFINE_MRS_S \
	__DEFINE_ASM_GPR_NUMS \
"	.macro	mrs_s, rt, sreg\n" \
	__emit_inst(0xd5200000|(\\sreg)|(.L__gpr_num_\\rt)) \
"	.endm\n"
#define UNDEFINE_MRS_S "	.purgem	mrs_s\n"
#define __mrs_s(v, r) DEFINE_MRS_S "	mrs_s " v ", " __stringify(r) "\n" UNDEFINE_MRS_S

#define sys_reg(op0, op1, crn, crm, op2) \
	(((op0) << 19) | ((op1) << 16) | ((crn) << 12) | ((crm) << 8) | ((op2) << 5))
#define SYS_CNTVCTSS_EL0 sys_reg(3, 3, 14, 0, 6)
#define SYS_CNTPCTSS_EL0 sys_reg(3, 3, 14, 0, 5)

#define ALTERNATIVE(oldinstr, newinstr, cpucap) \
	"661:\n\t" oldinstr "\n662:\n" \
	".pushsection .altinstructions,\"a\"\n" \
	" .word 661b - .\n" \
	" .word 663f - .\n" \
	" .hword " __stringify(cpucap) "\n" \
	" .byte 662b-661b\n" \
	" .byte 664f-663f\n" \
	".popsection\n" \
	".subsection 1\n" \
	"663:\n\t" newinstr "\n664:\n\t" \
	".org	. - (664b-663b) + (662b-661b)\n\t" \
	".org	. - (662b-661b) + (664b-663b)\n\t" \
	".previous\n"

/* 1. 2-insn barrier + sysreg ALTERNATIVE + arch_counter_enforce_ordering */
static inline u64 arch_timer_read_cntvct_el0(void) {
	u64 cnt;
	asm volatile(ALTERNATIVE("isb\n mrs %0, cntvct_el0",
				 "nop\n" __mrs_s("%0", SYS_CNTVCTSS_EL0),
				 42)
		     : "=r" (cnt));
	return cnt;
}

static inline u64 arch_timer_read_cntpct_el0(void) {
	u64 cnt;
	asm volatile(ALTERNATIVE("isb\n mrs %0, cntpct_el0",
				 "nop\n" __mrs_s("%0", SYS_CNTPCTSS_EL0),
				 42)
		     : "=r" (cnt));
	return cnt;
}

#define arch_counter_enforce_ordering(val) do { \
	u64 tmp, _val = (val); \
	asm volatile( \
	"	eor	%0, %1, %1\n" \
	"	add	%0, sp, %0\n" \
	"	ldr	xzr, [%0]" \
	: "=r" (tmp) : "r" (_val)); \
} while (0)

u64 read_vct_ordered(void) {
	u64 c = arch_timer_read_cntvct_el0();
	arch_counter_enforce_ordering(c);
	return c;
}

u64 read_pct_ordered(void) {
	u64 c = arch_timer_read_cntpct_el0();
	arch_counter_enforce_ordering(c);
	return c;
}

/* 2. Linux 6.19+ arch_static_branch with local char *k and nested &(&obj.f1.f2)->key */
struct static_key { int enabled; unsigned long type; };
struct static_key_false { struct static_key key; };
struct ddebug_desc {
	const char *mod;
	struct {
		struct static_key_false dd_key_false;
	} key;
};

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

struct tp_key { struct static_key_false sk; };
struct tp_key g_tp = { { { 0, 0 } } };

int test_nested_static_branch(int x) {
	static struct ddebug_desc __attribute__((__aligned__(8)))
		__attribute__((__section__("__dyndbg"))) dd = {
			.mod = "aurora",
			.key.dd_key_false = { .key = { 0, 0 } },
		};
	int r = x;
	if (arch_static_branch(&(&dd.key.dd_key_false)->key, 0))
		r += 100;
	if (arch_static_branch_jump(&(&g_tp.sk)->key, 1))
		r += 10;
	return r;
}

/* 2b. Negative soundness checks for known_kind == 1/2 pointer/const propagation */
struct pair_s { int a; int b; };
struct pair_s g_pair = { 11, 22 };
int *g_pair_ptr = &g_pair.b;
int *g_ptrs[2] = { &g_pair.a, &g_pair.b };

static __inline__ __attribute__((__always_inline__))
int read_via_pp(int **pp) { return **pp; }

static __inline__ __attribute__((__always_inline__))
int read_via_p(int *p) { return *p; }

static __inline__ __attribute__((__always_inline__))
int read_via_cp(char *p) { return *(int *)p; }

static __inline__ __attribute__((__always_inline__))
int read_via_ulong(unsigned long addr) { return *(int *)addr; }

static __inline__ __attribute__((__always_inline__))
int read_val(int x) { return x; }

int test_known_ptr_soundness(int rt) {
	/* Taking &p on a known_kind==2 local must yield &p (stack slot), not &g_pair.a! */
	int *p = &g_pair.a;
	int v1 = read_via_pp(&p);               /* 11 */
	/* Pointer arithmetic p + 1 must scale by sizeof(int) == 4, yielding g_pair.b (22)! */
	int v2 = read_via_p(p + 1);             /* 22 */
	/* &(*g_pair_ptr) and &((char *)g_pair_ptr)[0] must load g_pair_ptr at runtime! */
	int v3 = read_via_p(&(*g_pair_ptr));    /* 22 */
	int v3b = read_via_cp(&((char *)g_pair_ptr)[0]); /* 22 */
	/* Dereferencing known_kind==2 without outer & must load value, not pass address! */
	int v4 = read_val(p[1]);                /* 22 */
	int **pp = &g_pair_ptr;
	int v5 = read_via_p(pp[0]);             /* 22 */
	/* Multi-level dereference of known_kind==2 ptr-to-ptr must load, not alias &g_pair_ptr! */
	int v6 = read_via_p(&pp[0][0]);         /* 22 */
	int v7 = read_via_p(&(**pp));           /* 22 */
	/* &g_ptrs[0] + 1 must scale by sizeof(int *) == 8, yielding &g_ptrs[1] -> g_pair.b (22)! */
	int v8 = read_via_pp(&g_ptrs[0] + 1);   /* 22 */
	/* GNU elided ternary `5 ?: rt` on non-bool int must yield 5, not boolean 1! */
	int v9 = 5 ?: rt;                       /* 5 */
	/* Cast peeled across parens `(char *)(p + 1)` must scale inner `+ 1` by sizeof(int) == 4! */
	int v10 = read_via_cp((char *)(p + 1)); /* 22 */
	/* Non-pointer cast `(unsigned long)p + 4` must add 4 bytes, not 16! */
	int v11 = read_via_ulong((unsigned long)p + 4UL); /* 22 */
	/* Lower-precedence comparison `p + 1 == 0` must evaluate to 0, not `&g_pair`! */
	int v12 = read_val(p + 1 == 0);         /* 0 */
	/* `p - 1 + 2` must evaluate to `p + 1` -> g_pair.b (22), not `p - 3`! */
	int v13 = read_via_p(p - 1 + 2);        /* 22 */
	return v1 + v2 + v3 + v3b + v4 + v5 + v6 + v7 + v8 + v9 + v10 + v11 + v12 + v13;
}

/* 3. .BTF_ids top-level assembly (extern before & after, BTF_ID_LIST, BTF_ID, BTF_ID_FLAGS, BTF_ID_UNUSED, BTF_SET8) */
extern u32 pre_btf_list[];
asm(
".pushsection .BTF_ids,\"a\";       \n"
".local pre_btf_list;               \n"
"pre_btf_list:;                     \n"
".zero 4                            \n"
".long 77                           \n"
".popsection;                       \n");
asm(
".pushsection .BTF_ids,\"a\";       \n"
".local my_btf_set;                 \n"
"my_btf_set:;                       \n"
".popsection;                       \n");
asm(
".pushsection .BTF_ids,\"a\";       \n"
".local __BTF_ID__set8__my_btf_set; \n"
"__BTF_ID__set8__my_btf_set:;       \n"
".zero 4                            \n"
".long (1UL << 0)                   \n"
".popsection;                       \n");
asm(
".pushsection .BTF_ids,\"a\";       \n"
".local __BTF_ID__func__foo__1 ;    \n"
".type  __BTF_ID__func__foo__1, STT_OBJECT; \n"
".size  __BTF_ID__func__foo__1, 4;  \n"
"__BTF_ID__func__foo__1:            \n"
".zero 4                            \n"
".long (1UL << 0) | (1UL << 2)      \n"
".popsection;                       \n");
asm(
".pushsection .BTF_ids,\"a\";       \n"
".zero 4                            \n"
".popsection;                       \n");
asm(
".pushsection .BTF_ids,\"a\";       \n"
".size __BTF_ID__set8__my_btf_set, .-my_btf_set \n"
".popsection;                       \n");
extern u32 my_btf_set[];

u32 read_btf_set_flags(void) {
	return my_btf_set[1];
}

u32 read_btf_entry_flags(void) {
	return my_btf_set[3];
}

u32 read_pre_btf_val(void) {
	return pre_btf_list[1];
}
EOF

cat > "$TMP/driver.c" <<'EOF'
#include <stdio.h>
typedef unsigned long u64;
typedef unsigned int u32;

extern u64 read_vct_ordered(void);
extern int test_nested_static_branch(int x);
extern int test_known_ptr_soundness(int rt);
extern u32 read_btf_set_flags(void);
extern u32 read_btf_entry_flags(void);
extern u32 read_pre_btf_val(void);

int main(void) {
	int r = test_nested_static_branch(7);
	if (r != 17) {
		fprintf(stderr, "test_nested_static_branch(7) = %d (expected 17)\n", r);
		return 1;
	}
	int ks = test_known_ptr_soundness(99);
	if (ks != 11 + 22 * 11 + 5) {
		fprintf(stderr, "test_known_ptr_soundness(99) = %d (expected 258)\n", ks);
		return 1;
	}
	u32 f1 = read_btf_set_flags();
	u32 f2 = read_btf_entry_flags();
	u32 f3 = read_pre_btf_val();
	if (f1 != 1u || f2 != 5u || f3 != 77u) {
		fprintf(stderr, "BTF_ids flags mismatch: f1=%u f2=%u f3=%u (expected 1, 5, 77)\n", f1, f2, f3);
		return 1;
	}
	u64 v = read_vct_ordered();
	(void)v;
	return 0;
}
EOF

# Compile twice with -falign-functions=4 and verify byte-identical output.
"$GPUCC" --target=aarch64-linux-gnu -O2 -falign-functions=4 -c "$TMP/aurora_compat.c" -o "$TMP/a.o"
"$GPUCC" --target=aarch64-linux-gnu -O2 -falign-functions=4 -c "$TMP/aurora_compat.c" -o "$TMP/b.o"
cmp "$TMP/a.o" "$TMP/b.o"

# Verify .altinstructions, __jump_table, and .BTF_ids sections & symbols.
SECS="$("$READELF" -SW "$TMP/a.o")"
echo "$SECS" | grep -q '\.altinstructions'
echo "$SECS" | grep -q '__jump_table'
echo "$SECS" | grep -q '\.BTF_ids'

SYMS="$("$READELF" -sW "$TMP/a.o")"
# __BTF_ID__set8__my_btf_set should have size 20 (8 header + 8 entry + 4 unused).
echo "$SYMS" | grep '__BTF_ID__set8__my_btf_set' | grep -q ' 20 '
echo "$SYMS" | grep '__BTF_ID__func__foo__1' | grep -q 'OBJECT'

# Verify disassembly of read_vct_ordered / read_pct_ordered.
DIS="$("$OBJDUMP" -d "$TMP/a.o")"
echo "$DIS" | grep -q 'cntvct_el0'
echo "$DIS" | grep -q 'cntpct_el0'
echo "$DIS" | grep -q 'add.*sp,'
echo "$DIS" | grep -q 'ldr.*xzr,'

# Link and run under QEMU / native ARM64.
"$CC" -static "$TMP/driver.c" "$TMP/a.o" -o "$TMP/test_bin"
"$QEMU" "$TMP/test_bin"

echo "aurora-linux-compat passed"
