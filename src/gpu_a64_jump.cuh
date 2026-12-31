#pragma once
#include "gpu_types.cuh"
#include "gpu_a64_alt_parse.cuh"

// A Linux static key or arm64 alternative site.
// capability == 0: static key (__jump_table).
// capability & 0x8000: callback alternative (ALTERNATIVE_CB, alt_len = 0).
// capability & 0x10000: inline alternative (replacement words emitted at alt_pc
//                       at the end of the function in the same section).
// capability & 0x20000: asm-goto inline branch replacement (`b target` at alt_pc).
// capability & 0x40000: Linux __ex_table entry (type = capability & 0xffff,
//                       data = addend & 0xffff; alt_words[0] = faulting insn,
//                       orig_len = byte distance from faulting insn to fixup).
// capability & 0x80000: Linux __kvm_ex_table entry (.long (1b - .), (2b - .)).
// capability & 0x100000: Linux runtime_const entry (key = asm_text off of
//                        section name, addend = name len, .long 1b - .).
struct A64JumpSite {
    uint32_t key, addend, pc, target, next;
    uint32_t capability;
    uint32_t alt_pc;
    uint8_t  orig_len, alt_len;
    uint16_t pad;
    uint32_t alt_words[6];
};

__device__ inline A64JumpSite& a64_jump_site(const TuEnv& env, unsigned id) {
    return *reinterpret_cast<A64JumpSite*>(env.asm_text + id - 1);
}

// Require the complete arm64 jump-label or alternative-branch template. Do not
// accept additional instructions, alternate expressions, a second label or
// different flags.
static __device__ __noinline__ bool a64_parse_jump(const char* text, unsigned length,
                                                  const char* name, unsigned size, bool& branch,
                                                  bool alternative = false, bool* inline_alt = nullptr) {
    if (inline_alt) *inline_alt = false;
    unsigned i=0;
    auto space = [&]() {
        while (i<length && (text[i]==' ' || text[i]=='\t')) ++i;
    };
    auto accept = [&](const char* value) {
        space();
        unsigned j=i;
        while (*value) if (j>=length || text[j++]!=*value++) return false;
        i=j;
        return true;
    };
    auto label_in = [&](const char* s, unsigned n) -> bool {
        unsigned p = 0;
        while (p < n && (s[p] == ' ' || s[p] == '\t')) ++p;
        if (p + 2 > n || s[p] != 'b' || (s[p + 1] != ' ' && s[p + 1] != '\t')) return false;
        p += 1;
        while (p < n && (s[p] == ' ' || s[p] == '\t')) ++p;
        if (p + 3 + size + 1 > n || s[p] != '%' || s[p + 1] != 'l' || s[p + 2] != '[') return false;
        p += 3;
        if (!dev_streq(s + p, size, name, size)) return false;
        p += size;
        if (p >= n || s[p++] != ']') return false;
        while (p < n && (s[p] == ' ' || s[p] == '\t')) ++p;
        return p == n;
    };
    auto label = [&]() {
        if (!accept("%l[") || i+size>=length) return false;
        for (unsigned j=0; j<size; ++j) if (text[i++]!=name[j]) return false;
        return text[i++]==']';
    };
    // Linux arm64 callback or inline-replacement alternative.
    if (alternative) {
        branch = true;
        if (accept("661:") && accept("\n") && accept("b") && label() &&
            accept("\n") && accept("662:") && accept("\n") &&
            accept(".pushsection") && accept(".altinstructions") && accept(",") &&
            accept("\"a\"") && accept("\n") &&
            accept(".word") && accept("661b") && accept("-") && accept(".") && accept("\n") &&
            accept(".word") && accept("alt_cb_patch_nops") && accept("-") && accept(".") && accept("\n") &&
            accept(".hword") && accept("(") && accept("1") && accept("<<") && accept("15") &&
            accept(")") && accept("|") && accept("(") && accept("%[cpucap]") &&
            accept(")") && accept("\n") &&
            accept(".byte") && accept("662b-661b") && accept("\n") &&
            accept(".byte") && accept("664f-663f") && accept("\n") &&
            accept(".popsection") && accept("\n") && accept("663:") &&
            accept("\n") && accept("664:")) {
            accept("\n");
            space();
            if (i == length) return true;
        }
        unsigned pos = 0;
        A64AltBlock blk = a64_split_alternative(text, length, pos);
        if (!blk.ok || pos != length || !dev_streq_cstr(blk.cap_s, blk.cap_n, "%[cpucap]"))
            return false;
        if (dev_streq_cstr(blk.old_s, blk.old_n, "nop") && label_in(blk.new_s, blk.new_n)) {
            branch = false;
            if (inline_alt) *inline_alt = true;
            return true;
        }
        if (label_in(blk.old_s, blk.old_n) && dev_streq_cstr(blk.new_s, blk.new_n, "nop")) {
            branch = true;
            if (inline_alt) *inline_alt = true;
            return true;
        }
        return false;
    }
    if (!accept("1:")) return false;
    branch=accept("b");
    if (branch ? !label() : !accept("nop")) return false;
    if (!accept("\n") || !accept(".pushsection") || !accept("__jump_table") ||
        !accept(",") || !accept("\"aw\"") || !accept("\n") ||
        !accept(".align") || !accept("3") || !accept("\n") ||
        !accept(".long") || !accept("1b") || !accept("-") || !accept(".") || !accept(",") ||
        !label() || !accept("-") || !accept(".") || !accept("\n") ||
        !accept(".quad") || !accept("%c0") || !accept("-") || !accept(".") ||
        !accept("\n") || !accept(".popsection")) return false;
    accept("\n");
    space();
    return i==length;
}

// Verify Linux arm64 __DEFINE_ASM_GPR_NUMS verbatim and advance `i`.
static __device__ __noinline__ bool a64_consume_gpr_nums(const char* text, unsigned len, unsigned& i) {
    auto hsp = [&]() { while (i < len && (text[i] == ' ' || text[i] == '\t')) ++i; };
    auto accept = [&](const char* s) {
        hsp();
        unsigned j = i;
        while (*s) if (j >= len || text[j++] != *s++) return false;
        i = j;
        return true;
    };
    auto eol = [&]() {
        hsp();
        if (i < len && text[i] == '\n') { ++i; return true; }
        return false;
    };
    auto num = [&](unsigned& out) {
        hsp();
        if (i >= len || text[i] < '0' || text[i] > '9') return false;
        unsigned v = 0;
        while (i < len && text[i] >= '0' && text[i] <= '9') {
            v = v * 10u + (unsigned)(text[i++] - '0');
            if (v > 65535u) return false;
        }
        out = v;
        return true;
    };
    if (!accept(".irp") || !accept("num")) return false;
    for (unsigned k = 0; k <= 30; ++k) {
        unsigned v = 0;
        if (!accept(",") || !num(v) || v != k) return false;
    }
    return eol() &&
           accept(".equ") && accept(".L__gpr_num_x\\num,") && accept("\\num") && eol() &&
           accept(".equ") && accept(".L__gpr_num_w\\num,") && accept("\\num") && eol() &&
           accept(".endr") && eol() &&
           accept(".equ") && accept(".L__gpr_num_xzr,") && accept("31") && eol() &&
           accept(".equ") && accept(".L__gpr_num_wzr,") && accept("31") && eol();
}

// Verify Linux arm64 `_ASM_EXTABLE_UACCESS_ERR(from_lbl, to_lbl, err_op)` verbatim.
static __device__ __noinline__ bool a64_consume_uaccess_err_extable(
    const char* text, unsigned len, unsigned& i,
    const char* from_lbl, const char* to_lbl, const char* err_op, uint16_t& out_type)
{
    auto hsp = [&]() { while (i < len && (text[i] == ' ' || text[i] == '\t')) ++i; };
    auto accept = [&](const char* s) {
        hsp();
        unsigned j = i;
        while (*s) if (j >= len || text[j++] != *s++) return false;
        i = j;
        return true;
    };
    auto eol = [&]() {
        hsp();
        if (i < len && text[i] == '\n') { ++i; return true; }
        return false;
    };
    auto num = [&](unsigned& out) {
        hsp();
        if (i >= len || text[i] < '0' || text[i] > '9') return false;
        unsigned v = 0;
        while (i < len && text[i] >= '0' && text[i] <= '9') {
            v = v * 10u + (unsigned)(text[i++] - '0');
            if (v > 65535u) return false;
        }
        out = v;
        return true;
    };
    if (!a64_consume_gpr_nums(text, len, i)) return false;
    if (!accept(".pushsection") || !accept("__ex_table") || !accept(",") || !accept("\"a\"") || !eol() ||
        !accept(".align") || !accept("2") || !eol() ||
        !accept(".long") || !accept("(") || !accept("(") || !accept(from_lbl) || !accept(")") ||
        !accept("-") || !accept(".") || !accept(")") || !eol() ||
        !accept(".long") || !accept("(") || !accept("(") || !accept(to_lbl) || !accept(")") ||
        !accept("-") || !accept(".") || !accept(")") || !eol()) return false;
    unsigned type_v = 0;
    if (!accept(".short") || !accept("(") || !num(type_v) || !accept(")") || !eol()) return false;
    if (type_v != 2u && type_v != 3u) return false;
    if (!accept(".short") || !accept("(") || !accept("(") ||
        !accept("(") || !accept("(") || !accept(".L__gpr_num_") || !accept(err_op) || !accept(")") ||
        !accept("<<") || !accept("0") || !accept(")") || !accept("|") ||
        !accept("(") || !accept("(") || !accept(".L__gpr_num_wzr") || !accept(")") ||
        !accept("<<") || !accept("5") || !accept(")") || !accept(")") || !accept(")") || !eol())
        return false;
    if (!accept(".popsection")) return false;
    eol();
    out_type = (uint16_t)type_v;
    return true;
}

// Parse Linux arm64 __DEFINE_ASM_GPR_NUMS + __ASM_EXTABLE_RAW templates:
//   - __get_mem_asm: 1: ld[t]r[b|h] %{w,x}0, [%1]\n _ASM_EXTABLE_{U,K}ACCESS(1b, %l2)
//   - __put_mem_asm: 1: st[t]r[b|h] %{w,x}0, [%1]\n 2:\n _ASM_EXTABLE_{U,K}ACCESS(1b, %l2)
//   - load_unaligned_zeropad: 1: ldr %0, %2\n 2:\n _ASM_EXTABLE_LOAD_UNALIGNED_ZEROPAD(1b, 2b, %0, %1)
//   - __user_cache_maint: 1: <dc/ic/sys>, %1\n mov %w0, #0\n 2:\n _ASM_EXTABLE_UACCESS_ERR(1b, 2b, %w0)
struct A64ExtableAsm {
    enum Kind { Invalid, GetMem, PutMem, LoadZeroPad, FixedInstErr, CacheMaint } kind;
    unsigned width;
    uint32_t insn_word;
    uint16_t ex_type;
    uint16_t ex_data;

    __device__ __noinline__ bool parse(const char* text, unsigned len) {
        unsigned i = 0;
        auto hsp = [&]() { while (i < len && (text[i] == ' ' || text[i] == '\t')) ++i; };
        auto accept = [&](const char* s) {
            hsp();
            unsigned j = i;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            i = j;
            return true;
        };
        auto eol = [&]() {
            hsp();
            if (i < len && text[i] == '\n') { ++i; return true; }
            return false;
        };
        auto num = [&](unsigned& out) {
            hsp();
            if (i >= len || text[i] < '0' || text[i] > '9') return false;
            unsigned v = 0;
            while (i < len && text[i] >= '0' && text[i] <= '9') {
                v = v * 10u + (unsigned)(text[i++] - '0');
                if (v > 65535u) return false;
            }
            out = v;
            return true;
        };

        if (!accept("1:")) return false;
        hsp();
        bool is_store = false, is_unpriv = false, fixed_inst = false, cache_maint = false;
        uint32_t raw_word = 0;
        if (accept(".inst")) {
            if (i >= len || (text[i] != ' ' && text[i] != '\t')) return false;
            unsigned ws = i;
            while (i < len && text[i] != '\n') ++i;
            const char* wexpr = text + ws;
            unsigned wlen = i - ws;
            a64_trim_span(wexpr, wlen);
            if (!wlen || !a64_eval_u32_expr(wexpr, wlen, raw_word) || !eol()) return false;
            fixed_inst = true;
            width = 4;
        } else if (accept("dc") && i < len && (text[i] == ' ' || text[i] == '\t') && accept("civac")) {
            if (!accept(",") || !accept("%1") || !eol() ||
                !accept("mov") || !accept("%w0") || !accept(",") || !accept("#0") || !eol()) return false;
            raw_word = 0xd50b7e23u; // dc civac, x3
            cache_maint = true;
            width = 4;
        } else if (accept("ic") && i < len && (text[i] == ' ' || text[i] == '\t') && accept("ivau")) {
            if (!accept(",") || !accept("%1") || !eol() ||
                !accept("mov") || !accept("%w0") || !accept(",") || !accept("#0") || !eol()) return false;
            raw_word = 0xd50b7523u; // ic ivau, x3
            cache_maint = true;
            width = 4;
        } else if (accept("sys") && i < len && (text[i] == ' ' || text[i] == '\t')) {
            unsigned op1 = 0, crn = 0, crm = 0, op2 = 0;
            if (!num(op1) || !accept(",") || !accept("c") || !num(crn) || !accept(",") ||
                !accept("c") || !num(crm) || !accept(",") || !num(op2) || !accept(",") ||
                !accept("%1") || !eol() ||
                !accept("mov") || !accept("%w0") || !accept(",") || !accept("#0") || !eol()) return false;
            if (op1 > 7u || crn > 15u || crm > 15u || op2 > 7u) return false;
            raw_word = 0xd5080003u | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5); // sys #op1, cN, cM, #op2, x3
            cache_maint = true;
            width = 4;
        } else if (accept("ldtr")) { is_store = false; is_unpriv = true; }
        else if (accept("ldr")) { is_store = false; is_unpriv = false; }
        else if (accept("sttr")) { is_store = true; is_unpriv = true; }
        else if (accept("str")) { is_store = true; is_unpriv = false; }
        else return false;

        bool luz = false;
        if (!fixed_inst && !cache_maint) {
            width = 0;
            if (i < len && text[i] == 'b') { width = 1; ++i; }
            else if (i < len && text[i] == 'h') { width = 2; ++i; }
            if (i >= len || (text[i] != ' ' && text[i] != '\t')) return false;
            hsp();

            // Distinguish load_unaligned_zeropad (`ldr %0, %2`) from get/put (`%{w,x}0, [%1]`).
            if (!is_store && !is_unpriv && !width && accept("%0") && accept(",") && accept("%2") && eol()) {
                luz = true;
                width = 8;
            } else {
                if (!accept("%") || i >= len) return false;
                char rc = text[i++];
                if (rc == 'w') { if (!width) width = 4; }
                else if (rc == 'x') { if (width) return false; width = 8; }
                else return false;
                if (i >= len || text[i++] != '0' || !accept(",") || !accept("[") || !accept("%1") ||
                    !accept("]") || !eol()) return false;
            }
        }

        if (is_store || luz || fixed_inst || cache_maint) {
            if (!accept("2:") || !eol()) return false;
        }

        if (!a64_consume_gpr_nums(text, len, i)) return false;

        // Verify __ASM_EXTABLE_RAW.
        if (!accept(".pushsection") || !accept("__ex_table") || !accept(",") || !accept("\"a\"") || !eol() ||
            !accept(".align") || !accept("2") || !eol() ||
            !accept(".long") || !accept("(") || !accept("(") || !accept("1b") || !accept(")") ||
            !accept("-") || !accept(".") || !accept(")") || !eol() ||
            !accept(".long") || !accept("(") || !accept("(") ||
            !accept((luz || fixed_inst || cache_maint) ? "2b" : "%l2") || !accept(")") ||
            !accept("-") || !accept(".") || !accept(")") || !eol()) return false;

        unsigned type_v = 0;
        if (!accept(".short") || !accept("(") || !num(type_v) || !accept(")") || !eol()) return false;
        if (fixed_inst || cache_maint) {
            if (type_v != 2u && type_v != 3u) return false;
            if (!accept(".short") || !accept("(") || !accept("(") ||
                !accept("(") || !accept("(") || !accept(".L__gpr_num_%w0") || !accept(")") ||
                !accept("<<") || !accept("0") || !accept(")") || !accept("|") ||
                !accept("(") || !accept("(") || !accept(".L__gpr_num_wzr") || !accept(")") ||
                !accept("<<") || !accept("5") || !accept(")") || !accept(")") || !accept(")") || !eol())
                return false;
            ex_data = (8u << 0) | (31u << 5); // err = w8, zero = wzr
        } else if (luz) {
            if (type_v != 5u) return false;
            if (!accept(".short") || !accept("(") || !accept("(") ||
                !accept("(") || !accept("(") || !accept(".L__gpr_num_%0") || !accept(")") ||
                !accept("<<") || !accept("0") || !accept(")") || !accept("|") ||
                !accept("(") || !accept("(") || !accept(".L__gpr_num_%1") || !accept(")") ||
                !accept("<<") || !accept("5") || !accept(")") || !accept(")") || !accept(")") || !eol())
                return false;
            ex_data = (8u << 0) | (3u << 5); // data = x8, addr = x3
        } else {
            if (type_v != 2u && type_v != 3u) return false;
            if (!accept(".short") || !accept("(") || !accept("(") ||
                !accept("(") || !accept("(") || !accept(".L__gpr_num_wzr") || !accept(")") ||
                !accept("<<") || !accept("0") || !accept(")") || !accept("|") ||
                !accept("(") || !accept("(") || !accept(".L__gpr_num_wzr") || !accept(")") ||
                !accept("<<") || !accept("5") || !accept(")") || !accept(")") || !accept(")") || !eol())
                return false;
            ex_data = (31u << 0) | (31u << 5); // wzr, wzr
        }
        if (!accept(".popsection")) return false;
        eol();
        hsp();
        if (i != len) return false;

        if (fixed_inst || cache_maint) {
            insn_word = raw_word;
            kind = cache_maint ? CacheMaint : FixedInstErr;
        } else {
            unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
            if (is_store) {
                insn_word = (size << 30) | (is_unpriv ? 0x38000868u : 0x39000068u);
                kind = PutMem;
            } else {
                insn_word = (size << 30) | (is_unpriv ? 0x38400868u : 0x39400068u);
                kind = luz ? LoadZeroPad : GetMem;
            }
        }
        ex_type = (uint16_t)type_v;
        return true;
    }
};
