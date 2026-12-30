#pragma once
#include "common.cuh"

struct A64AltBlock {
    const char* old_s;
    unsigned    old_n;
    const char* new_s;
    unsigned    new_n;
    const char* cap_s;
    unsigned    cap_n;
    bool        ok;
};

__device__ inline void a64_trim_span(const char*& s, unsigned& n) {
    while (n && (s[0] == ' ' || s[0] == '\t' || s[0] == '\n' || s[0] == '\r')) { ++s; --n; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r')) --n;
}

// Parse one Linux __ALTERNATIVE(oldinstr, newinstr, cpucap) block starting at pos.
__device__ inline __noinline__ A64AltBlock a64_split_alternative(const char* text, unsigned length, unsigned& pos) {
    unsigned i = pos;
    auto hsp = [&]() {
        while (i < length && (text[i] == ' ' || text[i] == '\t')) ++i;
    };
    auto skip_blank_lines = [&]() {
        while (i < length && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
    };
    auto accept = [&](const char* v) {
        hsp();
        unsigned j = i;
        while (*v) if (j >= length || text[j++] != *v++) return false;
        i = j;
        return true;
    };
    auto eol = [&]() {
        hsp();
        if (i < length && text[i] == '\n') { ++i; return true; }
        return false;
    };
    auto find_label_line = [&](const char* lbl, unsigned& body_s, unsigned& body_e) -> bool {
        body_s = i;
        unsigned lbl_len = 0;
        while (lbl[lbl_len]) ++lbl_len;
        while (i < length) {
            unsigned ls = i;
            hsp();
            if (i + lbl_len <= length && dev_streq(text + i, lbl_len, lbl, lbl_len)) {
                unsigned after = i + lbl_len;
                while (after < length && (text[after] == ' ' || text[after] == '\t')) ++after;
                if (after == length || text[after] == '\n') {
                    body_e = ls;
                    i = after + (after < length ? 1 : 0);
                    return true;
                }
            }
            while (i < length && text[i] != '\n') ++i;
            if (i < length) ++i;
        }
        return false;
    };

    skip_blank_lines();
    if (!accept("661:") || !eol()) return {};
    unsigned old_s = 0, old_e = 0;
    if (!find_label_line("662:", old_s, old_e)) return {};
    if (!accept(".pushsection") || !accept(".altinstructions") || !accept(",") ||
        !accept("\"a\"") || !eol() ||
        !accept(".word") || !accept("661b") || !accept("-") || !accept(".") || !eol() ||
        !accept(".word") || !accept("663f") || !accept("-") || !accept(".") || !eol() ||
        !accept(".hword")) return {};
    hsp();
    unsigned cap_s = i;
    while (i < length && text[i] != '\n') ++i;
    unsigned cap_e = i;
    if (i >= length || text[i++] != '\n') return {};
    if (!accept(".byte") || !accept("662b-661b") || !eol() ||
        !accept(".byte") || !accept("664f-663f") || !eol() ||
        !accept(".popsection") || !eol() ||
        !accept(".subsection") || !accept("1") || !eol() ||
        !accept("663:") || !eol()) return {};
    unsigned new_s = 0, new_e = 0;
    if (!find_label_line("664:", new_s, new_e)) return {};
    if (!accept(".org") || !accept(".") || !accept("-") || !accept("(") || !accept("664b-663b") ||
        !accept(")") || !accept("+") || !accept("(") || !accept("662b-661b") || !accept(")") || !eol() ||
        !accept(".org") || !accept(".") || !accept("-") || !accept("(") || !accept("662b-661b") ||
        !accept(")") || !accept("+") || !accept("(") || !accept("664b-663b") || !accept(")") || !eol() ||
        !accept(".previous")) return {};
    eol();
    hsp();
    pos = i;

    A64AltBlock b{text + old_s, old_e - old_s, text + new_s, new_e - new_s,
                  text + cap_s, cap_e - cap_s, true};
    a64_trim_span(b.old_s, b.old_n);
    a64_trim_span(b.new_s, b.new_n);
    a64_trim_span(b.cap_s, b.cap_n);
    return b;
}

struct A64AltCbBlock {
    const char* old_s;
    unsigned    old_n;
    const char* cb_s;
    unsigned    cb_n;
    const char* cap_s;
    unsigned    cap_n;
    bool        ok;
};

// Parse one Linux __ALTERNATIVE_CB(oldinstr, cpucap, cb) block starting at pos.
__device__ inline __noinline__ A64AltCbBlock a64_split_alternative_cb(const char* text, unsigned length, unsigned& pos) {
    unsigned i = pos;
    auto hsp = [&]() {
        while (i < length && (text[i] == ' ' || text[i] == '\t')) ++i;
    };
    auto skip_blank_lines = [&]() {
        while (i < length && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) ++i;
    };
    auto accept = [&](const char* v) {
        hsp();
        unsigned j = i;
        while (*v) if (j >= length || text[j++] != *v++) return false;
        i = j;
        return true;
    };
    auto eol = [&]() {
        hsp();
        if (i < length && text[i] == '\n') { ++i; return true; }
        return false;
    };
    auto find_label_line = [&](const char* lbl, unsigned& body_s, unsigned& body_e) -> bool {
        body_s = i;
        unsigned lbl_len = 0;
        while (lbl[lbl_len]) ++lbl_len;
        while (i < length) {
            unsigned ls = i;
            hsp();
            if (i + lbl_len <= length && dev_streq(text + i, lbl_len, lbl, lbl_len)) {
                unsigned after = i + lbl_len;
                while (after < length && (text[after] == ' ' || text[after] == '\t')) ++after;
                if (after == length || text[after] == '\n') {
                    body_e = ls;
                    i = after + (after < length ? 1 : 0);
                    return true;
                }
            }
            while (i < length && text[i] != '\n') ++i;
            if (i < length) ++i;
        }
        return false;
    };

    skip_blank_lines();
    if (!accept("661:") || !eol()) return {};
    unsigned old_s = 0, old_e = 0;
    if (!find_label_line("662:", old_s, old_e)) return {};
    if (!accept(".pushsection") || !accept(".altinstructions") || !accept(",") ||
        !accept("\"a\"") || !eol() ||
        !accept(".word") || !accept("661b") || !accept("-") || !accept(".") || !eol() ||
        !accept(".word")) return {};
    hsp();
    unsigned cb_s = i;
    while (i < length && text[i] != '-' && text[i] != '\n') ++i;
    unsigned cb_e = i;
    if (!accept("-") || !accept(".") || !eol() || !accept(".hword")) return {};
    hsp();
    unsigned cap_s = i;
    while (i < length && text[i] != '\n') ++i;
    unsigned cap_e = i;
    if (i >= length || text[i++] != '\n') return {};
    if (!accept(".byte") || !accept("662b-661b") || !eol() ||
        !accept(".byte") || !accept("664f-663f") || !eol() ||
        !accept(".popsection") || !eol() ||
        !accept("663:") || !eol() ||
        !accept("664:")) return {};
    skip_blank_lines();
    pos = i;

    A64AltCbBlock b{text + old_s, old_e - old_s, text + cb_s, cb_e - cb_s,
                    text + cap_s, cap_e - cap_s, true};
    a64_trim_span(b.old_s, b.old_n);
    a64_trim_span(b.cb_s, b.cb_n);
    a64_trim_span(b.cap_s, b.cap_n);
    if (!b.old_n || !b.cb_n || !b.cap_n) return {};
    return b;
}

// Evaluate an unsigned 32-bit integer expression (used by Linux `.inst (...)`
// macros such as SET_PSTATE_PAN, SET_PSTATE_TCO, SB_BARRIER_INSN) iteratively.
__device__ inline __noinline__ bool a64_eval_u32_expr(const char* s, unsigned n, uint32_t& out) {
    // Operator codes: 1='(', 2='|', 3='&', 4='<<', 5='>>', 6='+', 7='-',
    //                 8=unary '!', 9=unary '~', 10=unary '-', 11=unary '+'
    uint32_t vals[32];
    uint8_t  ops[32];
    unsigned nv = 0, no = 0, i = 0;
    auto prec = [](uint8_t op) -> unsigned {
        if (op >= 8) return 5;
        if (op == 6 || op == 7) return 4;
        if (op == 4 || op == 5) return 3;
        if (op == 3) return 2;
        if (op == 2) return 1;
        return 0;
    };
    auto apply = [&]() -> bool {
        if (!no) return false;
        uint8_t op = ops[--no];
        if (op >= 8) {
            if (!nv) return false;
            uint32_t& a = vals[nv - 1];
            if (op == 8) a = a ? 0u : 1u;
            else if (op == 9) a = ~a;
            else if (op == 10) a = 0u - a;
            return true;
        }
        if (nv < 2) return false;
        uint32_t b = vals[--nv];
        uint32_t& a = vals[nv - 1];
        if (op == 2) a |= b;
        else if (op == 3) a &= b;
        else if (op == 4) { if (b >= 32) return false; a <<= b; }
        else if (op == 5) { if (b >= 32) return false; a >>= b; }
        else if (op == 6) a += b;
        else if (op == 7) a -= b;
        else return false;
        return true;
    };
    bool expect_operand = true;
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i == n) break;
        if (expect_operand) {
            if (s[i] == '(') {
                if (no == 32) return false;
                ops[no++] = 1; ++i;
            } else if (s[i] == '!' || s[i] == '~' || s[i] == '-' || s[i] == '+') {
                if (no == 32) return false;
                ops[no++] = s[i] == '!' ? 8 : s[i] == '~' ? 9 : s[i] == '-' ? 10 : 11;
                ++i;
            } else if (s[i] >= '0' && s[i] <= '9') {
                if (nv == 32) return false;
                uint32_t v = 0;
                if (s[i] == '0' && i + 1 < n && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
                    i += 2;
                    if (i == n) return false;
                    unsigned digits = 0;
                    while (i < n) {
                        char c = s[i];
                        uint32_t d;
                        if (c >= '0' && c <= '9') d = c - '0';
                        else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
                        else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
                        else break;
                        v = (v << 4) | d;
                        ++i; ++digits;
                    }
                    if (!digits || digits > 8) return false;
                } else if (s[i] == '0' && i + 1 < n && s[i + 1] >= '0' && s[i + 1] <= '9') {
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        if (s[i] > '7') return false;
                        uint32_t d = (uint32_t)(s[i++] - '0');
                        if (v > (UINT32_MAX - d) / 8u) return false;
                        v = v * 8u + d;
                    }
                } else {
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        uint32_t d = (uint32_t)(s[i++] - '0');
                        if (v > (UINT32_MAX - d) / 10u) return false;
                        v = v * 10u + d;
                    }
                }
                while (i < n && (s[i] == 'u' || s[i] == 'U' || s[i] == 'l' || s[i] == 'L')) ++i;
                vals[nv++] = v;
                expect_operand = false;
            } else return false;
        } else {
            if (s[i] == ')') {
                ++i;
                while (no && ops[no - 1] != 1) if (!apply()) return false;
                if (!no || ops[no - 1] != 1) return false;
                --no;
            } else {
                uint8_t op = 0;
                if (s[i] == '|') { op = 2; ++i; }
                else if (s[i] == '&') { op = 3; ++i; }
                else if (s[i] == '<' && i + 1 < n && s[i + 1] == '<') { op = 4; i += 2; }
                else if (s[i] == '>' && i + 1 < n && s[i + 1] == '>') { op = 5; i += 2; }
                else if (s[i] == '+') { op = 6; ++i; }
                else if (s[i] == '-') { op = 7; ++i; }
                else return false;
                while (no && ops[no - 1] != 1 && prec(ops[no - 1]) >= prec(op))
                    if (!apply()) return false;
                if (no == 32) return false;
                ops[no++] = op;
                expect_operand = true;
            }
        }
    }
    if (expect_operand) return false;
    while (no) {
        if (ops[no - 1] == 1) return false;
        if (!apply()) return false;
    }
    if (nv != 1) return false;
    out = vals[0];
    return true;
}

// Evaluate an unsigned 64-bit integer expression (used by file-scope module asm
// `.short`/`.long`/`.quad`/`.zero` and AArch64 logical immediates) iteratively.
__device__ inline __noinline__ bool a64_eval_u64_expr(const char* s, unsigned n, uint64_t& out, bool allow_octal = true) {
    // Operator codes: 1='(', 2='|', 3='^', 4='&', 5='<<', 6='>>', 7='+', 8='-',
    //                 9='*', 10='/', 11=unary '!', 12=unary '~', 13=unary '-', 14=unary '+'
    uint64_t vals[32];
    uint8_t  ops[32];
    unsigned nv = 0, no = 0, i = 0;
    auto prec = [](uint8_t op) -> unsigned {
        if (op >= 11) return 7;
        if (op == 9 || op == 10) return 6;
        if (op == 7 || op == 8) return 5;
        if (op == 5 || op == 6) return 4;
        if (op == 4) return 3;
        if (op == 3) return 2;
        if (op == 2) return 1;
        return 0;
    };
    auto apply = [&]() -> bool {
        if (!no) return false;
        uint8_t op = ops[--no];
        if (op >= 11) {
            if (!nv) return false;
            uint64_t& a = vals[nv - 1];
            if (op == 11) a = a ? 0ULL : 1ULL;
            else if (op == 12) a = ~a;
            else if (op == 13) a = 0ULL - a;
            return true;
        }
        if (nv < 2) return false;
        uint64_t b = vals[--nv];
        uint64_t& a = vals[nv - 1];
        if (op == 2) a |= b;
        else if (op == 3) a ^= b;
        else if (op == 4) a &= b;
        else if (op == 5) { if (b >= 64ULL) return false; a <<= b; }
        else if (op == 6) { if (b >= 64ULL) return false; a >>= b; }
        else if (op == 7) a += b;
        else if (op == 8) a -= b;
        else if (op == 9) a *= b;
        else if (op == 10) { if (b == 0ULL) return false; a /= b; }
        else return false;
        return true;
    };
    bool expect_operand = true;
    while (i < n) {
        while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i == n) break;
        if (expect_operand) {
            if (s[i] == '(') {
                if (no == 32) return false;
                ops[no++] = 1; ++i;
            } else if (s[i] == '!' || s[i] == '~' || s[i] == '-' || s[i] == '+') {
                if (no == 32) return false;
                ops[no++] = s[i] == '!' ? 11 : s[i] == '~' ? 12 : s[i] == '-' ? 13 : 14;
                ++i;
            } else if (s[i] >= '0' && s[i] <= '9') {
                if (nv == 32) return false;
                uint64_t v = 0;
                if (s[i] == '0' && i + 1 < n && (s[i + 1] == 'x' || s[i + 1] == 'X')) {
                    i += 2;
                    if (i == n) return false;
                    unsigned digits = 0;
                    while (i < n) {
                        char c = s[i];
                        uint64_t d;
                        if (c >= '0' && c <= '9') d = (uint64_t)(c - '0');
                        else if (c >= 'a' && c <= 'f') d = (uint64_t)(c - 'a' + 10);
                        else if (c >= 'A' && c <= 'F') d = (uint64_t)(c - 'A' + 10);
                        else break;
                        v = (v << 4) | d;
                        ++i; ++digits;
                    }
                    if (!digits || digits > 16) return false;
                } else if (s[i] == '0' && i + 1 < n && s[i + 1] >= '0' && s[i + 1] <= '9') {
                    if (!allow_octal) return false;
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        if (s[i] > '7') return false;
                        uint64_t d = (uint64_t)(s[i++] - '0');
                        if (v > (UINT64_MAX - d) / 8ULL) return false;
                        v = v * 8ULL + d;
                    }
                } else {
                    while (i < n && s[i] >= '0' && s[i] <= '9') {
                        uint64_t d = (uint64_t)(s[i++] - '0');
                        if (v > (UINT64_MAX - d) / 10ULL) return false;
                        v = v * 10ULL + d;
                    }
                }
                while (i < n && (s[i] == 'u' || s[i] == 'U' || s[i] == 'l' || s[i] == 'L')) ++i;
                vals[nv++] = v;
                expect_operand = false;
            } else return false;
        } else {
            if (s[i] == ')') {
                ++i;
                while (no && ops[no - 1] != 1) if (!apply()) return false;
                if (!no || ops[no - 1] != 1) return false;
                --no;
            } else {
                uint8_t op = 0;
                if (s[i] == '|') { op = 2; ++i; }
                else if (s[i] == '^') { op = 3; ++i; }
                else if (s[i] == '&') { op = 4; ++i; }
                else if (s[i] == '<' && i + 1 < n && s[i + 1] == '<') { op = 5; i += 2; }
                else if (s[i] == '>' && i + 1 < n && s[i + 1] == '>') { op = 6; i += 2; }
                else if (s[i] == '+') { op = 7; ++i; }
                else if (s[i] == '-') { op = 8; ++i; }
                else if (s[i] == '*') { op = 9; ++i; }
                else if (s[i] == '/') { op = 10; ++i; }
                else return false;
                while (no && ops[no - 1] != 1 && prec(ops[no - 1]) >= prec(op))
                    if (!apply()) return false;
                if (no == 32) return false;
                ops[no++] = op;
                expect_operand = true;
            }
        }
    }
    if (expect_operand) return false;
    while (no) {
        if (ops[no - 1] == 1) return false;
        if (!apply()) return false;
    }
    if (nv != 1) return false;
    out = vals[0];
    return true;
}

// Encode a 64-bit AArch64 logical bitmask immediate (N:immr:imms in bits 12..0).
__device__ inline bool a64_encode_bitmask64(uint64_t imm, uint32_t& out_n_immr_imms) {
    if (imm == 0ULL || imm == ~0ULL) return false;
    unsigned esz = 64u;
    for (unsigned s = 2u; s < 64u; s <<= 1) {
        if ((imm >> s) == (imm & ((~0ULL) >> s))) { esz = s; break; }
    }
    uint64_t mask = (esz == 64u) ? ~0ULL : ((1ULL << esz) - 1ULL);
    uint64_t elem = imm & mask;
    unsigned ones = 0u;
    for (unsigned b = 0u; b < esz; ++b) {
        if ((elem >> b) & 1ULL) ones++;
    }
    if (ones == 0u || ones == esz) return false;
    unsigned rot_right = 0u;
    bool found = false;
    for (unsigned b = 0u; b < esz; ++b) {
        unsigned prev = (b + esz - 1u) % esz;
        if (((elem >> b) & 1ULL) && !((elem >> prev) & 1ULL)) {
            rot_right = b;
            found = true;
            break;
        }
    }
    if (!found) return false;
    for (unsigned k = 0u; k < ones; ++k) {
        if (!((elem >> ((rot_right + k) % esz)) & 1ULL)) return false;
    }
    uint32_t N = (esz == 64u) ? 1u : 0u;
    uint32_t immr = (esz - rot_right) & (esz - 1u);
    uint32_t imms = ((~(esz * 2u - 1u)) & 0x3fu) | (ones - 1u);
    out_n_immr_imms = (N << 12) | (immr << 6) | imms;
    return true;
}
