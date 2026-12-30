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
