#pragma once
#include "gpu_types.cuh"

// Linux arm64's verbose relative BUG entry. Keep the site on the IR
// instruction until lowering determines its PC. Index zero means no site.
struct A64BugSite {
    uint32_t file, line_flags, pc, next;
};

__device__ inline A64BugSite& a64_bug_site(const TuEnv& env, unsigned id) {
    return *reinterpret_cast<A64BugSite*>(env.asm_text + id - 1);
}

// Accept only the operand-free BRK template. Unknown flag expressions,
// labels or extra instructions must take the normal unsupported-asm path.
static __device__ __noinline__ unsigned a64_parse_bug(TuEnv& env, const char* text, unsigned len) {
    unsigned i = 0;
    auto accept = [&](const char* literal) {
        unsigned j = i;
        while (*literal) {
            if (j == len || text[j++] != *literal++) return false;
        }
        i = j;
        return true;
    };
    if (!accept(".pushsection __bug_table,\"aw\"; .align 2; 14470: .long 14471f - .; "
                ".pushsection .rodata.str,\"aMS\",@progbits,1; 14472: .string \"")) return 0;
    unsigned start = i;
    while (i < len && text[i] != '"') {
        if ((unsigned char)text[i] < 32 || text[i] == '\\') return 0;
        ++i;
    }
    unsigned size = i - start;
    if (!size || !accept("\"; .popsection; .long 14472b - .; .short ")) return 0;
    if (i == len || text[i] < '1' || text[i] > '9') return 0;
    unsigned line = 0;
    while (i < len && text[i] >= '0' && text[i] <= '9') {
        line = 10*line + text[i++] - '0';
        if (line > 65535) return 0;
    }
    if (!accept("; .short ")) return 0;
    // The preprocessor can insert whitespace around substituted tokens.
    // Evaluate the unsigned .short expression with << binding before |.
    // Reject unknown syntax and truncation, including overflowing shifts.
    unsigned values[12] = {}, nv = 0, no = 0;
    char ops[12] = {};
    auto reduce = [&]() {
        if (nv < 2 || !no || !ops[no-1]) return false;
        unsigned right = values[--nv];
        if (ops[--no] == 1) values[nv-1] |= right;
        else {
            if (right >= 16 || values[nv-1] > (65535u >> right)) return false;
            values[nv-1] <<= right;
        }
        return true;
    };
    bool operand = true;
    while (i < len && text[i] != ';') {
        if (accept(" ")) continue;
        if (operand) {
            if (accept("(")) {
                if (no == 12) return 0;
                ops[no++] = 0;
                continue;
            }
            if (nv == 12 || text[i] < '0' || text[i] > '9') return 0;
            unsigned val = text[i++] - '0';
            if (val) while (i < len && text[i] >= '0' && text[i] <= '9') {
                val = val*10 + text[i++] - '0';
                if (val > 65535) return 0;
            }
            values[nv++] = val;
            operand = false;
        } else if (accept(")")) {
            while (no && ops[no-1]) if (!reduce()) return 0;
            if (!no) return 0;
            --no;
        } else {
            char op = accept("|") ? 1 : accept("<<") ? 2 : 0;
            if (!op) return 0;
            while (no && ops[no-1] >= op) if (!reduce()) return 0;
            if (no == 12) return 0;
            ops[no++] = op;
            operand = true;
        }
    }
    if (operand) return 0;
    while (no) if (!reduce()) return 0;
    if (nv != 1) return 0;
    unsigned flags = values[0];
    if (!accept("; .align 2; .popsection; 14471: brk 0x800") || i != len) return 0;

    unsigned base = tu_alloc_asm_text(env, sizeof(A64BugSite) + 3);
    if (base == UINT32_MAX) return 0;
    unsigned id = ((base + 3) & ~3u) + 1;
    unsigned file = tu_alloc_rodata(env, size + 1, 1);
    if (env.storage_exhausted || file + size >= env.rodata_cap) return 0;
    for (unsigned k=0; k<size; ++k) env.rodata[file+k] = text[start+k];
    env.rodata[file+size] = 0;
    a64_bug_site(env,id) = {file, line | (flags << 16), UINT32_MAX, 0};
    return id;
}
