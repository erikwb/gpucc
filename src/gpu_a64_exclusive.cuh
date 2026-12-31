#pragma once
#include "gpu_a64_alt_parse.cuh"

// Accept a complete scalar exclusive retry loop. Check every reference against
// the operand list before evaluating expressions (nested asm reuses asm_tpl).
struct A64ExclusiveAsm {
    struct Operand {
        const char* name;
        unsigned len, begin, end;
        char constraint[8];
        unsigned size;
    } args[5];
    const char* text;
    unsigned len, pos, outputs, inputs, width;
    bool memory, prefetch, acquire, release, fence;
    enum Op { Invalid, Add, Sub, And, Or, Xor, Bic, Cas } op;

    __device__ bool take(const char* s) {
        while (pos<len && (text[pos]==' ' || text[pos]=='\t')) ++pos;
        unsigned i=pos;
        while (*s) if (i==len || text[i++]!=*s++) return false;
        pos=i;
        return true;
    }

    // A mnemonic must be separated from its operands.
    __device__ bool mnemonic(const char* s) {
        unsigned start=pos;
        if (take(s) && pos<len && (text[pos]==' ' || text[pos]=='\t')) return true;
        pos=start;
        return false;
    }

    __device__ bool operand(unsigned index, unsigned bytes) {
        if (!take("%") || pos==len) return false;
        if (bytes && bytes<=4) {
            if (text[pos++]!='w') return false;
        } else if (bytes==8 && text[pos]=='x') ++pos;
        if (pos==len) return false;
        if (text[pos]!='[') return text[pos++]==char('0'+index);
        unsigned start=++pos;
        while (pos<len && text[pos]!=']') ++pos;
        const auto& arg=args[index];
        if (pos==len || !arg.len || !dev_streq(text+start,pos-start,arg.name,arg.len)) return false;
        ++pos;
        return true;
    }

    __device__ bool constraint(unsigned index, const char* s) const {
        return dev_streq_cstr(args[index].constraint,args[index].size,s);
    }

    __device__ __noinline__ bool parse() {
        if (!((outputs==3 && (inputs==1 || inputs==2)) || (outputs==4 && inputs==1)))
            return false;
        bool cas=inputs==2;
        unsigned mem=outputs-1, status=cas ? 0 : mem-1, result=cas ? 1 : 0;
        unsigned updated=outputs==4 ? 1 : 0;
        for (unsigned i=0; i<mem; ++i)
            if (!constraint(i,"=&r")) return false;
        if (!constraint(mem,"+Q") || (cas && !constraint(4,"r"))) return false;

        if (take("//")) {
            while (pos<len && text[pos]!='\n') {
                if (text[pos]=='%' || !text[pos]) return false;
                ++pos;
            }
            if (!take("\n")) return false;
        }
        prefetch=mnemonic("prfm");
        if (prefetch && (!take("pstl1strm") || !take(",") || !operand(mem,0) || !take("\n")))
            return false;
        if (!take("1:")) return false;
        acquire=take("ldaxr");
        if (!acquire && !take("ldxr")) return false;
        width=4;
        if (cas && pos<len && (text[pos]=='b' || text[pos]=='h'))
            width=text[pos++]=='b' ? 1 : 2;
        if (pos==len || (text[pos]!=' ' && text[pos]!='\t')) return false;
        unsigned start=pos;
        if (!operand(result,width)) {
            if (width!=4) return false;
            pos=start;
            width=8;
            if (!operand(result,width)) return false;
        }
        if (!take(",") || !operand(mem,0) || !take("\n")) return false;
        if (cas) {
            op=Cas;
            if (!mnemonic("eor") || !operand(status,width) || !take(",") || !operand(result,width) ||
                !take(",") || !operand(3,width) || !take("\n") ||
                !mnemonic("cbnz") || !operand(status,width) || !take(",") || !take("2f") || !take("\n"))
                return false;
        } else {
            op=mnemonic("add") ? Add : mnemonic("sub") ? Sub : mnemonic("and") ? And :
               mnemonic("orr") ? Or : mnemonic("eor") ? Xor : mnemonic("bic") ? Bic : Invalid;
            if (!op || !operand(updated,width) || !take(",") || !operand(result,width) ||
                !take(",") || !operand(outputs,width) || !take("\n")) return false;
        }
        // Always choose the register alternative, including for constants.
        if (!constraint(outputs,"r") && (op==Bic || !constraint(outputs,
            op==Add ? "Ir" : op==Sub ? "Jr" : width==8 ? "Lr" : "Kr"))) return false;
        release=take("stlxr");
        if (!release && !take("stxr")) return false;
        if (width<=2 && (pos==len || text[pos++]!=(width==1 ? 'b' : 'h'))) return false;
        if (pos==len || (text[pos]!=' ' && text[pos]!='\t') || !operand(status,4) ||
            !take(",") || !operand(cas ? 4 : updated,width) || !take(",") || !operand(mem,0) ||
            !take("\n") || !mnemonic("cbnz") || !operand(status,4) || !take(",") || !take("1b"))
            return false;
        bool newline=take("\n");
        fence=newline && mnemonic("dmb");
        if (fence && !take("ish")) return false;
        if (cas) {
            if (!newline || (fence && !take("\n"))) return false;
            while (take("\n")) {}
            if (!take("2:")) return false;
        }
        while (take("\n")) {}
        return pos==len && (memory || !(acquire || release || fence));
    }

    // One IR_A64_SYSTEM per word, with no operand evaluation or spills inside
    // the loop. x3 = address, x8 = input/replacement, x10 = expected (CAS).
    // On exit x8 = updated/read value, x10 = fetch result, x11 = status/XOR.
    template<class Recorder>
    __device__ void assemble(Recorder& a) const {
        unsigned field=(width==8 ? 3u : width==4 ? 2u : width==2 ? 1u : 0u)<<30;
        unsigned wide=width==8 ? 0x80000000u : 0;
        bool cas=op==Cas;
        if (prefetch) a.a64_system(0xf9800071); // prfm pstl1strm,[x3]
        a.a64_system(field | 0x085f7c60 | (acquire ? 0x8000 : 0) | (cas ? 9 : 10));
        if (cas) {
            a.a64_system(wide | 0x4a0a012b); // eor w11,w9,w10
            a.a64_system(wide | (fence ? 0x3500008b : 0x3500006b)); // cbnz w11,2f
        } else {
            const unsigned alu[]={0,0x0b080149,0x4b080149,0x0a080149,0x2a080149,0x4a080149,0x0a280149};
            a.a64_system(wide | alu[op]); // w9 = w10 op w8
        }
        a.a64_system(field | 0x080b7c60 | (release ? 0x8000 : 0) | (cas ? 8 : 9));
        a.a64_system(cas ? 0x35ffff8b : 0x35ffffab); // cbnz w11,1b
        if (fence) a.a64_system(0xd5033bbf); // dmb ish
        a.a64_system(0xaa0903e8); // 2: mov x8,x9
    }
};

// Linux arm64 LSE inline-asm templates from arch/arm64/include/asm/atomic_lse.h:
//   - st{add,clr,eor,set} %w[i], %[v] / %[i], %[v]
//   - ld{add,clr,eor,set}{,a,l,al} %w[i], %w[old], %[v] / %[i], %[old], %[v]
//   - cas{,a,l,al}{b,h,} %w[old], %w[new], %[v] / %x[old], %x[new], %[v]
//   - __lse_atomic64_dec_if_positive (7-instruction CAS retry loop)
struct A64LseAsm {
    A64ExclusiveAsm::Operand args[5];
    const char* text;
    unsigned len, pos, outputs, inputs, width, subop;
    bool memory, cc, acquire, release;
    enum Kind { Invalid, Store, LoadOp, Cas, DecIfPos, Casp } kind;

    __device__ bool take(const char* s) {
        while (pos < len && (text[pos] == ' ' || text[pos] == '\t')) ++pos;
        unsigned i = pos;
        while (*s) if (i == len || text[i++] != *s++) return false;
        pos = i;
        return true;
    }

    __device__ bool mnemonic(const char* s) {
        unsigned start = pos;
        if (take(s) && pos < len && (text[pos] == ' ' || text[pos] == '\t')) return true;
        pos = start;
        return false;
    }

    __device__ bool operand(unsigned index, unsigned bytes) {
        if (!take("%") || pos == len) return false;
        if (bytes && bytes <= 4) {
            if (text[pos++] != 'w') return false;
        } else if (bytes == 8 && text[pos] == 'x') ++pos;
        if (pos == len) return false;
        if (text[pos] != '[') return text[pos++] == char('0' + index);
        unsigned start = ++pos;
        while (pos < len && text[pos] != ']') ++pos;
        const auto& arg = args[index];
        if (pos == len || !arg.len || !dev_streq(text + start, pos - start, arg.name, arg.len)) return false;
        ++pos;
        return true;
    }

    __device__ bool constraint(unsigned index, const char* s) const {
        return dev_streq_cstr(args[index].constraint, args[index].size, s);
    }

    __device__ __noinline__ bool parse() {
        if (!take(".arch_extension") || !take("lse") || !take("\n")) return false;
        while (take("\n")) {}

        // __lse_atomic64_dec_if_positive
        if (outputs == 3 && inputs == 0 && cc && memory &&
            constraint(0, "+&r") && constraint(1, "+Q") && constraint(2, "=&r")) {
            if (take("1:") &&
                mnemonic("ldr") && operand(2, 8) && take(",") && operand(1, 0) && take("\n") &&
                mnemonic("subs") && operand(0, 8) && take(",") && operand(2, 8) && take(",") && take("#1") && take("\n") &&
                mnemonic("b.lt") && take("2f") && take("\n") &&
                mnemonic("casal") && operand(2, 8) && take(",") && operand(0, 8) && take(",") && operand(1, 0) && take("\n") &&
                mnemonic("sub") && operand(2, 8) && take(",") && operand(2, 8) && take(",") && take("#1") && take("\n") &&
                mnemonic("sub") && operand(2, 8) && take(",") && operand(2, 8) && take(",") && operand(0, 8) && take("\n") &&
                mnemonic("cbnz") && operand(2, 8) && take(",") && take("1b") && take("\n") &&
                take("2:")) {
                while (take("\n")) {}
                if (pos == len) { kind = DecIfPos; width = 8; return true; }
            }
            return false;
        }
        if (cc) return false;

        // st{add,clr,eor,set}
        if (outputs == 1 && inputs == 1 && constraint(0, "+Q") && constraint(1, "r")) {
            unsigned op = mnemonic("stadd") ? 0 : mnemonic("stclr") ? 1 :
                          mnemonic("steor") ? 2 : mnemonic("stset") ? 3 : 4;
            if (op == 4) return false;
            unsigned start = pos;
            width = 4;
            if (!operand(1, 4)) {
                pos = start;
                width = 8;
                if (!operand(1, 8)) return false;
            }
            if (!take(",") || !operand(0, 0)) return false;
            while (take("\n")) {}
            if (pos != len) return false;
            kind = Store;
            subop = op;
            return true;
        }

        // ld{add,clr,eor,set}{,a,l,al}
        if (outputs == 2 && inputs == 1 && constraint(0, "+Q") &&
            constraint(1, "=r") && constraint(2, "r")) {
            unsigned op = take("ldadd") ? 0 : take("ldclr") ? 1 :
                          take("ldeor") ? 2 : take("ldset") ? 3 : 4;
            if (op == 4) return false;
            acquire = release = false;
            if (pos + 1 < len && text[pos] == 'a' && text[pos + 1] == 'l') {
                acquire = release = true; pos += 2;
            } else if (pos < len && text[pos] == 'a') {
                acquire = true; ++pos;
            } else if (pos < len && text[pos] == 'l') {
                release = true; ++pos;
            }
            if (pos == len || (text[pos] != ' ' && text[pos] != '\t')) return false;
            unsigned start = pos;
            width = 4;
            if (!operand(2, 4) || !take(",") || !operand(1, 4)) {
                pos = start;
                width = 8;
                if (!operand(2, 8) || !take(",") || !operand(1, 8)) return false;
            }
            if (!take(",") || !operand(0, 0)) return false;
            while (take("\n")) {}
            if (pos != len || ((acquire || release) && !memory)) return false;
            kind = LoadOp;
            subop = op;
            return true;
        }

        // casp{,al} %[old1], %[old2], %[new1], %[new2], %[v] (__lse__cmpxchg128[_mb])
        if (outputs == 3 && inputs == 2 && constraint(0, "+&r") && constraint(1, "+&r") &&
            constraint(2, "+Q") && constraint(3, "r") && constraint(4, "r")) {
            if (!take("casp")) return false;
            acquire = release = false;
            if (pos + 1 < len && text[pos] == 'a' && text[pos + 1] == 'l') {
                acquire = release = true; pos += 2;
            }
            if (pos == len || (text[pos] != ' ' && text[pos] != '\t')) return false;
            if (!operand(0, 8) || !take(",") || !operand(1, 8) || !take(",") ||
                !operand(3, 8) || !take(",") || !operand(4, 8) || !take(",") ||
                !operand(2, 0)) return false;
            while (take("\n")) {}
            if (pos != len || (acquire && !memory)) return false;
            kind = Casp;
            width = 16;
            return true;
        }

        // cas{,a,l,al}{b,h,}
        if (outputs == 2 && inputs == 1 && constraint(0, "+Q") &&
            constraint(1, "+r") && (constraint(2, "rZ") || constraint(2, "r"))) {
            if (!take("cas")) return false;
            acquire = release = false;
            if (pos + 1 < len && text[pos] == 'a' && text[pos + 1] == 'l') {
                acquire = release = true; pos += 2;
            } else if (pos < len && text[pos] == 'a') {
                acquire = true; ++pos;
            } else if (pos < len && text[pos] == 'l') {
                release = true; ++pos;
            }
            width = 0;
            if (pos < len && text[pos] == 'b') { width = 1; ++pos; }
            else if (pos < len && text[pos] == 'h') { width = 2; ++pos; }
            if (pos == len || (text[pos] != ' ' && text[pos] != '\t')) return false;
            if (width) {
                if (!operand(1, width) || !take(",") || !operand(2, width)) return false;
            } else {
                unsigned start = pos;
                width = 4;
                if (!operand(1, 4) || !take(",") || !operand(2, 4)) {
                    pos = start;
                    width = 8;
                    if (!operand(1, 8) || !take(",") || !operand(2, 8)) return false;
                }
            }
            if (!take(",") || !operand(0, 0)) return false;
            while (take("\n")) {}
            if (pos != len || ((acquire || release) && !memory)) return false;
            kind = Cas;
            return true;
        }
        return false;
    }

    // x3 = address, x8 = input/new, x9 = old (for Cas).
    // On exit: LoadOp/Cas leave result in x8; DecIfPos leaves ret in x8 and tmp in x9.
    template<class Recorder>
    __device__ void assemble(Recorder& a) const {
        unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
        unsigned field = size << 30;
        if (kind == Store) {
            a.a64_system(field | 0x3828007fu | (subop << 12));
        } else if (kind == LoadOp) {
            a.a64_system(field | 0x38280069u | (acquire ? (1u << 23) : 0u) |
                         (release ? (1u << 22) : 0u) | (subop << 12));
            a.a64_system(0xaa0903e8u); // mov x8, x9
        } else if (kind == Cas) {
            a.a64_system(field | 0x08a97c68u | (acquire ? (1u << 22) : 0u) |
                         (release ? (1u << 15) : 0u));
            a.a64_system(0xaa0903e8u); // mov x8, x9
        } else if (kind == DecIfPos) {
            a.a64_system(0xf9400069u); // 1: ldr x9, [x3]
            a.a64_system(0xf1000528u); // subs x8, x9, #1
            a.a64_system(0x540000abu); // b.lt 2f
            a.a64_system(0xc8e9fc68u); // casal x9, x8, [x3]
            a.a64_system(0xd1000529u); // sub x9, x9, #1
            a.a64_system(0xcb080129u); // sub x9, x9, x8
            a.a64_system(0xb5ffff49u); // cbnz x9, 1b
        }
    }
};

// Linux arm64 __xchg_case_* (arch/arm64/include/asm/cmpxchg.h):
// ALTERNATIVE(ll/sc xchg loop, .arch_extension lse; swp + nops, ARM64_HAS_LSE_ATOMICS).
struct A64XchgAltAsm {
    unsigned width, n_words;
    uint32_t orig_words[5];
    uint32_t alt_words[5];

    __device__ __noinline__ bool parse(const char* old_s, unsigned old_n,
                                       const char* new_s, unsigned new_n) {
        auto take = [](const char* t, unsigned n, unsigned& p, const char* s) {
            while (p < n && (t[p] == ' ' || t[p] == '\t')) ++p;
            unsigned i = p;
            while (*s) if (i == n || t[i++] != *s++) return false;
            p = i;
            return true;
        };
        auto mnem = [&](const char* t, unsigned n, unsigned& p, const char* s) {
            unsigned st = p;
            if (take(t, n, p, s) && p < n && (t[p] == ' ' || t[p] == '\t')) return true;
            p = st;
            return false;
        };
        auto opnd = [&](const char* t, unsigned n, unsigned& p, char idx, unsigned bytes) {
            if (!take(t, n, p, "%") || p == n) return false;
            if (bytes && bytes <= 4) { if (t[p++] != 'w') return false; }
            else if (bytes == 8 && t[p] == 'x') ++p;
            return p < n && t[p++] == idx;
        };

        // Parse LL/SC body
        unsigned p = 0;
        if (!mnem(old_s, old_n, p, "prfm") || !take(old_s, old_n, p, "pstl1strm") ||
            !take(old_s, old_n, p, ",") || !opnd(old_s, old_n, p, '2', 0) ||
            !take(old_s, old_n, p, "\n") || !take(old_s, old_n, p, "1:")) return false;
        bool acq_ll = take(old_s, old_n, p, "ldaxr");
        if (!acq_ll && !take(old_s, old_n, p, "ldxr")) return false;
        width = 0;
        if (p < old_n && old_s[p] == 'b') { width = 1; ++p; }
        else if (p < old_n && old_s[p] == 'h') { width = 2; ++p; }
        if (p == old_n || (old_s[p] != ' ' && old_s[p] != '\t')) return false;
        if (width) {
            if (!opnd(old_s, old_n, p, '0', width)) return false;
        } else {
            unsigned st = p;
            width = 4;
            if (!opnd(old_s, old_n, p, '0', 4)) {
                p = st;
                width = 8;
                if (!opnd(old_s, old_n, p, '0', 8)) return false;
            }
        }
        if (!take(old_s, old_n, p, ",") || !opnd(old_s, old_n, p, '2', 0) ||
            !take(old_s, old_n, p, "\n")) return false;
        bool rel = take(old_s, old_n, p, "stlxr");
        if (!rel && !take(old_s, old_n, p, "stxr")) return false;
        if (width <= 2 && (p == old_n || old_s[p++] != (width == 1 ? 'b' : 'h'))) return false;
        if (p == old_n || (old_s[p] != ' ' && old_s[p] != '\t')) return false;
        if (!opnd(old_s, old_n, p, '1', 4) || !take(old_s, old_n, p, ",") ||
            !opnd(old_s, old_n, p, '3', width) || !take(old_s, old_n, p, ",") ||
            !opnd(old_s, old_n, p, '2', 0) || !take(old_s, old_n, p, "\n") ||
            !mnem(old_s, old_n, p, "cbnz") || !opnd(old_s, old_n, p, '1', 4) ||
            !take(old_s, old_n, p, ",") || !take(old_s, old_n, p, "1b")) return false;
        bool fence = false;
        if (take(old_s, old_n, p, "\n")) {
            if (mnem(old_s, old_n, p, "dmb") && take(old_s, old_n, p, "ish")) fence = true;
        }
        while (p < old_n && (old_s[p] == ' ' || old_s[p] == '\t' || old_s[p] == '\n')) ++p;
        if (p != old_n) return false;

        // Parse LSE replacement: .arch_extension lse\n swp[a][l][b|h] %[w]3, %[w]0, %2\n .rept 3\nnop\n.endr [nop]
        p = 0;
        if (!take(new_s, new_n, p, ".arch_extension") || !take(new_s, new_n, p, "lse") ||
            !take(new_s, new_n, p, "\n") || !take(new_s, new_n, p, "swp")) return false;
        bool acq_lse = false, rel_lse = false;
        if (p + 1 < new_n && new_s[p] == 'a' && new_s[p + 1] == 'l') { acq_lse = rel_lse = true; p += 2; }
        else if (p < new_n && new_s[p] == 'a') { acq_lse = true; ++p; }
        else if (p < new_n && new_s[p] == 'l') { rel_lse = true; ++p; }
        if (width <= 2 && (p == new_n || new_s[p++] != (width == 1 ? 'b' : 'h'))) return false;
        if (p == new_n || (new_s[p] != ' ' && new_s[p] != '\t')) return false;
        if (!opnd(new_s, new_n, p, '3', width) || !take(new_s, new_n, p, ",") ||
            !opnd(new_s, new_n, p, '0', width) || !take(new_s, new_n, p, ",") ||
            !opnd(new_s, new_n, p, '2', 0) || !take(new_s, new_n, p, "\n") ||
            !take(new_s, new_n, p, ".rept") || !take(new_s, new_n, p, "3") ||
            !take(new_s, new_n, p, "\n") || !take(new_s, new_n, p, "nop") ||
            !take(new_s, new_n, p, "\n") || !take(new_s, new_n, p, ".endr")) return false;
        bool nop_tail = false;
        if (take(new_s, new_n, p, "\n") && take(new_s, new_n, p, "nop")) nop_tail = true;
        while (p < new_n && (new_s[p] == ' ' || new_s[p] == '\t' || new_s[p] == '\n')) ++p;
        if (p != new_n || rel != rel_lse || fence != nop_tail || acq_lse != (acq_ll || fence)) return false;

        unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
        unsigned field = size << 30;
        n_words = fence ? 5u : 4u;
        orig_words[0] = 0xf9800071u;                                        // prfm pstl1strm, [x3]
        orig_words[1] = field | 0x085f7c69u | (acq_ll ? 0x8000u : 0u);      // ld[a]xr[b|h] w9/x9, [x3]
        orig_words[2] = field | 0x080b7c68u | (rel ? 0x8000u : 0u);         // st[l]xr[b|h] w11, w8/x8, [x3]
        orig_words[3] = 0x35ffffcbu;                                        // cbnz w11, 1b (-8)
        orig_words[4] = 0xd5033bbfu;                                        // dmb ish
        alt_words[0]  = field | 0x38288069u | (acq_lse ? (1u << 23) : 0u) | // swp[a][l][b|h] w8/x8, w9/x9, [x3]
                        (rel_lse ? (1u << 22) : 0u);
        alt_words[1]  = 0xd503201fu;
        alt_words[2]  = 0xd503201fu;
        alt_words[3]  = 0xd503201fu;
        alt_words[4]  = 0xd503201fu;
        return true;
    }
};

// Linux arm64 per-CPU critical section templates (arch/arm64/include/asm/percpu.h):
//   __percpu_read_{8,16,32,64}, __percpu_write_{8,16,32,64},
//   __percpu_{add,andnot,or}_case_{8,16,32,64}, __percpu_add_return_case_{8,16,32,64},
//   __percpu_xchg_case_{8,16,32,64}, __percpu_cmpxchg_case_{8,16,32,64}.
// Uses fixed distinct GPRs: x3 = gprs, x9 = pcp, x10 = off, x11 = addr (or xzr=31),
// x12 = loop/tmp, x8 = val/old, x13 = tmp/ret/new, x14 = oldval (cmpxchg).
struct A64PercpuAsm {
    enum Kind { Invalid, Read, Write, Op, AddRet, Xchg, Cmpxchg } kind;
    unsigned width, n_words, outputs, inputs;
    uint32_t cap_vhe, cap_lse;
    uint32_t orig_words[6];
    uint32_t alt_words[6];
    A64ExclusiveAsm::Operand args[8];

    __device__ bool constraint(unsigned idx, const char* s) const {
        return dev_streq_cstr(args[idx].constraint, args[idx].size, s);
    }
    __device__ bool has_name(unsigned idx, const char* s) const {
        return args[idx].len && dev_streq_cstr(args[idx].name, args[idx].len, s);
    }

    __device__ __noinline__ bool parse(const char* text, unsigned len) {
        auto hsp = [](const char* t, unsigned n, unsigned& p) {
            while (p < n && (t[p] == ' ' || t[p] == '\t')) ++p;
        };
        auto take = [&](const char* t, unsigned n, unsigned& p, const char* s) {
            hsp(t, n, p);
            unsigned i = p;
            while (*s) if (i == n || t[i++] != *s++) return false;
            p = i;
            return true;
        };
        auto eol = [&](const char* t, unsigned n, unsigned& p) {
            hsp(t, n, p);
            if (p < n && t[p] == '\n') { ++p; return true; }
            return false;
        };
        auto mnem = [&](const char* t, unsigned n, unsigned& p, const char* s) {
            unsigned st = p;
            if (take(t, n, p, s) && p < n && (t[p] == ' ' || t[p] == '\t')) return true;
            p = st;
            return false;
        };
        auto opnd = [&](const char* t, unsigned n, unsigned& p, const char* name, unsigned bytes) {
            if (!take(t, n, p, "%") || p == n) return false;
            if (bytes && bytes <= 4) { if (t[p++] != 'w') return false; }
            else if (bytes == 8 && t[p] == 'x') ++p;
            if (p >= n || t[p++] != '[') return false;
            unsigned st = p;
            while (p < n && t[p] != ']') ++p;
            if (p >= n || !dev_streq_cstr(t + st, p - st, name)) return false;
            ++p;
            return true;
        };

        unsigned p = 0;
        if (!take(text, len, p, "//") || !take(text, len, p, "____PCPU_GPRS_BEGIN(") ||
            !take(text, len, p, "%[gprs]") || !take(text, len, p, ",") ||
            !take(text, len, p, "%[pcp]") || !take(text, len, p, ",") ||
            !take(text, len, p, "%[off]") || !take(text, len, p, ",")) return false;
        bool offset_only = false;
        if (take(text, len, p, "xzr")) offset_only = true;
        else if (!take(text, len, p, "%[addr]")) return false;
        if (!take(text, len, p, ")") || !eol(text, len, p)) return false;

        // Verify __DEFINE_ASM_GPR_NUMS + __DEFINE_ASM_GPR_ALIASES + overlap assert.
        if (!take(text, len, p, ".irp") || !take(text, len, p, "num")) return false;
        for (unsigned k = 0; k <= 30; ++k) {
            if (!take(text, len, p, ",")) return false;
            hsp(text, len, p);
            unsigned v = 0;
            if (p >= len || text[p] < '0' || text[p] > '9') return false;
            while (p < len && text[p] >= '0' && text[p] <= '9') v = v * 10u + (unsigned)(text[p++] - '0');
            if (v != k) return false;
        }
        if (!eol(text, len, p) ||
            !take(text, len, p, ".equ") || !take(text, len, p, ".L__gpr_num_x\\num,") || !take(text, len, p, "\\num") || !eol(text, len, p) ||
            !take(text, len, p, ".equ") || !take(text, len, p, ".L__gpr_num_w\\num,") || !take(text, len, p, "\\num") || !eol(text, len, p) ||
            !take(text, len, p, ".endr") || !eol(text, len, p) ||
            !take(text, len, p, ".equ") || !take(text, len, p, ".L__gpr_num_xzr,") || !take(text, len, p, "31") || !eol(text, len, p) ||
            !take(text, len, p, ".equ") || !take(text, len, p, ".L__gpr_num_wzr,") || !take(text, len, p, "31") || !eol(text, len, p))
            return false;
        if (!take(text, len, p, ".irp") || !take(text, len, p, "n")) return false;
        for (unsigned k = 0; k <= 30; ++k) {
            if (!take(text, len, p, ",")) return false;
            hsp(text, len, p);
            unsigned v = 0;
            if (p >= len || text[p] < '0' || text[p] > '9') return false;
            while (p < len && text[p] >= '0' && text[p] <= '9') v = v * 10u + (unsigned)(text[p++] - '0');
            if (v != k) return false;
        }
        if (!eol(text, len, p) ||
            !take(text, len, p, "wx\\n") || !take(text, len, p, ".req") || !take(text, len, p, "w\\n") || !eol(text, len, p) ||
            !take(text, len, p, ".endr") || !eol(text, len, p)) return false;

        // Skip verified `.if ... .error "PCPU GPRS overlap: ..." .endif`
        if (!take(text, len, p, ".if")) return false;
        while (p < len && text[p] != '\n') ++p;
        if (!eol(text, len, p) || !take(text, len, p, ".error") || !take(text, len, p, "\"PCPU GPRS overlap:")) return false;
        while (p < len && text[p] != '\n') ++p;
        if (!eol(text, len, p) || !take(text, len, p, ".endif") || !eol(text, len, p)) return false;

        // mov w%[off], #(((.L__gpr_num_%[pcp]) << 0) | ((.L__gpr_num_%[off]) << 5) | ((.L__gpr_num_<addr>) << 10))
        // strh w%[off], %[gprs]
        if (!mnem(text, len, p, "mov") || !take(text, len, p, "w%[off]") || !take(text, len, p, ",") ||
            !take(text, len, p, "#(((.L__gpr_num_%[pcp])") || !take(text, len, p, "<<") || !take(text, len, p, "0)") ||
            !take(text, len, p, "|") || !take(text, len, p, "((.L__gpr_num_%[off])") || !take(text, len, p, "<<") ||
            !take(text, len, p, "5)") || !take(text, len, p, "|") ||
            !take(text, len, p, offset_only ? "((.L__gpr_num_xzr)" : "((.L__gpr_num_%[addr])") ||
            !take(text, len, p, "<<") || !take(text, len, p, "10))") || !eol(text, len, p) ||
            !mnem(text, len, p, "strh") || !take(text, len, p, "w%[off]") || !take(text, len, p, ",") ||
            !take(text, len, p, "%[gprs]") || !eol(text, len, p)) return false;

        // __KERN_ASM_CPU_OFFSET("%[off]")
        A64AltBlock vhe = a64_split_alternative(text, len, p);
        if (!vhe.ok || !a64_eval_u32_expr(vhe.cap_s, vhe.cap_n, cap_vhe) || cap_vhe >= 32768u) return false;
        if (!dev_streq_cstr(vhe.old_s, vhe.old_n, "mrs %[off], tpidr_el1") ||
            !dev_streq_cstr(vhe.new_s, vhe.new_n, "mrs %[off], tpidr_el2")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;

        if (offset_only) {
            bool is_store = false;
            if (take(text, len, p, "ldr")) is_store = false;
            else if (take(text, len, p, "str")) is_store = true;
            else return false;
            width = 0;
            if (p < len && text[p] == 'b') { width = 1; ++p; }
            else if (p < len && text[p] == 'h') { width = 2; ++p; }
            if (p == len || (text[p] != ' ' && text[p] != '\t')) return false;
            if (width) {
                if (!opnd(text, len, p, "val", width)) return false;
            } else {
                unsigned st = p;
                width = 4;
                if (!opnd(text, len, p, "val", 4)) {
                    p = st;
                    width = 8;
                    if (!opnd(text, len, p, "val", 8)) return false;
                }
            }
            if (!take(text, len, p, ",") || !take(text, len, p, "[") || !take(text, len, p, "%[pcp]") ||
                !take(text, len, p, ",") || !take(text, len, p, "%[off]") || !take(text, len, p, "]") ||
                !eol(text, len, p) || !mnem(text, len, p, "strh") || !take(text, len, p, "wzr") ||
                !take(text, len, p, ",") || !take(text, len, p, "%[gprs]")) return false;
            while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
            if (p != len) return false;
            if (!is_store) {
                if (outputs != 3 || inputs != 1 ||
                    !has_name(0, "gprs") || !constraint(0, "=Qo") ||
                    !has_name(1, "off")  || !constraint(1, "=&r") ||
                    !has_name(2, "val")  || !constraint(2, "=&r") ||
                    !has_name(3, "pcp")  || !constraint(3, "r")) return false;
                kind = Read;
                return true;
            } else {
                if (outputs != 2 || inputs != 2 ||
                    !has_name(0, "gprs") || !constraint(0, "=Qo") ||
                    !has_name(1, "off")  || !constraint(1, "=&r") ||
                    !has_name(2, "pcp")  || !constraint(2, "r") ||
                    !has_name(3, "val")  || !constraint(3, "r")) return false;
                kind = Write;
                return true;
            }
        }

        // Addr mode: add %[addr], %[pcp], %[off]
        if (!mnem(text, len, p, "add") || !take(text, len, p, "%[addr]") || !take(text, len, p, ",") ||
            !take(text, len, p, "%[pcp]") || !take(text, len, p, ",") || !take(text, len, p, "%[off]") ||
            !eol(text, len, p)) return false;

        A64AltBlock blk = a64_split_alternative(text, len, p);
        if (!blk.ok || !a64_eval_u32_expr(blk.cap_s, blk.cap_n, cap_lse) || cap_lse >= 32768u) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        if (!mnem(text, len, p, "strh") || !take(text, len, p, "wzr") || !take(text, len, p, ",") ||
            !take(text, len, p, "%[gprs]")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        if (p != len) return false;

        if (outputs != 5 || !has_name(0, "gprs") || !constraint(0, "=Qo") ||
            !has_name(1, "addr") || !constraint(1, "=&r") ||
            !has_name(2, "off")  || !constraint(2, "=&r") ||
            !has_name(5, "pcp")  || !constraint(5, "r")) return false;

        // Branch 1: Cmpxchg (inputs == 3: pcp, old, new; outputs 3=tmp, 4=oldval)
        if (inputs == 3 && has_name(3, "tmp") && constraint(3, "=&r") &&
            has_name(4, "oldval") && constraint(4, "=&r") &&
            has_name(6, "old") && constraint(6, "r") &&
            has_name(7, "new") && constraint(7, "r")) {
            unsigned op = 0, np = 0;
            if (!mnem(blk.old_s, blk.old_n, op, "prfm") || !take(blk.old_s, blk.old_n, op, "pstl1strm") ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "[%[addr]]") ||
                !eol(blk.old_s, blk.old_n, op) || !take(blk.old_s, blk.old_n, op, "1:") ||
                !take(blk.old_s, blk.old_n, op, "ldxr")) return false;
            width = 0;
            if (op < blk.old_n && blk.old_s[op] == 'b') { width = 1; ++op; }
            else if (op < blk.old_n && blk.old_s[op] == 'h') { width = 2; ++op; }
            if (op >= blk.old_n || (blk.old_s[op] != ' ' && blk.old_s[op] != '\t')) return false;
            if (width) { if (!opnd(blk.old_s, blk.old_n, op, "oldval", width)) return false; }
            else {
                unsigned st = op; width = 4;
                if (!opnd(blk.old_s, blk.old_n, op, "oldval", 4)) {
                    op = st; width = 8;
                    if (!opnd(blk.old_s, blk.old_n, op, "oldval", 8)) return false;
                }
            }
            if (!take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "[%[addr]]") ||
                !eol(blk.old_s, blk.old_n, op) ||
                !mnem(blk.old_s, blk.old_n, op, "eor") || !opnd(blk.old_s, blk.old_n, op, "tmp", width) ||
                !take(blk.old_s, blk.old_n, op, ",") || !opnd(blk.old_s, blk.old_n, op, "oldval", width) ||
                !take(blk.old_s, blk.old_n, op, ",") || !opnd(blk.old_s, blk.old_n, op, "old", width) ||
                !eol(blk.old_s, blk.old_n, op) ||
                !mnem(blk.old_s, blk.old_n, op, "cbnz") || !opnd(blk.old_s, blk.old_n, op, "tmp", width) ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "2f") ||
                !eol(blk.old_s, blk.old_n, op) || !take(blk.old_s, blk.old_n, op, "stxr")) return false;
            if (width <= 2 && (op >= blk.old_n || blk.old_s[op++] != (width == 1 ? 'b' : 'h'))) return false;
            if (op >= blk.old_n || (blk.old_s[op] != ' ' && blk.old_s[op] != '\t')) return false;
            if (!opnd(blk.old_s, blk.old_n, op, "tmp", 4) || !take(blk.old_s, blk.old_n, op, ",") ||
                !opnd(blk.old_s, blk.old_n, op, "new", width) || !take(blk.old_s, blk.old_n, op, ",") ||
                !take(blk.old_s, blk.old_n, op, "[%[addr]]") || !eol(blk.old_s, blk.old_n, op) ||
                !mnem(blk.old_s, blk.old_n, op, "cbnz") || !opnd(blk.old_s, blk.old_n, op, "tmp", 4) ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "1b") ||
                !eol(blk.old_s, blk.old_n, op) || !take(blk.old_s, blk.old_n, op, "2:")) return false;
            while (op < blk.old_n && (blk.old_s[op] == ' ' || blk.old_s[op] == '\t' || blk.old_s[op] == '\n')) ++op;
            if (op != blk.old_n) return false;

            if (!take(blk.new_s, blk.new_n, np, ".arch_extension") || !take(blk.new_s, blk.new_n, np, "lse") ||
                !eol(blk.new_s, blk.new_n, np) ||
                !mnem(blk.new_s, blk.new_n, np, "mov") || !opnd(blk.new_s, blk.new_n, np, "oldval", width) ||
                !take(blk.new_s, blk.new_n, np, ",") || !opnd(blk.new_s, blk.new_n, np, "old", width) ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "cas")) return false;
            if (width <= 2 && (np >= blk.new_n || blk.new_s[np++] != (width == 1 ? 'b' : 'h'))) return false;
            if (np >= blk.new_n || (blk.new_s[np] != ' ' && blk.new_s[np] != '\t')) return false;
            if (!opnd(blk.new_s, blk.new_n, np, "oldval", width) || !take(blk.new_s, blk.new_n, np, ",") ||
                !opnd(blk.new_s, blk.new_n, np, "new", width) || !take(blk.new_s, blk.new_n, np, ",") ||
                !take(blk.new_s, blk.new_n, np, "[%[addr]]") || !eol(blk.new_s, blk.new_n, np) ||
                !take(blk.new_s, blk.new_n, np, ".rept") || !take(blk.new_s, blk.new_n, np, "4") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "nop") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, ".endr")) return false;
            while (np < blk.new_n && (blk.new_s[np] == ' ' || blk.new_s[np] == '\t' || blk.new_s[np] == '\n')) ++np;
            if (np != blk.new_n) return false;

            unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
            unsigned field = size << 30;
            unsigned wide = width == 8 ? 0x80000000u : 0u;
            n_words = 6;
            orig_words[0] = 0xf9800171u;             // prfm pstl1strm, [x11]
            orig_words[1] = field | 0x085f7d6eu;     // ldxr[b|h] w14/x14, [x11]
            orig_words[2] = wide  | 0x4a0801ccu;     // eor w12/x12, w14/x14, w8/x8
            orig_words[3] = wide  | 0x3500006cu;     // cbnz w12/x12, 2f (+12)
            orig_words[4] = field | 0x080c7d6du;     // stxr[b|h] w12, w13/x13, [x11]
            orig_words[5] = 0x35ffff8cu;             // cbnz w12, 1b (-16)
            alt_words[0]  = wide  | 0x2a0803eeu;     // mov w14/x14, w8/x8
            alt_words[1]  = field | 0x08ae7d6du;     // cas[b|h] w14/x14, w13/x13, [x11]
            alt_words[2]  = 0xd503201fu;
            alt_words[3]  = 0xd503201fu;
            alt_words[4]  = 0xd503201fu;
            alt_words[5]  = 0xd503201fu;
            kind = Cmpxchg;
            return true;
        }

        // Branch 2: Op / AddRet / Xchg (inputs == 2: pcp, val; outputs 3=loop, 4=tmp|ret)
        if (inputs != 2 || !has_name(3, "loop") || !constraint(3, "=&r") ||
            !constraint(4, "=&r") || !has_name(6, "val") || !constraint(6, "r")) return false;
        bool is_ret = has_name(4, "ret");
        if (!is_ret && !has_name(4, "tmp")) return false;
        const char* dst_nm = is_ret ? "ret" : "tmp";

        unsigned op = 0, np = 0;
        if (is_ret && mnem(blk.old_s, blk.old_n, op, "prfm")) {
            // Xchg
            if (!take(blk.old_s, blk.old_n, op, "pstl1strm") || !take(blk.old_s, blk.old_n, op, ",") ||
                !take(blk.old_s, blk.old_n, op, "[%[addr]]") || !eol(blk.old_s, blk.old_n, op) ||
                !take(blk.old_s, blk.old_n, op, "1:") || !take(blk.old_s, blk.old_n, op, "ldxr")) return false;
            width = 0;
            if (op < blk.old_n && blk.old_s[op] == 'b') { width = 1; ++op; }
            else if (op < blk.old_n && blk.old_s[op] == 'h') { width = 2; ++op; }
            if (op >= blk.old_n || (blk.old_s[op] != ' ' && blk.old_s[op] != '\t')) return false;
            if (width) { if (!opnd(blk.old_s, blk.old_n, op, "ret", width)) return false; }
            else {
                unsigned st = op; width = 4;
                if (!opnd(blk.old_s, blk.old_n, op, "ret", 4)) {
                    op = st; width = 8;
                    if (!opnd(blk.old_s, blk.old_n, op, "ret", 8)) return false;
                }
            }
            if (!take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "[%[addr]]") ||
                !eol(blk.old_s, blk.old_n, op) || !take(blk.old_s, blk.old_n, op, "stxr")) return false;
            if (width <= 2 && (op >= blk.old_n || blk.old_s[op++] != (width == 1 ? 'b' : 'h'))) return false;
            if (op >= blk.old_n || (blk.old_s[op] != ' ' && blk.old_s[op] != '\t')) return false;
            if (!opnd(blk.old_s, blk.old_n, op, "loop", 4) || !take(blk.old_s, blk.old_n, op, ",") ||
                !opnd(blk.old_s, blk.old_n, op, "val", width) || !take(blk.old_s, blk.old_n, op, ",") ||
                !take(blk.old_s, blk.old_n, op, "[%[addr]]") || !eol(blk.old_s, blk.old_n, op) ||
                !mnem(blk.old_s, blk.old_n, op, "cbnz") || !opnd(blk.old_s, blk.old_n, op, "loop", 4) ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "1b")) return false;
            while (op < blk.old_n && (blk.old_s[op] == ' ' || blk.old_s[op] == '\t' || blk.old_s[op] == '\n')) ++op;
            if (op != blk.old_n) return false;

            if (!take(blk.new_s, blk.new_n, np, ".arch_extension") || !take(blk.new_s, blk.new_n, np, "lse") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "swp")) return false;
            if (width <= 2 && (np >= blk.new_n || blk.new_s[np++] != (width == 1 ? 'b' : 'h'))) return false;
            if (np >= blk.new_n || (blk.new_s[np] != ' ' && blk.new_s[np] != '\t')) return false;
            if (!opnd(blk.new_s, blk.new_n, np, "val", width) || !take(blk.new_s, blk.new_n, np, ",") ||
                !opnd(blk.new_s, blk.new_n, np, "ret", width) || !take(blk.new_s, blk.new_n, np, ",") ||
                !take(blk.new_s, blk.new_n, np, "[%[addr]]") || !eol(blk.new_s, blk.new_n, np) ||
                !take(blk.new_s, blk.new_n, np, ".rept") || !take(blk.new_s, blk.new_n, np, "3") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "nop") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, ".endr")) return false;
            while (np < blk.new_n && (blk.new_s[np] == ' ' || blk.new_s[np] == '\t' || blk.new_s[np] == '\n')) ++np;
            if (np != blk.new_n) return false;

            unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
            unsigned field = size << 30;
            n_words = 4;
            orig_words[0] = 0xf9800171u;             // prfm pstl1strm, [x11]
            orig_words[1] = field | 0x085f7d6du;     // ldxr[b|h] w13/x13, [x11]
            orig_words[2] = field | 0x080c7d68u;     // stxr[b|h] w12, w8/x8, [x11]
            orig_words[3] = 0x35ffffccu;             // cbnz w12, 1b (-8)
            alt_words[0]  = field | 0x3828816du;     // swp[b|h] w8/x8, w13/x13, [x11]
            alt_words[1]  = 0xd503201fu;
            alt_words[2]  = 0xd503201fu;
            alt_words[3]  = 0xd503201fu;
            kind = Xchg;
            return true;
        }

        // Op (add/bic/orr) or AddRet
        op = 0;
        if (!take(blk.old_s, blk.old_n, op, "1:") || !take(blk.old_s, blk.old_n, op, "ldxr")) return false;
        width = 0;
        if (op < blk.old_n && blk.old_s[op] == 'b') { width = 1; ++op; }
        else if (op < blk.old_n && blk.old_s[op] == 'h') { width = 2; ++op; }
        if (op >= blk.old_n || (blk.old_s[op] != ' ' && blk.old_s[op] != '\t')) return false;
        if (width) { if (!opnd(blk.old_s, blk.old_n, op, dst_nm, width)) return false; }
        else {
            unsigned st = op; width = 4;
            if (!opnd(blk.old_s, blk.old_n, op, dst_nm, 4)) {
                op = st; width = 8;
                if (!opnd(blk.old_s, blk.old_n, op, dst_nm, 8)) return false;
            }
        }
        if (!take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "[%[addr]]") ||
            !eol(blk.old_s, blk.old_n, op)) return false;
        unsigned sub = mnem(blk.old_s, blk.old_n, op, "add") ? 0 :
                       mnem(blk.old_s, blk.old_n, op, "bic") ? 1 :
                       mnem(blk.old_s, blk.old_n, op, "orr") ? 2 : 3;
        if (sub == 3 || (is_ret && sub != 0)) return false;
        if (!opnd(blk.old_s, blk.old_n, op, dst_nm, width) || !take(blk.old_s, blk.old_n, op, ",") ||
            !opnd(blk.old_s, blk.old_n, op, dst_nm, width) || !take(blk.old_s, blk.old_n, op, ",") ||
            !opnd(blk.old_s, blk.old_n, op, "val", width) || !eol(blk.old_s, blk.old_n, op) ||
            !take(blk.old_s, blk.old_n, op, "stxr")) return false;
        if (width <= 2 && (op >= blk.old_n || blk.old_s[op++] != (width == 1 ? 'b' : 'h'))) return false;
        if (op >= blk.old_n || (blk.old_s[op] != ' ' && blk.old_s[op] != '\t')) return false;
        if (!opnd(blk.old_s, blk.old_n, op, "loop", 4) || !take(blk.old_s, blk.old_n, op, ",") ||
            !opnd(blk.old_s, blk.old_n, op, dst_nm, width) || !take(blk.old_s, blk.old_n, op, ",") ||
            !take(blk.old_s, blk.old_n, op, "[%[addr]]") || !eol(blk.old_s, blk.old_n, op) ||
            !mnem(blk.old_s, blk.old_n, op, "cbnz") || !opnd(blk.old_s, blk.old_n, op, "loop", 4) ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "1b")) return false;
        while (op < blk.old_n && (blk.old_s[op] == ' ' || blk.old_s[op] == '\t' || blk.old_s[op] == '\n')) ++op;
        if (op != blk.old_n) return false;

        if (!take(blk.new_s, blk.new_n, np, ".arch_extension") || !take(blk.new_s, blk.new_n, np, "lse") ||
            !eol(blk.new_s, blk.new_n, np)) return false;
        const char* lse_mn = sub == 0 ? "ldadd" : sub == 1 ? "ldclr" : "ldset";
        if (!take(blk.new_s, blk.new_n, np, lse_mn)) return false;
        if (width <= 2 && (np >= blk.new_n || blk.new_s[np++] != (width == 1 ? 'b' : 'h'))) return false;
        if (np >= blk.new_n || (blk.new_s[np] != ' ' && blk.new_s[np] != '\t')) return false;
        if (!opnd(blk.new_s, blk.new_n, np, "val", width) || !take(blk.new_s, blk.new_n, np, ",") ||
            !opnd(blk.new_s, blk.new_n, np, dst_nm, width) || !take(blk.new_s, blk.new_n, np, ",") ||
            !take(blk.new_s, blk.new_n, np, "[%[addr]]") || !eol(blk.new_s, blk.new_n, np)) return false;
        if (is_ret) {
            if (!mnem(blk.new_s, blk.new_n, np, "add") || !opnd(blk.new_s, blk.new_n, np, "ret", width) ||
                !take(blk.new_s, blk.new_n, np, ",") || !opnd(blk.new_s, blk.new_n, np, "ret", width) ||
                !take(blk.new_s, blk.new_n, np, ",") || !opnd(blk.new_s, blk.new_n, np, "val", width) ||
                !eol(blk.new_s, blk.new_n, np) ||
                !take(blk.new_s, blk.new_n, np, ".rept") || !take(blk.new_s, blk.new_n, np, "2")) return false;
        } else {
            if (!take(blk.new_s, blk.new_n, np, ".rept") || !take(blk.new_s, blk.new_n, np, "3")) return false;
        }
        if (!eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "nop") ||
            !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, ".endr")) return false;
        while (np < blk.new_n && (blk.new_s[np] == ' ' || blk.new_s[np] == '\t' || blk.new_s[np] == '\n')) ++np;
        if (np != blk.new_n) return false;

        unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
        unsigned field = size << 30;
        unsigned wide = width == 8 ? 0x80000000u : 0u;
        uint32_t alu_w = (sub == 0 ? 0x0b0801adu : sub == 1 ? 0x0a2801adu : 0x2a0801adu) | wide;
        unsigned lse_kind = sub == 0 ? 0u : sub == 1 ? 1u : 3u;
        n_words = 4;
        orig_words[0] = field | 0x085f7d6du;     // ldxr[b|h] w13/x13, [x11]
        orig_words[1] = alu_w;                   // add/bic/orr w13/x13, w13/x13, w8/x8
        orig_words[2] = field | 0x080c7d6du;     // stxr[b|h] w12, w13/x13, [x11]
        orig_words[3] = 0x35ffffacu;             // cbnz w12, 1b (-12)
        alt_words[0]  = field | 0x3828016du | (lse_kind << 12);
        alt_words[1]  = is_ret ? alu_w : 0xd503201fu;
        alt_words[2]  = 0xd503201fu;
        alt_words[3]  = 0xd503201fu;
        kind = is_ret ? AddRet : Op;
        return true;
    }
};

// Linux arm64 __cmpwait_case_{8,16,32,64} (arch/arm64/include/asm/cmpxchg.h):
//   sevl; wfe; ldxr[b|h] %[w][tmp], %[v]; eor ...; cbnz ..., 1f; wfe; 1:
struct A64CmpwaitAsm {
    unsigned width;
    A64ExclusiveAsm::Operand args[3];

    __device__ __noinline__ bool parse(const char* text, unsigned len) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j == len || text[j++] != *s++) return false;
            p = j;
            return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };
        auto mnem = [&](const char* s) {
            unsigned st = p;
            if (take(s) && p < len && (text[p] == ' ' || text[p] == '\t')) return true;
            p = st; return false;
        };
        auto opnd = [&](unsigned idx, unsigned bytes) {
            if (!take("%") || p == len) return false;
            if (bytes && bytes <= 4) { if (text[p++] != 'w') return false; }
            else if (bytes == 8 && text[p] == 'x') ++p;
            if (p >= len) return false;
            if (text[p] != '[') return text[p++] == char('0' + idx);
            unsigned st = ++p;
            while (p < len && text[p] != ']') ++p;
            const auto& a = args[idx];
            if (p >= len || !a.len || !dev_streq(text + st, p - st, a.name, a.len)) return false;
            ++p;
            return true;
        };
        if (!dev_streq_cstr(args[0].constraint, args[0].size, "=&r") ||
            !dev_streq_cstr(args[1].constraint, args[1].size, "+Q") ||
            !dev_streq_cstr(args[2].constraint, args[2].size, "r")) return false;
        if (!take("sevl") || !eol() || !take("wfe") || !eol() || !take("ldxr")) return false;
        width = 0;
        if (p < len && text[p] == 'b') { width = 1; ++p; }
        else if (p < len && text[p] == 'h') { width = 2; ++p; }
        if (p >= len || (text[p] != ' ' && text[p] != '\t')) return false;
        if (width) { if (!opnd(0, width)) return false; }
        else {
            unsigned st = p; width = 4;
            if (!opnd(0, 4)) {
                p = st; width = 8;
                if (!opnd(0, 8)) return false;
            }
        }
        if (!take(",") || !opnd(1, 0) || !eol() ||
            !mnem("eor") || !opnd(0, width) || !take(",") || !opnd(0, width) ||
            !take(",") || !opnd(2, width) || !eol() ||
            !mnem("cbnz") || !opnd(0, width) || !take(",") || !take("1f") || !eol() ||
            !take("wfe") || !eol() || !take("1:")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        return p == len;
    }

    template<class Recorder>
    __device__ void assemble(Recorder& a) const {
        unsigned size = width == 8 ? 3u : width == 4 ? 2u : width == 2 ? 1u : 0u;
        unsigned field = size << 30;
        unsigned wide = width == 8 ? 0x80000000u : 0u;
        a.a64_system(0xd50320bfu);             // sevl
        a.a64_system(0xd503205fu);             // wfe
        a.a64_system(field | 0x085f7c69u);     // ldxr[b|h] w9/x9, [x3]
        a.a64_system(wide  | 0x4a080129u);     // eor w9/x9, w9/x9, w8/x8
        a.a64_system(wide  | 0x35000049u);     // cbnz w9/x9, 1f (+8)
        a.a64_system(0xd503205fu);             // wfe
    }
};

// Linux arm64 __ll_sc_atomic64_dec_if_positive (arch/arm64/include/asm/atomic_ll_sc.h):
//   prfm pstl1strm, %2; 1: ldxr %0, %2; subs %0, %0, #1; b.lt 2f;
//   stlxr %w1, %0, %2; cbnz %w1, 1b; dmb ish; 2:
struct A64DecIfPos64Asm {
    A64ExclusiveAsm::Operand args[3];

    __device__ __noinline__ bool parse(const char* text, unsigned len) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j == len || text[j++] != *s++) return false;
            p = j;
            return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };
        auto mnem = [&](const char* s) {
            unsigned st = p;
            if (take(s) && p < len && (text[p] == ' ' || text[p] == '\t')) return true;
            p = st; return false;
        };
        if (!dev_streq_cstr(args[0].constraint, args[0].size, "=&r") ||
            !dev_streq_cstr(args[1].constraint, args[1].size, "=&r") ||
            !dev_streq_cstr(args[2].constraint, args[2].size, "+Q")) return false;
        if (take("//")) {
            while (p < len && text[p] != '\n') { if (text[p] == '%') return false; ++p; }
            if (!eol()) return false;
        }
        if (!mnem("prfm") || !take("pstl1strm") || !take(",") || !take("%2") || !eol() ||
            !take("1:") || !mnem("ldxr") || (!take("%x0") && !take("%0")) || !take(",") || !take("%2") || !eol() ||
            !mnem("subs") || (!take("%x0") && !take("%0")) || !take(",") || (!take("%x0") && !take("%0")) ||
            !take(",") || !take("#1") || !eol() ||
            !mnem("b.lt") || !take("2f") || !eol() ||
            !mnem("stlxr") || !take("%w1") || !take(",") || (!take("%x0") && !take("%0")) ||
            !take(",") || !take("%2") || !eol() ||
            !mnem("cbnz") || !take("%w1") || !take(",") || !take("1b") || !eol() ||
            !mnem("dmb") || !take("ish") || !eol() ||
            !take("2:")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        return p == len;
    }

    // x3 = &v->counter; returns x8 = result, w9 = tmp.
    template<class Recorder>
    __device__ void assemble(Recorder& a) const {
        a.a64_system(0xf9800071u); // prfm pstl1strm, [x3]
        a.a64_system(0xc85f7c68u); // 1: ldxr x8, [x3]
        a.a64_system(0xf1000508u); // subs x8, x8, #1
        a.a64_system(0x5400008bu); // b.lt 2f (+16)
        a.a64_system(0xc809fc68u); // stlxr w9, x8, [x3]
        a.a64_system(0x35ffff89u); // cbnz w9, 1b (-16)
        a.a64_system(0xd5033bbfu); // dmb ish
    }
};

// Linux arm64 __ll_sc__cmpxchg128[_mb] (arch/arm64/include/asm/atomic_ll_sc.h):
//   prfm pstl1strm, %[v]; 1: ldxp %[rl], %[rh], %[v]; cmp %[rl], %[ol];
//   ccmp %[rh], %[oh], 0, eq; b.ne 2f; st[l]xp %w[tmp], %[nl], %[nh], %[v];
//   cbnz %w[tmp], 1b; [dmb ish]; 2:
struct A64Cmpxchg128Asm {
    A64ExclusiveAsm::Operand args[8];
    bool release, fence;

    __device__ __noinline__ bool parse(const char* text, unsigned len, bool has_mem) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j == len || text[j++] != *s++) return false;
            p = j;
            return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };
        auto mnem = [&](const char* s) {
            unsigned st = p;
            if (take(s) && p < len && (text[p] == ' ' || text[p] == '\t')) return true;
            p = st; return false;
        };
        auto opnd = [&](unsigned idx, bool is_w) {
            if (!take("%") || p == len) return false;
            if (is_w) { if (text[p++] != 'w') return false; }
            else if (text[p] == 'x') ++p;
            if (p >= len || text[p] != '[') return false;
            unsigned st = ++p;
            while (p < len && text[p] != ']') ++p;
            const auto& a = args[idx];
            if (p >= len || !a.len || !dev_streq(text + st, p - st, a.name, a.len)) return false;
            ++p;
            return true;
        };
        if (!dev_streq_cstr(args[0].constraint, args[0].size, "+Q") ||
            !dev_streq_cstr(args[1].constraint, args[1].size, "=&r") ||
            !dev_streq_cstr(args[2].constraint, args[2].size, "=&r") ||
            !dev_streq_cstr(args[3].constraint, args[3].size, "=&r") ||
            !dev_streq_cstr(args[4].constraint, args[4].size, "r") ||
            !dev_streq_cstr(args[5].constraint, args[5].size, "r") ||
            !dev_streq_cstr(args[6].constraint, args[6].size, "r") ||
            !dev_streq_cstr(args[7].constraint, args[7].size, "r")) return false;
        if (take("//")) {
            while (p < len && text[p] != '\n') { if (text[p] == '%') return false; ++p; }
            if (!eol()) return false;
        }
        if (!mnem("prfm") || !take("pstl1strm") || !take(",") || !opnd(0, false) || !eol() ||
            !take("1:") || !mnem("ldxp") || !opnd(1, false) || !take(",") || !opnd(2, false) ||
            !take(",") || !opnd(0, false) || !eol() ||
            !mnem("cmp") || !opnd(1, false) || !take(",") || !opnd(4, false) || !eol() ||
            !mnem("ccmp") || !opnd(2, false) || !take(",") || !opnd(5, false) ||
            !take(",") || !(take("#0") || take("0")) || !take(",") || !take("eq") || !eol() ||
            !mnem("b.ne") || !take("2f") || !eol()) return false;
        release = mnem("stlxp");
        if (!release && !mnem("stxp")) return false;
        if (!opnd(3, true) || !take(",") || !opnd(6, false) || !take(",") || !opnd(7, false) ||
            !take(",") || !opnd(0, false) || !eol() ||
            !mnem("cbnz") || !opnd(3, true) || !take(",") || !take("1b") || !eol()) return false;
        while (eol()) {}
        fence = mnem("dmb");
        if (fence) {
            if (!take("ish") || !eol()) return false;
            while (eol()) {}
        }
        if (!take("2:")) return false;
        while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
        if (p != len) return false;
        return has_mem || (!release && !fence);
    }

    // Inputs: x3 = &v, x11 = ol, x12 = oh, x13 = nl, x14 = nh.
    // Outputs: x8 = rl, x9 = rh, w10 = tmp.
    template<class Recorder>
    __device__ void assemble(Recorder& a) const {
        a.a64_system(0xf9800071u);                      // prfm pstl1strm, [x3]
        a.a64_system(0xc87f2468u);                      // 1: ldxp x8, x9, [x3]
        a.a64_system(0xeb0b011fu);                      // cmp x8, x11
        a.a64_system(0xfa4c0120u);                      // ccmp x9, x12, #0, eq
        a.a64_system(fence ? 0x54000081u : 0x54000061u);// b.ne 2f
        a.a64_system(release ? 0xc82ab86du : 0xc82a386du); // st[l]xp w10, x13, x14, [x3]
        a.a64_system(0x35ffff6au);                      // cbnz w10, 1b (-20)
        if (fence) a.a64_system(0xd5033bbfu);           // dmb ish
    }
};

// Linux arm64 KVM nVHE hyp_spin_lock / hyp_spin_unlock (arch/arm64/kvm/hyp/include/nvhe/spinlock.h).
struct A64HypSpinAsm {
    enum Kind { Invalid, Lock, Unlock } kind;
    uint32_t cap;
    uint32_t orig_words[5];
    uint32_t alt_words[5];
    unsigned n_words;

    __device__ __noinline__ bool parse(const char* text, unsigned len) {
        unsigned pos = 0;
        A64AltBlock blk = a64_split_alternative(text, len, pos);
        if (!blk.ok || !a64_eval_u32_expr(blk.cap_s, blk.cap_n, cap) || cap >= 32768u) return false;

        auto hsp = [](const char* s, unsigned n, unsigned& p) {
            while (p < n && (s[p] == ' ' || s[p] == '\t')) ++p;
        };
        auto take = [&](const char* s, unsigned n, unsigned& p, const char* w) {
            hsp(s, n, p);
            unsigned j = p;
            while (*w) if (j == n || s[j++] != *w++) return false;
            p = j;
            return true;
        };
        auto eol = [&](const char* s, unsigned n, unsigned& p) {
            hsp(s, n, p);
            if (p < n && s[p] == '\n') { ++p; return true; }
            return false;
        };
        auto mnem = [&](const char* s, unsigned n, unsigned& p, const char* w) {
            unsigned st = p;
            if (take(s, n, p, w) && p < n && (s[p] == ' ' || s[p] == '\t')) return true;
            p = st; return false;
        };
        auto skip_ws_nl = [](const char* s, unsigned n, unsigned& p) {
            while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n')) ++p;
        };

        // Case 1: hyp_spin_unlock (nothing after ALTERNATIVE block).
        unsigned tail = pos;
        skip_ws_nl(text, len, tail);
        if (tail == len) {
            unsigned op = 0, np = 0;
            if (!mnem(blk.old_s, blk.old_n, op, "ldrh") || !take(blk.old_s, blk.old_n, op, "%w1") ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%0") ||
                !eol(blk.old_s, blk.old_n, op) ||
                !mnem(blk.old_s, blk.old_n, op, "add") || !take(blk.old_s, blk.old_n, op, "%w1") ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%w1") ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "#1") ||
                !eol(blk.old_s, blk.old_n, op) ||
                !mnem(blk.old_s, blk.old_n, op, "stlrh") || !take(blk.old_s, blk.old_n, op, "%w1") ||
                !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%0")) return false;
            skip_ws_nl(blk.old_s, blk.old_n, op);
            if (op != blk.old_n) return false;

            if (!take(blk.new_s, blk.new_n, np, ".arch_extension") || !take(blk.new_s, blk.new_n, np, "lse") ||
                !eol(blk.new_s, blk.new_n, np) ||
                !mnem(blk.new_s, blk.new_n, np, "mov") || !take(blk.new_s, blk.new_n, np, "%w1") ||
                !take(blk.new_s, blk.new_n, np, ",") || !take(blk.new_s, blk.new_n, np, "#1") ||
                !eol(blk.new_s, blk.new_n, np) ||
                !mnem(blk.new_s, blk.new_n, np, "staddlh") || !take(blk.new_s, blk.new_n, np, "%w1") ||
                !take(blk.new_s, blk.new_n, np, ",") || !take(blk.new_s, blk.new_n, np, "%0") ||
                !eol(blk.new_s, blk.new_n, np) ||
                !take(blk.new_s, blk.new_n, np, ".rept") || !take(blk.new_s, blk.new_n, np, "1") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "nop") ||
                !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, ".endr")) return false;
            skip_ws_nl(blk.new_s, blk.new_n, np);
            if (np != blk.new_n) return false;

            kind = Unlock;
            n_words = 3;
            orig_words[0] = 0x79400069u; // ldrh w9, [x3]
            orig_words[1] = 0x11000529u; // add w9, w9, #1
            orig_words[2] = 0x489ffc69u; // stlrh w9, [x3]
            alt_words[0]  = 0x52800029u; // mov w9, #1
            alt_words[1]  = 0x7869007fu; // staddlh w9, [x3]
            alt_words[2]  = 0xd503201fu; // nop
            return true;
        }

        // Case 2: hyp_spin_lock (ALTERNATIVE ticket increment + spin-wait loop).
        unsigned op = 0, np = 0, tp = tail;
        if (!mnem(blk.old_s, blk.old_n, op, "prfm") || !take(blk.old_s, blk.old_n, op, "pstl1strm") ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%3") ||
            !eol(blk.old_s, blk.old_n, op) ||
            !take(blk.old_s, blk.old_n, op, "1:") || !mnem(blk.old_s, blk.old_n, op, "ldaxr") ||
            !take(blk.old_s, blk.old_n, op, "%w0") || !take(blk.old_s, blk.old_n, op, ",") ||
            !take(blk.old_s, blk.old_n, op, "%3") || !eol(blk.old_s, blk.old_n, op) ||
            !mnem(blk.old_s, blk.old_n, op, "add") || !take(blk.old_s, blk.old_n, op, "%w1") ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%w0") ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "#") ||
            !take(blk.old_s, blk.old_n, op, "(") || !take(blk.old_s, blk.old_n, op, "1") ||
            !take(blk.old_s, blk.old_n, op, "<<") || !take(blk.old_s, blk.old_n, op, "16") ||
            !take(blk.old_s, blk.old_n, op, ")") || !eol(blk.old_s, blk.old_n, op) ||
            !mnem(blk.old_s, blk.old_n, op, "stxr") || !take(blk.old_s, blk.old_n, op, "%w2") ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%w1") ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "%3") ||
            !eol(blk.old_s, blk.old_n, op) ||
            !mnem(blk.old_s, blk.old_n, op, "cbnz") || !take(blk.old_s, blk.old_n, op, "%w2") ||
            !take(blk.old_s, blk.old_n, op, ",") || !take(blk.old_s, blk.old_n, op, "1b")) return false;
        skip_ws_nl(blk.old_s, blk.old_n, op);
        if (op != blk.old_n) return false;

        if (!take(blk.new_s, blk.new_n, np, ".arch_extension") || !take(blk.new_s, blk.new_n, np, "lse") ||
            !eol(blk.new_s, blk.new_n, np) ||
            !mnem(blk.new_s, blk.new_n, np, "mov") || !take(blk.new_s, blk.new_n, np, "%w2") ||
            !take(blk.new_s, blk.new_n, np, ",") || !take(blk.new_s, blk.new_n, np, "#") ||
            !take(blk.new_s, blk.new_n, np, "(") || !take(blk.new_s, blk.new_n, np, "1") ||
            !take(blk.new_s, blk.new_n, np, "<<") || !take(blk.new_s, blk.new_n, np, "16") ||
            !take(blk.new_s, blk.new_n, np, ")") || !eol(blk.new_s, blk.new_n, np) ||
            !mnem(blk.new_s, blk.new_n, np, "ldadda") || !take(blk.new_s, blk.new_n, np, "%w2") ||
            !take(blk.new_s, blk.new_n, np, ",") || !take(blk.new_s, blk.new_n, np, "%w0") ||
            !take(blk.new_s, blk.new_n, np, ",") || !take(blk.new_s, blk.new_n, np, "%3") ||
            !eol(blk.new_s, blk.new_n, np) ||
            !take(blk.new_s, blk.new_n, np, ".rept") || !take(blk.new_s, blk.new_n, np, "3") ||
            !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, "nop") ||
            !eol(blk.new_s, blk.new_n, np) || !take(blk.new_s, blk.new_n, np, ".endr")) return false;
        skip_ws_nl(blk.new_s, blk.new_n, np);
        if (np != blk.new_n) return false;

        if (!mnem(text, len, tp, "eor") || !take(text, len, tp, "%w1") || !take(text, len, tp, ",") ||
            !take(text, len, tp, "%w0") || !take(text, len, tp, ",") || !take(text, len, tp, "%w0") ||
            !take(text, len, tp, ",") || !take(text, len, tp, "ror") || !take(text, len, tp, "#16") ||
            !eol(text, len, tp) ||
            !mnem(text, len, tp, "cbz") || !take(text, len, tp, "%w1") || !take(text, len, tp, ",") ||
            !take(text, len, tp, "3f") || !eol(text, len, tp) ||
            !take(text, len, tp, "sevl") || !eol(text, len, tp) ||
            !take(text, len, tp, "2:") || !take(text, len, tp, "wfe") || !eol(text, len, tp) ||
            !mnem(text, len, tp, "ldaxrh") || !take(text, len, tp, "%w2") || !take(text, len, tp, ",") ||
            !take(text, len, tp, "%4") || !eol(text, len, tp) ||
            !mnem(text, len, tp, "eor") || !take(text, len, tp, "%w1") || !take(text, len, tp, ",") ||
            !take(text, len, tp, "%w2") || !take(text, len, tp, ",") || !take(text, len, tp, "%w0") ||
            !take(text, len, tp, ",") || !take(text, len, tp, "lsr") || !take(text, len, tp, "#16") ||
            !eol(text, len, tp) ||
            !mnem(text, len, tp, "cbnz") || !take(text, len, tp, "%w1") || !take(text, len, tp, ",") ||
            !take(text, len, tp, "2b") || !eol(text, len, tp) ||
            !take(text, len, tp, "3:")) return false;
        skip_ws_nl(text, len, tp);
        if (tp != len) return false;

        kind = Lock;
        n_words = 5;
        orig_words[0] = 0xf9800071u; // prfm pstl1strm, [x3]
        orig_words[1] = 0x885ffc68u; // 1: ldaxr w8, [x3]
        orig_words[2] = 0x11404109u; // add w9, w8, #(1 << 16)
        orig_words[3] = 0x880a7c69u; // stxr w10, w9, [x3]
        orig_words[4] = 0x35ffffaau; // cbnz w10, 1b
        alt_words[0]  = 0x52a0002au; // mov w10, #(1 << 16)
        alt_words[1]  = 0xb8aa0068u; // ldadda w10, w8, [x3]
        alt_words[2]  = 0xd503201fu; // nop
        alt_words[3]  = 0xd503201fu; // nop
        alt_words[4]  = 0xd503201fu; // nop
        return true;
    }
};

// Linux arm64 futex LL/SC and FEAT_LSUI templates (arch/arm64/include/asm/futex.h):
//   - __lsui_futex_atomic_{add,or,andnot,set} (ldtaddal/ldtsetal/ldtclral/swptal)
//   - __lsui_cmpxchg64 (casalt)
//   - __llsc_futex_atomic_{add,or,and,eor,set}
//   - __llsc_futex_cmpxchg
struct A64FutexAsm {
    enum Kind { Invalid, LsuiOp, LsuiCas64, LlscOp, LlscCmpxchg, LsuiSwapDesc, LlscSwapDesc } kind;
    uint32_t insn_word; // LSUI insn or LLSC alu insn
    uint16_t ex_type1, ex_type2;
    A64ExclusiveAsm::Operand args[8];
    unsigned outputs, inputs;

    __device__ __noinline__ bool parse(const char* text, unsigned len) {
        unsigned p = 0;
        auto hsp = [&]() { while (p < len && (text[p] == ' ' || text[p] == '\t')) ++p; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = p;
            while (*s) if (j == len || text[j++] != *s++) return false;
            p = j;
            return true;
        };
        auto eol = [&]() { hsp(); if (p < len && text[p] == '\n') { ++p; return true; } return false; };
        auto mnem = [&](const char* s) {
            unsigned st = p;
            if (take(s) && p < len && (text[p] == ' ' || text[p] == '\t')) return true;
            p = st; return false;
        };
        auto arg_c = [&](unsigned idx, const char* s) {
            return dev_streq_cstr(args[idx].constraint, args[idx].size, s);
        };
        auto arg_n = [&](unsigned idx, const char* s) {
            return args[idx].len && dev_streq_cstr(args[idx].name, args[idx].len, s);
        };
        if (take("//")) {
            while (p < len && text[p] != '\n') { if (text[p] == '%') return false; ++p; }
            if (!eol()) return false;
        }

        // Case A/B: FEAT_LSUI / LSE with uaccess extable (`.arch_extension lsui|lse\n`)
        if (take(".arch_extension")) {
            bool is_lsui = take("lsui");
            bool is_lse  = !is_lsui && take("lse");
            if ((!is_lsui && !is_lse) || !eol() || !take("1:")) return false;
            // __lsui_swap_desc (cast) / __lse_swap_desc (cas) in arch/arm64/kvm/at.c
            if (outputs == 3 && inputs == 1 &&
                arg_c(0, "+r") && arg_n(0, "old") &&
                arg_c(1, "+Q") && arg_n(1, "addr") &&
                arg_c(2, "+r") && arg_n(2, "ret") &&
                arg_c(3, "r")  && arg_n(3, "new")) {
                if (is_lsui) {
                    if (!mnem("cast")) return false;
                    insn_word = 0xc98a7c6bu; // cast x10, x11, [x3]
                } else {
                    if (!mnem("cas")) return false;
                    insn_word = 0xc8aa7c6bu; // cas x10, x11, [x3]
                }
                if (!take("%[old]") || !take(",") || !take("%[new]") || !take(",") ||
                    !take("%[addr]") || !eol() || !take("2:") || !eol() ||
                    !a64_consume_uaccess_err_extable(text, len, p, "1b", "2b", "%w[ret]", ex_type1))
                    return false;
                while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
                if (p != len) return false;
                kind = LsuiSwapDesc;
                return true;
            }
            if (!is_lsui) return false;
            if (outputs == 3 && inputs == 1 &&
                arg_c(0, "+r") && arg_n(0, "ret") &&
                arg_c(1, "+Q") && arg_n(1, "uaddr") &&
                arg_c(2, "=r") && arg_n(2, "oldval") &&
                arg_c(3, "r")  && arg_n(3, "oparg")) {
                if (mnem("ldtaddal")) insn_word = 0x19ea046bu;
                else if (mnem("ldtsetal")) insn_word = 0x19ea346bu;
                else if (mnem("ldtclral")) insn_word = 0x19ea146bu;
                else if (mnem("swptal"))   insn_word = 0x19ea846bu;
                else return false;
                if (!take("%w[oparg]") || !take(",") || !take("%w[oldval]") || !take(",") ||
                    !take("%[uaddr]") || !eol() || !take("2:") || !eol() ||
                    !a64_consume_uaccess_err_extable(text, len, p, "1b", "2b", "%w[ret]", ex_type1))
                    return false;
                while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
                if (p != len) return false;
                kind = LsuiOp;
                return true;
            }
            if (outputs == 3 && inputs == 1 &&
                arg_c(0, "+r") && arg_n(0, "ret") &&
                arg_c(1, "+Q") && arg_n(1, "uaddr") &&
                arg_c(2, "+r") && arg_n(2, "oldval") &&
                arg_c(3, "r")  && arg_n(3, "newval")) {
                if (!mnem("casalt") || !take("%[oldval]") || !take(",") || !take("%[newval]") ||
                    !take(",") || !take("%[uaddr]") || !eol() || !take("2:") || !eol() ||
                    !a64_consume_uaccess_err_extable(text, len, p, "1b", "2b", "%w[ret]", ex_type1))
                    return false;
                while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
                if (p != len) return false;
                insn_word = 0xc9cafc6bu; // casalt x10, x11, [x3]
                kind = LsuiCas64;
                return true;
            }
            return false;
        }

        // Case C: LLSC_FUTEX_ATOMIC_OP
        if (outputs == 5 && inputs == 2 &&
            arg_c(0, "=&r") && arg_n(0, "ret") &&
            arg_c(1, "=&r") && arg_n(1, "oldval") &&
            arg_c(2, "+Q")  && arg_n(2, "uaddr") &&
            arg_c(3, "=&r") && arg_n(3, "newval") &&
            arg_c(4, "+r")  && arg_n(4, "loops") &&
            arg_c(5, "r")   && arg_n(5, "oparg") &&
            (arg_c(6, "Ir") || arg_c(6, "r")) && arg_n(6, "err")) {
            if (!mnem("prfm") || !take("pstl1strm") || !take(",") || !take("%[uaddr]") || !eol() ||
                !take("1:") || !mnem("ldxr") || !take("%w[oldval]") || !take(",") ||
                !take("%[uaddr]") || !eol()) return false;
            if (mnem("mov")) {
                if (!take("%w[newval]") || !take(",") || !take("%w[oparg]") || !eol()) return false;
                insn_word = 0x2a0403e9u; // mov w9, w4
            } else {
                if (mnem("add"))      insn_word = 0x0b040149u; // add w9, w10, w4
                else if (mnem("orr")) insn_word = 0x2a040149u; // orr w9, w10, w4
                else if (mnem("and")) insn_word = 0x0a040149u; // and w9, w10, w4
                else if (mnem("eor")) insn_word = 0x4a040149u; // eor w9, w10, w4
                else return false;
                if (!take("%w[newval]") || !take(",") || !take("%w[oldval]") || !take(",") ||
                    !take("%w[oparg]") || !eol()) return false;
            }
            if (!take("2:") || !mnem("stlxr") || !take("%w[ret]") || !take(",") ||
                !take("%w[newval]") || !take(",") || !take("%[uaddr]") || !eol() ||
                !mnem("cbz") || !take("%w[ret]") || !take(",") || !take("3f") || !eol() ||
                !mnem("sub") || !take("%w[loops]") || !take(",") || !take("%w[loops]") ||
                !take(",") || !take("%w[ret]") || !eol() ||
                !mnem("cbnz") || !take("%w[loops]") || !take(",") || !take("1b") || !eol() ||
                !mnem("mov") || !take("%w[ret]") || !take(",") || !take("%w[err]") || !eol() ||
                !take("3:") || !eol() || !mnem("dmb") || !take("ish") || !eol() ||
                !a64_consume_uaccess_err_extable(text, len, p, "1b", "3b", "%w[ret]", ex_type1) ||
                !a64_consume_uaccess_err_extable(text, len, p, "2b", "3b", "%w[ret]", ex_type2))
                return false;
            while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
            if (p != len) return false;
            kind = LlscOp;
            return true;
        }

        // Case E: __llsc_swap_desc in arch/arm64/kvm/at.c
        if (outputs == 3 && inputs == 2 &&
            arg_c(0, "+r")  && arg_n(0, "ret") &&
            arg_c(1, "+Q")  && arg_n(1, "addr") &&
            arg_c(2, "=&r") && arg_n(2, "tmp") &&
            arg_c(3, "r")   && arg_n(3, "old") &&
            arg_c(4, "r")   && arg_n(4, "new")) {
            if (!mnem("prfm") || !take("pstl1strm") || !take(",") || !take("%[addr]") || !eol() ||
                !take("1:") || !mnem("ldxr") || !take("%[tmp]") || !take(",") ||
                !take("%[addr]") || !eol() ||
                !mnem("sub") || !take("%[tmp]") || !take(",") || !take("%[tmp]") ||
                !take(",") || !take("%[old]") || !eol() ||
                !mnem("cbnz") || !take("%[tmp]") || !take(",") || !take("3f") || !eol() ||
                !take("2:") || !mnem("stlxr") || !take("%w[ret]") || !take(",") ||
                !take("%[new]") || !take(",") || !take("%[addr]") || !eol() ||
                !take("3:") || !eol() ||
                !a64_consume_uaccess_err_extable(text, len, p, "1b", "3b", "%w[ret]", ex_type1) ||
                !a64_consume_uaccess_err_extable(text, len, p, "2b", "3b", "%w[ret]", ex_type2))
                return false;
            while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
            if (p != len) return false;
            kind = LlscSwapDesc;
            return true;
        }

        // Case D: __llsc_futex_cmpxchg
        if (outputs == 5 && inputs == 3 &&
            arg_c(0, "+r")  && arg_n(0, "ret") &&
            arg_c(1, "=&r") && arg_n(1, "curval") &&
            arg_c(2, "+Q")  && arg_n(2, "uaddr") &&
            arg_c(3, "=&r") && arg_n(3, "tmp") &&
            arg_c(4, "+r")  && arg_n(4, "loops") &&
            arg_c(5, "r")   && arg_n(5, "oldval") &&
            arg_c(6, "r")   && arg_n(6, "newval") &&
            (arg_c(7, "Ir") || arg_c(7, "r")) && arg_n(7, "err")) {
            if (!mnem("prfm") || !take("pstl1strm") || !take(",") || !take("%[uaddr]") || !eol() ||
                !take("1:") || !mnem("ldxr") || !take("%w[curval]") || !take(",") ||
                !take("%[uaddr]") || !eol() ||
                !mnem("eor") || !take("%w[tmp]") || !take(",") || !take("%w[curval]") ||
                !take(",") || !take("%w[oldval]") || !eol() ||
                !mnem("cbnz") || !take("%w[tmp]") || !take(",") || !take("4f") || !eol() ||
                !take("2:") || !mnem("stlxr") || !take("%w[tmp]") || !take(",") ||
                !take("%w[newval]") || !take(",") || !take("%[uaddr]") || !eol() ||
                !mnem("cbz") || !take("%w[tmp]") || !take(",") || !take("3f") || !eol() ||
                !mnem("sub") || !take("%w[loops]") || !take(",") || !take("%w[loops]") ||
                !take(",") || !take("%w[tmp]") || !eol() ||
                !mnem("cbnz") || !take("%w[loops]") || !take(",") || !take("1b") || !eol() ||
                !mnem("mov") || !take("%w[ret]") || !take(",") || !take("%w[err]") || !eol() ||
                !take("3:") || !eol() || !mnem("dmb") || !take("ish") || !eol() ||
                !take("4:") || !eol() ||
                !a64_consume_uaccess_err_extable(text, len, p, "1b", "4b", "%w[ret]", ex_type1) ||
                !a64_consume_uaccess_err_extable(text, len, p, "2b", "4b", "%w[ret]", ex_type2))
                return false;
            while (p < len && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n')) ++p;
            if (p != len) return false;
            kind = LlscCmpxchg;
            return true;
        }
        return false;
    }
};
