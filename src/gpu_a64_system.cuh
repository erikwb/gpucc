#pragma once
#include "gpu_a64_alt_parse.cuh"

// One system instruction. A C input or output uses the integer accumulator
// x8. Literal xzr and immediate writes have no C operand.
struct A64SysInsn {
    unsigned word;
    enum Operand { None, Input, Output } operand;

    __device__ static A64SysInsn transfer(unsigned code, bool write, bool zero) {
        if (zero) return {code | 31u, None};
        return {code | 8u, write ? Input : Output};
    }
};

struct A64SysReg {
    const char* text;
    unsigned n, pos;

    __device__ void spaces() {
        while (pos<n && text[pos]==' ') ++pos;
    }
    __device__ bool take(const char* s) {
        spaces();
        unsigned i=pos;
        while (*s) if (i==n || text[i++]!=*s++) return false;
        pos=i;
        return true;
    }
    __device__ unsigned number() {
        spaces();
        if (pos==n || text[pos]<'0' || text[pos]>'9') return 32;
        unsigned v=text[pos++]-'0';
        if (!v) return 0; // Don't interpret octal as decimal.
        while (pos<n && text[pos]>='0' && text[pos]<='9') {
            v=v*10+text[pos++]-'0';
            if (v>=32) return 32;
        }
        return v;
    }

    // Check the entire register-number macro, instruction base, argument
    // order and shifted fields before accepting an encoded MRS or MSR.
    __device__ __noinline__ A64SysInsn encoded() {
        if (!take(".irp num")) return {};
        for (unsigned i=0; i<=30; ++i)
            if (!take(",") || number()!=i) return {};
        if (!take("\n") || !take(".equ .L__gpr_num_x\\num, \\num\n") ||
            !take(".equ .L__gpr_num_w\\num, \\num\n") || !take(".endr\n") ||
            !take(".equ .L__gpr_num_xzr, 31\n") || !take(".equ .L__gpr_num_wzr, 31\n")) return {};
        bool write=take(".macro msr_s, sreg, rt\n");
        if (write) {
            if (!take(".inst (0xd5000000|(\\sreg)|(.L__gpr_num_\\rt))\n") ||
                !take(".endm\n") || !take("msr_s ")) return {};
        } else {
            if (!take(".macro mrs_s, rt, sreg\n") ||
                !take(".inst (0xd5200000|(\\sreg)|(.L__gpr_num_\\rt))\n") ||
                !take(".endm\n") || !take("mrs_s %0,")) return {};
        }
        if (!take("(")) return {};
        // Peel optional redundant enclosing parentheses (e.g. `read_sysreg_s((reg))`).
        unsigned extra_parens = 0;
        for (;;) {
            unsigned save = pos;
            if (!take("(")) break;
            int pd = 1;
            unsigned q = pos;
            while (q < n && pd > 0) {
                if (text[q] == '(') ++pd;
                else if (text[q] == ')') --pd;
                ++q;
            }
            if (pd != 0) { pos = save; break; }
            while (q < n && text[q] == ' ') ++q;
            if (q < n && text[q] == ')') {
                ++extra_parens;
            } else {
                pos = save;
                break;
            }
        }
        unsigned code=write ? 0xd5000000 : 0xd5200000;
        const unsigned shift[]={19,16,12,8,5}, limit[]={3,7,15,15,7};
        for (unsigned i=0; i<5; ++i) {
            if ((i && !take("|")) || !take("((")) return {};
            unsigned es = pos;
            int pd = 1;
            while (pos < n && pd > 0) {
                if (text[pos] == '(') ++pd;
                else if (text[pos] == ')') --pd;
                if (pd > 0) ++pos;
            }
            if (pd != 0) return {};
            const char* sub = text + es;
            unsigned slen = pos - es;
            ++pos; // consume closing ')' of field value
            a64_trim_span(sub, slen);
            uint32_t v = 0;
            if (!slen || !a64_eval_u32_expr(sub, slen, v) || v > limit[i] ||
                !take("<<") || number() != shift[i] || !take(")")) return {};
            code |= v << shift[i];
        }
        if (!take(")")) return {};
        for (unsigned k = 0; k < extra_parens; ++k)
            if (!take(")")) return {};
        bool zero=false;
        if (write) {
            if (!take(",")) return {};
            zero=take("xzr");
            if (!zero && !take("%x0")) return {};
        }
        if (!take("\n") || !take(write ? ".purgem msr_s" : ".purgem mrs_s") || pos!=n) return {};
        // op0 < 2 is outside the system register space. Accept the explicit
        // SMSTART/SMSTOP aliases (with xzr) and GICv5 system instructions
        // (op0 == 1, crn == 12: gic_insn / gicr_insn).
        unsigned op0 = (code >> 19) & 3u, crn = (code >> 12) & 15u;
        if (op0 < 2u) {
            bool gicv5 = (op0 == 1u && crn == 12u);
            bool sm = zero && (code == 0xd5034260u || code == 0xd5034360u || code == 0xd5034660u);
            if (!gicv5 && !sm) return {};
        }
        return A64SysInsn::transfer(code,write,zero);
    }

    // Return the 16-bit op0:op1:CRn:CRm:op2 field, checking direction
    // for names which only permit one of MRS/MSR.
    __device__ __noinline__ unsigned reg_field(bool write) {
        if (n>=2 && text[0]=='s' && text[1]>='0' && text[1]<='9') {
            pos=1;
            unsigned op0=number();
            if (op0>3 || !take("_")) return 0;
            unsigned op1=number();
            if (op1>7 || !take("_c")) return 0;
            unsigned crn=number();
            if (crn>15 || !take("_c")) return 0;
            unsigned crm=number();
            if (crm>15 || !take("_")) return 0;
            unsigned op2=number();
            if (op2>7 || pos!=n) return 0;
            // Allow ARMv8.7-A WFET/WFIT writes (s0_3_c1_c0_{0,1}) and GICv5
            // system instructions (op0 == 1, crn == 12: s1_*_c12_*).
            if (op0<2) {
                bool gicv5 = (op0==1 && crn==12);
                bool wfxt = (write && op0==0 && op1==3 && crn==1 && crm==0 && op2<=1);
                if (!gicv5 && !wfxt) return 0;
            }
            return op0<<14 | op1<<11 | crn<<7 | crm<<3 | op2;
        }
        unsigned base=take("pmevcntr") ? 0xdf40 : take("pmevtyper") ? 0xdf60 : 0;
        if (base) {
            unsigned index=number();
            return index<=30 && take("_el0") && pos==n ? base+index : 0;
        }
        pos=0;
        unsigned dbg_base=take("dbgbvr") ? 0x8004 : take("dbgbcr") ? 0x8005 :
                          take("dbgwvr") ? 0x8006 : take("dbgwcr") ? 0x8007 : 0;
        if (dbg_base) {
            unsigned index=number();
            return index<=15 && take("_el1") && pos==n ? dbg_base+(index<<3) : 0;
        }
        auto reg = [&](const char* name) { return dev_streq_cstr(text,n,name); };
        if (reg("sp_el0")) return 0xc208;
        if (reg("sp_el1")) return 0xe208;
        if (reg("sp_el2")) return 0xf208;
        if (reg("tpidr_el0")) return 0xde82;
        if (reg("tpidrro_el0")) return 0xde83;
        if (reg("tpidr_el1")) return 0xc684;
        if (reg("tpidr_el2")) return 0xe682;
        if (reg("daif")) return 0xda11;
        if (reg("nzcv")) return 0xda10;
        if (reg("fpcr")) return 0xda20;
        if (reg("fpsr")) return 0xda21;
        if (reg("sctlr_el1")) return 0xc080;
        if (reg("actlr_el1")) return 0xc081;
        if (reg("cpacr_el1")) return 0xc082;
        if (reg("tcr_el1")) return 0xc102;
        if (reg("ttbr0_el1")) return 0xc100;
        if (reg("ttbr1_el1")) return 0xc101;
        if (reg("mair_el1")) return 0xc510;
        if (reg("amair_el1")) return 0xc518;
        if (reg("contextidr_el1")) return 0xc681;
        if (reg("vbar_el1")) return 0xc600;
        if (reg("elr_el1")) return 0xc201;
        if (reg("spsr_el1")) return 0xc200;
        if (reg("esr_el1")) return 0xc290;
        if (reg("afsr0_el1")) return 0xc288;
        if (reg("afsr1_el1")) return 0xc289;
        if (reg("far_el1")) return 0xc300;
        if (reg("par_el1")) return 0xc3a0;
        if (reg("csselr_el1")) return 0xd000;
        if (reg("mdccint_el1")) return 0x8010;
        if (reg("mdscr_el1")) return 0x8012;
        if (reg("oseccr_el1")) return 0x8032;
        if (reg("osdlr_el1")) return 0x809c;
        if (reg("dbgdtr_el0")) return 0x9820;
        if (reg("dbgvcr32_el2")) return 0xa038;
        if (reg("vpidr_el2")) return 0xe000;
        if (reg("vmpidr_el2")) return 0xe005;
        if (reg("vbar_el2")) return 0xe600;
        if (reg("sctlr_el2")) return 0xe080;
        if (reg("actlr_el2")) return 0xe081;
        if (reg("hcr_el2")) return 0xe088;
        if (reg("mdcr_el2")) return 0xe089;
        if (reg("cptr_el2")) return 0xe08a;
        if (reg("hstr_el2")) return 0xe08b;
        if (reg("ttbr0_el2")) return 0xe100;
        if (reg("ttbr1_el2")) return 0xe101;
        if (reg("tcr_el2")) return 0xe102;
        if (reg("vttbr_el2")) return 0xe108;
        if (reg("vtcr_el2")) return 0xe10a;
        if (reg("dacr32_el2")) return 0xe180;
        if (reg("spsr_el2")) return 0xe200;
        if (reg("elr_el2")) return 0xe201;
        if (reg("spsr_irq")) return 0xe218;
        if (reg("spsr_abt")) return 0xe219;
        if (reg("spsr_und")) return 0xe21a;
        if (reg("spsr_fiq")) return 0xe21b;
        if (reg("ifsr32_el2")) return 0xe281;
        if (reg("afsr0_el2")) return 0xe288;
        if (reg("afsr1_el2")) return 0xe289;
        if (reg("esr_el2")) return 0xe290;
        if (reg("fpexc32_el2")) return 0xe298;
        if (reg("far_el2")) return 0xe300;
        if (reg("hpfar_el2")) return 0xe304;
        if (reg("mair_el2")) return 0xe510;
        if (reg("amair_el2")) return 0xe518;
        if (reg("contextidr_el2")) return 0xe681;
        if (reg("cntvoff_el2")) return 0xe703;
        if (reg("cntpoff_el2")) return 0xe706;
        if (reg("cnthctl_el2")) return 0xe708;
        if (reg("cnthp_tval_el2")) return 0xe710;
        if (reg("cnthp_ctl_el2")) return 0xe711;
        if (reg("cnthp_cval_el2")) return 0xe712;
        if (reg("cnthv_tval_el2")) return 0xe718;
        if (reg("cnthv_ctl_el2")) return 0xe719;
        if (reg("cnthv_cval_el2")) return 0xe71a;
        if (reg("cntkctl_el1")) return 0xc708;
        if (reg("cntfrq_el0")) return 0xdf00;
        if (reg("cntp_ctl_el0")) return 0xdf11;
        if (reg("cntp_cval_el0")) return 0xdf12;
        if (reg("cntp_tval_el0")) return 0xdf10;
        if (reg("cntv_ctl_el0")) return 0xdf19;
        if (reg("cntv_cval_el0")) return 0xdf1a;
        if (reg("cntv_tval_el0")) return 0xdf18;
        if (reg("pmcr_el0")) return 0xdce0;
        if (reg("pmselr_el0")) return 0xdce5;
        if (reg("pmccntr_el0")) return 0xdce8;
        if (reg("pmxevtyper_el0")) return 0xdce9;
        if (reg("pmxevcntr_el0")) return 0xdcea;
        if (reg("pmcntenset_el0")) return 0xdce1;
        if (reg("pmcntenclr_el0")) return 0xdce2;
        if (reg("pmintenset_el1")) return 0xc4f1;
        if (reg("pmintenclr_el1")) return 0xc4f2;
        if (reg("pmccfiltr_el0")) return 0xdf7f;
        if (reg("pmovsclr_el0")) return 0xdce3;
        if (reg("pmovsset_el0")) return 0xdcf3;
        if (reg("pmuserenr_el0")) return 0xdcf0;
        if (!write && reg("ctr_el0")) return 0xd801;
        if (!write && reg("clidr_el1")) return 0xc801;
        if (!write && reg("ccsidr_el1")) return 0xc800;
        if (!write && reg("aidr_el1")) return 0xc807;
        if (!write && reg("dczid_el0")) return 0xd807;
        if (!write && reg("midr_el1")) return 0xc000;
        if (!write && reg("mpidr_el1")) return 0xc005;
        if (!write && reg("revidr_el1")) return 0xc006;
        if (!write && reg("isr_el1")) return 0xc608;
        if (!write && reg("currentel")) return 0xc212;
        if (!write && reg("cntvct_el0")) return 0xdf02;
        if (!write && reg("cntpct_el0")) return 0xdf01;
        if (!write && reg("id_aa64pfr0_el1")) return 0xc020;
        if (!write && reg("id_aa64pfr1_el1")) return 0xc021;
        if (!write && reg("id_aa64pfr2_el1")) return 0xc022;
        if (!write && reg("id_aa64zfr0_el1")) return 0xc024;
        if (!write && reg("id_aa64smfr0_el1")) return 0xc025;
        if (!write && reg("id_aa64fpfr0_el1")) return 0xc027;
        if (!write && reg("id_aa64dfr0_el1")) return 0xc028;
        if (!write && reg("id_aa64dfr1_el1")) return 0xc029;
        if (!write && reg("id_aa64dfr2_el1")) return 0xc02a;
        if (!write && reg("id_aa64isar0_el1")) return 0xc030;
        if (!write && reg("id_aa64isar1_el1")) return 0xc031;
        if (!write && reg("id_aa64isar2_el1")) return 0xc032;
        if (!write && reg("id_aa64mmfr0_el1")) return 0xc038;
        if (!write && reg("id_aa64mmfr1_el1")) return 0xc039;
        if (!write && reg("id_aa64mmfr2_el1")) return 0xc03a;
        if (!write && reg("id_aa64mmfr3_el1")) return 0xc03b;
        if (!write && reg("id_aa64mmfr4_el1")) return 0xc03c;
        if (!write && reg("dbgauthstatus_el1")) return 0x83f6;
        if (!write && reg("mdccsr_el0")) return 0x9808;
        if (!write && reg("dbgdtrrx_el0")) return 0x9828;
        if (!write && reg("osdtrrx_el1")) return 0x8002;
        if (!write && reg("oslsr_el1")) return 0x808c;
        if (!write && reg("rndr")) return 0xd920;
        if (!write && reg("rndrrs")) return 0xd921;
        if (!write && reg("pmceid0_el0")) return 0xdce6;
        if (!write && reg("pmceid1_el0")) return 0xdce7;
        if (write && reg("oslar_el1")) return 0x8084;
        if (write && reg("dbgdtrtx_el0")) return 0x9828;
        if (write && reg("osdtrtx_el1")) return 0x801a;
        if (write && reg("pmswinc_el0")) return 0xdce4;
        return 0;
    }

    __device__ A64SysInsn daif(bool set) {
        if (!take("#")) return {};
        unsigned imm;
        if (take("0x")) {
            if (pos==n) return {};
            char c=text[pos++];
            if (c>='0' && c<='9') imm=c-'0';
            else if (c>='a' && c<='f') imm=c-'a'+10;
            else if (c>='A' && c<='F') imm=c-'A'+10;
            else return {};
        } else imm=number();
        if (imm>15) return {};
        if (take("//")) {
            while (pos<n && text[pos]!='\n' && text[pos]!='\r') ++pos;
        }
        if (pos!=n) return {};
        return {(set ? 0xd50340dfu : 0xd50340ffu) | imm<<8, A64SysInsn::None};
    }

    __device__ bool take_ci(const char* s) {
        spaces();
        unsigned i = pos;
        while (*s) {
            if (i == n) return false;
            char c = text[i++];
            if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (c != *s++) return false;
        }
        pos = i;
        return true;
    }

    __device__ __noinline__ A64SysInsn parse() {
        if (n>100 && text[0]=='.') return encoded();
        // Generic ARM64 `sys #<op1>, c<n>, c<m>, #<op2>[, %0|xzr]` and
        // `sysl %0, #<op1>, c<n>, c<m>, #<op2>` (e.g. GCS gcsss1/gcsss2).
        if (take_ci("sysl ")) {
            if ((!take("%0") && !take("%x0")) || !take(",") || !take("#")) return {};
            unsigned op1 = number();
            if (op1 > 7 || !take(",") || !take_ci("c")) return {};
            unsigned crn = number();
            if (crn > 15 || !take(",") || !take_ci("c")) return {};
            unsigned crm = number();
            if (crm > 15 || !take(",") || !take("#")) return {};
            unsigned op2 = number();
            spaces();
            if (op2 > 7 || pos != n) return {};
            unsigned code = 0xd5280000u | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5);
            return A64SysInsn::transfer(code, false, false);
        }
        if (take_ci("sys ")) {
            if (!take("#")) return {};
            unsigned op1 = number();
            if (op1 > 7 || !take(",") || !take_ci("c")) return {};
            unsigned crn = number();
            if (crn > 15 || !take(",") || !take_ci("c")) return {};
            unsigned crm = number();
            if (crm > 15 || !take(",") || !take("#")) return {};
            unsigned op2 = number();
            if (op2 > 7) return {};
            bool zero = true;
            if (take(",")) {
                zero = take_ci("xzr");
                if (!zero && !take("%x0") && !take("%0")) return {};
            }
            spaces();
            if (pos != n) return {};
            unsigned code = 0xd5080000u | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5);
            return A64SysInsn::transfer(code, true, zero);
        }
        bool write=take_ci("msr ");
        if (write) {
            if (take_ci("daifset,")) return daif(true);
            if (take_ci("daifclr,")) return daif(false);
        } else if (!take_ci("mrs ") || (!take("%0") && !take("%x0")) || !take(",")) return {};
        spaces();
        char name[32];
        unsigned len=0;
        while (pos<n && text[pos]!=',' && text[pos]!=' ') {
            if (len==sizeof(name)) return {};
            char c=text[pos++];
            name[len++]=c>='A' && c<='Z' ? c+('a'-'A') : c;
        }
        bool zero=false;
        if (write) {
            if (!take(",")) return {};
            zero=take_ci("xzr");
            if (!zero && !take("%x0") && !take("%0")) return {};
        }
        spaces();
        if (pos!=n || !len) return {};
        unsigned field=A64SysReg{name,len,0}.reg_field(write);
        if (!field) return {};
        unsigned code=(write ? 0xd5000000u : 0xd5200000u) | field<<5;
        return A64SysInsn::transfer(code,write,zero);
    }
};

// DMB and DSB use the same CRm field for domain and access type.
__device__ inline unsigned a64_data_barrier_option(unsigned base, const char* text, unsigned n) {
    auto opt = [&](const char* s) { return dev_streq_cstr(text,n,s); };
    unsigned crm=opt("oshld") ? 1 : opt("oshst") ? 2 : opt("osh") ? 3 :
                 opt("nshld") ? 5 : opt("nshst") ? 6 : opt("nsh") ? 7 :
                 opt("ishld") ? 9 : opt("ishst") ? 10 : opt("ish") ? 11 :
                 opt("ld") ? 13 : opt("st") ? 14 : opt("sy") ? 15 : 0;
    return crm ? base | crm<<8 : 0;
}

__device__ inline unsigned a64_data_barrier(const char* text, unsigned n) {
    if (n<6) return 0;
    unsigned base=dev_streq_cstr(text,4,"dmb ") ? 0xd50330bfu :
                  dev_streq_cstr(text,4,"dsb ") ? 0xd503309fu : 0;
    return base ? a64_data_barrier_option(base,text+4,n-4) : 0;
}

__device__ inline unsigned a64_barrier(const char* text, unsigned n, bool v85) {
    auto matches = [&](const char* s) { return dev_streq_cstr(text,n,s); };
    if (matches("yield")) return 0xd503203f;
    if (matches("wfe")) return 0xd503205f;
    if (matches("wfi")) return 0xd503207f;
    if (matches("sev")) return 0xd503209f;
    if (matches("sevl")) return 0xd50320bf;
    if (matches("nop")) return 0xd503201f;
    if (matches("eret")) return 0xd69f03e0;
    if (matches("isb") || matches("isb sy")) return 0xd5033fdf;
    if (matches("ssbb")) return 0xd503309f;
    if (matches("pssbb")) return 0xd503349f;
    if (matches("hint #6")) return 0xd50320df;
    if (matches("hint #17")) return 0xd503223f;
    if (matches("hint #18")) return 0xd503225f;
    if (matches("csdb") || matches("hint #20")) return 0xd503229f;
    if (matches("ic ialluis")) return 0xd508711f;
    if (matches("ic iallu")) return 0xd508751f;
    if (v85) {
        if (matches("sb")) return 0xd50330ff;
        if (matches("bti c")) return 0xd503245f;
        if (matches("bti j")) return 0xd503249f;
        if (matches("bti jc")) return 0xd50324df;
    }
    return a64_data_barrier(text,n);
}

// Linux arm64 __tlbi(op[, arg]) templates from arch/arm64/include/asm/tlbflush.h.
// Accepts optional `.arch <isa>\n` preamble (ARM64_ASM_PREAMBLE).
struct A64TlbiInsn {
    uint32_t word;
    bool has_arg;

    __device__ __noinline__ static A64TlbiInsn parse(const char* text, unsigned len) {
        unsigned i = 0;
        auto hsp = [&]() { while (i < len && (text[i] == ' ' || text[i] == '\t')) ++i; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = i;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            i = j;
            return true;
        };
        if (take(".arch")) {
            if (i >= len || (text[i] != ' ' && text[i] != '\t')) return {};
            while (i < len && text[i] != '\n') ++i;
            if (i >= len) return {};
            ++i;
        }
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        if (!take("tlbi") || i >= len || (text[i] != ' ' && text[i] != '\t')) return {};
        hsp();
        unsigned ns = i;
        while (i < len && ((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= '0' && text[i] <= '9'))) ++i;
        unsigned nn = i - ns;
        if (!nn) return {};
        const char* op = text + ns;
        bool has_arg = false;
        if (take(",")) {
            if (!take("%x0") && !take("%0")) return {};
            has_arg = true;
        }
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        if (i != len) return {};

        auto eq = [&](const char* s) { return dev_streq_cstr(op, nn, s); };
        if (!has_arg) {
            if (eq("vmalle1"))      return {0xd508871fu, false};
            if (eq("vmalle1is"))    return {0xd508831fu, false};
            if (eq("vmalls12e1"))   return {0xd50c87dfu, false};
            if (eq("vmalls12e1is")) return {0xd50c83dfu, false};
            if (eq("alle1"))        return {0xd50c879fu, false};
            if (eq("alle1is"))      return {0xd50c839fu, false};
            if (eq("alle2"))        return {0xd50c871fu, false};
            if (eq("alle2is"))      return {0xd50c831fu, false};
            return {};
        }
        if (eq("vae1"))        return {0xd5088728u, true};
        if (eq("vae1is"))      return {0xd5088328u, true};
        if (eq("vae2"))        return {0xd50c8728u, true};
        if (eq("vae2is"))      return {0xd50c8328u, true};
        if (eq("vale1"))       return {0xd50887a8u, true};
        if (eq("vale1is"))     return {0xd50883a8u, true};
        if (eq("vale2"))       return {0xd50c87a8u, true};
        if (eq("vale2is"))     return {0xd50c83a8u, true};
        if (eq("vaae1"))       return {0xd5088768u, true};
        if (eq("vaae1is"))     return {0xd5088368u, true};
        if (eq("vaale1"))      return {0xd50887e8u, true};
        if (eq("vaale1is"))    return {0xd50883e8u, true};
        if (eq("aside1"))      return {0xd5088748u, true};
        if (eq("aside1is"))    return {0xd5088348u, true};
        if (eq("ipas2e1"))     return {0xd50c8428u, true};
        if (eq("ipas2e1is"))   return {0xd50c8028u, true};
        if (eq("ipas2le1"))    return {0xd50c84a8u, true};
        if (eq("ipas2le1is"))  return {0xd50c80a8u, true};
        if (eq("rvae1"))       return {0xd5088628u, true};
        if (eq("rvae1is"))     return {0xd5088228u, true};
        if (eq("rvale1"))      return {0xd50886a8u, true};
        if (eq("rvale1is"))    return {0xd50882a8u, true};
        if (eq("rvaae1"))      return {0xd5088668u, true};
        if (eq("rvaae1is"))    return {0xd5088268u, true};
        if (eq("rvaale1"))     return {0xd50886e8u, true};
        if (eq("rvaale1is"))   return {0xd50882e8u, true};
        if (eq("rvae2is"))     return {0xd50c8228u, true};
        if (eq("rvale2is"))    return {0xd50c82a8u, true};
        if (eq("ripas2e1is"))  return {0xd50c8048u, true};
        if (eq("ripas2le1is")) return {0xd50c80c8u, true};
        return {};
    }
};

// AArch64 `dc <op>, %0` cache maintenance templates (Rt = x8).
struct A64DcInsn {
    uint32_t word;

    __device__ __noinline__ static A64DcInsn parse(const char* text, unsigned len) {
        unsigned i = 0;
        auto hsp = [&]() { while (i < len && (text[i] == ' ' || text[i] == '\t')) ++i; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = i;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            i = j;
            return true;
        };
        if (take(".arch")) {
            if (i >= len || (text[i] != ' ' && text[i] != '\t')) return {};
            while (i < len && text[i] != '\n') ++i;
            if (i >= len) return {};
            ++i;
        }
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        if (!take("dc") || i >= len || (text[i] != ' ' && text[i] != '\t')) return {};
        hsp();
        char op[16];
        unsigned nn = 0;
        while (i < len && ((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z') ||
                           (text[i] >= '0' && text[i] <= '9'))) {
            if (nn == sizeof(op)) return {};
            char c = text[i++];
            op[nn++] = (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
        }
        if (!nn) return {};
        if (!take(",") || (!take("%x0") && !take("%0"))) return {};
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        if (i != len) return {};

        uint32_t base = op_base(op, nn);
        return {base ? (base | 8u) : 0u};
    }

    // Returns the DC encoding with Rt = 0 (bits 4:0 clear), or 0 if unknown.
    __device__ __noinline__ static uint32_t op_base(const char* op, unsigned nn) {
        auto eq = [&](const char* s) { return dev_streq_cstr(op, nn, s); };
        if (eq("ivac"))    return 0xd5087620u;
        if (eq("isw"))     return 0xd5087640u;
        if (eq("csw"))     return 0xd5087a40u;
        if (eq("cisw"))    return 0xd5087e40u;
        if (eq("zva"))     return 0xd50b7420u;
        if (eq("cvac"))    return 0xd50b7a20u;
        if (eq("cvau"))    return 0xd50b7b20u;
        if (eq("cvap"))    return 0xd50b7c20u;
        if (eq("cvadp"))   return 0xd50b7d20u;
        if (eq("civac"))   return 0xd50b7e20u;
        if (eq("igvac"))   return 0xd5087660u;
        if (eq("igsw"))    return 0xd5087680u;
        if (eq("igdvac"))  return 0xd50876a0u;
        if (eq("igdsw"))   return 0xd50876c0u;
        if (eq("cgvac"))   return 0xd50b7a60u;
        if (eq("cgsw"))    return 0xd5087a80u;
        if (eq("cgdvac"))  return 0xd50b7aa0u;
        if (eq("cgdsw"))   return 0xd5087ac0u;
        if (eq("cgvap"))   return 0xd50b7c60u;
        if (eq("cgdvap"))  return 0xd50b7ca0u;
        if (eq("cgvadp"))  return 0xd50b7d60u;
        if (eq("cgdvadp")) return 0xd50b7da0u;
        if (eq("cigvac"))  return 0xd50b7e60u;
        if (eq("cigsw"))   return 0xd5087e80u;
        if (eq("cigdvac")) return 0xd50b7ea0u;
        if (eq("cigdsw"))  return 0xd5087ec0u;
        if (eq("gva"))     return 0xd50b7460u;
        if (eq("gzva"))    return 0xd50b7480u;
        return 0u;
    }
};

// AArch64 `at <op>, %0` address translation templates (Rt = x8).
struct A64AtInsn {
    uint32_t word;

    __device__ __noinline__ static A64AtInsn parse(const char* text, unsigned len) {
        unsigned i = 0;
        auto hsp = [&]() { while (i < len && (text[i] == ' ' || text[i] == '\t')) ++i; };
        auto take = [&](const char* s) {
            hsp();
            unsigned j = i;
            while (*s) if (j >= len || text[j++] != *s++) return false;
            i = j;
            return true;
        };
        if (take(".arch")) {
            if (i >= len || (text[i] != ' ' && text[i] != '\t')) return {};
            while (i < len && text[i] != '\n') ++i;
            if (i >= len) return {};
            ++i;
        }
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        if (!take("at") || i >= len || (text[i] != ' ' && text[i] != '\t')) return {};
        hsp();
        char op[16];
        unsigned nn = 0;
        while (i < len && ((text[i] >= 'a' && text[i] <= 'z') || (text[i] >= 'A' && text[i] <= 'Z') ||
                           (text[i] >= '0' && text[i] <= '9'))) {
            if (nn == sizeof(op)) return {};
            char c = text[i++];
            op[nn++] = (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
        }
        if (!nn) return {};
        if (!take(",") || (!take("%x0") && !take("%0"))) return {};
        while (i < len && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n')) ++i;
        if (i != len) return {};

        auto eq = [&](const char* s) { return dev_streq_cstr(op, nn, s); };
        if (eq("s1e1r"))   return {0xd5087808u};
        if (eq("s1e1w"))   return {0xd5087828u};
        if (eq("s1e0r"))   return {0xd5087848u};
        if (eq("s1e0w"))   return {0xd5087868u};
        if (eq("s1e2r"))   return {0xd50c7808u};
        if (eq("s1e2w"))   return {0xd50c7828u};
        if (eq("s12e1r"))  return {0xd50c7888u};
        if (eq("s12e1w"))  return {0xd50c78a8u};
        if (eq("s12e0r"))  return {0xd50c78c8u};
        if (eq("s12e0w"))  return {0xd50c78e8u};
        if (eq("s1e1rp"))  return {0xd5087908u};
        if (eq("s1e1wp"))  return {0xd5087928u};
        if (eq("s1e1a"))   return {0xd5087948u};
        return {};
    }
};

// Parse a single BL to a bare identifier or assembler-local .L label.
// The caller has normalized tabs to spaces and stripped one final newline.
__device__ inline unsigned a64_bl_target(const char* s, unsigned n) {
    if (n < 4 || s[0]!='b' || s[1]!='l' || s[2]!=' ') return 0;
    unsigned start=3;
    while (start<n && s[start]==' ') ++start;
    unsigned i=start;
    if (i+2<=n && s[i]=='.' && s[i+1]=='L') i+=2;
    if (i==n) return 0;
    for (; i<n; ++i) {
        char c=s[i];
        if (c!='_' && !(c>='a' && c<='z') && !(c>='A' && c<='Z') &&
            !(i>start && c>='0' && c<='9')) return 0;
    }
    return start;
}

template<class Env>
__device__ inline bool a64_top_label(const Env& env, const char* name, unsigned len) {
    for (unsigned i=0; i<env.num_top_asms; ++i) {
        const char* s=env.asm_text+env.top_asm_offs[i];
        unsigned n=env.top_asm_lens[i];
        for (unsigned p=0; p<n;) {
            while (p<n && (s[p]==' ' || s[p]=='\t')) ++p;
            if (len<n-p && s[p+len]==':' && dev_streq(s+p,len,name,len)) return true;
            while (p<n && s[p++]!='\n') {}
        }
    }
    return false;
}
