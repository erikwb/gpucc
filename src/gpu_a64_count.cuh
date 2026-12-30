#pragma once

// Propagate count-leading/trailing-zero expressions through small static
// integer wrappers before call-graph pruning. Keep a separate result for
// zero so a guarded builtin is folded only if its fallback also matches.
namespace a64_count {
enum Kind : uint8_t { Unknown, Input, Constant, Leading, Trailing };
struct Value {
    unsigned bias;
    Kind kind;
    uint8_t bits;
    bool negative;
};
struct Summary {
    unsigned sym, input_bits, zero;
    Value nonzero;
};

// Track only low 32 result bits. A nonconstant result has the form
// bias +/- count(input). No other arithmetic on the input is allowed.
__device__ __noinline__ Value evaluate(const IrOp* ops, unsigned n, unsigned bits,
                                       const Summary* known, unsigned count, bool zero) {
    Value r[16]{}, slots[8]{}, stack[4]{};
    r[RDI]={0,Input,(uint8_t)bits,false};
    unsigned sp=0;
    for (unsigned i=0; i<n; ++i) {
        const IrOp& op=ops[i];
        unsigned a=op.r1, b=op.r2, v=op.imm;
        if (op.flags & 0x30) return {};
        if (op.op==IR_NOP || op.op==IR_PROLOGUE_SUB_RSP) continue;
        if (i==0 && op.op==IR_PUSH && a==RBP) continue;
        if (i==1 && op.op==IR_MOV_RR64 && a==RBP && b==RSP) continue;
        if (op.op==IR_LEAVE && !sp && i+1<n && ops[i+1].op==IR_RET) return r[RAX];
        if (op.op==IR_JMP && v>i && v<n) { i=v-1; continue; }
        if (a>=16 || b>=16) return {};
        Value& dst=r[a];
        Value src=r[b];
        if (op.op==IR_PUSH && sp<4) { stack[sp++]=dst; continue; }
        if (op.op==IR_POP && sp) { dst=stack[--sp]; continue; }
        if ((op.op==IR_TEST_RR64 || op.op==IR_TEST_RR32) && a==b && dst.kind==Input &&
            (op.op==IR_TEST_RR64 || bits==32) && i+1<n) {
            const IrOp& branch=ops[++i];
            if (branch.op!=IR_JCC || (branch.r1!=CC_E && branch.r1!=CC_NE) ||
                branch.imm<=i || branch.imm>=n) return {};
            if (zero==(branch.r1==CC_E)) i=branch.imm-1;
            continue;
        }
        // The only stack memory admitted is the compiler's private,
        // aligned spill slots and the fixed one-register call sequence.
        if (op.op==IR_MOV_RR64 && a==R11 && b==RSP && i+6<n) {
            const IrOp* c=ops+i;
            if (c[1].op!=IR_SUB_RI64 || c[1].r1!=RSP || c[1].imm!=16 ||
                c[2].op!=IR_AND_RI64 || c[2].r1!=RSP || (int)c[2].imm!=-16 ||
                c[3].op!=IR_MOV_MR64 || c[3].r1!=RSP || c[3].r2!=R11 || c[3].imm ||
                c[4].op!=IR_MOV_RM64 || c[4].r1!=RDI || c[4].r2!=RBP ||
                c[5].op!=IR_CALL_SYM || c[6].op!=IR_MOV_RM64 || c[6].r1!=RSP ||
                c[6].r2!=RSP || c[6].imm) return {};
            unsigned slot=0u-unsigned(c[4].imm);
            if (!slot || slot>64 || slot%8 || slots[slot/8-1].kind!=Input) return {};
            unsigned j=0;
            while (j<count && known[j].sym!=c[5].imm) ++j;
            if (j==count) return {};
            const Summary& fn=known[j];
            if (bits!=fn.input_bits && !(bits==32 && fn.nonzero.kind==Trailing)) return {};
            for (auto& reg : r) reg={};
            r[RAX]=zero ? Value{fn.zero,Constant,0,false} : fn.nonzero;
            i+=6;
            continue;
        }
        if ((op.op==IR_MOV_MR64 || (op.op==IR_MOV_MR32 && bits==32)) &&
            a==RBP && v && !(v&7) && 0u-v<=64) {
            slots[(0u-v)/8-1]=src;
            continue;
        }
        if (a==RBP || a==RSP) return {};
        if ((op.op==IR_MOV_RM64 || op.op==IR_MOV_RM32 || op.op==IR_MOVSXD_RM) &&
            b==RBP && v && !(v&7) && 0u-v<=64) {
            src=slots[(0u-v)/8-1];
            if (op.op!=IR_MOV_RM64 && src.kind==Input && bits!=32) return {};
            dst=src;
        } else if (op.op==IR_MOV_RR64 || op.op==IR_MOV_RR32 || op.op==IR_MOVSXD_RR) {
            if (op.op!=IR_MOV_RR64 && src.kind==Input && bits!=32) return {};
            dst=src;
        } else if (op.op==IR_MOV_RI32 || op.op==IR_MOV_RI64) {
            dst={v,Constant,0,false};
        } else if (op.op==IR_IMUL_RRI64 && src.kind==Constant) {
            dst={src.bias*v,Constant,0,false};
        } else if (op.op==IR_IMUL_RR64 && src.kind==Constant && dst.kind==Constant) {
            dst.bias*=src.bias;
        } else if ((op.op==IR_BSR32 || op.op==IR_BSR64 || op.op==IR_BSF32 || op.op==IR_BSF64) &&
                   src.kind==Input) {
            bool leading=op.op==IR_BSR32 || op.op==IR_BSR64;
            unsigned width=(op.op==IR_BSR32 || op.op==IR_BSF32) ? 32 : 64;
            if (width!=bits && (leading || bits!=32)) return {};
            if (leading) {
                if (++i>=n || ops[i].op!=IR_XOR_RI64 || ops[i].r1!=a || ops[i].imm!=width-1) return {};
            }
            dst=zero ? Value{width,Constant,0,false}
                     : Value{0,leading ? Leading : Trailing,(uint8_t)width,false};
        } else if (op.op==IR_ADD_RI64 || op.op==IR_ADD_RI32 || op.op==IR_SUB_RI64 || op.op==IR_SUB_RI32) {
            if (dst.kind<Constant) return {};
            dst.bias+=(op.op==IR_ADD_RI64 || op.op==IR_ADD_RI32) ? v : 0u-v;
        } else if (op.op==IR_SUB_RR64 || op.op==IR_SUB_RR32 || op.op==IR_ADD_RR64 || op.op==IR_ADD_RR32) {
            bool sub=op.op==IR_SUB_RR64 || op.op==IR_SUB_RR32;
            if (src.kind<Constant || dst.kind<Constant) return {};
            unsigned result=dst.bias+(sub ? 0u-src.bias : src.bias);
            if (src.kind!=Constant) {
                if (dst.kind!=Constant) return {};
                dst=src;
                dst.negative^=sub;
            }
            dst.bias=result;
        } else return {};
    }
    return {};
}

} // namespace a64_count

#include "gpu_a64_digit.cuh"
#include "gpu_a64_subtract.cuh"

namespace a64_count {
// A warp owns one translation unit. Each round reads only summaries
// published by earlier rounds. Cap propagation at two levels of calls.
static __global__ void simplify(const TuDesc* tus, const TuEnv* envs, FuncJob* jobs,
                                IrOp* ir, IrFuncMeta* meta, TokenStreamSoA ts,
                                const uint8_t* icf_has_dup = nullptr) {
    __shared__ Summary known[64];
    const TuDesc& tu=tus[blockIdx.x];
    const TuEnv& env=envs[blockIdx.x];
    unsigned lane=threadIdx.x, count=0;
    bool subtract_helper=false;
    for (unsigned pass=0; pass<3; ++pass) {
        unsigned available=count;
        for (unsigned base=0; base<tu.func_count; base+=32) {
            Summary result{};
            bool publish=false;
            unsigned j=tu.func_start+base+lane;
            if (base+lane<tu.func_count) {
                const FuncJob& job=jobs[j];
                IrFuncMeta& fm=meta[j];
                const TypeRec& ft=env.types[job.type_id];
                bool shared_ir = (job.func_flags & 512u) != 0 || (icf_has_dup && icf_has_dup[j] != 0);
                if (!pass && !shared_ir && ft.members_count==3 && fm.ir_len>=16 && fm.ir_len<=64 &&
                    a64_subtract::fold(env,ts,tu,jobs,ir,meta,j,false))
                    subtract_helper |= (job.func_flags & 1u)!=0;
                if (!job.error_code && !(job.func_flags & 256u) && fm.ir_len>=4 && fm.ir_len<=64 &&
                    ft.members_count==1 && !ft.is_variadic && (env.types[ft.base].kind==TY_I32 ||
                    env.types[ft.base].kind==TY_U32) && job.body_end<ts.total_tokens) {
                    const TypeRec& param=env.types[env.params[ft.members_start].type_id];
                    IrOp* ops=ir+fm.ir_off;
                    bool candidate=false;
                    if (param.kind>=TY_I32 && param.kind<=TY_U64) {
                        for (unsigned k=0; k<fm.ir_len; ++k)
                            candidate |= pass ? ops[k].op==IR_CALL_SYM :
                                (ops[k].op>=IR_BSR32 && ops[k].op<=IR_BSF64);
                    }
                    if (candidate) {
                        unsigned start=job.body_start;
                        while (start>tu.tok_start && ts.d_kind[start-1]!=TK_SEMI &&
                               ts.d_kind[start-1]!=TK_RBRACE) --start;
                        for (unsigned k=start; k<job.body_end; ++k)
                            if (ts.d_kind[k]==TK_VOLATILE || ts.d_kind[k]==TK_ASM ||
                                (ts.d_kind[k]==TK_IDENT && (ts.d_val[k]==decl_fnv1a_cstr("noinline") ||
                                 ts.d_val[k]==decl_fnv1a_cstr("__noinline__")))) candidate=false;
                    }
                    if (candidate) {
                        unsigned bits=param.size*8;
                        Value nz=evaluate(ops,fm.ir_len,bits,known,available,false);
                        if (nz.kind==Leading || nz.kind==Trailing) {
                            Value z=evaluate(ops,fm.ir_len,bits,known,available,true);
                            if (z.kind==Constant) {
                                const SymRec& sym=env.syms[job.sym_id];
                                publish=(job.func_flags & 1u) && sym.linkage==LINK_STATIC && !sym.is_alias && !sym.is_weak;
                                for (unsigned k=0; k<available; ++k)
                                    if (known[k].sym==job.sym_id) publish=false;
                                result={job.sym_id,bits,z.bias,nz};
                                if (!shared_ir && !nz.bias && !nz.negative && z.bias==nz.bits) {
                                    ops[0]={IR_A64_COUNT,nz.bits,(uint8_t)(nz.kind==Trailing),0,bits,0};
                                    fm.ir_len=1;
                                }
                            }
                        }
                    }
                }
            }
            unsigned mask=__ballot_sync(0xffffffffu,publish);
            unsigned slot=count+__popc(mask & ((1u<<lane)-1));
            if (publish && slot<64) known[slot]=result;
            count+=__popc(mask);
            if (count>64) count=64;
        }
        __syncwarp();
        if (count==available) break;
    }
    // All lanes have published their loop summaries. Only non-inline
    // callers are rewritten here, so static inline callees stay immutable.
    if (__any_sync(0xffffffffu,subtract_helper)) {
        for (unsigned k=lane;k<tu.func_count;k+=32) {
            unsigned j=tu.func_start+k;
            if (!(jobs[j].func_flags & (1u | 512u)) && !(icf_has_dup && icf_has_dup[j]) &&
                env.types[jobs[j].type_id].members_count==3)
                a64_subtract::fold(env,ts,tu,jobs,ir,meta,j,true);
        }
        __syncwarp();
    }
    if (!count) return;
    // The loop matcher needs fused comparisons and promoted locals, but
    // must remove calls before reachability. Run the normal allocator once
    // for callers of a known helper, even if the loop later fails to match.
    __shared__ OptWarpSmem scratch;
    for (unsigned base=0; base<tu.func_count; base+=32) {
        unsigned j=tu.func_start+base+lane;
        bool candidate=false;
        if (base+lane<tu.func_count) {
            const FuncJob& job=jobs[j];
            const IrFuncMeta& fm=meta[j];
            const TypeRec& ft=env.types[job.type_id];
            if (!job.error_code && !(job.func_flags & (256u|512u|1024u)) &&
                !(icf_has_dup && icf_has_dup[j]) &&
                fm.ir_len>=20 && fm.ir_len<=128 && job.body_end<ts.total_tokens &&
                job.body_end>job.body_start+1 && ft.members_count==1 && !ft.is_variadic &&
                env.types[ft.base].kind==TY_U64 &&
                env.types[env.params[ft.members_start].type_id].kind==TY_U64) {
                for (unsigned i=0; i<fm.ir_len; ++i) {
                    const IrOp& op=ir[fm.ir_off+i];
                    if (op.op!=IR_CALL_SYM) continue;
                    for (unsigned h=0; h<count; ++h)
                        candidate |= known[h].sym==op.imm;
                }
            }
        }
        unsigned mask=__ballot_sync(0xffffffffu,candidate);
        while (mask) {
            unsigned id=tu.func_start+base+__ffs(mask)-1;
            opt_regalloc_warp(id,lane,scratch,jobs,envs,ts.d_src,ir,meta);
            __syncwarp();
            mask &= mask-1;
        }
        if (!candidate) continue;
        FuncJob& job=jobs[j];
        job.func_flags |= FJ_EARLY_REGALLOC;
        IrFuncMeta& fm=meta[j];
        IrOp* ops=ir+fm.ir_off;
        a64_digit::Loop loop{ops,fm.ir_len};
        if (!loop.match(known,count)) continue;
        unsigned start=job.body_start;
        while (start && ts.d_kind[start-1]!=TK_SEMI && ts.d_kind[start-1]!=TK_RBRACE) --start;
        bool safe=true;
        for (unsigned t=start; t<job.body_end; ++t)
            if (ts.d_kind[t]==TK_VOLATILE || ts.d_kind[t]==TK_ASM) safe=false;
        if (!safe) continue;
        ops[0]={IR_A64_DIGIT_LOOP,(uint8_t)loop.digit_shift,(uint8_t)loop.step,0,loop.limit,0};
        fm.ir_len=1;
    }
}
} // namespace a64_count
