#pragma once

// Bounded, straight-line capability analysis. Resolve annotations from
// declarations in this token stream, including a named first parameter.
// Do not propagate inferred lock state across a branch or indirect call.
namespace a64_locks {
struct Annotation {
    uint64_t kind, key;
    bool parameter;
};

static __device__ __noinline__ Annotation annotation(
    const TuEnv& env, TokenStreamSoA ts, unsigned start, unsigned end, unsigned use)
{
    int sid=tu_find_sym_ro(env,ts.d_src,env.sym_hash,ts.d_val[use],
                           ts.d_src+ts.d_off[use],ts.d_len[use]);
    if (sid<0) return {};
    const SymRec& s=env.syms[sid];
    if ((s.name_off & (env.pch_src ? 0xc0000000u : 0x80000000u)) || (s.kind!=SYM_FUNC && s.kind!=SYM_VAR)) return {};
    unsigned lo=start, hi=end;
    while (lo<hi) {
        unsigned m=lo+(hi-lo)/2;
        if (ts.d_off[m]<s.name_off) lo=m+1;
        else hi=m;
    }
    if (lo>=end || ts.d_off[lo]!=s.name_off || ts.d_depth[lo]) return {};
    // Top-level declarations can bypass the function matcher. Scan
    // just this parameter/attribute list, even when d_match is absent.
    auto closing = [&](unsigned open) {
        unsigned level=1;
        for (unsigned j=open+1; j<end; ++j) {
            if (ts.d_kind[j]==TK_LPAREN) ++level;
            if (ts.d_kind[j]==TK_RPAREN && !--level) return j;
        }
        return end;
    };
    unsigned i=lo+1;
    uint64_t param=0;
    if (s.kind==SYM_FUNC) {
        if (i>=end || ts.d_kind[i]!=TK_LPAREN) return {};
        unsigned close=closing(i);
        if (close>=end || close<=i) return {};
        for (unsigned p=i+1; p<close && ts.d_kind[p]!=TK_COMMA; ++p)
            if (ts.d_kind[p]==TK_IDENT) param=ts.d_val[p];
        i=close+1;
    }
    while (i+3<end && ts.d_kind[i]==TK_ATTRIBUTE && ts.d_kind[i+1]==TK_LPAREN) {
        unsigned close=closing(i+1);
        if (close>=end || close<=i+3) break;
        unsigned k=i+3;
        i=close+1;
        if (ts.d_kind[k]!=TK_IDENT || ts.d_kind[k+1]!=TK_LPAREN) continue;
        unsigned stop=closing(k+1), arg=k+2;
        if (stop>=close || arg>=stop) continue;
        if (ts.d_kind[arg]==TK_AMP || ts.d_kind[arg]==TK_STAR) ++arg;
        if (arg+1!=stop || ts.d_kind[arg]!=TK_IDENT) continue;
        uint64_t kind=ts.d_val[k], key=ts.d_val[arg];
        if (kind==decl_fnv1a_cstr("guarded_by") || kind==decl_fnv1a_cstr("pt_guarded_by") ||
            kind==decl_fnv1a_cstr("acquired_after") || kind==decl_fnv1a_cstr("acquired_before") ||
            kind==decl_fnv1a_cstr("acquire_capability") || kind==decl_fnv1a_cstr("release_capability") ||
            kind==decl_fnv1a_cstr("requires_capability") || kind==decl_fnv1a_cstr("locks_excluded") ||
            kind==decl_fnv1a_cstr("assert_capability"))
            return {kind,key,param==key};
    }
    return {};
}

static __device__ __noinline__ uint64_t check(const TuEnv& env, TokenStreamSoA ts,
                                             const TuDesc& td, const FuncJob& job) {
    const unsigned end=td.tok_start+td.tok_count;
    const auto* k=ts.d_kind;
    const auto* v=ts.d_val;
    // Function contracts describe the caller's state. Skip annotated
    // definitions unless their entry and exit states can both be modeled.
    for (unsigned j=job.body_start; j>td.tok_start; ) {
        --j;
        if (k[j]==TK_SEMI || k[j]==TK_RBRACE) break;
        if (k[j]==TK_ATTRIBUTE) return 0;
    }
    unsigned held[8], n=0;
    bool acquired[8];
    uint64_t found=0;
    auto holds = [&](uint64_t key) {
        for (unsigned j=0; j<n; ++j) if (v[held[j]]==key) return j;
        return n;
    };
    for (unsigned i=job.body_start+1; i<job.body_end; ++i) {
        if (k[i]==TK_IF || k[i]==TK_FOR || k[i]==TK_WHILE || k[i]==TK_SWITCH || k[i]==TK_DO ||
            k[i]==TK_GOTO || k[i]==TK_QUEST || k[i]==TK_LOR || k[i]==TK_LAND) return found;
        if (k[i]==TK_SIZEOF || k[i]==TK_TYPEOF || k[i]==TK_ASM || k[i]==TK_ATTRIBUTE) return found;
        if (k[i]!=TK_IDENT || k[i-1]==TK_DOT || k[i-1]==TK_ARROW) continue;
        Annotation a=annotation(env,ts,td.tok_start,end,i);
        if (!a.kind) continue;
        if (a.kind==decl_fnv1a_cstr("guarded_by") || a.kind==decl_fnv1a_cstr("pt_guarded_by")) {
            if (holds(a.key)<n) continue;
            if (a.kind==decl_fnv1a_cstr("pt_guarded_by")) {
                if (k[i-1]==TK_STAR || k[i+1]==TK_LBRACK || k[i+1]==TK_ARROW) found|=AW_THREAD;
            } else if (k[i-1]==TK_AMP) {
                if (i>=2 && (k[i-2]==TK_RETURN || k[i-2]==TK_LPAREN || k[i-2]==TK_COMMA))
                    found|=AW_THREAD_POINTER;
            } else found|=AW_THREAD;
            continue;
        }
        if (k[i+1]!=TK_LPAREN) continue;
        unsigned arg=i+2;
        if (arg>=job.body_end) continue;
        if (k[arg]==TK_AMP) ++arg;
        if (a.parameter) {
            if (arg>=job.body_end || k[arg]!=TK_IDENT ||
                (k[arg+1]!=TK_RPAREN && k[arg+1]!=TK_COMMA)) return found;
            a.key=v[arg];
        }
        unsigned h=holds(a.key);
        if (a.kind==decl_fnv1a_cstr("requires_capability")) {
            if (h==n) found|=AW_THREAD;
        } else if (a.kind==decl_fnv1a_cstr("locks_excluded")) {
            if (h<n) found|=AW_THREAD;
        } else if (a.kind==decl_fnv1a_cstr("release_capability")) {
            if (h==n) found|=AW_THREAD;
            else { --n; held[h]=held[n]; acquired[h]=acquired[n]; }
        } else if (a.kind==decl_fnv1a_cstr("acquire_capability") ||
                   a.kind==decl_fnv1a_cstr("assert_capability")) {
            bool acquire=a.kind==decl_fnv1a_cstr("acquire_capability");
            if (h<n) { if (acquire) found|=AW_THREAD; continue; }
            if (n==8) return found;
            // Global (non-parameter) capability names may be absent at
            // the call site. Find the token in the declaration instead.
            if (!a.parameter) {
                for (arg=td.tok_start; arg<end; ++arg)
                    if (k[arg]==TK_IDENT && v[arg]==a.key) break;
                if (arg==end) return found;
            }
            if (acquire && (env.warnings.enabled & (AW_THREAD | AW_THREAD_BETA))) {
                uint64_t order_bit=(env.warnings.enabled & AW_THREAD_BETA) ? AW_THREAD_BETA : AW_THREAD;
                Annotation order=annotation(env,ts,td.tok_start,end,arg);
                if (order.kind==decl_fnv1a_cstr("acquired_before") && holds(order.key)<n)
                    found|=order_bit;
                for (unsigned j=0; j<n; ++j) {
                    order=annotation(env,ts,td.tok_start,end,held[j]);
                    if (order.kind==decl_fnv1a_cstr("acquired_after") && order.key==a.key)
                        found|=order_bit;
                }
            }
            held[n]=arg;
            acquired[n++]=acquire;
        }
    }
    for (unsigned j=0; j<n; ++j) if (acquired[j]) found|=AW_THREAD;
    return found;
}
} // namespace a64_locks
